//! Pure-Rust Alpine Linux `APK` v2 package manager (`crates/pkg-manager`).
//!
//! Provides offline RSA-SHA1/SHA256 `.SIGN.RSA` verification against official Alpine release
//! keys, `APKINDEX.tar.gz` parsing, topological dependency resolution, and transactional
//! `overlayfs` / persistent root installation without C libraries or shell scriptlets.

#![forbid(unsafe_code)]

pub mod crypto;
pub mod db;
pub mod index;
pub mod repo_builder;
pub mod transport;

use crate::crypto::{verify_and_extract_apkindex, verify_apk_archive, KeyRing, VerifiedApkPayload};
use crate::db::{
    extract_verified_data_tar, normalize_archive_rel_path, prescan_and_validate_data_tar,
    prune_empty_dirs, verify_installed_binary, write_string_atomic, InstalledPackageRecord,
    PkgDatabase,
};
use crate::index::{parse_apkindex, resolve_install_plan, search_entries, ApkIndexEntry};
use crate::transport::fetch_repo_artifact;
use abi_contract::{PackageSummary, StateSnapshot};
use std::collections::BTreeSet;
use std::fs;
use std::os::unix::fs::PermissionsExt as _;
use std::path::{Path, PathBuf};

const INDEX_CACHE_FILENAME: &str = "index-cache.json";

/// Configuration and persistent paths for [`ApkPackageManager`].
#[derive(Debug, Clone)]
pub struct ApkConfig {
    pub root_dir: PathBuf,
    pub cache_dir: PathBuf,
    pub db_path: PathBuf,
    pub arch: String,
    pub repositories: Vec<String>,
    pub extra_keys_dir: Option<PathBuf>,
    pub allow_untrusted: bool,
}

impl Default for ApkConfig {
    fn default() -> Self {
        let arch = if cfg!(target_arch = "aarch64") {
            "aarch64"
        } else {
            "x86_64"
        };
        Self {
            root_dir: PathBuf::from("/"),
            cache_dir: PathBuf::from("/var/cache/apk"),
            db_path: PathBuf::from("/var/lib/svc0/pkgdb.json"),
            arch: arch.to_string(),
            repositories: vec![
                "http://dl-cdn.alpinelinux.org/alpine/v3.21/main".to_string(),
                "http://dl-cdn.alpinelinux.org/alpine/v3.21/community".to_string(),
            ],
            extra_keys_dir: None,
            allow_untrusted: false,
        }
    }
}

impl ApkConfig {
    /// Resolve active repositories, preferring non-empty, non-comment lines from
    /// `{root_dir}/etc/apk/repositories` when that file exists and contains entries.
    pub fn active_repositories(&self) -> Vec<String> {
        let repos_file = self.root_dir.join("etc/apk/repositories");
        if let Ok(contents) = fs::read_to_string(&repos_file) {
            let parsed: Vec<String> = contents
                .lines()
                .map(str::trim)
                .filter(|line| !line.is_empty() && !line.starts_with('#'))
                .map(ToOwned::to_owned)
                .collect();
            if !parsed.is_empty() {
                return parsed;
            }
        }
        self.repositories.clone()
    }
}

/// Pure-Rust Alpine APK v2 package manager handle.
#[derive(Debug, Clone, Default)]
pub struct ApkPackageManager {
    config: ApkConfig,
}

impl ApkPackageManager {
    pub fn new(config: ApkConfig) -> Self {
        Self { config }
    }

    pub fn config(&self) -> &ApkConfig {
        &self.config
    }

    fn index_cache_path(&self) -> PathBuf {
        self.config.cache_dir.join(INDEX_CACHE_FILENAME)
    }

    fn load_or_sync_index(&self) -> Result<Vec<ApkIndexEntry>, String> {
        let cache_path = self.index_cache_path();
        if !cache_path.is_file() {
            self.sync_indexes()?;
        }
        let raw = fs::read_to_string(&cache_path)
            .map_err(|e| format!("failed reading cached APKINDEX '{}': {e}", cache_path.display()))?;
        serde_json::from_str(&raw)
            .map_err(|e| format!("corrupt cached APKINDEX JSON '{}': {e}", cache_path.display()))
    }

    /// Download, RSA-verify, parse, and cache `APKINDEX.tar.gz` across all active repositories,
    /// returning the total number of indexed package stanzas.
    pub fn sync_indexes(&self) -> Result<usize, String> {
        let repos = self.config.active_repositories();
        if repos.is_empty() {
            return Err("no APK repositories configured".to_string());
        }

        let keyring = KeyRing::from_config(&self.config)?;
        let mut all_entries = Vec::new();

        for repo_url in &repos {
            let raw_index =
                fetch_repo_artifact(repo_url, &self.config.arch, "APKINDEX.tar.gz")?;
            let index_text =
                verify_and_extract_apkindex(&raw_index, &keyring, self.config.allow_untrusted)?;
            let parsed = parse_apkindex(&index_text, repo_url);
            all_entries.extend(parsed);
        }

        let serialized = serde_json::to_string(&all_entries)
            .map_err(|e| format!("failed serializing index cache: {e}"))?;
        write_string_atomic(&self.index_cache_path(), &serialized)?;

        Ok(all_entries.len())
    }

    /// Case-insensitive package search over `name` and `description`, ranked with exact/prefix
    /// matches first, capped at [`abi_contract::MAX_PACKAGE_ROWS`].
    pub fn search(&self, query: &str) -> Result<Vec<PackageSummary>, String> {
        let entries = self.load_or_sync_index()?;
        let (db, _) = PkgDatabase::load_if_exists(&self.config.db_path)?;
        let installed_names: BTreeSet<String> = db.packages.keys().cloned().collect();
        Ok(search_entries(&entries, query, &installed_names))
    }

    /// List all packages currently installed in `db_path`, sorted ascending by package name.
    pub fn list_installed(&self) -> Result<Vec<PackageSummary>, String> {
        let (db, _) = PkgDatabase::load_if_exists(&self.config.db_path)?;
        Ok(db.list_summaries())
    }

    /// Resolve the topological install plan for `name` (auto-syncing index if needed) and capture
    /// pre-mutation `pkgdb.json` + preexisting regular files at target extraction paths.
    pub fn snapshot_before_install(&self, name: &str) -> Result<StateSnapshot, String> {
        let entries = self.load_or_sync_index()?;
        let (db, previous_pkgdb_json) = PkgDatabase::load_if_exists(&self.config.db_path)?;
        let installed_caps = db.installed_capabilities();
        let plan = resolve_install_plan(&entries, name, &installed_caps)?;
        let keyring = KeyRing::from_config(&self.config)?;

        let mut seen_rel_paths = BTreeSet::new();
        let mut preexisting_files: Vec<(String, Vec<u8>, u32)> = Vec::new();

        for pkg_entry in &plan {
            let apk_filename = pkg_entry.apk_filename();
            let raw_apk =
                fetch_repo_artifact(&pkg_entry.repo_url, &self.config.arch, &apk_filename)?;
            let verified = verify_apk_archive(
                &raw_apk,
                Some(&pkg_entry.checksum),
                &keyring,
                self.config.allow_untrusted,
            )?;
            let touched_paths = prescan_and_validate_data_tar(&verified.data_tar_bytes)?;
            for rel_str in touched_paths {
                if !seen_rel_paths.insert(rel_str.clone()) {
                    continue;
                }
                let disk_path = self.config.root_dir.join(&rel_str);
                if let Ok(meta) = fs::symlink_metadata(&disk_path) {
                    if meta.file_type().is_file() {
                        let bytes = fs::read(&disk_path).map_err(|e| {
                            format!(
                                "failed snapshotting preexisting file '{}': {e}",
                                disk_path.display()
                            )
                        })?;
                        let mode = meta.permissions().mode() & 0o777;
                        preexisting_files.push((rel_str, bytes, mode));
                    }
                }
            }
        }

        Ok(StateSnapshot::PackageTransaction {
            package_name: name.to_string(),
            previous_pkgdb_json,
            preexisting_files,
        })
    }

    /// Download, cryptographically verify, and extract missing dependencies + `name` into
    /// `root_dir`, updating `db_path` (`pkgdb.json`) with per-file SHA-256 digests.
    pub fn install_package(&self, name: &str) -> Result<String, String> {
        let entries = self.load_or_sync_index()?;
        let (mut db, _) = PkgDatabase::load_if_exists(&self.config.db_path)?;
        let installed_caps = db.installed_capabilities();
        let plan = resolve_install_plan(&entries, name, &installed_caps)?;

        if plan.is_empty() {
            return Ok(format!("package '{name}' is already installed"));
        }

        let keyring = KeyRing::from_config(&self.config)?;

        // Phase 1: Download, RSA/checksum-verify, and pre-validate EVERY `.apk` in the plan
        // BEFORE mutating `root_dir` or `pkgdb.json`.
        let mut verified_plan: Vec<(&ApkIndexEntry, VerifiedApkPayload)> =
            Vec::with_capacity(plan.len());
        for pkg_entry in &plan {
            let apk_filename = pkg_entry.apk_filename();
            let raw_apk =
                fetch_repo_artifact(&pkg_entry.repo_url, &self.config.arch, &apk_filename)?;
            let verified = verify_apk_archive(
                &raw_apk,
                Some(&pkg_entry.checksum),
                &keyring,
                self.config.allow_untrusted,
            )?;
            if verified.pkginfo.pkgname != pkg_entry.name {
                return Err(format!(
                    "APK package name mismatch: expected '{}', .PKGINFO declared '{}'",
                    pkg_entry.name, verified.pkginfo.pkgname
                ));
            }
            prescan_and_validate_data_tar(&verified.data_tar_bytes)?;
            verified_plan.push((pkg_entry, verified));
        }

        // Phase 2: Extract verified payloads in topological order and update `pkgdb.json`.
        let mut installed_labels = Vec::with_capacity(verified_plan.len());
        let mut total_files = 0usize;

        for (pkg_entry, verified) in verified_plan {
            let (files, symlinks, dirs) =
                extract_verified_data_tar(&self.config.root_dir, &verified.data_tar_bytes)?;
            total_files += files.len();

            let deps = if !pkg_entry.dependencies.is_empty() {
                pkg_entry.dependencies.clone()
            } else {
                verified.pkginfo.dependencies
            };
            let provs = if !pkg_entry.provides.is_empty() {
                pkg_entry.provides.clone()
            } else {
                verified.pkginfo.provides
            };

            let record = InstalledPackageRecord {
                name: pkg_entry.name.clone(),
                version: pkg_entry.version.clone(),
                description: if !pkg_entry.description.is_empty() {
                    pkg_entry.description.clone()
                } else {
                    verified.pkginfo.pkgdesc
                },
                arch: if !pkg_entry.arch.is_empty() {
                    pkg_entry.arch.clone()
                } else {
                    verified.pkginfo.arch
                },
                installed_bytes: if pkg_entry.installed_bytes > 0 {
                    pkg_entry.installed_bytes
                } else {
                    verified.pkginfo.installed_bytes
                },
                dependencies: deps,
                provides: provs,
                files,
                symlinks,
                dirs,
            };

            installed_labels.push(format!("{}-{}", record.name, record.version));
            db.packages.insert(record.name.clone(), record);
        }

        db.save_atomic(&self.config.db_path)?;
        Ok(format!(
            "installed {} package(s) [{}] ({} verified files)",
            installed_labels.len(),
            installed_labels.join(", "),
            total_files
        ))
    }

    /// Roll back a [`StateSnapshot::PackageTransaction`], deleting newly extracted files/symlinks,
    /// restoring overwritten preexisting files (bytes + mode), and restoring `previous_pkgdb_json`.
    pub fn restore_transaction(&self, snapshot: &StateSnapshot) -> Result<String, String> {
        let StateSnapshot::PackageTransaction {
            package_name,
            previous_pkgdb_json,
            preexisting_files,
        } = snapshot
        else {
            return Err("invalid StateSnapshot variant passed to restore_transaction (expected PackageTransaction)".to_string());
        };

        let (current_db, _) = PkgDatabase::load_if_exists(&self.config.db_path)?;
        let prev_db = PkgDatabase::from_json_or_empty(previous_pkgdb_json)?;

        let current_paths = current_db.all_tracked_paths();
        let prev_paths = prev_db.all_tracked_paths();
        let preexisting_set: BTreeSet<&str> =
            preexisting_files.iter().map(|(p, _, _)| p.as_str()).collect();

        let mut removed_count = 0usize;
        for path_str in current_paths.difference(&prev_paths) {
            if preexisting_set.contains(path_str.as_str()) {
                continue;
            }
            let Ok(Some(rel_path)) = normalize_archive_rel_path(Path::new(path_str)) else {
                continue;
            };
            let disk_path = self.config.root_dir.join(&rel_path);
            if fs::symlink_metadata(&disk_path).is_ok() && fs::remove_file(&disk_path).is_ok() {
                removed_count += 1;
            }
        }

        let current_dirs = current_db.all_tracked_dirs();
        let prev_dirs = prev_db.all_tracked_dirs();
        let added_dirs: Vec<String> = current_dirs.difference(&prev_dirs).cloned().collect();
        prune_empty_dirs(&self.config.root_dir, added_dirs);

        // Restore preexisting regular files (bytes + mode).
        for (rel_str, bytes, mode) in preexisting_files {
            let Some(rel_path) = normalize_archive_rel_path(Path::new(rel_str))? else {
                continue;
            };
            let disk_path = self.config.root_dir.join(&rel_path);
            if let Some(parent) = disk_path.parent() {
                fs::create_dir_all(parent).map_err(|e| {
                    format!(
                        "failed recreating parent dir '{}' during rollback: {e}",
                        parent.display()
                    )
                })?;
            }
            if fs::symlink_metadata(&disk_path).is_ok() {
                let _ = fs::remove_file(&disk_path);
            }
            fs::write(&disk_path, bytes).map_err(|e| {
                format!(
                    "failed restoring preexisting file '{}' during rollback: {e}",
                    disk_path.display()
                )
            })?;
            fs::set_permissions(&disk_path, fs::Permissions::from_mode(mode & 0o777)).map_err(
                |e| {
                    format!(
                        "failed restoring mode on '{}' during rollback: {e}",
                        disk_path.display()
                    )
                },
            )?;
        }

        if previous_pkgdb_json.is_empty() {
            if self.config.db_path.exists() {
                let _ = fs::remove_file(&self.config.db_path);
            }
        } else {
            write_string_atomic(&self.config.db_path, previous_pkgdb_json)?;
        }

        Ok(format!(
            "rolled back package transaction for '{package_name}' (removed {removed_count} newly added files, restored {} preexisting files)",
            preexisting_files.len()
        ))
    }

    /// Remove an installed package, deleting its owned files/symlinks not shared with any other
    /// remaining installed package, and updating `pkgdb.json`.
    pub fn remove_package(&self, name: &str) -> Result<String, String> {
        let (mut db, _) = PkgDatabase::load_if_exists(&self.config.db_path)?;
        let removed_pkg = db
            .packages
            .remove(name)
            .ok_or_else(|| format!("package '{name}' is not installed"))?;

        let retained_paths = db.all_tracked_paths();
        let retained_dirs = db.all_tracked_dirs();

        let mut deleted_files = 0usize;
        for file_rec in &removed_pkg.files {
            if retained_paths.contains(&file_rec.path) {
                continue;
            }
            if let Ok(Some(rel_path)) = normalize_archive_rel_path(Path::new(&file_rec.path)) {
                let disk_path = self.config.root_dir.join(&rel_path);
                if fs::symlink_metadata(&disk_path).is_ok() && fs::remove_file(&disk_path).is_ok() {
                    deleted_files += 1;
                }
            }
        }

        for sym_str in &removed_pkg.symlinks {
            if retained_paths.contains(sym_str) {
                continue;
            }
            if let Ok(Some(rel_path)) = normalize_archive_rel_path(Path::new(sym_str)) {
                let disk_path = self.config.root_dir.join(&rel_path);
                if fs::symlink_metadata(&disk_path).is_ok() && fs::remove_file(&disk_path).is_ok() {
                    deleted_files += 1;
                }
            }
        }

        let removable_dirs: Vec<String> = removed_pkg
            .dirs
            .into_iter()
            .filter(|d| !retained_dirs.contains(d))
            .collect();
        prune_empty_dirs(&self.config.root_dir, removable_dirs);

        db.save_atomic(&self.config.db_path)?;
        Ok(format!(
            "removed package '{}-{}' ({deleted_files} unshared files deleted)",
            removed_pkg.name, removed_pkg.version
        ))
    }

    /// Verify that `path` (resolved relative to `root_dir`) is an executable non-shell binary
    /// owned by an installed package in `pkgdb.json` whose on-disk SHA-256 matches the recorded digest.
    pub fn is_verified_binary(&self, path: &Path) -> bool {
        let Ok((db, _)) = PkgDatabase::load_if_exists(&self.config.db_path) else {
            return false;
        };
        verify_installed_binary(&self.config.root_dir, &db, path)
    }
}

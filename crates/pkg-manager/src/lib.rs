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
    prune_empty_dirs, verify_installed_binary, verify_owned_file_bytes_in_db,
    verify_owned_file_in_db, write_string_atomic, InstalledPackageRecord, PkgDatabase,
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

    /// Verify that `path` (resolved safely inside `root_dir`) is a regular non-shell file owned
    /// by an installed package in `pkgdb.json` whose live SHA-256 matches the recorded digest,
    /// returning `Some(pkg_name)` on match.
    pub fn verify_owned_file(&self, path: &Path) -> Option<String> {
        let (db, _) = PkgDatabase::load_if_exists(&self.config.db_path).ok()?;
        verify_owned_file_in_db(&self.config.root_dir, &db, path, false)
    }

    /// Single-read TOCTOU-free variant verifying already-read `contents` for `path` against `pkgdb.json`.
    pub fn verify_owned_file_bytes(&self, path: &Path, contents: &[u8]) -> Option<String> {
        let (db, _) = PkgDatabase::load_if_exists(&self.config.db_path).ok()?;
        verify_owned_file_bytes_in_db(&self.config.root_dir, &db, path, contents, false)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::crypto::{split_gzip_streams, verify_and_extract_apkindex, verify_apk_archive};
    use crate::repo_builder::{
        build_signed_apk_bytes, build_signed_apkindex_bytes, build_signed_repo,
        generate_signing_keypair, SyntheticApkSpec,
    };
    use std::io::{BufRead as _, BufReader, Write as _};
    use std::net::TcpListener;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Arc;
    use std::thread;
    use std::time::{SystemTime, UNIX_EPOCH};

    struct TempTestDir {
        path: PathBuf,
    }

    impl TempTestDir {
        fn new(prefix: &str) -> Self {
            let nanos = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos();
            let pid = std::process::id();
            let path = std::env::temp_dir().join(format!("svc0-pkgmgr-{prefix}-{pid}-{nanos}"));
            fs::create_dir_all(&path).expect("create temp test dir");
            Self { path }
        }

        fn path(&self) -> &Path {
            &self.path
        }
    }

    impl Drop for TempTestDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    /// Spawn a minimal synchronous loopback HTTP/1.1 server supporting:
    /// - `302 Found` redirect from `/redirect/...` -> `/repo/...`
    /// - `Transfer-Encoding: chunked` on `APKINDEX.tar.gz`
    /// - `Content-Length` on `.apk` files
    fn spawn_loopback_http_repo_server(
        repo_root: PathBuf,
    ) -> (String, Arc<AtomicBool>, thread::JoinHandle<()>) {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback port");
        let addr = listener.local_addr().expect("local_addr");
        listener
            .set_nonblocking(true)
            .expect("set_nonblocking listener");

        let stop = Arc::new(AtomicBool::new(false));
        let stop_flag = Arc::clone(&stop);

        let handle = thread::spawn(move || {
            while !stop_flag.load(Ordering::Relaxed) {
                match listener.accept() {
                    Ok((mut stream, _peer)) => {
                        let _ = stream.set_read_timeout(Some(std::time::Duration::from_secs(5)));
                        let _ = stream.set_write_timeout(Some(std::time::Duration::from_secs(5)));
                        let mut reader = BufReader::new(stream.try_clone().expect("clone stream"));
                        let mut req_line = String::new();
                        if reader.read_line(&mut req_line).unwrap_or(0) == 0 {
                            continue;
                        }
                        loop {
                            let mut hdr = String::new();
                            if reader.read_line(&mut hdr).unwrap_or(0) == 0
                                || hdr.trim_end_matches(['\r', '\n']).is_empty()
                            {
                                break;
                            }
                        }

                        let req_path = req_line
                            .split_whitespace()
                            .nth(1)
                            .unwrap_or("/")
                            .to_string();

                        if let Some(rest) = req_path.strip_prefix("/redirect/") {
                            let resp = format!(
                                "HTTP/1.1 302 Found\r\nLocation: /repo/{rest}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                            );
                            let _ = stream.write_all(resp.as_bytes());
                            continue;
                        }

                        let Some(rel) = req_path.strip_prefix("/repo/") else {
                            let _ = stream.write_all(
                                b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                            );
                            continue;
                        };

                        if rel.contains("..") {
                            let _ = stream.write_all(
                                b"HTTP/1.1 400 Bad Request\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                            );
                            continue;
                        }

                        let disk_file = repo_root.join(rel);
                        let Ok(bytes) = fs::read(&disk_file) else {
                            let _ = stream.write_all(
                                b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                            );
                            continue;
                        };

                        if rel.ends_with("APKINDEX.tar.gz") {
                            // Exercise multi-chunk Transfer-Encoding: chunked path.
                            let _ = stream.write_all(
                                b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n",
                            );
                            for chunk in bytes.chunks(197) {
                                let hdr = format!("{:x}\r\n", chunk.len());
                                let _ = stream.write_all(hdr.as_bytes());
                                let _ = stream.write_all(chunk);
                                let _ = stream.write_all(b"\r\n");
                            }
                            let _ = stream.write_all(b"0\r\n\r\n");
                        } else {
                            let hdr = format!(
                                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                                bytes.len()
                            );
                            let _ = stream.write_all(hdr.as_bytes());
                            let _ = stream.write_all(&bytes);
                        }
                        let _ = stream.flush();
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        thread::sleep(std::time::Duration::from_millis(5));
                    }
                    Err(_) => break,
                }
            }
        });

        (format!("http://127.0.0.1:{}/redirect", addr.port()), stop, handle)
    }

    #[test]
    fn verifies_real_alpine_apkindex_and_apk_if_present_on_host() {
        let index_path = Path::new("/tmp/alpine-keys-inspect/APKINDEX.tar.gz");
        let apk_path = Path::new("/tmp/alpine-keys-inspect/alpine-keys.apk");
        if !index_path.is_file() || !apk_path.is_file() {
            return;
        }

        let cfg = ApkConfig::default();
        let keyring = KeyRing::from_config(&cfg).expect("load embedded Alpine keys");

        let raw_index = fs::read(index_path).expect("read real APKINDEX.tar.gz");
        let index_streams = split_gzip_streams(&raw_index).expect("split APKINDEX streams");
        assert_eq!(index_streams.len(), 2);

        let index_text = verify_and_extract_apkindex(&raw_index, &keyring, false)
            .expect("RSA-verify real Alpine APKINDEX.tar.gz against embedded keys");
        let entries = parse_apkindex(&index_text, "file:///tmp/alpine-keys-inspect");
        assert!(entries.len() > 1000, "expected full Alpine catalog");

        let alpine_keys_entry = entries
            .iter()
            .find(|e| e.name == "alpine-keys")
            .expect("find alpine-keys stanza in real APKINDEX");

        let raw_apk = fs::read(apk_path).expect("read real alpine-keys.apk");
        let apk_streams = split_gzip_streams(&raw_apk).expect("split real .apk streams");
        assert_eq!(apk_streams.len(), 3);

        let verified = verify_apk_archive(
            &raw_apk,
            Some(&alpine_keys_entry.checksum),
            &keyring,
            false,
        )
        .expect("RSA + C:Q1 + datahash verify real alpine-keys.apk");
        assert_eq!(verified.pkginfo.pkgname, "alpine-keys");
        assert_eq!(verified.pkginfo.pkgver, alpine_keys_entry.version);

        // Tamper 1 bit in Stream 2 (`data.tar.gz`) -> must fail datahash check.
        let mut tampered_data = raw_apk.clone();
        let last_idx = tampered_data.len() - 12;
        tampered_data[last_idx] ^= 0x01;
        assert!(
            verify_apk_archive(
                &tampered_data,
                Some(&alpine_keys_entry.checksum),
                &keyring,
                false,
            )
            .is_err(),
            "tampered data stream must be rejected"
        );

        // Tamper 1 bit in Stream 0 signature -> must fail RSA signature verification.
        let mut tampered_sig = raw_apk;
        tampered_sig[120] ^= 0x40;
        assert!(
            verify_apk_archive(
                &tampered_sig,
                Some(&alpine_keys_entry.checksum),
                &keyring,
                false,
            )
            .is_err(),
            "tampered signature stream must be rejected"
        );
    }

    #[test]
    fn end_to_end_loopback_http_signed_repo_install_rollback_tamper_and_remove() {
        let tmp = TempTestDir::new("e2e");
        let repo_root = tmp.path().join("repo");
        let root_dir = tmp.path().join("rootfs");
        let cache_dir = tmp.path().join("cache");
        let db_path = tmp.path().join("var/lib/svc0/pkgdb.json");
        let keys_dir = tmp.path().join("extra-keys");
        fs::create_dir_all(&keys_dir).unwrap();
        fs::create_dir_all(root_dir.join("etc/apk")).unwrap();

        let elf_payload = b"\x7fELF\x02\x01\x01\x00svc0-appbar-verified-elf".to_vec();

        let specs = vec![
            SyntheticApkSpec::new("libfoo", "1.2.0-r0")
                .with_description("Shared foo support library")
                .with_provides(["so:libfoo.so.1=1.2.0"])
                .with_dir("usr/lib", 0o755)
                .with_file("usr/lib/libfoo.so.1.2.0", b"FOO_SO_BYTES".to_vec(), 0o755)
                .with_symlink("usr/lib/libfoo.so.1", "libfoo.so.1.2.0")
                .with_file("etc/svc0/shared.conf", b"shared=1\n".to_vec(), 0o644),
            SyntheticApkSpec::new("appbar", "2.0.1-r0")
                .with_description("High-speed bar network daemon")
                .with_dependencies(["so:libfoo.so.1>=1.0", "!obsolete-bar"])
                .with_provides(["cmd:appbar=2.0.1-r0"])
                .with_file("usr/bin/appbar", elf_payload.clone(), 0o755)
                .with_file("etc/appbar.conf", b"port=8080\n".to_vec(), 0o644)
                .with_file("etc/svc0/shared.conf", b"shared=1\n".to_vec(), 0o644)
                // Attempted shell regular file (must have execute bits stripped)
                .with_file("bin/sh", b"#!/forbidden-shell\n".to_vec(), 0o755)
                // Attempted shell symlinks (both name-matching and target-matching must be skipped)
                .with_symlink("usr/bin/ash", "../../usr/bin/appbar")
                .with_symlink("usr/bin/helper-sh", "../../bin/sh"),
            SyntheticApkSpec::new("appbar-doc", "2.0.1-r0")
                .with_description("Documentation for appbar"),
        ];

        let (key_name, pub_pem) =
            build_signed_repo(&repo_root, "x86_64", &specs).expect("build signed synthetic repo");
        fs::write(keys_dir.join(&key_name), &pub_pem).unwrap();

        let (repo_http_url, stop_server, server_handle) =
            spawn_loopback_http_repo_server(repo_root.clone());

        // Exercise `{root_dir}/etc/apk/repositories` override with comments + blank lines.
        fs::write(
            root_dir.join("etc/apk/repositories"),
            format!("# Managed by svc0 test\n\n{repo_http_url}\n"),
        )
        .unwrap();

        // Pre-populate `etc/appbar.conf` to verify `snapshot_before_install` + `restore_transaction`.
        fs::create_dir_all(root_dir.join("etc")).unwrap();
        let pre_conf = root_dir.join("etc/appbar.conf");
        fs::write(&pre_conf, b"port=80\n").unwrap();
        fs::set_permissions(&pre_conf, fs::Permissions::from_mode(0o600)).unwrap();

        let mgr = ApkPackageManager::new(ApkConfig {
            root_dir: root_dir.clone(),
            cache_dir: cache_dir.clone(),
            db_path: db_path.clone(),
            arch: "x86_64".to_string(),
            repositories: vec!["http://127.0.0.1:9/unused-fallback".to_string()],
            extra_keys_dir: Some(keys_dir),
            allow_untrusted: false,
        });

        // 1. Lazy auto-sync via `search`, verifying exact match ranks ahead of prefix match.
        let results = mgr.search("appbar").expect("lazy auto-sync search");
        assert_eq!(results.len(), 2);
        assert_eq!(results[0].name, "appbar");
        assert!(!results[0].installed);
        assert_eq!(results[1].name, "appbar-doc");

        // 2. Capture pre-install transaction snapshot.
        let snapshot = mgr
            .snapshot_before_install("appbar")
            .expect("snapshot before install");
        match &snapshot {
            StateSnapshot::PackageTransaction {
                package_name,
                previous_pkgdb_json,
                preexisting_files,
            } => {
                assert_eq!(package_name, "appbar");
                assert!(previous_pkgdb_json.is_empty());
                assert_eq!(preexisting_files.len(), 1);
                assert_eq!(preexisting_files[0].0, "etc/appbar.conf");
                assert_eq!(preexisting_files[0].1, b"port=80\n");
                assert_eq!(preexisting_files[0].2, 0o600);
            }
            other => panic!("unexpected snapshot variant: {other:?}"),
        }

        // 3. Install `appbar` (must pull in `libfoo` first via `so:libfoo.so.1`).
        let install_msg = mgr.install_package("appbar").expect("install appbar + libfoo");
        assert!(
            install_msg.contains("libfoo-1.2.0-r0, appbar-2.0.1-r0"),
            "unexpected topological order in '{install_msg}'"
        );

        let installed = mgr.list_installed().expect("list_installed");
        assert_eq!(installed.len(), 2);
        assert_eq!(installed[0].name, "appbar");
        assert_eq!(installed[1].name, "libfoo");

        let post_search = mgr.search("appbar").expect("search post-install");
        assert!(post_search[0].installed);

        // Verify regular ELF binary & relative library symlink.
        let appbar_bin = root_dir.join("usr/bin/appbar");
        assert_eq!(fs::read(&appbar_bin).unwrap(), elf_payload);
        assert_eq!(
            fs::symlink_metadata(&appbar_bin).unwrap().permissions().mode() & 0o777,
            0o755
        );
        assert_eq!(
            fs::read_link(root_dir.join("usr/lib/libfoo.so.1")).unwrap(),
            PathBuf::from("libfoo.so.1.2.0")
        );
        assert_eq!(fs::read(&pre_conf).unwrap(), b"port=8080\n");

        // Verify shell hardening invariants: execute bits stripped on `bin/sh`, symlinks skipped.
        let sh_file = root_dir.join("bin/sh");
        let sh_mode = fs::symlink_metadata(&sh_file).unwrap().permissions().mode() & 0o777;
        assert_eq!(sh_mode & 0o111, 0, "shell execute bits must be stripped");
        assert_eq!(sh_mode, 0o644);
        assert!(fs::symlink_metadata(root_dir.join("usr/bin/ash")).is_err());
        assert!(fs::symlink_metadata(root_dir.join("usr/bin/helper-sh")).is_err());

        // 4. `is_verified_binary`: true before tamper, false on shell, false after 1-byte tamper!
        assert!(mgr.is_verified_binary(&appbar_bin));
        assert!(mgr.is_verified_binary(Path::new("/usr/bin/appbar")));
        assert!(!mgr.is_verified_binary(&sh_file));
        assert!(!mgr.is_verified_binary(Path::new("/usr/bin/nonexistent")));

        let mut corrupted_elf = elf_payload.clone();
        corrupted_elf[8] ^= 0xff;
        fs::write(&appbar_bin, &corrupted_elf).unwrap();
        assert!(
            !mgr.is_verified_binary(&appbar_bin),
            "modified binary on disk must fail SHA-256 verification"
        );
        fs::write(&appbar_bin, &elf_payload).unwrap();
        assert!(mgr.is_verified_binary(&appbar_bin));

        // 5. `restore_transaction`: full rollback to pre-install state!
        mgr.restore_transaction(&snapshot)
            .expect("restore_transaction rollback");
        assert!(mgr.list_installed().unwrap().is_empty());
        assert!(!appbar_bin.exists());
        assert!(!root_dir.join("usr/lib/libfoo.so.1.2.0").exists());
        assert!(fs::symlink_metadata(root_dir.join("usr/lib/libfoo.so.1")).is_err());
        assert_eq!(fs::read(&pre_conf).unwrap(), b"port=80\n");
        assert_eq!(
            fs::symlink_metadata(&pre_conf).unwrap().permissions().mode() & 0o777,
            0o600
        );

        // 6. Re-install and test `remove_package` preserving shared files until last owner removed.
        mgr.install_package("appbar").expect("re-install appbar");
        assert!(mgr.is_verified_binary(&appbar_bin));
        mgr.remove_package("appbar").expect("remove appbar");
        assert!(!appbar_bin.exists());
        assert!(
            root_dir.join("etc/svc0/shared.conf").is_file(),
            "shared file owned by libfoo must remain after removing appbar"
        );
        let remaining = mgr.list_installed().unwrap();
        assert_eq!(remaining.len(), 1);
        assert_eq!(remaining[0].name, "libfoo");

        mgr.remove_package("libfoo").expect("remove libfoo");
        assert!(!root_dir.join("etc/svc0/shared.conf").exists());
        assert!(mgr.list_installed().unwrap().is_empty());

        stop_server.store(true, Ordering::Relaxed);
        let _ = server_handle.join();
    }

    #[test]
    fn rejects_untrusted_keys_corrupted_archives_and_path_traversal() {
        let tmp = TempTestDir::new("tamper");
        let (priv_key, pub_pem) = generate_signing_keypair(1024).expect("1024-bit test key");
        let (_other_priv, other_pub_pem) =
            generate_signing_keypair(1024).expect("wrong 1024-bit key");

        let key_name = "custom-signer.rsa.pub";
        let keys_dir = tmp.path().join("keys");
        let wrong_keys_dir = tmp.path().join("wrong-keys");
        fs::create_dir_all(&keys_dir).unwrap();
        fs::create_dir_all(&wrong_keys_dir).unwrap();
        fs::write(keys_dir.join(key_name), &pub_pem).unwrap();
        fs::write(wrong_keys_dir.join(key_name), &other_pub_pem).unwrap();

        // Verify legacy `.SIGN.RSA.<keyname>` (RSA-SHA1) roundtrip as well as RSA-SHA256.
        let sha1_spec = SyntheticApkSpec::new("sha1pkg", "1.0-r0")
            .with_file("usr/bin/sha1bin", b"\x7fELFsha1".to_vec(), 0o755);
        let (sha1_apk, sha1_c, sha1_inst) =
            build_signed_apk_bytes(&sha1_spec, "x86_64", key_name, &priv_key, false)
                .expect("build SHA1-signed apk");
        let sha1_index_txt = format!(
            "C:{sha1_c}\nP:sha1pkg\nV:1.0-r0\nA:x86_64\nS:{}\nI:{sha1_inst}\nT:sha1 test\n\n",
            sha1_apk.len()
        );
        let sha1_index_gz =
            build_signed_apkindex_bytes(&sha1_index_txt, key_name, &priv_key, false)
                .expect("build SHA1-signed index");

        let repo_dir = tmp.path().join("sha1-repo/x86_64");
        fs::create_dir_all(&repo_dir).unwrap();
        fs::write(repo_dir.join("APKINDEX.tar.gz"), &sha1_index_gz).unwrap();
        fs::write(repo_dir.join("sha1pkg-1.0-r0.apk"), &sha1_apk).unwrap();

        let repo_file_url = format!("file://{}", tmp.path().join("sha1-repo").display());

        // Wrong RSA public key -> must reject `sync_indexes`.
        let wrong_key_mgr = ApkPackageManager::new(ApkConfig {
            root_dir: tmp.path().join("root-wrong"),
            cache_dir: tmp.path().join("cache-wrong"),
            db_path: tmp.path().join("db-wrong.json"),
            arch: "x86_64".to_string(),
            repositories: vec![repo_file_url.clone()],
            extra_keys_dir: Some(wrong_keys_dir),
            allow_untrusted: false,
        });
        assert!(wrong_key_mgr.sync_indexes().is_err());

        // Missing key with `allow_untrusted: false` -> must reject.
        let untrusted_mgr = ApkPackageManager::new(ApkConfig {
            root_dir: tmp.path().join("root-untrusted"),
            cache_dir: tmp.path().join("cache-untrusted"),
            db_path: tmp.path().join("db-untrusted.json"),
            arch: "x86_64".to_string(),
            repositories: vec![repo_file_url.clone()],
            extra_keys_dir: None,
            allow_untrusted: false,
        });
        assert!(untrusted_mgr.sync_indexes().is_err());

        // Matching key -> sync succeeds; then corrupt `.apk` `data.tar.gz` and verify install fails cleanly.
        let good_root = tmp.path().join("root-good");
        let good_mgr = ApkPackageManager::new(ApkConfig {
            root_dir: good_root.clone(),
            cache_dir: tmp.path().join("cache-good"),
            db_path: tmp.path().join("db-good.json"),
            arch: "x86_64".to_string(),
            repositories: vec![repo_file_url],
            extra_keys_dir: Some(keys_dir.clone()),
            allow_untrusted: false,
        });
        assert_eq!(good_mgr.sync_indexes().expect("sync sha1 repo"), 1);

        let mut corrupted_apk = sha1_apk.clone();
        let tail = corrupted_apk.len() - 11;
        corrupted_apk[tail] ^= 0x55;
        fs::write(repo_dir.join("sha1pkg-1.0-r0.apk"), &corrupted_apk).unwrap();
        assert!(
            good_mgr.install_package("sha1pkg").is_err(),
            "corrupted data.tar.gz must be rejected"
        );
        assert!(!good_root.join("usr/bin/sha1bin").exists());

        // Restore valid `.apk` -> succeeds!
        fs::write(repo_dir.join("sha1pkg-1.0-r0.apk"), &sha1_apk).unwrap();
        good_mgr
            .install_package("sha1pkg")
            .expect("valid sha1pkg install");
        assert!(good_mgr.is_verified_binary(Path::new("/usr/bin/sha1bin")));

        // Verify symlink escape rejection (`usr/bin/escape -> ../../../etc/passwd`).
        let escape_spec = SyntheticApkSpec::new("escapepkg", "1.0-r0")
            .with_symlink("usr/bin/escape", "../../../etc/passwd");
        let (escape_apk, escape_c, _) =
            build_signed_apk_bytes(&escape_spec, "x86_64", key_name, &priv_key, true).unwrap();
        let keyring = KeyRing::from_config(good_mgr.config()).unwrap();
        let verified_escape =
            verify_apk_archive(&escape_apk, Some(&escape_c), &keyring, false).unwrap();
        assert!(
            prescan_and_validate_data_tar(&verified_escape.data_tar_bytes).is_err(),
            "root-escaping relative symlink must be rejected"
        );
    }

    #[test]
    fn package_plugin_directory_signed_apk_roundtrip_and_verify_owned_file() {
        let tmp = TempTestDir::new("plugin-pack");
        let staging = tmp.path().join("staging");
        let repo_root = tmp.path().join("repo");
        let root_dir = tmp.path().join("rootfs");
        let cache_dir = tmp.path().join("cache");
        let db_path = tmp.path().join("var/lib/svc0/pkgdb.json");
        let keys_dir = tmp.path().join("keys");
        fs::create_dir_all(staging.join("usr/lib/svc0/plugins")).unwrap();
        fs::create_dir_all(staging.join("usr/libexec/svc0/plugins")).unwrap();
        fs::create_dir_all(&keys_dir).unwrap();

        let manifest_bytes = b"@plugin demo_probe\n@summary Demo plugin\n@safety read_only\n@exec argv /usr/libexec/svc0/plugins/demo_probe\n";
        let manifest_path = staging.join("usr/lib/svc0/plugins/demo_probe.plugin");
        fs::write(&manifest_path, manifest_bytes).unwrap();
        fs::set_permissions(&manifest_path, fs::Permissions::from_mode(0o644)).unwrap();

        let elf_bytes = b"\x7fELF\x02\x01\x01\x00demo-plugin-elf".to_vec();
        let bin_path = staging.join("usr/libexec/svc0/plugins/demo_probe");
        fs::write(&bin_path, &elf_bytes).unwrap();
        fs::set_permissions(&bin_path, fs::Permissions::from_mode(0o755)).unwrap();

        std::os::unix::fs::symlink(
            "demo_probe.plugin",
            staging.join("usr/lib/svc0/plugins/demo_alias.plugin"),
        )
        .unwrap();

        let spec = crate::repo_builder::package_plugin_directory(
            &staging,
            "svc0-plugin-demo",
            "0.2.0-r0",
            "Demo svc0-os plugin package",
            &["chrony".to_string()],
        )
        .expect("package_plugin_directory");

        let (key_name, pub_pem) =
            build_signed_repo(&repo_root, "x86_64", &[spec]).expect("build_signed_repo");
        fs::write(keys_dir.join(&key_name), &pub_pem).unwrap();

        let mgr = ApkPackageManager::new(ApkConfig {
            root_dir: root_dir.clone(),
            cache_dir,
            db_path,
            arch: "x86_64".to_string(),
            repositories: vec![format!("file://{}", repo_root.display())],
            extra_keys_dir: Some(keys_dir),
            allow_untrusted: false,
        });

        // Create a dummy `chrony` capability provider? Wait: avoid unmet dep in install test:
        // verify dependencies were preserved in APKINDEX, then test install with empty deps.
        let index_entries = mgr.load_or_sync_index().expect("sync repo");
        assert_eq!(index_entries.len(), 1);
        assert_eq!(index_entries[0].dependencies, vec!["chrony"]);

        let spec_no_deps = crate::repo_builder::package_plugin_directory(
            &staging,
            "svc0-plugin-demo",
            "0.2.0-r0",
            "Demo svc0-os plugin package",
            &[],
        )
        .expect("package_plugin_directory without external deps");
        let (key_name2, pub_pem2) =
            build_signed_repo(&repo_root, "x86_64", &[spec_no_deps]).expect("rebuild repo");
        let keys_dir2 = tmp.path().join("keys2");
        fs::create_dir_all(&keys_dir2).unwrap();
        fs::write(keys_dir2.join(&key_name2), &pub_pem2).unwrap();

        let mgr2 = ApkPackageManager::new(ApkConfig {
            root_dir: root_dir.clone(),
            cache_dir: tmp.path().join("cache2"),
            db_path: tmp.path().join("var/lib/svc0/pkgdb2.json"),
            arch: "x86_64".to_string(),
            repositories: vec![format!("file://{}", repo_root.display())],
            extra_keys_dir: Some(keys_dir2),
            allow_untrusted: false,
        });
        mgr2.install_package("svc0-plugin-demo")
            .expect("install packed plugin apk");

        let installed_manifest = root_dir.join("usr/lib/svc0/plugins/demo_probe.plugin");
        assert_eq!(
            mgr2.verify_owned_file(&installed_manifest),
            Some("svc0-plugin-demo".to_string())
        );
        assert_eq!(
            mgr2.verify_owned_file(Path::new("/usr/lib/svc0/plugins/demo_probe.plugin")),
            Some("svc0-plugin-demo".to_string())
        );
        assert_eq!(
            mgr2.verify_owned_file(Path::new("/usr/lib/svc0/plugins/demo_alias.plugin")),
            Some("svc0-plugin-demo".to_string())
        );
        assert!(mgr2.is_verified_binary(Path::new("/usr/libexec/svc0/plugins/demo_probe")));

        // 1-byte tamper on `.plugin` manifest -> verify_owned_file must return None!
        let mut tampered = manifest_bytes.to_vec();
        tampered[0] ^= 0x20;
        fs::write(&installed_manifest, &tampered).unwrap();
        assert_eq!(mgr2.verify_owned_file(&installed_manifest), None);
        assert_eq!(
            mgr2.verify_owned_file(Path::new("/usr/lib/svc0/plugins/demo_alias.plugin")),
            None
        );

        // Path traversal and unowned files must return None.
        fs::write(root_dir.join("usr/lib/svc0/plugins/rogue.plugin"), b"@plugin rogue\n").unwrap();
        assert_eq!(
            mgr2.verify_owned_file(Path::new("/usr/lib/svc0/plugins/rogue.plugin")),
            None
        );
        assert_eq!(
            mgr2.verify_owned_file(Path::new("/usr/lib/svc0/plugins/../../etc/passwd")),
            None
        );
    }
}

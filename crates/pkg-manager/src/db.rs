//! Persistent `pkgdb.json` tracking, safe root-confined tar extraction, shell execute-bit
//! stripping, transactional snapshots/rollbacks, and SHA-256 binary verification.

use crate::crypto::sha256_hex;
use crate::index::{strip_version_constraint, InstalledCapabilities};
use abi_contract::{PackageSummary, FORBIDDEN_SHELL_BINARIES};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::ffi::OsStr;
use std::fs;
use std::io::{Cursor, Read as _};
use std::os::unix::fs::{ symlink as unix_symlink, PermissionsExt as _ };
use std::path::{Component, Path, PathBuf};

/// Single regular file owned by an installed Alpine package.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InstalledFileRecord {
    /// Clean relative path inside `root_dir` (e.g., `"usr/bin/appbar"`).
    pub path: String,
    /// Lowercase hex SHA-256 digest of the extracted file contents.
    pub sha256: String,
    /// Applied POSIX permission bits (`0o000..=0o777`).
    pub mode: u32,
}

/// Metadata and owned filesystem entries for a single installed package in `pkgdb.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InstalledPackageRecord {
    pub name: String,
    pub version: String,
    pub description: String,
    pub arch: String,
    pub installed_bytes: u64,
    #[serde(default)]
    pub dependencies: Vec<String>,
    #[serde(default)]
    pub provides: Vec<String>,
    #[serde(default)]
    pub files: Vec<InstalledFileRecord>,
    #[serde(default)]
    pub symlinks: Vec<String>,
    #[serde(default)]
    pub dirs: Vec<String>,
}

/// Root persistent package database stored at `ApkConfig::db_path` (`pkgdb.json`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PkgDatabase {
    #[serde(default)]
    pub packages: BTreeMap<String, InstalledPackageRecord>,
}

impl PkgDatabase {
    pub fn load_if_exists(db_path: &Path) -> Result<(Self, String), String> {
        if !db_path.exists() {
            return Ok((Self::default(), String::new()));
        }
        let raw = fs::read_to_string(db_path)
            .map_err(|e| format!("failed reading package database '{}': {e}", db_path.display()))?;
        let parsed = Self::from_json_or_empty(&raw)?;
        Ok((parsed, raw))
    }

    pub fn from_json_or_empty(raw: &str) -> Result<Self, String> {
        if raw.trim().is_empty() {
            return Ok(Self::default());
        }
        serde_json::from_str(raw).map_err(|e| format!("corrupt pkgdb.json: {e}"))
    }

    pub fn save_atomic(&self, db_path: &Path) -> Result<(), String> {
        let serialized = serde_json::to_string_pretty(self)
            .map_err(|e| format!("failed serializing pkgdb.json: {e}"))?;
        write_string_atomic(db_path, &serialized)
    }

    pub fn installed_capabilities(&self) -> InstalledCapabilities {
        let mut caps = InstalledCapabilities::default();
        for pkg in self.packages.values() {
            caps.names.insert(pkg.name.clone());
            for prov in &pkg.provides {
                let stripped = strip_version_constraint(prov.trim());
                if !stripped.is_empty() {
                    caps.provides.insert(stripped.to_string());
                }
            }
        }
        caps
    }

    pub fn list_summaries(&self) -> Vec<PackageSummary> {
        self.packages
            .values()
            .map(|p| PackageSummary {
                name: p.name.clone(),
                version: p.version.clone(),
                description: p.description.clone(),
                installed_bytes: p.installed_bytes,
                installed: true,
            })
            .collect()
    }

    pub fn all_tracked_paths(&self) -> BTreeSet<String> {
        let mut out = BTreeSet::new();
        for pkg in self.packages.values() {
            for f in &pkg.files {
                out.insert(f.path.clone());
            }
            for s in &pkg.symlinks {
                out.insert(s.clone());
            }
        }
        out
    }

    pub fn all_tracked_dirs(&self) -> BTreeSet<String> {
        let mut out = BTreeSet::new();
        for pkg in self.packages.values() {
            for d in &pkg.dirs {
                out.insert(d.clone());
            }
        }
        out
    }
}

pub(crate) fn write_string_atomic(path: &Path, contents: &str) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("failed creating parent dir '{}': {e}", parent.display()))?;
        }
    }
    let tmp_name = format!(
        ".{}.tmp",
        path.file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("pkgdb.json")
    );
    let tmp_path = path.with_file_name(tmp_name);
    fs::write(&tmp_path, contents.as_bytes())
        .map_err(|e| format!("failed writing temp file '{}': {e}", tmp_path.display()))?;
    fs::rename(&tmp_path, path).map_err(|e| {
        format!(
            "failed renaming '{}' -> '{}': {e}",
            tmp_path.display(),
            path.display()
        )
    })
}

/// Check if a path's final filename matches [`FORBIDDEN_SHELL_BINARIES`] case-insensitively.
pub fn is_forbidden_shell_path(path: &Path) -> bool {
    let Some(fname) = path.file_name().and_then(|s| s.to_str()) else {
        return false;
    };
    FORBIDDEN_SHELL_BINARIES
        .iter()
        .any(|forbidden| fname.eq_ignore_ascii_case(forbidden))
}

/// Normalize an archive entry path to a clean relative `PathBuf`, rejecting `..`, prefixes, or NULs.
pub fn normalize_archive_rel_path(raw: &Path) -> Result<Option<PathBuf>, String> {
    let raw_str = raw
        .to_str()
        .ok_or_else(|| format!("non-UTF8 path in tar archive: '{}'", raw.display()))?;
    if raw_str.contains('\0') {
        return Err("tar archive path contains NUL byte".to_string());
    }

    let mut clean = PathBuf::new();
    for comp in raw.components() {
        match comp {
            Component::Prefix(_) => {
                return Err(format!("disallowed path prefix in tar entry '{raw_str}'"));
            }
            Component::ParentDir => {
                return Err(format!(
                    "path traversal ('..') rejected in tar entry '{raw_str}'"
                ));
            }
            Component::RootDir | Component::CurDir => {}
            Component::Normal(seg) => {
                if seg.is_empty() {
                    continue;
                }
                clean.push(seg);
            }
        }
    }

    if clean.as_os_str().is_empty() {
        Ok(None)
    } else {
        Ok(Some(clean))
    }
}

/// Validate that a relative symlink placed at `link_rel_path` inside `root_dir` targeting
/// `link_target` does not escape `root_dir` (and is not an absolute symlink).
pub fn validate_relative_symlink_target(
    link_rel_path: &Path,
    link_target: &Path,
) -> Result<PathBuf, String> {
    let target_str = link_target
        .to_str()
        .ok_or_else(|| format!("non-UTF8 symlink target '{}'", link_target.display()))?;
    if target_str.is_empty() || target_str.contains('\0') {
        return Err("empty or NUL-containing symlink target".to_string());
    }
    if link_target.is_absolute() {
        return Err(format!(
            "absolute symlink '{}' -> '{}' rejected (must be relative within root_dir)",
            link_rel_path.display(),
            link_target.display()
        ));
    }

    let mut stack: Vec<&OsStr> = link_rel_path
        .parent()
        .map(|p| {
            p.components()
                .filter_map(|c| match c {
                    Component::Normal(s) => Some(s),
                    _ => None,
                })
                .collect()
        })
        .unwrap_or_default();

    for comp in link_target.components() {
        match comp {
            Component::CurDir => {}
            Component::Normal(seg) => stack.push(seg),
            Component::ParentDir => {
                if stack.pop().is_none() {
                    return Err(format!(
                        "symlink '{}' -> '{}' escapes root_dir",
                        link_rel_path.display(),
                        link_target.display()
                    ));
                }
            }
            Component::RootDir | Component::Prefix(_) => {
                return Err(format!(
                    "disallowed root/prefix in symlink target '{}'",
                    link_target.display()
                ));
            }
        }
    }

    let mut resolved = PathBuf::new();
    for seg in stack {
        resolved.push(seg);
    }
    Ok(resolved)
}

/// Pre-scan a `data.tar` byte slice to validate every entry's path/link safety BEFORE mutating
/// `root_dir`, returning all target relative paths that extraction may touch.
pub fn prescan_and_validate_data_tar(data_tar_bytes: &[u8]) -> Result<Vec<String>, String> {
    let mut archive = tar::Archive::new(Cursor::new(data_tar_bytes));
    let entries = archive
        .entries()
        .map_err(|e| format!("invalid APK data tar: {e}"))?;

    let mut target_paths = Vec::new();

    for entry_res in entries {
        let entry = entry_res.map_err(|e| format!("corrupt APK data tar entry: {e}"))?;
        let raw_path = entry
            .path()
            .map_err(|e| format!("invalid path in APK data tar: {e}"))?
            .into_owned();
        let Some(rel_path) = normalize_archive_rel_path(&raw_path)? else {
            continue;
        };

        let entry_type = entry.header().entry_type();
        match entry_type {
            tar::EntryType::Directory | tar::EntryType::Regular | tar::EntryType::Continuous => {
                if entry_type != tar::EntryType::Directory {
                    target_paths.push(rel_path.to_string_lossy().into_owned());
                }
            }
            tar::EntryType::Symlink => {
                let target = entry
                    .link_name()
                    .map_err(|e| format!("invalid symlink target in tar: {e}"))?
                    .ok_or_else(|| {
                        format!("symlink '{}' missing link target", rel_path.display())
                    })?
                    .into_owned();
                let resolved = validate_relative_symlink_target(&rel_path, &target)?;
                if !is_forbidden_shell_path(&rel_path)
                    && !is_forbidden_shell_path(&target)
                    && !is_forbidden_shell_path(&resolved)
                {
                    target_paths.push(rel_path.to_string_lossy().into_owned());
                }
            }
            tar::EntryType::Link => {
                let target = entry
                    .link_name()
                    .map_err(|e| format!("invalid hardlink target in tar: {e}"))?
                    .ok_or_else(|| {
                        format!("hardlink '{}' missing link target", rel_path.display())
                    })?
                    .into_owned();
                let Some(_clean_target) = normalize_archive_rel_path(&target)? else {
                    return Err(format!(
                        "hardlink '{}' points to empty root path",
                        rel_path.display()
                    ));
                };
                target_paths.push(rel_path.to_string_lossy().into_owned());
            }
            tar::EntryType::XGlobalHeader | tar::EntryType::XHeader => {}
            other => {
                return Err(format!(
                    "unsupported special tar entry '{}' of type {other:?}",
                    rel_path.display()
                ));
            }
        }
    }

    Ok(target_paths)
}

/// Safely create parent directories inside `root_dir`, verifying no existing symlink component
/// escapes `root_dir`.
fn ensure_safe_parent_dirs(
    root_dir: &Path,
    rel_path: &Path,
    created_dirs: &mut BTreeSet<String>,
) -> Result<(), String> {
    let Some(parent) = rel_path.parent() else {
        return Ok(());
    };
    let mut current_disk = root_dir.to_path_buf();
    let mut current_rel = PathBuf::new();

    for comp in parent.components() {
        let Component::Normal(seg) = comp else {
            continue;
        };
        current_rel.push(seg);
        current_disk.push(seg);

        match fs::symlink_metadata(&current_disk) {
            Ok(meta) => {
                if meta.file_type().is_symlink() {
                    let link_target = fs::read_link(&current_disk).map_err(|e| {
                        format!(
                            "failed reading symlink '{}': {e}",
                            current_disk.display()
                        )
                    })?;
                    validate_relative_symlink_target(&current_rel, &link_target)?;
                } else if !meta.file_type().is_dir() {
                    return Err(format!(
                        "cannot extract '{}': parent '{}' exists and is not a directory",
                        rel_path.display(),
                        current_disk.display()
                    ));
                }
            }
            Err(_) => {
                fs::create_dir(&current_disk).map_err(|e| {
                    format!("failed creating directory '{}': {e}", current_disk.display())
                })?;
                created_dirs.insert(current_rel.to_string_lossy().into_owned());
            }
        }
    }
    Ok(())
}

/// Extract a pre-validated `data.tar` archive into `root_dir`, enforcing:
/// - execute-bit stripping (`& !0o111`) on any regular file matching `FORBIDDEN_SHELL_BINARIES`
/// - skipping symlinks whose name or target matches `FORBIDDEN_SHELL_BINARIES`
/// - recording SHA-256 digests of every extracted regular file.
pub fn extract_verified_data_tar(
    root_dir: &Path,
    data_tar_bytes: &[u8],
) -> Result<(Vec<InstalledFileRecord>, Vec<String>, Vec<String>), String> {
    fs::create_dir_all(root_dir)
        .map_err(|e| format!("failed creating root_dir '{}': {e}", root_dir.display()))?;

    let mut archive = tar::Archive::new(Cursor::new(data_tar_bytes));
    let entries = archive
        .entries()
        .map_err(|e| format!("invalid APK data tar: {e}"))?;

    let mut files_map: BTreeMap<String, InstalledFileRecord> = BTreeMap::new();
    let mut symlinks_set: BTreeSet<String> = BTreeSet::new();
    let mut created_dirs: BTreeSet<String> = BTreeSet::new();

    for entry_res in entries {
        let mut entry = entry_res.map_err(|e| format!("corrupt APK data tar entry: {e}"))?;
        let raw_path = entry
            .path()
            .map_err(|e| format!("invalid path in APK data tar: {e}"))?
            .into_owned();
        let Some(rel_path) = normalize_archive_rel_path(&raw_path)? else {
            continue;
        };

        let entry_type = entry.header().entry_type();
        let raw_mode = entry.header().mode().unwrap_or(0o644) & 0o777;
        let rel_str = rel_path.to_string_lossy().into_owned();

        match entry_type {
            tar::EntryType::Directory => {
                ensure_safe_parent_dirs(root_dir, &rel_path, &mut created_dirs)?;
                let dest = root_dir.join(&rel_path);
                if !dest.exists() {
                    fs::create_dir(&dest)
                        .map_err(|e| format!("failed creating dir '{}': {e}", dest.display()))?;
                    created_dirs.insert(rel_str);
                }
                let dir_mode = if raw_mode == 0 { 0o755 } else { raw_mode };
                let _ = fs::set_permissions(&dest, fs::Permissions::from_mode(dir_mode));
            }
            tar::EntryType::Regular | tar::EntryType::Continuous => {
                ensure_safe_parent_dirs(root_dir, &rel_path, &mut created_dirs)?;
                let dest = root_dir.join(&rel_path);
                if fs::symlink_metadata(&dest).is_ok() {
                    fs::remove_file(&dest).map_err(|e| {
                        format!("failed removing existing target '{}': {e}", dest.display())
                    })?;
                }

                let mut contents = Vec::new();
                entry
                    .read_to_end(&mut contents)
                    .map_err(|e| format!("failed reading tar file '{rel_str}': {e}"))?;

                let effective_mode = if is_forbidden_shell_path(&rel_path) {
                    raw_mode & !0o111
                } else {
                    raw_mode
                };

                fs::write(&dest, &contents)
                    .map_err(|e| format!("failed writing '{}': {e}", dest.display()))?;
                fs::set_permissions(&dest, fs::Permissions::from_mode(effective_mode)).map_err(
                    |e| format!("failed setting permissions on '{}': {e}", dest.display()),
                )?;

                let digest = sha256_hex(&contents);
                files_map.insert(
                    rel_str.clone(),
                    InstalledFileRecord {
                        path: rel_str,
                        sha256: digest,
                        mode: effective_mode,
                    },
                );
            }
            tar::EntryType::Symlink => {
                let target = entry
                    .link_name()
                    .map_err(|e| format!("invalid symlink target: {e}"))?
                    .ok_or_else(|| format!("symlink '{rel_str}' missing link target"))?
                    .into_owned();
                let resolved = validate_relative_symlink_target(&rel_path, &target)?;

                // Skip shell symlinks unconditionally.
                if is_forbidden_shell_path(&rel_path)
                    || is_forbidden_shell_path(&target)
                    || is_forbidden_shell_path(&resolved)
                {
                    continue;
                }

                ensure_safe_parent_dirs(root_dir, &rel_path, &mut created_dirs)?;
                let dest = root_dir.join(&rel_path);
                if fs::symlink_metadata(&dest).is_ok() {
                    fs::remove_file(&dest).map_err(|e| {
                        format!("failed removing existing symlink '{}': {e}", dest.display())
                    })?;
                }
                unix_symlink(&target, &dest).map_err(|e| {
                    format!(
                        "failed creating symlink '{}' -> '{}': {e}",
                        dest.display(),
                        target.display()
                    )
                })?;
                symlinks_set.insert(rel_str);
            }
            tar::EntryType::Link => {
                let target = entry
                    .link_name()
                    .map_err(|e| format!("invalid hardlink target: {e}"))?
                    .ok_or_else(|| format!("hardlink '{rel_str}' missing target"))?
                    .into_owned();
                let clean_target = normalize_archive_rel_path(&target)?
                    .ok_or_else(|| format!("hardlink '{rel_str}' has empty target"))?;

                let src_disk = root_dir.join(&clean_target);
                let src_meta = fs::symlink_metadata(&src_disk).map_err(|e| {
                    format!(
                        "hardlink '{rel_str}' target '{}' missing: {e}",
                        src_disk.display()
                    )
                })?;
                if !src_meta.file_type().is_file() {
                    return Err(format!(
                        "hardlink '{rel_str}' target '{}' is not a regular file",
                        src_disk.display()
                    ));
                }

                ensure_safe_parent_dirs(root_dir, &rel_path, &mut created_dirs)?;
                let dest = root_dir.join(&rel_path);
                if fs::symlink_metadata(&dest).is_ok() {
                    fs::remove_file(&dest).map_err(|e| {
                        format!("failed removing existing file '{}': {e}", dest.display())
                    })?;
                }

                let contents = fs::read(&src_disk).map_err(|e| {
                    format!("failed reading hardlink source '{}': {e}", src_disk.display())
                })?;
                let src_mode = src_meta.permissions().mode() & 0o777;
                if is_forbidden_shell_path(&rel_path) || is_forbidden_shell_path(&clean_target) {
                    // Copy without execute bits rather than sharing executable inode with a shell name.
                    let stripped_mode = src_mode & !0o111;
                    fs::write(&dest, &contents)
                        .map_err(|e| format!("failed writing '{}': {e}", dest.display()))?;
                    fs::set_permissions(&dest, fs::Permissions::from_mode(stripped_mode)).map_err(
                        |e| format!("failed setting permissions on '{}': {e}", dest.display()),
                    )?;
                    files_map.insert(
                        rel_str.clone(),
                        InstalledFileRecord {
                            path: rel_str,
                            sha256: sha256_hex(&contents),
                            mode: stripped_mode,
                        },
                    );
                } else {
                    fs::hard_link(&src_disk, &dest).or_else(|_| {
                        fs::write(&dest, &contents)?;
                        fs::set_permissions(&dest, fs::Permissions::from_mode(src_mode))
                    }).map_err(|e| {
                        format!("failed creating hardlink '{}': {e}", dest.display())
                    })?;
                    files_map.insert(
                        rel_str.clone(),
                        InstalledFileRecord {
                            path: rel_str,
                            sha256: sha256_hex(&contents),
                            mode: src_mode,
                        },
                    );
                }
            }
            tar::EntryType::XGlobalHeader | tar::EntryType::XHeader => {}
            other => {
                return Err(format!(
                    "unsupported tar entry '{rel_str}' of type {other:?}"
                ));
            }
        }
    }

    Ok((
        files_map.into_values().collect(),
        symlinks_set.into_iter().collect(),
        created_dirs.into_iter().collect(),
    ))
}

/// Remove empty directories from deepest to shallowest inside `root_dir` (best-effort).
pub fn prune_empty_dirs<I: IntoIterator<Item = String>>(root_dir: &Path, dirs: I) {
    let mut sorted: Vec<String> = dirs.into_iter().collect();
    sorted.sort_by(|a, b| b.len().cmp(&a.len()).then_with(|| b.cmp(a)));
    for rel in sorted {
        if rel.is_empty() || rel.contains("..") {
            continue;
        }
        let target = root_dir.join(&rel);
        if target != root_dir {
            let _ = fs::remove_dir(&target);
        }
    }
}

/// Verify that `path` resolves to a non-shell regular file inside `root_dir` owned by an
/// installed package in `db` whose live SHA-256 matches `pkgdb.json`, returning `Some(pkg_name)`.
pub fn verify_owned_file_in_db(
    root_dir: &Path,
    db: &PkgDatabase,
    path: &Path,
    require_executable: bool,
) -> Option<String> {
    verify_owned_file_inner(root_dir, db, path, None, require_executable)
}

/// Verify an already-read `contents` buffer for `path` against `pkgdb.json` without re-reading disk.
pub fn verify_owned_file_bytes_in_db(
    root_dir: &Path,
    db: &PkgDatabase,
    path: &Path,
    contents: &[u8],
    require_executable: bool,
) -> Option<String> {
    verify_owned_file_inner(root_dir, db, path, Some(contents), require_executable)
}

fn verify_owned_file_inner(
    root_dir: &Path,
    db: &PkgDatabase,
    path: &Path,
    preloaded_bytes: Option<&[u8]>,
    require_executable: bool,
) -> Option<String> {
    let raw_rel = if let Ok(stripped) = path.strip_prefix(root_dir) {
        stripped
    } else if let Ok(stripped) = path.strip_prefix("/") {
        stripped
    } else {
        path
    };

    let Ok(Some(mut rel_path)) = normalize_archive_rel_path(raw_rel) else {
        return None;
    };

    if is_forbidden_shell_path(&rel_path) {
        return None;
    }

    // Resolve up to 8 hops of relative symlinks safely within `root_dir`.
    for _ in 0..8 {
        let candidate_disk = root_dir.join(&rel_path);
        let Ok(meta) = fs::symlink_metadata(&candidate_disk) else {
            return None;
        };
        if meta.file_type().is_symlink() {
            let Ok(target) = fs::read_link(&candidate_disk) else {
                return None;
            };
            if is_forbidden_shell_path(&target) {
                return None;
            }
            let Ok(resolved) = validate_relative_symlink_target(&rel_path, &target) else {
                return None;
            };
            if is_forbidden_shell_path(&resolved) {
                return None;
            }
            rel_path = resolved;
        } else {
            break;
        }
    }

    let disk_path = root_dir.join(&rel_path);
    let Ok(meta) = fs::symlink_metadata(&disk_path) else {
        return None;
    };
    if !meta.file_type().is_file() {
        return None;
    }
    if require_executable && (meta.permissions().mode() & 0o111) == 0 {
        return None;
    }

    let canonical_root = fs::canonicalize(root_dir).ok()?;
    let canonical_disk = fs::canonicalize(&disk_path).ok()?;
    if !canonical_disk.starts_with(&canonical_root) {
        return None;
    }

    let rel_str = rel_path.to_string_lossy();
    let mut owners: Vec<(&str, &str)> = Vec::new();
    for pkg in db.packages.values() {
        for f in &pkg.files {
            if f.path == rel_str {
                owners.push((pkg.name.as_str(), f.sha256.as_str()));
            }
        }
    }
    if owners.is_empty() {
        return None;
    }

    let actual_sha256 = match preloaded_bytes {
        Some(buf) => sha256_hex(buf),
        None => {
            let Ok(bytes) = fs::read(&disk_path) else {
                return None;
            };
            sha256_hex(&bytes)
        }
    };
    owners
        .into_iter()
        .find(|(_, expected)| actual_sha256.eq_ignore_ascii_case(expected))
        .map(|(pkg_name, _)| pkg_name.to_string())
}

/// Verify that `path` resolves to an executable, non-shell regular file inside `root_dir` owned
/// by an installed package in `db`, and that its current on-disk SHA-256 matches the recorded hash.
pub fn verify_installed_binary(root_dir: &Path, db: &PkgDatabase, path: &Path) -> bool {
    verify_owned_file_in_db(root_dir, db, path, true).is_some()
}

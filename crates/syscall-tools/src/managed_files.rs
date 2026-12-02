//! Managed configuration and web/application text file operations (`crates/syscall-tools`).
//!
//! Enforces [`abi_contract::SysAdminTool::validate`] path/content rules
//! (`ALLOWED_MANAGED_FILE_PREFIXES`, `PROTECTED_FILE_PATHS`, no `..`, no symlink escapes
//! outside `root` or into protected paths), 16 KiB UTF-8 read caps, atomic temp-file + `rename`
//! writes with `0o644` permissions, and `StateSnapshot::ManagedFile` rollback.

use std::fs::{self, File, OpenOptions};
use std::io::{ErrorKind, Read, Write};
use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use abi_contract::{
    ManagedFileContent, StateSnapshot, SysAdminTool, ALLOWED_MANAGED_FILE_PREFIXES,
    MAX_MANAGED_FILE_BYTES, PROTECTED_FILE_PATHS,
};

/// Safety ceiling when snapshotting a pre-existing managed file before overwrite (256 KiB).
const MAX_SNAPSHOT_FILE_BYTES: u64 = 256 * 1024;

static TMP_FILE_SEQ: AtomicU64 = AtomicU64::new(1);

fn validate_lexical_managed_path(file_path: &str) -> Result<Vec<&str>, String> {
    SysAdminTool::ReadConfigFile {
        file_path: file_path.to_string(),
    }
    .validate()
    .map_err(|e| e.to_string())?;

    if !file_path.starts_with('/') || file_path.contains("//") {
        return Err(format!("disallowed managed file path '{file_path}'"));
    }

    let segments: Vec<&str> = file_path[1..].split('/').collect();
    if segments.len() < 2
        || segments
            .iter()
            .any(|seg| seg.is_empty() || *seg == "." || *seg == "..")
    {
        return Err(format!("disallowed managed file path '{file_path}'"));
    }

    Ok(segments)
}

fn verify_resolved_virtual_target(
    canon_root: &Path,
    resolved: &Path,
    original_path: &str,
) -> Result<(), String> {
    let rel = resolved.strip_prefix(canon_root).map_err(|_| {
        format!(
            "symlink escapes root '{}': '{original_path}'",
            canon_root.display()
        )
    })?;
    let virt = format!("/{}", rel.to_string_lossy());
    if PROTECTED_FILE_PATHS.contains(&virt.as_str())
        || virt.starts_with("/etc/apk/keys")
        || !ALLOWED_MANAGED_FILE_PREFIXES
            .iter()
            .any(|pfx| virt.starts_with(pfx))
    {
        return Err(format!(
            "resolved target '{virt}' for '{original_path}' is protected or outside managed prefixes"
        ));
    }
    SysAdminTool::ReadConfigFile { file_path: virt }
        .validate()
        .map_err(|e| format!("symlink target for '{original_path}' rejected: {e}"))
}

fn resolve_managed_path(
    root: &Path,
    file_path: &str,
    create_parents: bool,
    forbid_leaf_symlink: bool,
) -> Result<PathBuf, String> {
    let segments = validate_lexical_managed_path(file_path)?;

    if !root.exists() {
        if create_parents {
            fs::create_dir_all(root)
                .map_err(|e| format!("failed to create root '{}': {e}", root.display()))?;
        } else {
            return Err(format!(
                "managed root '{}' does not exist",
                root.display()
            ));
        }
    }

    let canon_root = fs::canonicalize(root)
        .map_err(|e| format!("failed to canonicalize root '{}': {e}", root.display()))?;

    let mut cur = canon_root.clone();
    let parent_segments = &segments[..segments.len() - 1];
    let leaf = segments[segments.len() - 1];

    for &seg in parent_segments {
        let next = cur.join(seg);
        match fs::symlink_metadata(&next) {
            Ok(_) => {
                let resolved = fs::canonicalize(&next).map_err(|_| {
                    format!("refusing traversal through dangling symlink in '{file_path}'")
                })?;
                if !resolved.starts_with(&canon_root) {
                    return Err(format!(
                        "symlink escapes root '{}': '{file_path}'",
                        canon_root.display()
                    ));
                }
                if !resolved.is_dir() {
                    return Err(format!(
                        "parent component '{seg}' in '{file_path}' is not a directory"
                    ));
                }
                if let Ok(rel) = resolved.strip_prefix(&canon_root) {
                    let virt_dir = format!("/{}", rel.to_string_lossy());
                    if virt_dir == "/etc/apk/keys" || virt_dir.starts_with("/etc/apk/keys/") {
                        return Err(format!(
                            "disallowed protected directory '{virt_dir}' for '{file_path}'"
                        ));
                    }
                }
                cur = resolved;
            }
            Err(e) if e.kind() == ErrorKind::NotFound => {
                if create_parents {
                    fs::create_dir(&next).map_err(|err| {
                        format!("failed to create directory '{}': {err}", next.display())
                    })?;
                    cur = fs::canonicalize(&next).map_err(|err| {
                        format!(
                            "failed to verify created directory '{}': {err}",
                            next.display()
                        )
                    })?;
                    if !cur.starts_with(&canon_root) {
                        return Err(format!(
                            "directory creation escaped root '{}': '{file_path}'",
                            canon_root.display()
                        ));
                    }
                } else {
                    cur = next;
                }
            }
            Err(e) => {
                return Err(format!("failed inspecting '{}': {e}", next.display()));
            }
        }
    }

    let target = cur.join(leaf);
    match fs::symlink_metadata(&target) {
        Ok(meta) => {
            if meta.file_type().is_symlink() {
                if forbid_leaf_symlink {
                    return Err(format!(
                        "refusing to overwrite or snapshot symlink at '{file_path}'"
                    ));
                }
                let resolved_leaf = fs::canonicalize(&target).map_err(|_| {
                    format!("refusing to read dangling symlink '{file_path}'")
                })?;
                verify_resolved_virtual_target(&canon_root, &resolved_leaf, file_path)?;
                let target_meta = fs::metadata(&resolved_leaf)
                    .map_err(|e| format!("failed to stat '{file_path}': {e}"))?;
                if !target_meta.is_file() {
                    return Err(format!("managed path '{file_path}' is not a regular file"));
                }
                return Ok(resolved_leaf);
            }
            if !meta.is_file() {
                return Err(format!("managed path '{file_path}' is not a regular file"));
            }
            let canon_target = fs::canonicalize(&target)
                .map_err(|e| format!("failed to canonicalize '{file_path}': {e}"))?;
            verify_resolved_virtual_target(&canon_root, &canon_target, file_path)?;
            return Ok(canon_target);
        }
        Err(e) if e.kind() == ErrorKind::NotFound => {
            let check_path = if cur.exists() {
                let canon_parent = fs::canonicalize(&cur).map_err(|err| {
                    format!("failed to canonicalize parent for '{file_path}': {err}")
                })?;
                canon_parent.join(leaf)
            } else {
                target.clone()
            };
            verify_resolved_virtual_target(&canon_root, &check_path, file_path)?;
        }
        Err(e) => {
            return Err(format!("failed to stat '{file_path}': {e}"));
        }
    }

    Ok(target)
}

fn write_bytes_atomically(target: &Path, data: &[u8], mode: u32) -> Result<(), String> {
    let parent = target
        .parent()
        .ok_or_else(|| format!("missing parent directory for '{}'", target.display()))?;
    let leaf_name = target
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("file");
    let seq = TMP_FILE_SEQ.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let tmp_path = parent.join(format!(".svc0-tmp-{leaf_name}-{pid}-{seq}"));

    let effective_mode = if mode == 0 { 0o644 } else { mode & 0o7777 };

    let write_res = (|| -> Result<(), String> {
        let mut f = OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(effective_mode)
            .open(&tmp_path)
            .map_err(|e| format!("failed to create temp file '{}': {e}", tmp_path.display()))?;
        f.write_all(data)
            .map_err(|e| format!("failed writing temp file '{}': {e}", tmp_path.display()))?;
        f.sync_all()
            .map_err(|e| format!("failed syncing temp file '{}': {e}", tmp_path.display()))?;
        drop(f);

        fs::set_permissions(&tmp_path, fs::Permissions::from_mode(effective_mode)).map_err(|e| {
            format!(
                "failed setting permissions {:04o} on '{}': {e}",
                effective_mode,
                tmp_path.display()
            )
        })?;

        fs::rename(&tmp_path, target).map_err(|e| {
            format!(
                "atomic rename '{}' -> '{}' failed: {e}",
                tmp_path.display(),
                target.display()
            )
        })?;
        Ok(())
    })();

    if write_res.is_err() {
        let _ = fs::remove_file(&tmp_path);
    }
    write_res
}

/// Read a managed configuration or web file under `root`, capped at `16 KiB` valid UTF-8.
pub fn read_config_file(root: &Path, file_path: &str) -> Result<ManagedFileContent, String> {
    let resolved = resolve_managed_path(root, file_path, false, false)?;
    let file =
        File::open(&resolved).map_err(|e| format!("failed to open '{file_path}': {e}"))?;
    let meta = file
        .metadata()
        .map_err(|e| format!("failed to read metadata for '{file_path}': {e}"))?;
    if !meta.is_file() {
        return Err(format!("managed path '{file_path}' is not a regular file"));
    }

    let mut buf = Vec::with_capacity(MAX_MANAGED_FILE_BYTES.min(meta.len() as usize) + 1);
    file.take((MAX_MANAGED_FILE_BYTES + 1) as u64)
        .read_to_end(&mut buf)
        .map_err(|e| format!("failed reading '{file_path}': {e}"))?;

    let was_capped = buf.len() > MAX_MANAGED_FILE_BYTES;
    let slice = &buf[..buf.len().min(MAX_MANAGED_FILE_BYTES)];

    if slice.contains(&0) {
        return Err(format!(
            "managed file '{file_path}' contains binary NUL bytes (UTF-8 text required)"
        ));
    }

    let content = match std::str::from_utf8(slice) {
        Ok(s) => s.to_string(),
        Err(err) if was_capped && err.error_len().is_none() => {
            // Truncation split a multi-byte UTF-8 codepoint at byte 16384; back off to char boundary.
            let valid = &slice[..err.valid_up_to()];
            std::str::from_utf8(valid)
                .map_err(|e| format!("managed file '{file_path}' is not valid UTF-8: {e}"))?
                .to_string()
        }
        Err(err) => {
            return Err(format!(
                "managed file '{file_path}' is not valid UTF-8: {err}"
            ));
        }
    };

    Ok(ManagedFileContent {
        path: file_path.to_string(),
        bytes: content.len(),
        content,
    })
}

/// Capture pre-mutation state for `file_path` under `root` before `write_managed_file`.
pub fn snapshot_managed_file(root: &Path, file_path: &str) -> Result<StateSnapshot, String> {
    let _ = validate_lexical_managed_path(file_path)?;
    if !root.exists() {
        return Ok(StateSnapshot::ManagedFile {
            path: file_path.to_string(),
            existed: false,
            previous_bytes: Vec::new(),
            previous_mode: 0o644,
        });
    }

    let resolved = resolve_managed_path(root, file_path, false, true)?;
    match fs::symlink_metadata(&resolved) {
        Ok(meta) => {
            if !meta.is_file() {
                return Err(format!("managed path '{file_path}' is not a regular file"));
            }
            if meta.len() > MAX_SNAPSHOT_FILE_BYTES {
                return Err(format!(
                    "existing file '{file_path}' ({} bytes) exceeds snapshot safety ceiling ({} bytes)",
                    meta.len(),
                    MAX_SNAPSHOT_FILE_BYTES
                ));
            }
            let previous_bytes = fs::read(&resolved)
                .map_err(|e| format!("failed reading existing '{file_path}' for snapshot: {e}"))?;
            let previous_mode = meta.permissions().mode() & 0o7777;
            Ok(StateSnapshot::ManagedFile {
                path: file_path.to_string(),
                existed: true,
                previous_bytes,
                previous_mode,
            })
        }
        Err(e) if e.kind() == ErrorKind::NotFound => Ok(StateSnapshot::ManagedFile {
            path: file_path.to_string(),
            existed: false,
            previous_bytes: Vec::new(),
            previous_mode: 0o644,
        }),
        Err(e) => Err(format!("failed inspecting '{file_path}' for snapshot: {e}")),
    }
}

/// Atomically write `content` to `file_path` under `root` (`0o644` permissions), creating parents.
pub fn write_managed_file(
    root: &Path,
    file_path: &str,
    content: &str,
) -> Result<String, String> {
    SysAdminTool::WriteManagedFile {
        file_path: file_path.to_string(),
        content: content.to_string(),
    }
    .validate()
    .map_err(|e| e.to_string())?;

    let resolved = resolve_managed_path(root, file_path, true, true)?;
    write_bytes_atomically(&resolved, content.as_bytes(), 0o644)?;

    Ok(format!(
        "wrote {} bytes to {file_path} (mode 0644)",
        content.len()
    ))
}

/// Revert a `StateSnapshot::ManagedFile` under `root` (restoring previous bytes/mode or removing newly created file).
pub fn restore_managed_file(root: &Path, snap: &StateSnapshot) -> Result<String, String> {
    let StateSnapshot::ManagedFile {
        path,
        existed,
        previous_bytes,
        previous_mode,
    } = snap
    else {
        return Err("restore_managed_file requires StateSnapshot::ManagedFile".to_string());
    };

    if *existed {
        let resolved = resolve_managed_path(root, path, true, true)?;
        let mode = if *previous_mode == 0 {
            0o644
        } else {
            *previous_mode & 0o7777
        };
        write_bytes_atomically(&resolved, previous_bytes, mode)?;
        Ok(format!(
            "restored managed file {path} ({} bytes, mode {:04o})",
            previous_bytes.len(),
            mode
        ))
    } else {
        if !root.exists() {
            return Ok(format!("managed file {path} already absent"));
        }
        let resolved = resolve_managed_path(root, path, false, true)?;
        match fs::remove_file(&resolved) {
            Ok(()) => Ok(format!("removed newly created managed file {path}")),
            Err(e) if e.kind() == ErrorKind::NotFound => {
                Ok(format!("managed file {path} already absent"))
            }
            Err(e) => Err(format!("failed removing newly created '{path}': {e}")),
        }
    }
}

/// Verify post-write integrity of a `StateSnapshot::ManagedFile` target under `root`.
pub fn probe_managed_file(root: &Path, snap: &StateSnapshot) -> Result<(), String> {
    let StateSnapshot::ManagedFile { path, .. } = snap else {
        return Err("probe_managed_file requires StateSnapshot::ManagedFile".to_string());
    };

    let resolved = resolve_managed_path(root, path, false, true)?;
    let meta = fs::symlink_metadata(&resolved)
        .map_err(|e| format!("managed file probe failed for '{path}': {e}"))?;
    if !meta.is_file() {
        return Err(format!("managed file '{path}' is not a regular file"));
    }
    if meta.len() > MAX_MANAGED_FILE_BYTES as u64 {
        return Err(format!(
            "managed file '{path}' ({} bytes) exceeds 16 KiB limit",
            meta.len()
        ));
    }
    let bytes =
        fs::read(&resolved).map_err(|e| format!("managed file '{path}' unreadable: {e}"))?;
    if bytes.contains(&0) {
        return Err(format!("managed file '{path}' contains NUL bytes"));
    }
    std::str::from_utf8(&bytes)
        .map_err(|e| format!("managed file '{path}' invalid UTF-8: {e}"))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::symlink;

    static TEST_SEQ: AtomicU64 = AtomicU64::new(1);

    fn temp_root(label: &str) -> PathBuf {
        let seq = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!(
            "svc0-managed-files-{label}-{}-{seq}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&p);
        fs::create_dir_all(&p).expect("create temp root");
        p
    }

    #[test]
    fn write_read_snapshot_and_restore_new_and_existing_files() {
        let root = temp_root("lifecycle");

        // 1. Brand-new file snapshot -> write -> probe -> rollback removes file
        let new_path = "/var/www/site/index.html";
        let snap_new = snapshot_managed_file(&root, new_path).expect("snapshot new");
        assert_eq!(
            snap_new,
            StateSnapshot::ManagedFile {
                path: new_path.to_string(),
                existed: false,
                previous_bytes: vec![],
                previous_mode: 0o644,
            }
        );

        write_managed_file(&root, new_path, "<h1>Hello svc0</h1>\n").expect("write new");
        probe_managed_file(&root, &snap_new).expect("probe new");

        let disk_path = root.join("var/www/site/index.html");
        let mode = fs::metadata(&disk_path).unwrap().permissions().mode() & 0o7777;
        assert_eq!(mode, 0o644);

        let read_back = read_config_file(&root, new_path).expect("read back");
        assert_eq!(read_back.path, new_path);
        assert_eq!(read_back.content, "<h1>Hello svc0</h1>\n");
        assert_eq!(read_back.bytes, read_back.content.len());

        restore_managed_file(&root, &snap_new).expect("rollback new file");
        assert!(!disk_path.exists(), "rollback must remove newly created file");

        // 2. Pre-existing file snapshot -> overwrite -> rollback restores content & mode
        let cfg_path = "/etc/caddy/Caddyfile";
        write_managed_file(&root, cfg_path, ":8080 {\n  respond \"v1\"\n}\n").expect("seed v1");
        let cfg_disk = root.join("etc/caddy/Caddyfile");
        fs::set_permissions(&cfg_disk, fs::Permissions::from_mode(0o640)).expect("chmod 0640");

        let snap_existing = snapshot_managed_file(&root, cfg_path).expect("snapshot existing");
        assert!(matches!(
            snap_existing,
            StateSnapshot::ManagedFile {
                existed: true,
                previous_mode: 0o640,
                ..
            }
        ));

        write_managed_file(&root, cfg_path, ":8080 {\n  respond \"v2-broken\"\n}\n")
            .expect("write v2");
        assert_eq!(
            read_config_file(&root, cfg_path).unwrap().content,
            ":8080 {\n  respond \"v2-broken\"\n}\n"
        );
        assert_eq!(
            fs::metadata(&cfg_disk).unwrap().permissions().mode() & 0o7777,
            0o644
        );

        restore_managed_file(&root, &snap_existing).expect("restore v1");
        assert_eq!(
            read_config_file(&root, cfg_path).unwrap().content,
            ":8080 {\n  respond \"v1\"\n}\n"
        );
        assert_eq!(
            fs::metadata(&cfg_disk).unwrap().permissions().mode() & 0o7777,
            0o640
        );

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn rejects_protected_paths_traversal_and_symlinks_escaping_root() {
        let root = temp_root("security");
        let outside = temp_root("outside");
        let outside_secret = outside.join("secret.txt");
        fs::write(&outside_secret, "top-secret").unwrap();

        for forbidden in [
            "/etc/shadow",
            "/etc/gshadow",
            "/etc/passwd",
            "/etc/group",
            "/etc/ssh/ssh_host_ed25519_key",
            "/data/etc/ssh/ssh_host_ed25519_key",
            "/data/overlay/lower/etc/ssh/ssh_host_ed25519_key",
            "/data/overlay/upper/etc/ssh/ssh_host_ed25519_key",
            "/etc/ssh/authorized_keys",
            "/data/etc/ssh/authorized_keys",
            "/data/overlay/lower/etc/ssh/authorized_keys",
            "/data/overlay/upper/etc/ssh/authorized_keys",
            "/boot/authorized_keys",
            "/var/lib/svc0/ssh/boot_authorized_keys.sha256",
            "/data/var/lib/svc0/ssh/boot_authorized_keys.sha256",
            "/etc/apk/keys/alpine.rsa.pub",
            "/etc//shadow",
            "/etc/./shadow",
            "/etc/../etc/shadow",
            "/var/www/../../etc/shadow",
            "/tmp/unmanaged.txt",
            "/root/secret",
        ] {
            assert!(
                read_config_file(&root, forbidden).is_err(),
                "expected read rejection for {forbidden}"
            );
            assert!(
                write_managed_file(&root, forbidden, "x").is_err(),
                "expected write rejection for {forbidden}"
            );
            assert!(
                snapshot_managed_file(&root, forbidden).is_err(),
                "expected snapshot rejection for {forbidden}"
            );
        }

        // Leaf symlink escaping `root`
        fs::create_dir_all(root.join("var/www")).unwrap();
        symlink(&outside_secret, root.join("var/www/escape.txt")).unwrap();
        assert!(read_config_file(&root, "/var/www/escape.txt").is_err());
        assert!(write_managed_file(&root, "/var/www/escape.txt", "overwrite").is_err());
        assert_eq!(fs::read_to_string(&outside_secret).unwrap(), "top-secret");

        // Parent directory symlink escaping `root`
        symlink(&outside, root.join("data")).unwrap();
        assert!(read_config_file(&root, "/data/secret.txt").is_err());
        assert!(write_managed_file(&root, "/data/pwn.txt", "overwrite").is_err());
        assert!(!outside.join("pwn.txt").exists());

        // Internal symlink pointing to protected `/etc/shadow` inside `root`
        fs::create_dir_all(root.join("etc")).unwrap();
        fs::write(root.join("etc/shadow"), "root:!:0::::::").unwrap();
        symlink(root.join("etc/shadow"), root.join("var/www/shadow_alias")).unwrap();
        assert!(read_config_file(&root, "/var/www/shadow_alias").is_err());

        let _ = fs::remove_dir_all(&root);
        let _ = fs::remove_dir_all(&outside);
    }

    #[test]
    fn caps_read_config_file_at_16_kib_utf8_boundary_and_rejects_oversized_writes() {
        let root = temp_root("cap16k");
        fs::create_dir_all(root.join("data")).unwrap();

        // Build a 20 KiB UTF-8 file with a 3-byte '€' straddling byte 16384 (16382 'a' + many '€').
        let mut large = "a".repeat(MAX_MANAGED_FILE_BYTES - 2);
        large.push_str(&"€".repeat(2000));
        assert!(large.len() > MAX_MANAGED_FILE_BYTES + 1000);
        fs::write(root.join("data/large.txt"), large.as_bytes()).unwrap();

        let capped = read_config_file(&root, "/data/large.txt").expect("capped UTF-8 read");
        assert!(capped.bytes <= MAX_MANAGED_FILE_BYTES);
        assert_eq!(capped.bytes, MAX_MANAGED_FILE_BYTES - 2);
        assert_eq!(capped.bytes, capped.content.len());

        // Oversized write (> 16 KiB) must be rejected by WriteManagedFile validation.
        assert!(write_managed_file(&root, "/data/too_big.txt", &large).is_err());

        // Binary / invalid UTF-8 file must be rejected on read.
        fs::write(root.join("data/bin.dat"), [0xff, 0xfe, 0xfd]).unwrap();
        assert!(read_config_file(&root, "/data/bin.dat").is_err());

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn rejects_directory_symlink_bypass_into_protected_paths() {
        let root = temp_root("dir-symlink-bypass");
        fs::create_dir_all(root.join("data/var/lib/svc0/ble")).unwrap();
        fs::write(
            root.join("data/var/lib/svc0/ble/bonds.json"),
            r#"{"bonds":[]}"#,
        )
        .unwrap();
        symlink("ble", root.join("data/var/lib/svc0/b")).unwrap();

        assert!(read_config_file(&root, "/data/var/lib/svc0/b/bonds.json").is_err());
        assert!(write_managed_file(&root, "/data/var/lib/svc0/b/bonds.json", "{}").is_err());
        assert!(snapshot_managed_file(&root, "/data/var/lib/svc0/b/bonds.json").is_err());

        // Leaf symlink to protected bond vault or outside allowed prefix (/boot/ble.conf)
        fs::create_dir_all(root.join("var/www")).unwrap();
        fs::create_dir_all(root.join("var/lib/svc0/ble")).unwrap();
        fs::write(root.join("var/lib/svc0/ble/bonds.json"), "{}").unwrap();
        symlink(
            "../../var/lib/svc0/ble/bonds.json",
            root.join("var/www/index.html"),
        )
        .unwrap();
        assert!(read_config_file(&root, "/var/www/index.html").is_err());
        assert!(write_managed_file(&root, "/var/www/index.html", "x").is_err());

        fs::create_dir_all(root.join("etc")).unwrap();
        fs::create_dir_all(root.join("boot")).unwrap();
        fs::write(root.join("boot/ble.conf"), "powered = true\n").unwrap();
        symlink("../boot/ble.conf", root.join("etc/ble.conf")).unwrap();
        assert!(read_config_file(&root, "/etc/ble.conf").is_err());

        let _ = fs::remove_dir_all(&root);
    }
}

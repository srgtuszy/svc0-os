//! Headless `/boot/authorized_keys` first-boot/rotation importer and multi-source
//! `ssh-ed25519` public-key loader (`/etc/ssh/authorized_keys`, `/boot/authorized_keys`,
//! and `/proc/cmdline` `svc0.ssh_key=...`).

use console_io::{
    load_authorized_keys_file, parse_authorized_keys, parse_cmdline_ssh_keys,
    AuthorizedEd25519Key, MAX_AUTHORIZED_KEYS, MAX_AUTHORIZED_KEYS_BYTES,
};
use std::collections::HashSet;
use std::fs::{self, OpenOptions};
use std::io::{self, Read as _, Write as _};
use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};

const DEFAULT_ETC_AUTHORIZED_KEYS: &str = "/etc/ssh/authorized_keys";
const DEFAULT_BOOT_AUTHORIZED_KEYS: &str = "/boot/authorized_keys";
const DEFAULT_PROC_CMDLINE: &str = "/proc/cmdline";
const DEFAULT_DATA_BOOT_SHA_MARKER: &str = "/data/var/lib/svc0/ssh/boot_authorized_keys.sha256";
const DEFAULT_FALLBACK_BOOT_SHA_MARKER: &str = "/var/lib/svc0/ssh/boot_authorized_keys.sha256";

/// Headless SSH `authorized_keys` provisioner and loader for `PID 1`.
#[derive(Debug, Clone)]
pub struct SshAuthProvisioner {
    etc_authorized_keys_path: PathBuf,
    boot_authorized_keys_path: PathBuf,
    cmdline_path: PathBuf,
    data_sha_marker_path: PathBuf,
    fallback_sha_marker_path: PathBuf,
}

impl Default for SshAuthProvisioner {
    fn default() -> Self {
        Self::new()
    }
}

impl SshAuthProvisioner {
    pub fn new() -> Self {
        Self {
            etc_authorized_keys_path: PathBuf::from(DEFAULT_ETC_AUTHORIZED_KEYS),
            boot_authorized_keys_path: PathBuf::from(DEFAULT_BOOT_AUTHORIZED_KEYS),
            cmdline_path: PathBuf::from(DEFAULT_PROC_CMDLINE),
            data_sha_marker_path: PathBuf::from(DEFAULT_DATA_BOOT_SHA_MARKER),
            fallback_sha_marker_path: PathBuf::from(DEFAULT_FALLBACK_BOOT_SHA_MARKER),
        }
    }

    #[cfg(test)]
    pub(crate) fn with_paths_for_test(
        etc_authorized_keys_path: PathBuf,
        boot_authorized_keys_path: PathBuf,
        cmdline_path: PathBuf,
        data_sha_marker_path: PathBuf,
        fallback_sha_marker_path: PathBuf,
    ) -> Self {
        Self {
            etc_authorized_keys_path,
            boot_authorized_keys_path,
            cmdline_path,
            data_sha_marker_path,
            fallback_sha_marker_path,
        }
    }

    fn resolve_sha_marker_path(&self) -> &Path {
        if self
            .data_sha_marker_path
            .parent()
            .and_then(Path::parent)
            .is_some_and(Path::is_dir)
        {
            &self.data_sha_marker_path
        } else {
            &self.fallback_sha_marker_path
        }
    }

    /// Sync `/boot/authorized_keys` (when present and changed) into `/etc/ssh/authorized_keys`
    /// (`0o600`), then load and deduplicate all valid `ssh-ed25519` keys across
    /// `/etc/ssh/authorized_keys`, `/boot/authorized_keys`, and `/proc/cmdline`.
    pub fn provision_and_load(&self) -> Vec<AuthorizedEd25519Key> {
        let mut keys = Vec::new();
        let mut seen = HashSet::new();

        // 1. Inspect `/boot/authorized_keys` (headless FAT32 BOOTFS first-boot / key recovery).
        let mut boot_keys_cached: Vec<AuthorizedEd25519Key> = Vec::new();
        match read_bounded_regular_utf8(&self.boot_authorized_keys_path) {
            Ok(Some(raw_boot)) => {
                let (boot_keys, warnings) = parse_authorized_keys(&raw_boot);
                for w in warnings {
                    eprintln!(
                        "[ssh] WARN: '{}': {w}",
                        self.boot_authorized_keys_path.display()
                    );
                }
                if !boot_keys.is_empty() {
                    let sha = crate::ble::sha256_hex(raw_boot.as_bytes());
                    let marker_path = self.resolve_sha_marker_path();
                    let marker_matches = fs::read_to_string(marker_path)
                        .ok()
                        .is_some_and(|s| s.trim() == sha);
                    let etc_exists = self.etc_authorized_keys_path.is_file();

                    if !etc_exists || !marker_matches {
                        match write_canonical_authorized_keys(
                            &self.etc_authorized_keys_path,
                            &boot_keys,
                        ) {
                            Ok(()) => {
                                persist_sha_marker_best_effort(marker_path, &sha);
                                eprintln!(
                                    "[ssh] imported {} authorized key(s) from '{}' -> '{}'",
                                    boot_keys.len(),
                                    self.boot_authorized_keys_path.display(),
                                    self.etc_authorized_keys_path.display()
                                );
                            }
                            Err(err) => {
                                eprintln!(
                                    "[ssh] WARN: failed persisting '{}' -> '{}': {err}",
                                    self.boot_authorized_keys_path.display(),
                                    self.etc_authorized_keys_path.display()
                                );
                            }
                        }
                    }
                    boot_keys_cached = boot_keys;
                }
            }
            Ok(None) => {}
            Err(err) => {
                eprintln!(
                    "[ssh] WARN: skipping '{}': {err}",
                    self.boot_authorized_keys_path.display()
                );
            }
        }

        // 2. Load `/etc/ssh/authorized_keys` (persistent OverlayFS or newly imported from `/boot`).
        match load_authorized_keys_file(&self.etc_authorized_keys_path) {
            Ok((etc_keys, warnings)) => {
                for w in warnings {
                    eprintln!(
                        "[ssh] WARN: '{}': {w}",
                        self.etc_authorized_keys_path.display()
                    );
                }
                append_unique(&mut keys, &mut seen, etc_keys);
            }
            Err(err) if err.kind() == io::ErrorKind::NotFound => {}
            Err(err) => {
                eprintln!(
                    "[ssh] WARN: failed loading '{}': {err}",
                    self.etc_authorized_keys_path.display()
                );
            }
        }

        // Ensure `/boot/authorized_keys` still takes effect even on read-only root filesystems.
        append_unique(&mut keys, &mut seen, boot_keys_cached);

        // 3. Load `svc0.ssh_key=...` tokens from `/proc/cmdline`.
        if let Ok(cmdline) = fs::read_to_string(&self.cmdline_path) {
            let (cmd_keys, warnings) = parse_cmdline_ssh_keys(&cmdline);
            for w in warnings {
                eprintln!("[ssh] WARN: {}: {w}", self.cmdline_path.display());
            }
            append_unique(&mut keys, &mut seen, cmd_keys);
        }

        if keys.is_empty() {
            eprintln!("[ssh] WARN: 0 authorized keys configured; all SSH logins will be rejected");
        } else {
            eprintln!(
                "[ssh] loaded {} authorized ssh-ed25519 key(s) for user 'admin'",
                keys.len()
            );
        }

        keys
    }
}

/// Provision `/boot/authorized_keys` (if present) and load all predefined `ssh-ed25519` keys.
pub fn provision_authorized_keys() -> Vec<AuthorizedEd25519Key> {
    SshAuthProvisioner::new().provision_and_load()
}

fn append_unique(
    out: &mut Vec<AuthorizedEd25519Key>,
    seen: &mut HashSet<AuthorizedEd25519Key>,
    incoming: Vec<AuthorizedEd25519Key>,
) {
    for key in incoming {
        if seen.contains(&key) {
            continue;
        }
        if out.len() >= MAX_AUTHORIZED_KEYS {
            break;
        }
        seen.insert(key);
        out.push(key);
    }
}

fn read_bounded_regular_utf8(path: &Path) -> io::Result<Option<String>> {
    let sym = match fs::symlink_metadata(path) {
        Ok(m) => m,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e),
    };
    if sym.file_type().is_symlink() || !sym.file_type().is_file() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "not a regular non-symlink file",
        ));
    }

    let mut opts = OpenOptions::new();
    opts.read(true).custom_flags(libc::O_NOFOLLOW);
    let file = opts.open(path)?;
    let meta = file.metadata()?;
    if !meta.file_type().is_file() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "not a regular file",
        ));
    }
    if meta.len() > MAX_AUTHORIZED_KEYS_BYTES as u64 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("exceeds {MAX_AUTHORIZED_KEYS_BYTES} bytes"),
        ));
    }

    let mut raw = Vec::new();
    file.take(MAX_AUTHORIZED_KEYS_BYTES as u64 + 1)
        .read_to_end(&mut raw)?;
    if raw.len() > MAX_AUTHORIZED_KEYS_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("exceeds {MAX_AUTHORIZED_KEYS_BYTES} bytes"),
        ));
    }

    let text = String::from_utf8(raw)
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "invalid UTF-8"))?;
    Ok(Some(text))
}

fn write_canonical_authorized_keys(
    target: &Path,
    keys: &[AuthorizedEd25519Key],
) -> Result<(), String> {
    if let Ok(sym) = fs::symlink_metadata(target) {
        if sym.file_type().is_symlink() {
            return Err(format!(
                "refusing to overwrite symlink '{}'",
                target.display()
            ));
        }
    }

    if let Some(parent) = target.parent() {
        if !parent.as_os_str().is_empty() {
            if let Ok(psym) = fs::symlink_metadata(parent) {
                if psym.file_type().is_symlink() {
                    return Err(format!(
                        "refusing symlink parent directory '{}'",
                        parent.display()
                    ));
                }
            }
            fs::create_dir_all(parent)
                .map_err(|e| format!("failed creating '{}': {e}", parent.display()))?;
            let _ = fs::set_permissions(parent, fs::Permissions::from_mode(0o700));
        }
    }

    let mut payload = String::new();
    for k in keys {
        payload.push_str(&k.to_openssh_line(None));
        payload.push('\n');
    }

    let tmp_path = target.with_extension("tmp");
    let _ = fs::remove_file(&tmp_path);
    let mut opts = OpenOptions::new();
    opts.write(true)
        .create_new(true)
        .mode(0o600)
        .custom_flags(libc::O_NOFOLLOW);
    let mut file = opts
        .open(&tmp_path)
        .map_err(|e| format!("failed opening '{}': {e}", tmp_path.display()))?;
    fs::set_permissions(&tmp_path, fs::Permissions::from_mode(0o600))
        .map_err(|e| format!("chmod 0600 '{}' failed: {e}", tmp_path.display()))?;
    file.write_all(payload.as_bytes())
        .map_err(|e| format!("failed writing '{}': {e}", tmp_path.display()))?;
    let _ = file.sync_all();
    drop(file);

    fs::rename(&tmp_path, target)
        .map_err(|e| format!("rename -> '{}' failed: {e}", target.display()))
}

fn persist_sha_marker_best_effort(marker_path: &Path, sha: &str) {
    if let Some(parent) = marker_path.parent() {
        if fs::create_dir_all(parent).is_err() {
            return;
        }
        let _ = fs::set_permissions(parent, fs::Permissions::from_mode(0o700));
    }
    let mut opts = OpenOptions::new();
    opts.write(true)
        .create(true)
        .truncate(true)
        .mode(0o600)
        .custom_flags(libc::O_NOFOLLOW);
    if let Ok(mut f) = opts.open(marker_path) {
        let _ = fs::set_permissions(marker_path, fs::Permissions::from_mode(0o600));
        let _ = writeln!(f, "{sha}");
        let _ = f.sync_all();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use console_io::{encode_openssh_ed25519_public_key, generate_host_key};

    #[test]
    fn provisioner_imports_bootfs_merges_cmdline_rotates_on_sha_change_and_fails_closed() {
        let dir = std::env::temp_dir().join(format!(
            "svc0-ssh-prov-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(dir.join("boot")).unwrap();
        fs::create_dir_all(dir.join("data/var/lib/svc0")).unwrap();

        let etc_path = dir.join("etc/ssh/authorized_keys");
        let boot_path = dir.join("boot/authorized_keys");
        let cmdline_path = dir.join("cmdline");
        let data_sha = dir.join("data/var/lib/svc0/ssh/boot_authorized_keys.sha256");
        let fallback_sha = dir.join("var/lib/svc0/ssh/boot_authorized_keys.sha256");

        let prov = SshAuthProvisioner::with_paths_for_test(
            etc_path.clone(),
            boot_path.clone(),
            cmdline_path.clone(),
            data_sha.clone(),
            fallback_sha,
        );

        // 1. Empty environment -> 0 keys (fail-closed)
        fs::write(&cmdline_path, "console=ttyS0 quiet init=/init\n").unwrap();
        assert!(prov.provision_and_load().is_empty());

        // 2. First boot with `/boot/authorized_keys` + `svc0.ssh_key` on cmdline
        let k_boot1 = generate_host_key().unwrap();
        let k_boot2 = generate_host_key().unwrap();
        let k_cmd = generate_host_key().unwrap();
        let ak_boot1 = AuthorizedEd25519Key::from_sign_key(&k_boot1).unwrap();
        let ak_boot2 = AuthorizedEd25519Key::from_sign_key(&k_boot2).unwrap();
        let ak_cmd = AuthorizedEd25519Key::from_sign_key(&k_cmd).unwrap();

        let boot_line1 = encode_openssh_ed25519_public_key(&k_boot1, Some("pi5-key1")).unwrap();
        fs::write(&boot_path, format!("# headless boot key\n{boot_line1}\n")).unwrap();
        fs::write(
            &cmdline_path,
            format!("console=ttyS0 svc0.ssh_key={} init=/init\n", ak_cmd.to_base64_blob()),
        )
        .unwrap();

        let loaded1 = prov.provision_and_load();
        assert_eq!(loaded1, vec![ak_boot1, ak_cmd]);
        assert!(etc_path.is_file());
        assert_eq!(
            fs::metadata(&etc_path).unwrap().permissions().mode() & 0o777,
            0o600
        );
        assert!(data_sha.is_file());

        // 3. Removing `/boot/authorized_keys` on subsequent boot keeps persisted `/etc/ssh/authorized_keys`
        fs::remove_file(&boot_path).unwrap();
        fs::write(&cmdline_path, "console=ttyS0 quiet init=/init\n").unwrap();
        let loaded2 = prov.provision_and_load();
        assert_eq!(loaded2, vec![ak_boot1]);

        // 4. Updating `/boot/authorized_keys` with a new key rotates `/etc/ssh/authorized_keys`
        let boot_line2 = encode_openssh_ed25519_public_key(&k_boot2, Some("pi5-rotated")).unwrap();
        fs::write(&boot_path, format!("{boot_line2}\n")).unwrap();
        let loaded3 = prov.provision_and_load();
        assert_eq!(loaded3, vec![ak_boot2]);

        let _ = fs::remove_dir_all(&dir);
    }
}

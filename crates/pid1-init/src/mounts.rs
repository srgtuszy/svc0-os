//! Early VFS mounting, ext4 partition label discovery (`svc0-models`, `svc0-data`),
//! persistent `OverlayFS` bind-mounting, and cgroup v2 controller setup for PID 1.

use rustix::fs::{mkdir, Mode};
use rustix::io::Errno;
use rustix::mount::{mount, mount_remount, MountFlags};
use std::ffi::{CStr, CString};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

const EXT4_SUPERBLOCK_OFFSET: u64 = 1024;
const EXT4_MAGIC_OFFSET: usize = 0x38;
const EXT4_LABEL_OFFSET: usize = 0x78;
const EXT4_LABEL_LEN: usize = 16;
const EXT4_SUPER_MAGIC: u16 = 0xEF53;

/// Candidate block devices probed on QEMU (`virtio-blk`) and Raspberry Pi 5 (SDHCI / NVMe).
const BLOCK_CANDIDATES: &[&str] = &[
    "/dev/vda",
    "/dev/vdb",
    "/dev/vdc",
    "/dev/mmcblk0p2",
    "/dev/mmcblk0p3",
    "/dev/nvme0n1p2",
    "/dev/nvme0n1p3",
    "/dev/sda2",
    "/dev/sda3",
];

fn ensure_dir(path: &str, mode: u32) {
    let _ = mkdir(path, Mode::from_raw_mode(mode));
}

fn ensure_dir_all(path: &str, mode: u32) {
    let p = Path::new(path);
    let mut acc = String::new();
    for comp in p.components() {
        let part = comp.as_os_str().to_string_lossy();
        if part == "/" {
            acc.push('/');
            continue;
        }
        if !acc.ends_with('/') {
            acc.push('/');
        }
        acc.push_str(&part);
        ensure_dir(&acc, mode);
    }
}

fn cstr_empty() -> &'static CStr {
    c""
}

fn mount_or_already_present(
    src: &str,
    target: &str,
    fstype: &str,
    flags: MountFlags,
    mode: u32,
    already_present_probe: &str,
) -> bool {
    ensure_dir_all(target, mode);
    match mount(src, target, fstype, flags, cstr_empty()) {
        Ok(()) => true,
        Err(Errno::BUSY) => true,
        Err(_) => Path::new(already_present_probe).exists(),
    }
}

/// Candidate block devices probed for Partition 1 FAT32 `BOOTFS` on Raspberry Pi 5 (SD / NVMe).
const BOOT_VFAT_CANDIDATES: &[&str] = &[
    "/dev/mmcblk0p1",
    "/dev/nvme0n1p1",
    "/dev/sda1",
    "/dev/vdc1",
];

/// Inspect a FAT32 boot sector (512 bytes) checking `0x55 0xAA` signature at offset 510
/// and `"FAT32"` filesystem type tag at offset `0x52`.
pub(crate) fn is_fat32_boot_partition(dev_path: &Path) -> bool {
    let Ok(mut f) = File::open(dev_path) else {
        return false;
    };
    let mut sector = [0u8; 512];
    if f.read_exact(&mut sector).is_err() {
        return false;
    }
    sector[510] == 0x55 && sector[511] == 0xAA && &sector[0x52..0x57] == b"FAT32"
}
/// the device holds a valid ext4 filesystem (`s_magic == 0xEF53`).
/// Inspect an ext4 superblock at byte offset 1024, returning `Some(volume_label)` if
pub(crate) fn probe_ext4_label(dev_path: &Path) -> Option<String> {
    let mut f = File::open(dev_path).ok()?;
    f.seek(SeekFrom::Start(EXT4_SUPERBLOCK_OFFSET)).ok()?;
    let mut sb = [0u8; 256];
    f.read_exact(&mut sb).ok()?;
    let magic = u16::from_le_bytes([sb[EXT4_MAGIC_OFFSET], sb[EXT4_MAGIC_OFFSET + 1]]);
    if magic != EXT4_SUPER_MAGIC {
        return None;
    }
    let raw_label = &sb[EXT4_LABEL_OFFSET..EXT4_LABEL_OFFSET + EXT4_LABEL_LEN];
    let end = raw_label
        .iter()
        .position(|&b| b == 0)
        .unwrap_or(EXT4_LABEL_LEN);
    Some(String::from_utf8_lossy(&raw_label[..end]).trim().to_string())
}

fn select_models_and_data_devices() -> (Option<&'static str>, Option<&'static str>) {
    let mut models_dev: Option<&'static str> = None;
    let mut data_dev: Option<&'static str> = None;
    let mut unlabeled_vda = false;
    let mut unlabeled_vdb = false;

    for &dev in BLOCK_CANDIDATES {
        let p = Path::new(dev);
        if !p.exists() {
            continue;
        }
        let Some(label) = probe_ext4_label(p) else {
            continue;
        };
        if label == "svc0-models" && models_dev.is_none() {
            models_dev = Some(dev);
        } else if label == "svc0-data" && data_dev.is_none() {
            data_dev = Some(dev);
        } else if label.is_empty() {
            if dev == "/dev/vda" {
                unlabeled_vda = true;
            } else if dev == "/dev/vdb" {
                unlabeled_vdb = true;
            }
        }
    }

    if models_dev.is_none() && unlabeled_vda {
        models_dev = Some("/dev/vda");
    }
    if data_dev.is_none() && unlabeled_vdb && models_dev != Some("/dev/vdb") {
        data_dev = Some("/dev/vdb");
    }

    (models_dev, data_dev)
}

/// Ensure FDs 0, 1, and 2 are open on `/dev/console` (or `/dev/null` fallback)
/// without disturbing already-opened console/serial descriptors.
pub fn ensure_stdio_open() {
    let fallback_path = if Path::new("/dev/console").exists() {
        c"/dev/console"
    } else {
        c"/dev/null"
    };

    for target_fd in 0..=2 {
        // SAFETY: `fcntl(target_fd, F_GETFD)` is a side-effect-free query checking whether
        // the file descriptor is currently open in this process.
        let is_open = unsafe { libc::fcntl(target_fd, libc::F_GETFD) } != -1;
        if is_open {
            continue;
        }

        // SAFETY: `fallback_path` is a static NUL-terminated path; `dup2` binds `fd` to
        // `target_fd` (0, 1, or 2), and any temporary descriptor > 2 is closed immediately.
        unsafe {
            let opened = libc::open(fallback_path.as_ptr(), libc::O_RDWR | libc::O_NOCTTY);
            if opened >= 0 {
                if opened != target_fd {
                    let _ = libc::dup2(opened, target_fd);
                    if opened > 2 {
                        let _ = libc::close(opened);
                    }
                }
            }
        }
    }
}

/// Format cgroup v2 `cgroup.controllers` contents into a `+ctrl1 +ctrl2` string
/// suitable for writing to `cgroup.subtree_control`.
pub(crate) fn format_subtree_controllers(controllers_raw: &str) -> Option<String> {
    let preferred = ["cpu", "memory", "io", "pids"];
    let available: Vec<&str> = controllers_raw.split_whitespace().collect();
    let mut enabled = Vec::new();
    for ctrl in preferred {
        if available.contains(&ctrl) {
            enabled.push(format!("+{ctrl}"));
        }
    }
    if enabled.is_empty() {
        None
    } else {
        Some(enabled.join(" "))
    }
}

/// Best-effort enablement of cgroup v2 controllers in `/sys/fs/cgroup/cgroup.subtree_control`.
pub fn enable_cgroup_controllers() {
    let controllers_path = Path::new("/sys/fs/cgroup/cgroup.controllers");
    let Ok(raw) = std::fs::read_to_string(controllers_path) else {
        return;
    };
    let Some(payload) = format_subtree_controllers(&raw) else {
        return;
    };
    let _ = std::fs::write("/sys/fs/cgroup/cgroup.subtree_control", payload);
}

fn ensure_fhs_directories() {
    for dir in [
        "/lib",
        "/usr/bin",
        "/usr/sbin",
        "/usr/lib",
        "/usr/lib/svc0/plugins",
        "/usr/share/svc0/plugins",
        "/usr/libexec/svc0/plugins",
        "/bin",
        "/sbin",
        "/etc/apk/keys",
        "/etc/ssh",
        "/etc/svc0/services",
        "/etc/svc0/scripts",
        "/etc/svc0/plugins",
        "/etc/wpa_supplicant",
        "/var/cache/apk",
        "/var/lib/svc0",
        "/var/www",
        "/data/scripts",
        "/run/wpa_supplicant",
    ] {
        ensure_dir_all(dir, 0o755);
    }
}

/// Mount persistent `overlayfs` at `/mnt/sysroot` backed by `/data/overlay/{lower,upper,work}`
/// and bind-mount `/lib`, `/usr`, `/bin`, `/sbin`, `/etc`, and `/var` (`MS_NOEXEC`) into `/`.
fn mount_persistent_overlay() -> bool {
    for dir in [
        "/data/overlay/lower",
        "/data/overlay/upper",
        "/data/overlay/work",
        "/data/apps",
        "/data/scripts",
        "/mnt/sysroot",
    ] {
        ensure_dir_all(dir, 0o755);
    }

    let opts = match CString::new(
        "lowerdir=/data/overlay/lower,upperdir=/data/overlay/upper,workdir=/data/overlay/work",
    ) {
        Ok(c) => c,
        Err(_) => return false,
    };

    match mount(
        "overlay",
        "/mnt/sysroot",
        "overlay",
        MountFlags::NOSUID | MountFlags::NODEV,
        opts.as_c_str(),
    ) {
        Ok(()) | Err(Errno::BUSY) => {}
        Err(err) => {
            eprintln!("[mounts] WARN: overlayfs mount on /mnt/sysroot failed: {err}");
            return false;
        }
    }

    for sub in ["lib", "usr", "bin", "sbin", "etc", "var"] {
        let src = format!("/mnt/sysroot/{sub}");
        let dst = format!("/{sub}");
        ensure_dir_all(&src, 0o755);
        ensure_dir_all(&dst, 0o755);
        let _ = mount(
            src.as_str(),
            dst.as_str(),
            "",
            MountFlags::BIND,
            cstr_empty(),
        );
    }

    // Enforce `MS_NOEXEC | MS_NOSUID | MS_NODEV` on `/var` so service data/cache files cannot be execve'd.
    let _ = mount_remount(
        "/var",
        MountFlags::BIND | MountFlags::NOSUID | MountFlags::NODEV | MountFlags::NOEXEC,
        cstr_empty(),
    );

    true
}

/// Mount core kernel VFS filesystems (`/proc`, `/sys`, `/dev`, `/tmp`, `/run`, `/sys/fs/cgroup`),
/// read-only `/models`, and optional persistent `/data` + `overlayfs`, then verify stdio & FHS dirs.
pub fn mount_vfs() -> Vec<&'static str> {
    let mut mounted = Vec::new();
    let specs: &[(&str, &str, &str, MountFlags, u32, &str)] = &[
        (
            "proc",
            "/proc",
            "proc",
            MountFlags::NOSUID | MountFlags::NOEXEC | MountFlags::NODEV,
            0o555,
            "/proc/self",
        ),
        (
            "sysfs",
            "/sys",
            "sysfs",
            MountFlags::NOSUID | MountFlags::NOEXEC | MountFlags::NODEV,
            0o555,
            "/sys/kernel",
        ),
        (
            "devtmpfs",
            "/dev",
            "devtmpfs",
            MountFlags::NOSUID,
            0o755,
            "/dev/null",
        ),
        (
            "tmpfs",
            "/tmp",
            "tmpfs",
            MountFlags::NOSUID | MountFlags::NODEV | MountFlags::NOEXEC,
            0o1777,
            "/tmp",
        ),
        (
            "tmpfs",
            "/run",
            "tmpfs",
            MountFlags::NOSUID | MountFlags::NODEV | MountFlags::NOEXEC,
            0o755,
            "/run",
        ),
    ];

    for &(src, target, fstype, flags, mode, probe) in specs {
        if mount_or_already_present(src, target, fstype, flags, mode, probe) {
            mounted.push(target);
        }
    }

    ensure_stdio_open();

    if mount_or_already_present(
        "cgroup2",
        "/sys/fs/cgroup",
        "cgroup2",
        MountFlags::NOSUID | MountFlags::NOEXEC | MountFlags::NODEV,
        0o555,
        "/sys/fs/cgroup/cgroup.controllers",
    ) {
        mounted.push("/sys/fs/cgroup");
        enable_cgroup_controllers();
    }

    let (models_dev, data_dev) = select_models_and_data_devices();

    if let Some(mdev) = models_dev {
        if mount_or_already_present(
            mdev,
            "/models",
            "ext4",
            MountFlags::RDONLY | MountFlags::NODEV | MountFlags::NOEXEC,
            0o555,
            "/models",
        ) {
            mounted.push("/models");
        }
    }

    if let Some(ddev) = data_dev {
        if mount_or_already_present(
            ddev,
            "/data",
            "ext4",
            MountFlags::NOSUID | MountFlags::NODEV,
            0o755,
            "/data",
        ) {
            mounted.push("/data");
            if mount_persistent_overlay() {
                mounted.push("/mnt/sysroot");
            }
        }
    }

    for &bdev in BOOT_VFAT_CANDIDATES {
        let p = Path::new(bdev);
        if p.exists()
            && is_fat32_boot_partition(p)
            && mount_or_already_present(
                bdev,
                "/boot",
                "vfat",
                MountFlags::RDONLY | MountFlags::NOSUID | MountFlags::NODEV | MountFlags::NOEXEC,
                0o555,
                "/boot",
            )
        {
            mounted.push("/boot");
            break;
        }
    }

    ensure_fhs_directories();
    mounted
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn formats_cgroup_controllers_in_preferred_order() {
        assert_eq!(
            format_subtree_controllers("cpuset cpu io memory hugetlb pids\n"),
            Some("+cpu +memory +io +pids".to_string())
        );
        assert_eq!(
            format_subtree_controllers("memory\n"),
            Some("+memory".to_string())
        );
        assert_eq!(format_subtree_controllers("   \n"), None);
    }

    #[test]
    fn ensure_stdio_open_leaves_existing_fds_intact() {
        ensure_stdio_open();
        for fd in 0..=2 {
            // SAFETY: Querying open status on standard FDs 0, 1, 2.
            let rc = unsafe { libc::fcntl(fd, libc::F_GETFD) };
            assert_ne!(rc, -1, "expected stdio fd {fd} to remain open");
        }
    }

    #[test]
    fn probes_ext4_superblock_magic_and_volume_label() {
        let tmp = std::env::temp_dir().join(format!("svc0-ext4-probe-{}", std::process::id()));
        let mut buf = vec![0u8; 2048];
        // Valid ext4 magic 0xEF53 at 1024 + 0x38
        buf[1024 + EXT4_MAGIC_OFFSET] = 0x53;
        buf[1024 + EXT4_MAGIC_OFFSET + 1] = 0xEF;
        let label = b"svc0-data";
        buf[1024 + EXT4_LABEL_OFFSET..1024 + EXT4_LABEL_OFFSET + label.len()]
            .copy_from_slice(label);
        {
            let mut f = File::create(&tmp).unwrap();
            f.write_all(&buf).unwrap();
        }
        assert_eq!(probe_ext4_label(&tmp), Some("svc0-data".to_string()));

        // Corrupt magic -> None
        buf[1024 + EXT4_MAGIC_OFFSET] = 0x00;
        {
            let mut f = File::create(&tmp).unwrap();
            f.write_all(&buf).unwrap();
        }
        assert_eq!(probe_ext4_label(&tmp), None);
        let _ = std::fs::remove_file(&tmp);
    }
}

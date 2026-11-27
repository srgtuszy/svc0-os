//! Early VFS mounting, cgroup v2 controller setup, and stdio FD verification for PID 1.

use rustix::fs::{mkdir, Mode};
use rustix::io::Errno;
use rustix::mount::{mount, MountFlags};
use std::ffi::CStr;
use std::path::Path;

fn ensure_dir(path: &str, mode: u32) {
    let _ = mkdir(path, Mode::from_raw_mode(mode));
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
    ensure_dir(target, mode);
    match mount(src, target, fstype, flags, cstr_empty()) {
        Ok(()) => true,
        Err(Errno::BUSY) => true,
        Err(_) => Path::new(already_present_probe).exists(),
    }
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
    // Root cgroup may reject subtree_control writes while PID 1 resides in the root cgroup;
    // ignore errors cleanly while still enabling controllers whenever the kernel permits.
    let _ = std::fs::write("/sys/fs/cgroup/cgroup.subtree_control", payload);
}

/// Mount core kernel VFS filesystems (`/proc`, `/sys`, `/dev`, `/tmp`, `/sys/fs/cgroup`)
/// and read-only `/models` if `/dev/vda` is attached, then verify stdio & cgroup v2 controllers.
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
            MountFlags::NOSUID | MountFlags::NODEV,
            0o1777,
            "/tmp",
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

    if Path::new("/dev/vda").exists()
        && mount_or_already_present(
            "/dev/vda",
            "/models",
            "ext4",
            MountFlags::RDONLY | MountFlags::NODEV | MountFlags::NOEXEC,
            0o555,
            "/models",
        )
    {
        mounted.push("/models");
    }

    mounted
}

#[cfg(test)]
mod tests {
    use super::*;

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
}

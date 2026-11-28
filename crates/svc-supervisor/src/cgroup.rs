//! `cgroup v2` slice setup, memory accounting, `/proc/<pid>/stat` starttime identity
//! tracking, and PID-1-reaper-tolerant `waitpid` / signal helpers.

use crate::config::SupervisorConfig;
use std::fs;
use std::io;
use std::path::Path;
use std::thread;
use std::time::{Duration, Instant};

/// Parsed process state and boot-relative `starttime` (field 22) from `/proc/<pid>/stat`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ProcStatInfo {
    pub state: char,
    pub starttime: u64,
}

/// Outcome of non-blocking child liveness inspection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ChildWaitState {
    Running,
    Exited(i32),
}

/// Parse `/proc/<pid>/stat` safely even when `(comm)` contains whitespace or parentheses.
pub(crate) fn parse_proc_stat(content: &str) -> Option<ProcStatInfo> {
    let close_paren = content.rfind(')')?;
    let after_comm = content.get(close_paren + 1..)?.trim_start();
    let mut fields = after_comm.split_ascii_whitespace();
    let state_str = fields.next()?;
    let state = state_str.chars().next()?;
    // `state` was field 3 (index 0 after comm); `starttime` is field 22 (18 fields further).
    let starttime_str = fields.nth(18)?;
    let starttime = starttime_str.parse::<u64>().ok()?;
    Some(ProcStatInfo { state, starttime })
}

/// Read `/proc/<pid>/stat` for a live or zombie process.
pub(crate) fn read_proc_stat(pid: u32) -> Option<ProcStatInfo> {
    let raw = fs::read_to_string(format!("/proc/{pid}/stat")).ok()?;
    parse_proc_stat(&raw)
}

/// Parse `VmRSS` (in KiB) from `/proc/<pid>/status`.
pub(crate) fn parse_status_vm_rss_kib(content: &str) -> Option<u64> {
    for line in content.lines() {
        if let Some(rest) = line.strip_prefix("VmRSS:") {
            let num_str = rest.split_ascii_whitespace().next()?;
            return num_str.parse::<u64>().ok();
        }
    }
    None
}

const PLUGIN_MEMORY_MAX_BYTES: u64 = 64 * 1024 * 1024;
const PLUGIN_PIDS_MAX: u32 = 16;

/// Best-effort `cgroup v2` slice initialization and process enrollment.
///
/// Gracefully ignores `EACCES`/`EPERM`/`ENOENT` when running unprivileged in host unit tests.
pub(crate) fn setup_service_cgroup(config: &SupervisorConfig, slice_name: &str, pid: u32) {
    let _ = fs::create_dir_all(&config.cgroup_root);

    // On bare cgroup2 mounts in PID 1, enable memory & pids controllers down the hierarchy
    // when `cgroup.subtree_control` is present on the filesystem.
    if let Some(parent) = config.cgroup_root.parent() {
        let parent_ctl = parent.join("cgroup.subtree_control");
        if parent_ctl.exists() {
            let _ = fs::write(&parent_ctl, "+memory");
            let _ = fs::write(&parent_ctl, "+pids");
        }
    }
    let root_ctl = config.cgroup_root.join("cgroup.subtree_control");
    if root_ctl.exists() {
        let _ = fs::write(&root_ctl, "+memory");
        let _ = fs::write(&root_ctl, "+pids");
    }

    let (memory_max, pids_max) = if slice_name.starts_with("_plugin_") {
        (PLUGIN_MEMORY_MAX_BYTES, PLUGIN_PIDS_MAX)
    } else {
        (config.default_memory_max_bytes, config.default_pids_max)
    };

    let slice_dir = config.cgroup_root.join(slice_name);
    if fs::create_dir_all(&slice_dir).is_ok() {
        let _ = fs::write(slice_dir.join("memory.max"), memory_max.to_string());
        let _ = fs::write(slice_dir.join("pids.max"), pids_max.to_string());
        let _ = fs::write(slice_dir.join("cgroup.procs"), pid.to_string());
    }
}

/// Best-effort cgroup-wide kill (`cgroup.kill` + `cgroup.procs` `SIGKILL`) on plugin/oneshot timeout
/// so detached grandchildren cannot hold stdout/stderr pipes open indefinitely.
pub(crate) fn kill_cgroup_slice(config: &SupervisorConfig, slice_name: &str) {
    let slice_dir = config.cgroup_root.join(slice_name);
    let _ = fs::write(slice_dir.join("cgroup.kill"), "1");
    if let Ok(procs) = fs::read_to_string(slice_dir.join("cgroup.procs")) {
        for line in procs.lines() {
            if let Ok(p) = line.trim().parse::<u32>() {
                if p > 1 && p <= i32::MAX as u32 {
                    // SAFETY: `p > 1` is an active PID inside our dedicated child cgroup slice.
                    unsafe {
                        let _ = libc::kill(p as libc::pid_t, libc::SIGKILL);
                    }
                }
            }
        }
    }
}

/// Read live service memory usage in KiB from `cgroup v2` `memory.current` or `/proc/<pid>/status` `VmRSS`.
pub(crate) fn read_service_memory_kib(
    config: &SupervisorConfig,
    service: &str,
    pid: u32,
    expected_starttime: Option<u64>,
) -> u64 {
    let mem_current = config
        .cgroup_root
        .join(service)
        .join("memory.current");
    if let Ok(raw) = fs::read_to_string(mem_current) {
        if let Ok(bytes) = raw.trim().parse::<u64>() {
            if bytes > 0 {
                return bytes.div_ceil(1024);
            }
        }
    }

    if let Some(exp) = expected_starttime {
        match read_proc_stat(pid) {
            Some(st) if st.starttime == exp => {}
            _ => return 0,
        }
    }

    if let Ok(status_raw) = fs::read_to_string(format!("/proc/{pid}/status")) {
        if let Some(kib) = parse_status_vm_rss_kib(&status_raw) {
            return kib;
        }
    }
    0
}

/// Convert raw POSIX `waitpid` status word into a conventional exit code.
pub(crate) fn decode_wait_status(status: libc::c_int) -> i32 {
    if libc::WIFEXITED(status) {
        libc::WEXITSTATUS(status)
    } else if libc::WIFSIGNALED(status) {
        128 + libc::WTERMSIG(status)
    } else {
        1
    }
}

fn try_waitpid_nonblocking(pid: u32) -> Result<Option<i32>, i32> {
    if pid <= 1 || pid > i32::MAX as u32 {
        return Err(libc::ESRCH);
    }
    loop {
        let mut status: libc::c_int = 0;
        // SAFETY: `waitpid` with `WNOHANG` on a positive `pid_t` writes only to stack-local `status`.
        let rc = unsafe { libc::waitpid(pid as libc::pid_t, &mut status, libc::WNOHANG) };
        if rc == pid as libc::pid_t {
            return Ok(Some(decode_wait_status(status)));
        }
        if rc == 0 {
            return Ok(None);
        }
        let err = io::Error::last_os_error().raw_os_error().unwrap_or(libc::ECHILD);
        if err == libc::EINTR {
            continue;
        }
        return Err(err);
    }
}

/// Inspect child liveness while tolerating concurrent `PID 1` `waitpid(-1, WNOHANG)` reaping.
pub(crate) fn poll_child_state(pid: u32, expected_starttime: Option<u64>) -> ChildWaitState {
    match try_waitpid_nonblocking(pid) {
        Ok(Some(code)) => ChildWaitState::Exited(code),
        Err(_echild) => {
            // In PID 1, `pid1-reaper` may have already reaped the exited child (`ECHILD`).
            ChildWaitState::Exited(0)
        }
        Ok(None) => match read_proc_stat(pid) {
            Some(stat) => {
                if let Some(exp) = expected_starttime {
                    if stat.starttime != exp {
                        return ChildWaitState::Exited(0);
                    }
                }
                if matches!(stat.state, 'Z' | 'X' | 'x') {
                    if let Ok(Some(code)) = try_waitpid_nonblocking(pid) {
                        return ChildWaitState::Exited(code);
                    }
                    return ChildWaitState::Exited(0);
                }
                ChildWaitState::Running
            }
            None => {
                if Path::new("/proc/self/stat").exists() {
                    if let Ok(Some(code)) = try_waitpid_nonblocking(pid) {
                        return ChildWaitState::Exited(code);
                    }
                    ChildWaitState::Exited(0)
                } else {
                    ChildWaitState::Running
                }
            }
        },
    }
}

/// Verify child PID identity (`pid > 1`, unreaped, matching `/proc/<pid>/stat` `starttime`)
/// before delivering `sig` (`SIGTERM` / `SIGKILL`).
pub(crate) fn signal_verified_child(
    pid: u32,
    expected_starttime: Option<u64>,
    sig: libc::c_int,
) -> bool {
    if pid <= 1 || pid > i32::MAX as u32 {
        return false;
    }
    if matches!(
        poll_child_state(pid, expected_starttime),
        ChildWaitState::Exited(_)
    ) {
        return false;
    }
    if let Some(exp) = expected_starttime {
        match read_proc_stat(pid) {
            Some(stat) if stat.starttime == exp && !matches!(stat.state, 'Z' | 'X' | 'x') => {}
            None if !Path::new("/proc/self/stat").exists() => {}
            _ => return false,
        }
    }

    let raw_pid = pid as libc::pid_t;
    // SAFETY: `raw_pid > 1` and identity was verified via `/proc/<pid>/stat` starttime;
    // every child calls `setsid()` before `execve`, making `-raw_pid` its isolated process group.
    let pg_rc = unsafe { libc::kill(-raw_pid, sig) };
    if pg_rc == 0 {
        return true;
    }
    // SAFETY: Fallback direct signal to verified child `raw_pid > 1`.
    unsafe { libc::kill(raw_pid, sig) == 0 }
}

/// Terminate a supervised child cleanly (`SIGTERM` -> poll up to `grace` -> `SIGKILL` + reap).
pub(crate) fn stop_child_gracefully(pid: u32, expected_starttime: Option<u64>, grace: Duration) {
    if matches!(
        poll_child_state(pid, expected_starttime),
        ChildWaitState::Exited(_)
    ) {
        return;
    }

    let _ = signal_verified_child(pid, expected_starttime, libc::SIGTERM);
    let deadline = Instant::now() + grace;
    while Instant::now() < deadline {
        if matches!(
            poll_child_state(pid, expected_starttime),
            ChildWaitState::Exited(_)
        ) {
            return;
        }
        thread::sleep(Duration::from_millis(10));
    }

    let _ = signal_verified_child(pid, expected_starttime, libc::SIGKILL);
    let kill_deadline = Instant::now() + Duration::from_millis(100);
    while Instant::now() < kill_deadline {
        if matches!(
            poll_child_state(pid, expected_starttime),
            ChildWaitState::Exited(_)
        ) {
            break;
        }
        thread::sleep(Duration::from_millis(5));
    }
}

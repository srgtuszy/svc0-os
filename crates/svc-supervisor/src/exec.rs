//! Single audited `execve_verified` process-spawning boundary, ring-log reader threads,
//! and bounded one-shot ELF binary execution.

use crate::cgroup::{
    kill_cgroup_slice, poll_child_state, read_proc_stat, setup_service_cgroup,
    signal_verified_child, ChildWaitState,
};
use crate::config::{
    is_forbidden_shell_name, validate_binary_and_args, validate_plugin_binary_and_args,
    validate_service_name, SupervisorConfig,
};
use abi_contract::{CommandExecOutput, MAX_PLUGIN_STATE_BYTES};
use std::collections::VecDeque;
use std::ffi::CString;
use std::fs::{self, File};
use std::io::{self, BufRead, BufReader, Read, Write};
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

/// Expected 4-byte ELF header (`\x7fELF`). Scripts (`#!`) are unconditionally rejected.
pub(crate) const ELF_MAGIC: [u8; 4] = [0x7f, b'E', b'L', b'F'];

/// Maximum ring-buffered log lines retained per service.
pub(crate) const MAX_RING_LOG_LINES: usize = 256;
/// Maximum total bytes retained across a service's ring-buffered log lines (64 KiB).
pub(crate) const MAX_RING_LOG_BYTES: usize = 64 * 1024;
/// Maximum bytes retained per single log line.
const MAX_SINGLE_LOG_LINE_BYTES: usize = 2048;
/// Hard output cap on stdout and stderr for `run_binary` (8 KiB each).
pub(crate) const MAX_ONESHOT_OUTPUT_BYTES: usize = 8192;

/// Handle to a freshly spawned verified ELF child process and its output pipes.
pub(crate) struct SpawnedChild {
    pub pid: u32,
    pub starttime: Option<u64>,
    pub stdin_pipe: Option<File>,
    pub stdout_pipe: File,
    pub stderr_pipe: File,
}

fn verify_candidate_path(
    canonical_root: &Path,
    config: &SupervisorConfig,
    binary: &str,
    candidate: &Path,
) -> Result<PathBuf, String> {
    let resolved_path = fs::canonicalize(candidate).map_err(|e| {
        format!(
            "failed to canonicalize binary '{}': {e}",
            candidate.display()
        )
    })?;

    if !resolved_path.starts_with(canonical_root) {
        return Err(format!(
            "binary '{binary}' resolved outside root_dir '{}': '{}'",
            canonical_root.display(),
            resolved_path.display()
        ));
    }

    if let Some(fname) = resolved_path.file_name().and_then(|s| s.to_str()) {
        if is_forbidden_shell_name(fname) {
            return Err(format!(
                "binary '{binary}' resolves to forbidden shell executable '{}'",
                resolved_path.display()
            ));
        }
    }

    let mut file = File::open(&resolved_path).map_err(|e| {
        format!(
            "failed to open binary '{}' ('{}'): {e}",
            binary,
            resolved_path.display()
        )
    })?;
    let meta = file.metadata().map_err(|e| {
        format!(
            "failed to stat binary '{}' ('{}'): {e}",
            binary,
            resolved_path.display()
        )
    })?;
    if !meta.is_file() {
        return Err(format!(
            "binary '{binary}' ('{}') is not a regular file",
            resolved_path.display()
        ));
    }
    if (meta.permissions().mode() & 0o111) == 0 {
        return Err(format!(
            "binary '{binary}' ('{}') is not executable (mode {:o})",
            resolved_path.display(),
            meta.permissions().mode()
        ));
    }

    let mut magic = [0u8; 4];
    if file.read_exact(&mut magic).is_err() || magic != ELF_MAGIC {
        return Err(format!(
            "binary '{binary}' ('{}') rejected: invalid ELF header (shebang scripts are forbidden)",
            resolved_path.display()
        ));
    }

    if let Some(ref verifier) = config.verifier {
        if !verifier(&resolved_path) {
            return Err(format!(
                "binary '{binary}' ('{}') rejected: unverified binary refused by package verifier",
                resolved_path.display()
            ));
        }
    }

    Ok(resolved_path)
}

/// Resolve, canonicalize, and verify either an explicit root-confined plugin path or a bare
/// binary name across `config.search_dirs`.
pub(crate) fn resolve_verified_binary(
    config: &SupervisorConfig,
    binary: &str,
    args: &[String],
) -> Result<PathBuf, String> {
    validate_plugin_binary_and_args(binary, args)?;

    let canonical_root = fs::canonicalize(&config.root_dir).map_err(|e| {
        format!(
            "failed to canonicalize supervisor root_dir '{}': {e}",
            config.root_dir.display()
        )
    })?;

    if binary.starts_with('/') {
        let rel = binary.trim_start_matches('/');
        let candidate = config.root_dir.join(rel);
        fs::symlink_metadata(&candidate).map_err(|e| {
            format!(
                "plugin binary '{}' ('{}') not accessible: {e}",
                binary,
                candidate.display()
            )
        })?;
        return verify_candidate_path(&canonical_root, config, binary, &candidate);
    }

    for dir in &config.search_dirs {
        let candidate = dir.join(binary);
        match fs::symlink_metadata(&candidate) {
            Err(e) if e.kind() == io::ErrorKind::NotFound => continue,
            Err(e) => {
                return Err(format!(
                    "failed to inspect binary candidate '{}': {e}",
                    candidate.display()
                ));
            }
            Ok(_) => {}
        }

        return verify_candidate_path(&canonical_root, config, binary, &candidate);
    }

    Err(format!(
        "binary '{binary}' not found in search_dirs {:?}",
        config.search_dirs
    ))
}

pub(crate) fn create_cloexec_pipe() -> Result<(OwnedFd, OwnedFd), String> {
    let mut fds = [-1i32; 2];
    // SAFETY: `fds` is a valid 2-element stack array passed to `libc::pipe2`.
    let rc = unsafe { libc::pipe2(fds.as_mut_ptr(), libc::O_CLOEXEC) };
    if rc != 0 {
        return Err(format!("pipe2(O_CLOEXEC) failed: {}", io::Error::last_os_error()));
    }
    // SAFETY: `pipe2` succeeded and returned two fresh open file descriptors owned exclusively here.
    let read_fd = unsafe { OwnedFd::from_raw_fd(fds[0]) };
    // SAFETY: `fds[1]` is the freshly created write descriptor from `pipe2`.
    let write_fd = unsafe { OwnedFd::from_raw_fd(fds[1]) };
    Ok((read_fd, write_fd))
}

// SAFETY: Invoked exclusively inside the forked child (`pid == 0`) using only pre-allocated
// pointers and POSIX async-signal-safe syscalls before `execve` or `_exit(127)`.
unsafe fn child_exec_trampoline(
    c_path: *const libc::c_char,
    argv_ptrs: *const *const libc::c_char,
    envp_ptrs: *const *const libc::c_char,
    mut stdin_read_fd: libc::c_int,
    stdin_write_fd: libc::c_int,
    stdout_read_fd: libc::c_int,
    mut stdout_write_fd: libc::c_int,
    stderr_read_fd: libc::c_int,
    mut stderr_write_fd: libc::c_int,
    mut cg_sync_read_fd: libc::c_int,
    cg_sync_write_fd: libc::c_int,
) -> ! {
    let mut sa: libc::sigaction = core::mem::zeroed();
    sa.sa_sigaction = libc::SIG_DFL;
    sa.sa_flags = 0;
    libc::sigemptyset(&mut sa.sa_mask);
    for sig in [
        libc::SIGTERM,
        libc::SIGINT,
        libc::SIGPIPE,
        libc::SIGHUP,
        libc::SIGCHLD,
    ] {
        let _ = libc::sigaction(sig, &sa, core::ptr::null_mut());
    }

    let mut empty_mask: libc::sigset_t = core::mem::zeroed();
    libc::sigemptyset(&mut empty_mask);
    let _ = libc::sigprocmask(libc::SIG_SETMASK, &empty_mask, core::ptr::null_mut());

    let _ = libc::setsid();
    let _ = libc::prctl(
        libc::PR_SET_NO_NEW_PRIVS,
        1 as libc::c_ulong,
        0 as libc::c_ulong,
        0 as libc::c_ulong,
        0 as libc::c_ulong,
    );

    if stdin_read_fd >= 0 && stdin_read_fd < 3 {
        let moved = libc::fcntl(stdin_read_fd, libc::F_DUPFD_CLOEXEC, 3);
        if moved >= 3 {
            stdin_read_fd = moved;
        }
    }
    if stdout_write_fd < 3 {
        let moved = libc::fcntl(stdout_write_fd, libc::F_DUPFD_CLOEXEC, 3);
        if moved >= 3 {
            stdout_write_fd = moved;
        }
    }
    if stderr_write_fd < 3 {
        let moved = libc::fcntl(stderr_write_fd, libc::F_DUPFD_CLOEXEC, 3);
        if moved >= 3 {
            stderr_write_fd = moved;
        }
    }
    if cg_sync_read_fd >= 0 && cg_sync_read_fd < 3 {
        let moved = libc::fcntl(cg_sync_read_fd, libc::F_DUPFD_CLOEXEC, 3);
        if moved >= 3 {
            cg_sync_read_fd = moved;
        }
    }

    if stdin_read_fd >= 0 {
        if libc::dup2(stdin_read_fd, libc::STDIN_FILENO) < 0 {
            libc::_exit(127);
        }
    } else {
        let devnull_fd = libc::open(
            b"/dev/null\0".as_ptr().cast::<libc::c_char>(),
            libc::O_RDONLY,
        );
        if devnull_fd >= 0 && devnull_fd != libc::STDIN_FILENO {
            let _ = libc::dup2(devnull_fd, libc::STDIN_FILENO);
            let _ = libc::close(devnull_fd);
        }
    }

    if libc::dup2(stdout_write_fd, libc::STDOUT_FILENO) < 0 {
        libc::_exit(127);
    }
    if libc::dup2(stderr_write_fd, libc::STDERR_FILENO) < 0 {
        libc::_exit(127);
    }

    for fd in [
        stdin_read_fd,
        stdin_write_fd,
        stdout_read_fd,
        stdout_write_fd,
        stderr_read_fd,
        stderr_write_fd,
        cg_sync_write_fd,
    ] {
        if fd > libc::STDERR_FILENO && fd != cg_sync_read_fd {
            let _ = libc::close(fd);
        }
    }

    if cg_sync_read_fd >= 0 {
        if cg_sync_read_fd != 3 {
            if libc::dup2(cg_sync_read_fd, 3) < 0 {
                libc::_exit(127);
            }
            let _ = libc::close(cg_sync_read_fd);
            cg_sync_read_fd = 3;
        }
        let _ = libc::fcntl(cg_sync_read_fd, libc::F_SETFD, libc::FD_CLOEXEC);
        // Close all other inherited descriptors >= 4 BEFORE blocking on the cgroup barrier so
        // concurrent threads' open `O_WRONLY` descriptors never cause `ETXTBSY` across threads.
        let _ = libc::syscall(
            libc::SYS_close_range,
            4 as libc::c_uint,
            libc::c_uint::MAX,
            0 as libc::c_uint,
        );
        let mut sync_byte: u8 = 0;
        loop {
            let n = libc::read(
                cg_sync_read_fd,
                (&mut sync_byte as *mut u8).cast::<libc::c_void>(),
                1,
            );
            if n >= 0 {
                break;
            }
            if *libc::__errno_location() != libc::EINTR {
                break;
            }
        }
        let _ = libc::close(cg_sync_read_fd);
    } else {
        let _ = libc::syscall(
            libc::SYS_close_range,
            3 as libc::c_uint,
            libc::c_uint::MAX,
            0 as libc::c_uint,
        );
    }

    let _ = libc::execve(c_path, argv_ptrs, envp_ptrs);
    libc::_exit(127);
}

/// Single audited `execve` boundary: verifies binary path, ELF magic, and package signature
/// callback, pre-allocates `argv`/`envp` before `fork()`, and spawns the child cleanly.
pub(crate) fn execve_verified(
    config: &SupervisorConfig,
    cgroup_slice: Option<&str>,
    binary: &str,
    args: &[String],
) -> Result<SpawnedChild, String> {
    execve_verified_with_stdin(config, cgroup_slice, binary, args, false)
}

pub(crate) fn execve_verified_with_stdin(
    config: &SupervisorConfig,
    cgroup_slice: Option<&str>,
    binary: &str,
    args: &[String],
    with_stdin_pipe: bool,
) -> Result<SpawnedChild, String> {
    let resolved_path = resolve_verified_binary(config, binary, args)?;

    let c_path = CString::new(resolved_path.as_os_str().as_bytes())
        .map_err(|_| format!("resolved path contains interior NUL: '{}'", resolved_path.display()))?;

    let mut c_args = Vec::with_capacity(1 + args.len());
    c_args.push(
        CString::new(binary.as_bytes())
            .map_err(|_| format!("binary name contains interior NUL: '{binary}'"))?,
    );
    for arg in args {
        c_args.push(
            CString::new(arg.as_bytes())
                .map_err(|_| format!("argument contains interior NUL: '{arg}'"))?,
        );
    }
    let mut argv_ptrs: Vec<*const libc::c_char> = c_args.iter().map(|s| s.as_ptr()).collect();
    argv_ptrs.push(core::ptr::null());

    let c_envs = [
        CString::new("PATH=/usr/bin:/usr/sbin:/bin:/sbin").map_err(|e| e.to_string())?,
        CString::new("HOME=/tmp").map_err(|e| e.to_string())?,
        CString::new("LANG=C.UTF-8").map_err(|e| e.to_string())?,
    ];
    let mut envp_ptrs: Vec<*const libc::c_char> = c_envs.iter().map(|s| s.as_ptr()).collect();
    envp_ptrs.push(core::ptr::null());

    let stdin_pair = if with_stdin_pipe {
        Some(create_cloexec_pipe()?)
    } else {
        None
    };
    let cg_sync_pair = if cgroup_slice.is_some() {
        Some(create_cloexec_pipe()?)
    } else {
        None
    };
    let (stdout_read, stdout_write) = create_cloexec_pipe()?;
    let (stderr_read, stderr_write) = create_cloexec_pipe()?;

    let stdin_r_raw = stdin_pair.as_ref().map_or(-1, |(r, _)| r.as_raw_fd());
    let stdin_w_raw = stdin_pair.as_ref().map_or(-1, |(_, w)| w.as_raw_fd());
    let cg_sync_r_raw = cg_sync_pair.as_ref().map_or(-1, |(r, _)| r.as_raw_fd());
    let cg_sync_w_raw = cg_sync_pair.as_ref().map_or(-1, |(_, w)| w.as_raw_fd());
    let stdout_r_raw = stdout_read.as_raw_fd();
    let stdout_w_raw = stdout_write.as_raw_fd();
    let stderr_r_raw = stderr_read.as_raw_fd();
    let stderr_w_raw = stderr_write.as_raw_fd();
    let c_path_ptr = c_path.as_ptr();
    let argv_ptr = argv_ptrs.as_ptr();
    let envp_ptr = envp_ptrs.as_ptr();

    // SAFETY: All `CString` and pointer buffers are pre-allocated prior to `fork()`;
    // the child branch executes exclusively async-signal-safe syscalls and never unwinds.
    let pid = unsafe { libc::fork() };
    if pid < 0 {
        return Err(format!(
            "fork() failed for '{binary}': {}",
            io::Error::last_os_error()
        ));
    }
    if pid == 0 {
        // SAFETY: Child branch (`pid == 0`) immediately enters async-signal-safe `execve` trampoline.
        unsafe {
            child_exec_trampoline(
                c_path_ptr,
                argv_ptr,
                envp_ptr,
                stdin_r_raw,
                stdin_w_raw,
                stdout_r_raw,
                stdout_w_raw,
                stderr_r_raw,
                stderr_w_raw,
                cg_sync_r_raw,
                cg_sync_w_raw,
            )
        }
    }

    let stdin_pipe = stdin_pair.map(|(r, w)| {
        drop(r);
        File::from(w)
    });
    drop(stdout_write);
    drop(stderr_write);

    let child_pid = pid as u32;
    let starttime = read_proc_stat(child_pid).map(|s| s.starttime);

    if let Some(slice) = cgroup_slice {
        setup_service_cgroup(config, slice, child_pid);
    }
    // Release child from cgroup sync barrier AFTER `cgroup.procs` + `memory.max` + `pids.max` are set.
    drop(cg_sync_pair);

    Ok(SpawnedChild {
        pid: child_pid,
        starttime,
        stdin_pipe,
        stdout_pipe: File::from(stdout_read),
        stderr_pipe: File::from(stderr_read),
    })
}

fn truncate_utf8_str(s: &str, max_bytes: usize) -> &str {
    if s.len() <= max_bytes {
        return s;
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    &s[..end]
}

pub(crate) fn push_bounded_log_line(
    ring: &Arc<Mutex<VecDeque<(Instant, String)>>>,
    prefix: &str,
    line: &str,
) {
    let trimmed = line.trim_end_matches(['\r', '\n']);
    let clipped = truncate_utf8_str(trimmed, MAX_SINGLE_LOG_LINE_BYTES);
    let formatted = format!("{prefix} {clipped}");
    let now = Instant::now();

    if let Ok(mut guard) = ring.lock() {
        guard.push_back((now, formatted));
        while guard.len() > MAX_RING_LOG_LINES {
            guard.pop_front();
        }
        let mut total_bytes: usize = guard.iter().map(|(_, s)| s.len()).sum();
        while total_bytes > MAX_RING_LOG_BYTES && guard.len() > 1 {
            if let Some((_, removed)) = guard.pop_front() {
                total_bytes = total_bytes.saturating_sub(removed.len());
            }
        }
    }
}

/// Spawn a lightweight background thread draining `pipe` line-by-line into `ring`.
pub(crate) fn spawn_ring_log_reader(
    pipe: File,
    prefix: &'static str,
    ring: Arc<Mutex<VecDeque<(Instant, String)>>>,
) {
    let _ = thread::Builder::new()
        .name(format!("svc-log-{prefix}"))
        .spawn(move || {
            let mut reader = BufReader::with_capacity(4096, pipe);
            let mut line_buf = Vec::with_capacity(256);
            loop {
                line_buf.clear();
                match reader
                    .by_ref()
                    .take((MAX_SINGLE_LOG_LINE_BYTES * 2) as u64)
                    .read_until(b'\n', &mut line_buf)
                {
                    Ok(0) => break,
                    Ok(_) => {
                        let text = String::from_utf8_lossy(&line_buf);
                        push_bounded_log_line(&ring, prefix, &text);
                    }
                    Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                    Err(_) => break,
                }
            }
        });
}

pub(crate) fn spawn_capped_output_reader(mut pipe: File, cap: usize) -> JoinHandle<String> {
    thread::spawn(move || {
        let mut collected = Vec::with_capacity(cap.min(1024));
        let mut chunk = [0u8; 2048];
        loop {
            match pipe.read(&mut chunk) {
                Ok(0) => break,
                Ok(n) => {
                    if collected.len() < cap {
                        let remain = cap - collected.len();
                        collected.extend_from_slice(&chunk[..n.min(remain)]);
                    }
                    // Continue draining after `cap` so the child never blocks on a full pipe buffer.
                }
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(_) => break,
            }
        }
        let lossy = String::from_utf8_lossy(&collected);
        truncate_utf8_str(&lossy, cap).to_string()
    })
}

fn wait_for_oneshot_exit(
    config: &SupervisorConfig,
    slice_name: &str,
    pid: u32,
    starttime: Option<u64>,
    timeout: Duration,
) -> (i32, bool) {
    let start = Instant::now();
    let mut timed_out = false;
    let mut exit_code = -1;
    let mut poll_step = 0u32;

    loop {
        if let ChildWaitState::Exited(code) = poll_child_state(pid, starttime) {
            exit_code = code;
            break;
        }
        if start.elapsed() >= timeout {
            timed_out = true;
            kill_cgroup_slice(config, slice_name);
            let _ = signal_verified_child(pid, starttime, libc::SIGKILL);
            let kill_deadline = Instant::now() + Duration::from_millis(100);
            while Instant::now() < kill_deadline {
                if let ChildWaitState::Exited(code) = poll_child_state(pid, starttime) {
                    exit_code = code;
                    break;
                }
                thread::sleep(Duration::from_millis(5));
            }
            break;
        }
        let sleep_ms = if poll_step < 5 { 2 } else { 10 };
        poll_step = poll_step.saturating_add(1);
        thread::sleep(Duration::from_millis(sleep_ms));
    }

    (exit_code, timed_out)
}

/// Execute a one-shot verified ELF binary, enforcing `config.command_timeout` and `8192`-byte output caps.
pub(crate) fn run_oneshot_binary(
    config: &SupervisorConfig,
    binary: &str,
    args: &[String],
) -> Result<CommandExecOutput, String> {
    validate_binary_and_args(binary, args)?;
    let child = execve_verified(config, Some("_oneshot"), binary, args)?;
    let stdout_handle = spawn_capped_output_reader(child.stdout_pipe, MAX_ONESHOT_OUTPUT_BYTES);
    let stderr_handle = spawn_capped_output_reader(child.stderr_pipe, MAX_ONESHOT_OUTPUT_BYTES);

    let (exit_code, timed_out) =
        wait_for_oneshot_exit(config, "_oneshot", child.pid, child.starttime, config.command_timeout);

    let stdout = stdout_handle.join().unwrap_or_default();
    let stderr = stderr_handle.join().unwrap_or_default();

    Ok(CommandExecOutput {
        binary: binary.to_string(),
        args: args.to_vec(),
        exit_code,
        stdout,
        stderr,
        timed_out,
    })
}

/// Execute a verified plugin ELF binary inside cgroup slice `_plugin_<plugin_name>` with bounded
/// optional `stdin_payload` (`<= MAX_PLUGIN_STATE_BYTES`), clamped timeout (`100ms..=15s`), and
/// `8192`-byte stdout/stderr caps.
pub(crate) fn run_plugin_oneshot(
    config: &SupervisorConfig,
    plugin_name: &str,
    binary: &str,
    args: &[String],
    stdin_payload: Option<&[u8]>,
    timeout: Duration,
) -> Result<CommandExecOutput, String> {
    validate_service_name(plugin_name)?;
    if let Some(payload) = stdin_payload {
        if payload.len() > MAX_PLUGIN_STATE_BYTES {
            return Err(format!(
                "plugin '{plugin_name}' stdin payload ({} bytes) exceeds limit ({MAX_PLUGIN_STATE_BYTES} bytes)",
                payload.len()
            ));
        }
    }

    let clamped_timeout = timeout.clamp(Duration::from_millis(100), Duration::from_secs(15));
    let slice = format!("_plugin_{plugin_name}");
    let mut child = execve_verified_with_stdin(
        config,
        Some(&slice),
        binary,
        args,
        stdin_payload.is_some(),
    )?;

    let stdout_handle = spawn_capped_output_reader(child.stdout_pipe, MAX_ONESHOT_OUTPUT_BYTES);
    let stderr_handle = spawn_capped_output_reader(child.stderr_pipe, MAX_ONESHOT_OUTPUT_BYTES);

    let stdin_handle = stdin_payload.and_then(|payload| {
        let mut pipe = child.stdin_pipe.take()?;
        let bytes = payload.to_vec();
        Some(thread::spawn(move || {
            let _ = pipe.write_all(&bytes);
            let _ = pipe.flush();
            drop(pipe);
        }))
    });

    let (exit_code, timed_out) =
        wait_for_oneshot_exit(config, &slice, child.pid, child.starttime, clamped_timeout);

    if let Some(handle) = stdin_handle {
        let _ = handle.join();
    }
    let stdout = stdout_handle.join().unwrap_or_default();
    let stderr = stderr_handle.join().unwrap_or_default();

    Ok(CommandExecOutput {
        binary: binary.to_string(),
        args: args.to_vec(),
        exit_code,
        stdout,
        stderr,
        timed_out,
    })
}

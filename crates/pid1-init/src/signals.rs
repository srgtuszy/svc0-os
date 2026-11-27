//! PID 1 POSIX signal handling (`SIGCHLD`, `SIGTERM`, `SIGINT`, `SIGPIPE`)
//! and non-blocking / self-pipe-woken zombie reaper.

use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU64, Ordering};
use std::sync::Once;

static SHUTDOWN_REQUESTED: AtomicBool = AtomicBool::new(false);
static SHUTDOWN_SIGNAL: AtomicI32 = AtomicI32::new(0);
static SIGCHLD_PENDING: AtomicBool = AtomicBool::new(false);
static REAPED_COUNT: AtomicU64 = AtomicU64::new(0);
static REAPER_WAKE_WRITE_FD: AtomicI32 = AtomicI32::new(-1);
static REAPER_ONCE: Once = Once::new();

extern "C" fn handle_sigchld(_sig: libc::c_int) {
    SIGCHLD_PENDING.store(true, Ordering::Release);
    let wake_fd = REAPER_WAKE_WRITE_FD.load(Ordering::Acquire);
    if wake_fd >= 0 {
        let byte: u8 = b'c';
        // SAFETY: `libc::write` on a non-blocking pipe fd is POSIX async-signal-safe.
        unsafe {
            let _ = libc::write(wake_fd, (&byte as *const u8).cast::<libc::c_void>(), 1);
        }
    }
}

extern "C" fn handle_shutdown_signal(sig: libc::c_int) {
    SHUTDOWN_SIGNAL.store(sig, Ordering::Relaxed);
    SHUTDOWN_REQUESTED.store(true, Ordering::Release);
}

fn install_action(
    sig: libc::c_int,
    handler: libc::sighandler_t,
    flags: libc::c_int,
) -> Result<(), i32> {
    // SAFETY: `sigaction` struct is zero-initialized and populated with a valid signal handler
    // address or `SIG_IGN`/`SIG_DFL` constant.
    unsafe {
        let mut sa: libc::sigaction = core::mem::zeroed();
        sa.sa_sigaction = handler;
        sa.sa_flags = flags;
        libc::sigemptyset(&mut sa.sa_mask);
        if libc::sigaction(sig, &sa, core::ptr::null_mut()) != 0 {
            return Err(*libc::__errno_location());
        }
    }
    Ok(())
}

/// Register explicit PID 1 handlers for `SIGCHLD`, `SIGTERM`, `SIGINT`, and `SIGPIPE`.
pub fn install_pid1_handlers() -> Result<(), i32> {
    install_action(
        libc::SIGCHLD,
        handle_sigchld as *const () as usize,
        libc::SA_RESTART | libc::SA_NOCLDSTOP,
    )?;
    // Leave `SA_RESTART` unset on SIGTERM/SIGINT so blocking console I/O wakes cleanly.
    install_action(
        libc::SIGTERM,
        handle_shutdown_signal as *const () as usize,
        0,
    )?;
    install_action(
        libc::SIGINT,
        handle_shutdown_signal as *const () as usize,
        0,
    )?;
    install_action(libc::SIGPIPE, libc::SIG_IGN, 0)?;
    Ok(())
}

/// Reset signal dispositions inside a forked child process (`!chaos`) using only
/// async-signal-safe `sigaction` calls.
///
/// # Safety
/// Must only be called in a forked child process before performing child work, and `term_handler`
/// must either be `libc::SIG_DFL` or a valid async-signal-safe `extern "C" fn(c_int)`.
pub unsafe fn reset_child_signals(term_handler: libc::sighandler_t, term_flags: libc::c_int) {
    let _ = install_action(libc::SIGCHLD, libc::SIG_DFL, 0);
    let _ = install_action(libc::SIGINT, libc::SIG_DFL, 0);
    let _ = install_action(libc::SIGPIPE, libc::SIG_DFL, 0);
    let _ = install_action(libc::SIGTERM, term_handler, term_flags);
}

/// Non-blocking zombie reaper draining all exited children via `waitpid(-1, WNOHANG)`.
/// Returns `(pid, raw_status)` pairs for reaped children.
pub fn reap_zombies() -> Vec<(i32, i32)> {
    SIGCHLD_PENDING.store(false, Ordering::Release);
    let mut reaped = Vec::new();
    loop {
        let mut status: libc::c_int = 0;
        // SAFETY: `waitpid(-1, &mut status, WNOHANG)` is safe and non-blocking; `status` is valid stack memory.
        let pid = unsafe { libc::waitpid(-1, &mut status, libc::WNOHANG) };
        if pid > 0 {
            REAPED_COUNT.fetch_add(1, Ordering::Relaxed);
            reaped.push((pid, status));
        } else if pid == -1 {
            // SAFETY: `__errno_location` returns the thread-local errno pointer.
            let err = unsafe { *libc::__errno_location() };
            if err == libc::EINTR {
                continue;
            }
            break;
        } else {
            break;
        }
    }
    reaped
}

/// Spawn a lightweight background zombie-reaper thread driven by a non-blocking `SIGCHLD`
/// self-pipe (with a 250 ms fallback poll interval). Idempotent across multiple calls.
pub fn spawn_zombie_reaper() -> Result<(), String> {
    let mut init_err: Option<String> = None;
    REAPER_ONCE.call_once(|| {
        let mut fds = [-1i32; 2];
        // SAFETY: `fds` is a valid 2-element array for `pipe2`.
        let rc = unsafe { libc::pipe2(fds.as_mut_ptr(), libc::O_NONBLOCK | libc::O_CLOEXEC) };
        if rc != 0 {
            // SAFETY: Reading thread-local errno after failed `pipe2`.
            let err = unsafe { *libc::__errno_location() };
            init_err = Some(format!("pipe2 for zombie reaper failed: errno={err}"));
            return;
        }
        let read_fd = fds[0];
        let write_fd = fds[1];
        REAPER_WAKE_WRITE_FD.store(write_fd, Ordering::Release);

        let spawn_res = std::thread::Builder::new()
            .name("pid1-reaper".to_string())
            .spawn(move || {
                let mut buf = [0u8; 64];
                loop {
                    let _ = reap_zombies();
                    let mut pfd = libc::pollfd {
                        fd: read_fd,
                        events: libc::POLLIN,
                        revents: 0,
                    };
                    // SAFETY: `pfd` points to valid stack memory for a single-fd `poll`.
                    let _ = unsafe { libc::poll(&mut pfd, 1, 250) };
                    if (pfd.revents & libc::POLLIN) != 0 {
                        loop {
                            // SAFETY: Draining non-blocking `read_fd` into valid stack `buf`.
                            let n = unsafe {
                                libc::read(
                                    read_fd,
                                    buf.as_mut_ptr().cast::<libc::c_void>(),
                                    buf.len(),
                                )
                            };
                            if n <= 0 {
                                break;
                            }
                        }
                    }
                    if sigchld_pending() {
                        let _ = reap_zombies();
                    }
                }
            });

        if let Err(e) = spawn_res {
            REAPER_WAKE_WRITE_FD.store(-1, Ordering::Release);
            // SAFETY: Closing unused pipe descriptors if thread spawn failed.
            unsafe {
                let _ = libc::close(read_fd);
                let _ = libc::close(write_fd);
            }
            init_err = Some(format!("failed to spawn pid1-reaper thread: {e}"));
        }
    });

    if let Some(err) = init_err {
        return Err(err);
    }
    Ok(())
}

/// Returns whether a `SIGCHLD` arrived since the last `reap_zombies()` pass.
pub fn sigchld_pending() -> bool {
    SIGCHLD_PENDING.load(Ordering::Acquire)
}

/// Returns `Some(signo)` once `SIGTERM` or `SIGINT` has been received.
pub fn shutdown_requested() -> Option<i32> {
    if SHUTDOWN_REQUESTED.load(Ordering::Acquire) {
        Some(SHUTDOWN_SIGNAL.load(Ordering::Relaxed))
    } else {
        None
    }
}

/// Total child processes reaped by `reap_zombies()`.
#[allow(dead_code)]
pub fn reaped_count() -> u64 {
    REAPED_COUNT.load(Ordering::Relaxed)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{Duration, Instant};

    #[test]
    fn reap_zombies_collects_exited_fork_child() {
        // SAFETY: Forking a trivial test child that exits immediately with status 42.
        let child = unsafe { libc::fork() };
        assert!(child >= 0, "fork failed");
        if child == 0 {
            // SAFETY: Child terminates immediately without touching shared Rust state.
            unsafe { libc::_exit(42) };
        }

        let start = Instant::now();
        let mut found = None;
        while start.elapsed() < Duration::from_millis(500) {
            for (pid, status) in reap_zombies() {
                if pid == child {
                    found = Some(status);
                }
            }
            if found.is_some() {
                break;
            }
            std::thread::sleep(Duration::from_millis(5));
        }

        let raw_status = found.expect("expected reap_zombies to reap forked child");
        assert!(libc::WIFEXITED(raw_status));
        assert_eq!(libc::WEXITSTATUS(raw_status), 42);
        assert!(reaped_count() >= 1);
    }
}

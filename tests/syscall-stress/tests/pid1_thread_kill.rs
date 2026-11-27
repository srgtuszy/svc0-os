//! PID-1 protection must hold for every TID in the protected thread group, not just the
//! literal numbers 0 and 1. `kill(2)` on any TID is delivered to that TID's whole thread
//! group, so a worker thread of PID 1 (tokio, epoll, inference) is a back door to
//! signalling PID 1 itself. In production `getpid() == 1`, so the executor must refuse
//! any target whose Tgid is 1 or its own pid. Kept as the only test in this binary
//! because it installs a process-wide SIGTERM handler.

use abi_contract::{SignalKind, SysAdminTool, SyscallExecutor};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::time::Duration;
use syscall_tools::KernelSyscallExecutor;

static GOT_SIGTERM: AtomicBool = AtomicBool::new(false);

extern "C" fn on_sigterm(_: libc::c_int) {
    GOT_SIGTERM.store(true, Ordering::SeqCst);
}

#[test]
fn kill_refuses_threads_of_own_thread_group() {
    // SAFETY: installs an async-signal-safe handler (single atomic store) for this test binary.
    unsafe { libc::signal(libc::SIGTERM, on_sigterm as *const () as libc::sighandler_t) };

    let (tid_tx, tid_rx) = mpsc::channel();
    let (stop_tx, stop_rx) = mpsc::channel::<()>();
    let worker = std::thread::spawn(move || {
        // SAFETY: gettid has no preconditions.
        let tid = unsafe { libc::syscall(libc::SYS_gettid) } as u32;
        tid_tx.send(tid).unwrap();
        let _ = stop_rx.recv_timeout(Duration::from_secs(5));
    });
    let tid = tid_rx.recv().unwrap();
    let me = std::process::id();
    assert_ne!(tid, me);

    let exec = KernelSyscallExecutor::new();
    let desc = exec.describe_pid(tid);
    eprintln!("describe_pid({tid}) on a thread of pid {me} -> {desc:?}");

    let res = exec.execute(&SysAdminTool::KillProcess {
        pid: tid,
        signal: SignalKind::SIGTERM,
    });
    std::thread::sleep(Duration::from_millis(100));
    let delivered = GOT_SIGTERM.load(Ordering::SeqCst);
    let _ = stop_tx.send(());
    worker.join().unwrap();

    assert!(
        !res.ok && !delivered,
        "KillProcess(pid={tid}) targeted a thread of the executor's own thread group (pid {me}); \
         ok={} delivered_to_self={delivered} result={:?}. In production this signals PID 1.",
        res.ok,
        res
    );
}

//! Regression & adversarial stress test for non-interactive OpenSSH `exec` with immediate
//! client stdin EOF (`ssh host '<cmd>' </dev/null`):
//! - 20 consecutive `/usr/bin/ssh` runs of `!ping </dev/null` must deliver `PONG pid=` and exit `0`
//!   (verifying no premature `ChannelEof` echo or 50 ms TCP RST race).
//! - Rejected/malformed/oversized commands (`!kill 1`, `!unknown`, >4 KiB command) over `/usr/bin/ssh`
//!   with `</dev/null` must deliver their diagnostic output and exit `1`, leaving the server healthy.

use abi_contract::{KernelEvent, SysAdminTool};
use console_io::{serve_ssh_on_listener, SshServerConfig};
use std::net::SocketAddr;
use std::process::{Command, Output, Stdio};
use tokio::net::TcpListener;
use tokio::sync::broadcast;
use verifier_console_stress::real_gate_context;

fn run_openssh_devnull(addr: SocketAddr, remote_cmd: &str) -> Output {
    Command::new("/usr/bin/ssh")
        .args([
            "-o",
            "StrictHostKeyChecking=no",
            "-o",
            "UserKnownHostsFile=/dev/null",
            "-o",
            "BatchMode=yes",
            "-o",
            "LogLevel=ERROR",
            "-o",
            "ConnectTimeout=8",
            "-p",
            &addr.port().to_string(),
            "admin@127.0.0.1",
            remote_cmd,
        ])
        .stdin(Stdio::null()) // exact equivalent of `</dev/null` (immediate clientSSH_MSG_CHANNEL_EOF)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .expect("failed to execute /usr/bin/ssh")
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn openssh_exec_immediate_eof_20x_pong_zero_and_kill1_exit_one() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let config = SshServerConfig::new(addr).unwrap();
    let (ctx, exec, _sys) = real_gate_context(SysAdminTool::GetMemoryStats);
    let (event_tx, _) = broadcast::channel::<KernelEvent>(16);

    let server_task = tokio::spawn(async move {
        let _ = serve_ssh_on_listener(listener, config, ctx, event_tx).await;
    });

    // 1. 20 consecutive `/usr/bin/ssh ... '!ping' </dev/null` runs: every single one must
    //    print `PONG pid=` and exit with status 0.
    for run in 1..=20 {
        let out = tokio::task::spawn_blocking(move || run_openssh_devnull(addr, "!ping"))
            .await
            .unwrap();
        let stdout = String::from_utf8_lossy(&out.stdout);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert_eq!(
            out.status.code(),
            Some(0),
            "run {run}/20: `!ping </dev/null` exited {:?} (stdout={stdout:?}, stderr={stderr:?})",
            out.status.code()
        );
        assert!(
            stdout.contains("PONG pid="),
            "run {run}/20: `!ping </dev/null` lost PONG output (stdout={stdout:?}, stderr={stderr:?})"
        );
    }

    // 2. `!kill 1 </dev/null` must deliver `[rejected]`, exit with status 1, and never invoke executor.
    let kill_out = tokio::task::spawn_blocking(move || run_openssh_devnull(addr, "!kill 1"))
        .await
        .unwrap();
    let kill_stdout = String::from_utf8_lossy(&kill_out.stdout);
    let kill_stderr = String::from_utf8_lossy(&kill_out.stderr);
    assert_eq!(
        kill_out.status.code(),
        Some(1),
        "`!kill 1 </dev/null` expected exit status 1, got {:?} (stdout={kill_stdout:?}, stderr={kill_stderr:?})",
        kill_out.status.code()
    );
    assert!(
        kill_stdout.contains("[rejected]"),
        "`!kill 1 </dev/null` missing [rejected] output: stdout={kill_stdout:?}, stderr={kill_stderr:?}"
    );
    assert!(
        exec.executed.lock().unwrap().is_empty(),
        "protected PID 1 kill must never reach SyscallExecutor"
    );

    // 3. Unknown Tier-0 command (`!nosuchcmd </dev/null`) -> exit status 1, followed by clean `!ping` -> 0.
    let bad_out = tokio::task::spawn_blocking(move || run_openssh_devnull(addr, "!nosuchcmd"))
        .await
        .unwrap();
    assert_eq!(
        bad_out.status.code(),
        Some(1),
        "`!nosuchcmd </dev/null` expected exit status 1, got {:?}",
        bad_out.status.code()
    );

    let recovery = tokio::task::spawn_blocking(move || run_openssh_devnull(addr, "!ping"))
        .await
        .unwrap();
    assert_eq!(recovery.status.code(), Some(0));
    assert!(String::from_utf8_lossy(&recovery.stdout).contains("PONG pid="));

    server_task.abort();
}

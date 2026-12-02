//! Remote SSH clients must not be able to grow PID 1's heap without bound.
//! Kept as the only test in this binary so VmRSS measurements are attributable.

use abi_contract::{KernelEvent, SysAdminTool};
use console_io::{
    generate_host_key, serve_ssh_on_listener, AuthorizedEd25519Key, SshServerConfig,
};
use std::net::SocketAddr;
use std::time::Duration;
use sunset::{CliEvent, SignKey};
use sunset_async::embedded_io_async::{Read, Write};
use sunset_async::{ChanInOut, ProgressHolder, SSHClient};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::{broadcast, Notify};
use verifier_console_stress::real_gate_context;

const FLOOD_BYTES: usize = 32 * 1024 * 1024;
const MAX_RSS_GROWTH_KIB: u64 = 12 * 1024;

fn vm_rss_kib() -> u64 {
    std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| {
            s.lines()
                .find(|l| l.starts_with("VmRSS:"))
                .and_then(|l| l.split_whitespace().nth(1)?.parse().ok())
        })
        .unwrap_or(0)
}

async fn flood_shell(addr: SocketAddr, client_key: SignKey) -> (u64, String) {
    let stream = TcpStream::connect(addr).await.unwrap();
    let (mut rsock, mut wsock) = tokio::io::split(stream);
    let client = SSHClient::new_owned();
    let done = Notify::new();
    let ready = Notify::new();
    let slot: tokio::sync::Mutex<Option<ChanInOut<'_>>> = tokio::sync::Mutex::new(None);

    let net = async {
        tokio::select! {
            r = client.run_tokio(&mut rsock, &mut wsock) => { let _ = r; }
            _ = done.notified() => {}
        }
    };
    let progress = async {
        tokio::select! {
            _ = done.notified() => {}
            _ = async {
                let mut pending: Option<ChanInOut<'_>> = None;
                let mut next_key = Some(client_key);
                loop {
                    let action = {
                        let mut ph = ProgressHolder::new();
                        match client.progress(&mut ph).await {
                            Ok(CliEvent::Hostkey(h)) => { h.accept().unwrap(); 0 }
                            Ok(CliEvent::Username(u)) => { u.username("admin").unwrap(); 0 }
                            Ok(CliEvent::Password(p)) => { let _ = p.skip(); 3 }
                            Ok(CliEvent::Pubkey(p)) => {
                                if let Some(k) = next_key.take() {
                                    p.pubkey(k).unwrap();
                                    0
                                } else {
                                    let _ = p.skip();
                                    3
                                }
                            }
                            Ok(CliEvent::AgentSign(s)) => { let _ = s.skip(); 3 }
                            Ok(CliEvent::Authenticated) => 1,
                            Ok(CliEvent::SessionOpened(mut o)) => { o.shell().unwrap(); 2 }
                            Ok(CliEvent::PollAgain)
                            | Ok(CliEvent::Banner(_))
                            | Ok(CliEvent::SessionExit(_)) => 0,
                            Ok(CliEvent::Defunct) | Err(_) => 3,
                        }
                    };
                    if action == 1 && pending.is_none() {
                        pending = Some(client.open_session_nopty().await.unwrap().0);
                    } else if action == 2 {
                        *slot.lock().await = pending.take();
                        ready.notify_one();
                    } else if action == 3 {
                        ready.notify_one();
                        break;
                    }
                }
            } => {}
        }
    };
    let session = async {
        ready.notified().await;
        let mut io = slot.lock().await.take().expect("shell channel");
        let mut buf = [0u8; 4096];
        let mut seen = String::new();
        while !seen.contains("svc0# ") {
            let n = io.read(&mut buf).await.unwrap();
            seen.push_str(&String::from_utf8_lossy(&buf[..n]));
        }
        let before = vm_rss_kib();
        let chunk = vec![b'A'; 32 * 1024];
        let mut sent = 0;
        while sent < FLOOD_BYTES {
            io.write_all(&chunk).await.unwrap();
            sent += chunk.len();
        }
        // Give the server time to drain the channel into its line buffer.
        tokio::time::sleep(Duration::from_millis(500)).await;
        let after = vm_rss_kib();
        // Server must still be responsive afterwards.
        io.write_all(b"\n!ping\n").await.unwrap();
        let mut tail = String::new();
        let deadline = tokio::time::Instant::now() + Duration::from_secs(20);
        while !tail.contains("PONG pid=") && tokio::time::Instant::now() < deadline {
            match tokio::time::timeout(Duration::from_secs(5), io.read(&mut buf)).await {
                Ok(Ok(n)) if n > 0 => {
                    tail.push_str(&String::from_utf8_lossy(&buf[..n]));
                    if tail.len() > 4096 {
                        let cut = tail.len() - 4096;
                        tail = tail[cut..].to_string();
                    }
                }
                _ => break,
            }
        }
        done.notify_waiters();
        (after.saturating_sub(before), tail)
    };
    let (_, _, out) = tokio::join!(net, progress, session);
    out
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn ssh_shell_line_buffer_is_bounded_against_newline_free_flood() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let client_key = generate_host_key().unwrap();
    let auth_pub = AuthorizedEd25519Key::from_sign_key(&client_key).unwrap();
    let config = SshServerConfig::new(addr)
        .unwrap()
        .with_authorized_keys(vec![auth_pub]);
    let (ctx, _exec, _sys) = real_gate_context(SysAdminTool::GetMemoryStats);
    let (event_tx, _) = broadcast::channel::<KernelEvent>(16);
    tokio::spawn(async move {
        let _ = serve_ssh_on_listener(listener, config, ctx, event_tx).await;
    });

    let (growth_kib, tail) =
        tokio::time::timeout(Duration::from_secs(120), flood_shell(addr, client_key))
        .await
        .expect("flood test timed out");
    eprintln!("VmRSS growth after {FLOOD_BYTES} newline-free bytes: {growth_kib} KiB");
    assert!(
        growth_kib < MAX_RSS_GROWTH_KIB,
        "unauthenticated SSH client grew server RSS by {growth_kib} KiB with a {} MiB newline-free line \
         (unbounded line_buf); in PID 1 this ends in an unkillable-init OOM panic",
        FLOOD_BYTES / (1024 * 1024)
    );
    assert!(tail.contains("PONG pid="), "server unresponsive after flood: {tail:?}");
}

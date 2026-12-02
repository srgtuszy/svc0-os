//! With a bounded SSH connection pool, idle pre-auth TCP sockets must not be able to
//! lock legitimate administrators out forever (slowloris). An unauthenticated peer that
//! never speaks SSH must be timed out (cf. OpenSSH LoginGraceTime) so its permit frees.

use abi_contract::{KernelEvent, SysAdminTool};
use console_io::{
    generate_host_key, serve_ssh_on_listener, AuthorizedEd25519Key, SshServerConfig,
};
use std::net::SocketAddr;
use std::time::Duration;
use sunset::{CliEvent, SignKey};
use sunset_async::embedded_io_async::Read;
use sunset_async::{ChanInOut, ProgressHolder, SSHClient};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::{broadcast, Notify};
use verifier_console_stress::real_gate_context;

/// Generous bound: admins must get back in within this long after a socket flood.
const MAX_LOCKOUT: Duration = Duration::from_secs(75);

async fn ssh_exec(addr: SocketAddr, client_key: SignKey, cmd: &str) -> String {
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
                            Ok(CliEvent::SessionOpened(mut o)) => { o.exec(cmd).unwrap(); 2 }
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
    let io = async {
        ready.notified().await;
        let mut out = String::new();
        if let Some(mut io) = slot.lock().await.take() {
            let mut buf = [0u8; 512];
            while let Ok(n) = io.read(&mut buf).await {
                if n == 0 {
                    break;
                }
                out.push_str(&String::from_utf8_lossy(&buf[..n]));
            }
        }
        done.notify_waiters();
        out
    };
    let (_, _, out) = tokio::join!(net, progress, io);
    out
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn idle_preauth_sockets_cannot_lock_out_admins_forever() {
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

    // Attacker: 32 TCP sockets that never send a byte, held open for the whole test.
    let mut idle = Vec::new();
    for _ in 0..32 {
        idle.push(TcpStream::connect(addr).await.unwrap());
    }
    tokio::time::sleep(Duration::from_millis(200)).await;

    let start = tokio::time::Instant::now();
    let mut last = String::new();
    while start.elapsed() < MAX_LOCKOUT {
        match tokio::time::timeout(
            Duration::from_secs(5),
            ssh_exec(addr, client_key.clone(), "!ping"),
        )
        .await {
            Ok(out) if out.contains("PONG pid=") => {
                eprintln!("admin regained access after {:?} with {} idle sockets held", start.elapsed(), idle.len());
                drop(idle);
                return;
            }
            Ok(out) => last = out,
            Err(_) => last = "<timeout>".into(),
        }
        tokio::time::sleep(Duration::from_secs(1)).await;
    }
    drop(idle);
    panic!(
        "SSH locked out for > {MAX_LOCKOUT:?} by idle unauthenticated TCP sockets (no pre-auth timeout \
         frees connection permits); last attempt: {last:?}"
    );
}

//! Embedded pure-Rust `sunset` Ed25519 SSH2 server (`0` C/C++, `0` shell subprocesses).

use std::collections::{HashMap, HashSet};
use std::future::Future;
use std::io;
use std::net::SocketAddr;
use std::pin::Pin;
use std::sync::Arc;
use std::time::Duration;

use abi_contract::KernelEvent;
use futures::stream::FuturesUnordered;
use futures::StreamExt;
use sunset::{ChanNum, KeyType, ServEvent, SignKey};
use sunset_async::embedded_io_async::{Read as AsyncChanRead, Write as AsyncChanWrite};
use sunset_async::{ChanInOut, ChanOut, ProgressHolder, SSHServer};
use tokio::io::AsyncWriteExt;
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::{broadcast, Notify, Semaphore};

use crate::repl::{ConsoleContext, ReplSession};
use crate::uart::MAX_CONSOLE_LINE_BYTES;

/// Default cap on concurrent SSH2 client connections to protect PID 1 FDs/memory.
pub const DEFAULT_MAX_SSH_CONNECTIONS: usize = 8;
/// Default pre-authentication grace period (`LoginGraceTime`) before disconnecting
/// unauthenticated or slowloris TCP connections.
pub const DEFAULT_LOGIN_GRACE_TIME: Duration = Duration::from_secs(10);
/// Default idle timeout after authentication when no SSH channel is open.
pub const DEFAULT_IDLE_NO_CHANNEL_TIMEOUT: Duration = Duration::from_secs(15);

/// Configuration for the embedded pure-Rust `sunset` SSH2 server.
#[derive(Clone)]
pub struct SshServerConfig {
    pub bind_addr: SocketAddr,
    pub host_key: SignKey,
    /// When `true` (default local appliance mode), accepts any username and allows
    /// `"none"`, password, or pubkey authentication without pre-provisioned keys.
    pub allow_any_auth: bool,
    /// When `allow_any_auth` is `false`, restricts login to these usernames.
    pub allowed_users: Vec<String>,
    /// Maximum number of concurrent SSH2 connections permitted.
    pub max_connections: usize,
    /// Maximum time allowed from TCP accept to completing SSH authentication.
    pub login_grace_time: Duration,
    /// Maximum time an authenticated connection may sit with zero open channels.
    pub idle_no_channel_timeout: Duration,
}

impl SshServerConfig {
    /// Build a default appliance configuration bound to `bind_addr` with a freshly
    /// generated Ed25519 host key.
    pub fn new(bind_addr: SocketAddr) -> Result<Self, sunset::Error> {
        Ok(Self {
            bind_addr,
            host_key: generate_host_key()?,
            allow_any_auth: true,
            allowed_users: vec!["admin".to_string(), "root".to_string()],
            max_connections: DEFAULT_MAX_SSH_CONNECTIONS,
            login_grace_time: DEFAULT_LOGIN_GRACE_TIME,
            idle_no_channel_timeout: DEFAULT_IDLE_NO_CHANNEL_TIMEOUT,
        })
    }

    fn is_user_allowed(&self, username: Option<&str>) -> bool {
        if self.allow_any_auth {
            return true;
        }
        let Some(u) = username else {
            return false;
        };
        self.allowed_users.iter().any(|allowed| allowed == u)
    }
}

impl Default for SshServerConfig {
    fn default() -> Self {
        Self::new(SocketAddr::from(([0, 0, 0, 0], 22)))
            .expect("Ed25519 host key generation must succeed")
    }
}

/// Generate a fresh Ed25519 SSH2 host key using pure-Rust `ed25519-dalek` via `sunset`.
pub fn generate_host_key() -> Result<SignKey, sunset::Error> {
    SignKey::generate(KeyType::Ed25519, None)
}

/// Bind and serve SSH2 connections forever on `config.bind_addr`.
pub async fn serve_ssh(
    config: SshServerConfig,
    ctx: Arc<ConsoleContext>,
    event_tx: broadcast::Sender<KernelEvent>,
) -> io::Result<()> {
    let listener = TcpListener::bind(config.bind_addr).await?;
    serve_ssh_on_listener(listener, config, ctx, event_tx).await
}

/// Accept and handle SSH2 connections on a pre-bound [`TcpListener`].
pub async fn serve_ssh_on_listener(
    listener: TcpListener,
    config: SshServerConfig,
    ctx: Arc<ConsoleContext>,
    event_tx: broadcast::Sender<KernelEvent>,
) -> io::Result<()> {
    let limit = config.max_connections.max(1);
    let permits = Arc::new(Semaphore::new(limit));
    loop {
        let (stream, _peer) = listener.accept().await?;
        let Ok(permit) = permits.clone().try_acquire_owned() else {
            drop(stream);
            continue;
        };
        let cfg = config.clone();
        let ctx = ctx.clone();
        let rx = event_tx.subscribe();
        tokio::spawn(async move {
            let _permit = permit;
            let _ = handle_ssh_connection(stream, cfg, ctx, rx).await;
        });
    }
}

enum ServerAction {
    Authenticated,
    OpenChannel(sunset::ChanHandle),
    StartShell(ChanNum),
    StartExec(ChanNum, String),
    Defunct,
}

struct SessionFinish {
    drain_connection: bool,
}

/// Handle a single accepted SSH2 TCP connection through `sunset_async::SSHServer`.
pub async fn handle_ssh_connection(
    stream: TcpStream,
    config: SshServerConfig,
    ctx: Arc<ConsoleContext>,
    event_rx: broadcast::Receiver<KernelEvent>,
) -> io::Result<()> {
    let server = SSHServer::new_owned();
    let (mut rsock, mut wsock) = tokio::io::split(stream);
    let close_signal = Arc::new(Notify::new());
    let net_done = Arc::new(Notify::new());

    let net_fut = async {
        let res = tokio::select! {
            res = server.run_tokio(&mut rsock, &mut wsock) => {
                let _ = wsock.shutdown().await;
                res.map_err(sunset_err_to_io)
            }
            _ = close_signal.notified() => {
                let _ = wsock.shutdown().await;
                Ok(())
            }
        };
        net_done.notify_waiters();
        res
    };

    let app_fut = run_ssh_server_app(
        &server,
        &config,
        &ctx,
        event_rx,
        &close_signal,
        &net_done,
    );

    let (net_res, app_res) = tokio::join!(net_fut, app_fut);
    net_res.and(app_res)
}

async fn run_ssh_server_app<'a>(
    server: &'a SSHServer<'static>,
    config: &SshServerConfig,
    ctx: &Arc<ConsoleContext>,
    event_rx: broadcast::Receiver<KernelEvent>,
    close_signal: &Notify,
    net_done: &Notify,
) -> io::Result<()> {
    let mut pending_channels: HashMap<ChanNum, ChanInOut<'a>> = HashMap::new();
    let mut pty_channels: HashSet<ChanNum> = HashSet::new();
    let mut active_sessions: FuturesUnordered<Pin<Box<dyn Future<Output = SessionFinish> + Send + 'a>>> =
        FuturesUnordered::new();

    let mut authenticated = false;
    let auth_deadline = tokio::time::sleep(config.login_grace_time);
    tokio::pin!(auth_deadline);
    let mut drain_deadline: Option<Pin<Box<tokio::time::Sleep>>> = None;

    loop {
        tokio::select! {
            _ = net_done.notified() => {
                break;
            }
            _ = &mut auth_deadline, if !authenticated => {
                // Pre-authentication LoginGraceTime expired (anti-slowloris guard).
                break;
            }
            _ = async {
                if let Some(d) = drain_deadline.as_mut() {
                    d.as_mut().await;
                }
            }, if drain_deadline.is_some() => {
                // Fallback drain timeout after server already sent ChannelClose.
                break;
            }
            _ = tokio::time::sleep(config.idle_no_channel_timeout),
                if authenticated && drain_deadline.is_none() && active_sessions.is_empty() => {
                break;
            }
            action_res = poll_next_server_action(server, config, &mut pty_channels) => {
                match action_res {
                    Ok(ServerAction::Authenticated) => {
                        authenticated = true;
                    }
                    Ok(ServerAction::OpenChannel(ch)) => {
                        drain_deadline = None;
                        let num = ch.num();
                        if let Ok(io) = server.stdio(ch).await {
                            pending_channels.insert(num, io);
                        }
                    }
                    Ok(ServerAction::StartShell(num)) => {
                        if let Some(io) = pending_channels.remove(&num) {
                            drain_deadline = None;
                            let is_pty = pty_channels.remove(&num);
                            let rx = event_rx.resubscribe();
                            let ctx = ctx.clone();
                            active_sessions.push(Box::pin(run_ssh_shell(server, io, is_pty, ctx, rx)));
                        }
                    }
                    Ok(ServerAction::StartExec(num, cmd)) => {
                        if let Some(io) = pending_channels.remove(&num) {
                            drain_deadline = None;
                            let is_pty = pty_channels.remove(&num);
                            let ctx = ctx.clone();
                            active_sessions.push(Box::pin(run_ssh_exec(server, io, is_pty, cmd, ctx)));
                        }
                    }
                    Ok(ServerAction::Defunct) | Err(_) => {
                        break;
                    }
                }
            }
            Some(finish) = active_sessions.next(), if !active_sessions.is_empty() => {
                if finish.drain_connection && active_sessions.is_empty() && pending_channels.is_empty() {
                    drain_deadline = Some(Box::pin(tokio::time::sleep(Duration::from_secs(2))));
                }
            }
        }
    }

    close_signal.notify_waiters();
    Ok(())
}

async fn poll_next_server_action(
    server: &SSHServer<'_>,
    config: &SshServerConfig,
    pty_channels: &mut HashSet<ChanNum>,
) -> Result<ServerAction, sunset::Error> {
    loop {
        let mut ph = ProgressHolder::new();
        let ev = server.progress(&mut ph).await?;
        match ev {
            ServEvent::PollAgain => {}
            ServEvent::Authenticated => {
                return Ok(ServerAction::Authenticated);
            }
            ServEvent::Hostkeys(h) => {
                h.hostkeys(&[&config.host_key])?;
            }
            ServEvent::FirstAuth(a) => {
                if config.is_user_allowed(a.username().ok()) {
                    a.allow()?;
                } else {
                    a.reject()?;
                }
            }
            ServEvent::PasswordAuth(a) => {
                if config.is_user_allowed(a.username().ok()) {
                    a.allow()?;
                } else {
                    a.reject()?;
                }
            }
            ServEvent::PubkeyAuth(a) => {
                if config.is_user_allowed(a.username().ok()) {
                    a.allow()?;
                } else {
                    a.reject()?;
                }
            }
            ServEvent::OpenSession(s) => {
                let ch = s.accept()?;
                return Ok(ServerAction::OpenChannel(ch));
            }
            ServEvent::SessionPty(p) => {
                pty_channels.insert(p.channel());
                p.succeed()?;
            }
            ServEvent::SessionEnv(e) => {
                e.succeed()?;
            }
            ServEvent::SessionShell(s) => {
                let num = s.channel();
                s.succeed()?;
                return Ok(ServerAction::StartShell(num));
            }
            ServEvent::SessionExec(e) => {
                let num = e.channel();
                let cmd = e.command()?.to_string();
                e.succeed()?;
                return Ok(ServerAction::StartExec(num, cmd));
            }
            ServEvent::SessionSubsystem(sub) => {
                sub.fail()?;
            }
            ServEvent::Defunct => {
                return Ok(ServerAction::Defunct);
            }
        }
    }
}

async fn run_ssh_exec(
    server: &SSHServer<'_>,
    io: ChanInOut<'_>,
    is_pty: bool,
    cmd: String,
    ctx: Arc<ConsoleContext>,
) -> SessionFinish {
    let (chan_in, mut chan_out) = io.split();
    let chan_num = chan_out.num();
    drop(chan_in);
    drop(io);

    if cmd.len() > MAX_CONSOLE_LINE_BYTES {
        let msg = format!(
            "[console] line too long (max {MAX_CONSOLE_LINE_BYTES} bytes); dropped\n"
        );
        let payload = format_for_channel(&msg, is_pty);
        let _ = write_chan_all(&mut chan_out, &payload).await;
        let _ = server.send_exit_status(chan_num, 1).await;
        let _ = server.close_channel(chan_num).await;
        drop(chan_out);
        return SessionFinish {
            drain_connection: true,
        };
    }

    let outcome = tokio::task::spawn_blocking(move || {
        let mut repl = ReplSession::new(ctx);
        repl.handle_line(&cmd)
    })
    .await;

    let exit_code = match outcome {
        Ok(outcome) => {
            let code = outcome.exit_code();
            let payload = format_for_channel(&outcome.output, is_pty);
            let _ = write_chan_all(&mut chan_out, &payload).await;
            code
        }
        Err(_) => 1,
    };

    let _ = server.send_exit_status(chan_num, exit_code).await;
    let _ = server.close_channel(chan_num).await;
    drop(chan_out);
    SessionFinish {
        drain_connection: true,
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum EscState {
    Normal,
    Esc,
    Csi,
}

async fn run_ssh_shell(
    server: &SSHServer<'_>,
    io: ChanInOut<'_>,
    is_pty: bool,
    ctx: Arc<ConsoleContext>,
    mut events: broadcast::Receiver<KernelEvent>,
) -> SessionFinish {
    let (mut chan_in, mut chan_out) = io.split();
    let chan_num = chan_out.num();
    drop(io);

    let mut repl = Some(ReplSession::new(ctx));

    let welcome = concat!(
        "================================================================\n",
        " svc0-os | Pure-Rust sunset Ed25519 SSH2 Console\n",
        " Type !help for Tier-0 commands or plain English for Gemma.\n",
        "================================================================\n",
    );
    let mut init_bytes = format_for_channel(welcome, is_pty);
    init_bytes.extend_from_slice(repl.as_ref().unwrap().prompt().as_bytes());
    if write_chan_all(&mut chan_out, &init_bytes).await.is_err() {
        return SessionFinish {
            drain_connection: false,
        };
    }

    let mut read_buf = [0u8; 256];
    let mut line_buf: Vec<u8> = Vec::new();
    let mut line_overflowed = false;
    let mut events_open = true;
    let mut esc_state = EscState::Normal;
    let mut last_was_cr = false;

    loop {
        tokio::select! {
            ev = events.recv(), if events_open => {
                match ev {
                    Ok(kernel_event) => {
                        let prompt = repl.as_ref().map(|r| r.prompt()).unwrap_or("svc0# ");
                        let msg = format!("\n{kernel_event}\n{prompt}");
                        let bytes = format_for_channel(&msg, is_pty);
                        if write_chan_all(&mut chan_out, &bytes).await.is_err() {
                            return SessionFinish { drain_connection: false };
                        }
                    }
                    Err(broadcast::error::RecvError::Lagged(skipped)) => {
                        let prompt = repl.as_ref().map(|r| r.prompt()).unwrap_or("svc0# ");
                        let msg = format!("\n[reflex] ({skipped} buffered events skipped)\n{prompt}");
                        let bytes = format_for_channel(&msg, is_pty);
                        if write_chan_all(&mut chan_out, &bytes).await.is_err() {
                            return SessionFinish { drain_connection: false };
                        }
                    }
                    Err(broadcast::error::RecvError::Closed) => {
                        events_open = false;
                    }
                }
            }
            read_res = chan_in.read(&mut read_buf) => {
                match read_res {
                    Ok(0) | Err(_) => {
                        return SessionFinish { drain_connection: false };
                    }
                    Ok(n) => {
                        enum LineAction {
                            Execute(String),
                            OverflowWarning,
                        }

                        let mut actions: Vec<LineAction> = Vec::new();
                        let mut echo_bytes: Vec<u8> = Vec::new();
                        let mut ctrl_d_exit = false;

                        for &b in &read_buf[..n] {
                            if is_pty {
                                match esc_state {
                                    EscState::Esc => {
                                        esc_state = if b == b'[' || b == b'O' {
                                            EscState::Csi
                                        } else {
                                            EscState::Normal
                                        };
                                        continue;
                                    }
                                    EscState::Csi => {
                                        if (0x40..=0x7e).contains(&b) {
                                            esc_state = EscState::Normal;
                                        }
                                        continue;
                                    }
                                    EscState::Normal => {}
                                }

                                if b == 0x1b {
                                    esc_state = EscState::Esc;
                                    last_was_cr = false;
                                    continue;
                                }
                                if (b == b'\n' || b == 0) && last_was_cr {
                                    last_was_cr = false;
                                    continue;
                                }
                                last_was_cr = b == b'\r';

                                match b {
                                    b'\r' | b'\n' => {
                                        echo_bytes.extend_from_slice(b"\r\n");
                                        if line_overflowed {
                                            line_overflowed = false;
                                            actions.push(LineAction::OverflowWarning);
                                        } else {
                                            let line = String::from_utf8_lossy(&line_buf).into_owned();
                                            line_buf.clear();
                                            actions.push(LineAction::Execute(line));
                                        }
                                    }
                                    0x7f | 0x08 => {
                                        if !line_overflowed && pop_utf8_char(&mut line_buf) {
                                            echo_bytes.extend_from_slice(b"\x08 \x08");
                                        }
                                    }
                                    0x03 => {
                                        line_buf.clear();
                                        line_buf.shrink_to(256);
                                        line_overflowed = false;
                                        let prompt = repl.as_ref().map(|r| r.prompt()).unwrap_or("svc0# ");
                                        echo_bytes.extend_from_slice(b"^C\r\n");
                                        echo_bytes.extend_from_slice(prompt.as_bytes());
                                    }
                                    0x04 => {
                                        if line_buf.is_empty() && !line_overflowed {
                                            ctrl_d_exit = true;
                                            break;
                                        }
                                    }
                                    byte if byte >= 0x20 => {
                                        if line_overflowed {
                                            // Discard remainder of oversized line until CR/LF.
                                        } else if line_buf.len() >= MAX_CONSOLE_LINE_BYTES {
                                            line_buf.clear();
                                            line_buf.shrink_to(256);
                                            line_overflowed = true;
                                        } else {
                                            line_buf.push(byte);
                                            echo_bytes.push(byte);
                                        }
                                    }
                                    _ => {}
                                }
                            } else if b == b'\n' {
                                if line_overflowed {
                                    line_overflowed = false;
                                    actions.push(LineAction::OverflowWarning);
                                } else {
                                    let line = String::from_utf8_lossy(&line_buf).into_owned();
                                    line_buf.clear();
                                    actions.push(LineAction::Execute(line));
                                }
                            } else if b != b'\r' {
                                if line_overflowed {
                                    // Discard remainder of oversized line until '\n'.
                                } else if line_buf.len() >= MAX_CONSOLE_LINE_BYTES {
                                    line_buf.clear();
                                    line_buf.shrink_to(256);
                                    line_overflowed = true;
                                } else {
                                    line_buf.push(b);
                                }
                            }
                        }

                        if !echo_bytes.is_empty()
                            && write_chan_all(&mut chan_out, &echo_bytes).await.is_err()
                        {
                            return SessionFinish { drain_connection: false };
                        }

                        if ctrl_d_exit {
                            let bye = format_for_channel("\n[svc0] closing SSH session\n", is_pty);
                            let _ = write_chan_all(&mut chan_out, &bye).await;
                            let _ = server.send_exit_status(chan_num, 0).await;
                            let _ = server.close_channel(chan_num).await;
                            return SessionFinish { drain_connection: true };
                        }

                        for action in actions {
                            match action {
                                LineAction::OverflowWarning => {
                                    let prompt = repl.as_ref().map(|r| r.prompt()).unwrap_or("svc0# ");
                                    let warn = format_for_channel(
                                        &format!(
                                            "[console] line too long (max {MAX_CONSOLE_LINE_BYTES} bytes); dropped\n{prompt}"
                                        ),
                                        is_pty,
                                    );
                                    if write_chan_all(&mut chan_out, &warn).await.is_err() {
                                        return SessionFinish { drain_connection: false };
                                    }
                                }
                                LineAction::Execute(line) => {
                                    let mut session = repl.take().expect("repl session present");
                                    let trimmed = line.trim();
                                    if !session.has_pending_confirmation()
                                        && (trimmed == "exit" || trimmed == "quit")
                                    {
                                        let bye = format_for_channel("[svc0] closing SSH session\n", is_pty);
                                        let _ = write_chan_all(&mut chan_out, &bye).await;
                                        let _ = server.send_exit_status(chan_num, 0).await;
                                        let _ = server.close_channel(chan_num).await;
                                        return SessionFinish { drain_connection: true };
                                    }

                                    let (returned_session, outcome) = if trimmed.is_empty() {
                                        let outcome = session.handle_line(&line);
                                        (session, outcome)
                                    } else {
                                        match tokio::task::spawn_blocking(move || {
                                            let outcome = session.handle_line(&line);
                                            (session, outcome)
                                        })
                                        .await
                                        {
                                            Ok(pair) => pair,
                                            Err(_) => {
                                                return SessionFinish { drain_connection: false };
                                            }
                                        }
                                    };
                                    repl = Some(returned_session);

                                    let mut resp = format_for_channel(&outcome.output, is_pty);
                                    if outcome.should_exit {
                                        let _ = write_chan_all(&mut chan_out, &resp).await;
                                        let _ = server.send_exit_status(chan_num, 0).await;
                                        let _ = server.close_channel(chan_num).await;
                                        return SessionFinish { drain_connection: true };
                                    }
                                    let prompt = repl.as_ref().map(|r| r.prompt()).unwrap_or("svc0# ");
                                    resp.extend_from_slice(prompt.as_bytes());
                                    if write_chan_all(&mut chan_out, &resp).await.is_err() {
                                        return SessionFinish { drain_connection: false };
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

fn pop_utf8_char(buf: &mut Vec<u8>) -> bool {
    if buf.is_empty() {
        return false;
    }
    while let Some(b) = buf.pop() {
        // Stop once we pop the leading byte of a UTF-8 codepoint.
        if (b & 0b1100_0000) != 0b1000_0000 {
            break;
        }
    }
    true
}

fn format_for_channel(text: &str, is_pty: bool) -> Vec<u8> {
    if !is_pty {
        return text.as_bytes().to_vec();
    }
    let mut out = Vec::with_capacity(text.len() + 16);
    for &b in text.as_bytes() {
        if b == b'\n' {
            out.extend_from_slice(b"\r\n");
        } else {
            out.push(b);
        }
    }
    out
}

async fn write_chan_all(chan: &mut ChanOut<'_>, mut data: &[u8]) -> Result<(), sunset::Error> {
    while !data.is_empty() {
        let n = chan.write(data).await?;
        if n == 0 {
            return Err(sunset::Error::ChannelEOF);
        }
        data = &data[n..];
    }
    chan.flush().await?;
    Ok(())
}

fn sunset_err_to_io(err: sunset::Error) -> io::Error {
    io::Error::other(format!("sunset ssh error: {err}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::repl::test_support::make_test_context;
    use abi_contract::{PsiResource, SysAdminTool};
    use sunset::CliEvent;
    use sunset_async::SSHClient;

    async fn loopback_ssh_exec(addr: SocketAddr, cmd: &str) -> String {
        let (out, exit) = loopback_ssh_exec_inner(addr, cmd, false).await;
        assert_eq!(exit, Some(0), "expected SSH exit-status 0, got {exit:?}");
        out
    }

    async fn loopback_ssh_exec_inner(
        addr: SocketAddr,
        cmd: &str,
        send_immediate_eof: bool,
    ) -> (String, Option<u32>) {
        let stream = TcpStream::connect(addr).await.expect("connect loopback ssh");
        let (mut rsock, mut wsock) = tokio::io::split(stream);
        let client = SSHClient::new_owned();
        let done = Notify::new();
        let ready = Notify::new();
        let chan_slot: tokio::sync::Mutex<Option<ChanInOut<'_>>> = tokio::sync::Mutex::new(None);
        let exit_status_slot: tokio::sync::Mutex<Option<u32>> = tokio::sync::Mutex::new(None);

        let net_fut = async {
            tokio::select! {
                res = client.run_tokio(&mut rsock, &mut wsock) => res,
                _ = done.notified() => Ok(()),
            }
        };

        let progress_fut = async {
            tokio::select! {
                _ = done.notified() => {}
                _ = async {
                    let mut pending_io: Option<ChanInOut<'_>> = None;
                    loop {
                        let action = {
                            let mut ph = ProgressHolder::new();
                            match client.progress(&mut ph).await {
                                Ok(CliEvent::Hostkey(h)) => {
                                    h.accept().unwrap();
                                    0
                                }
                                Ok(CliEvent::Username(u)) => {
                                    u.username("admin").unwrap();
                                    0
                                }
                                Ok(CliEvent::Password(p)) => {
                                    p.skip().unwrap();
                                    0
                                }
                                Ok(CliEvent::Pubkey(p)) => {
                                    p.skip().unwrap();
                                    0
                                }
                                Ok(CliEvent::Authenticated) => 1,
                                Ok(CliEvent::SessionOpened(mut opener)) => {
                                    opener.exec(cmd).unwrap();
                                    2
                                }
                                Ok(CliEvent::SessionExit(sunset::CliSessionExit::Status(code))) => {
                                    *exit_status_slot.lock().await = Some(code);
                                    0
                                }
                                Ok(CliEvent::SessionExit(_)) => 0,
                                Ok(CliEvent::PollAgain) | Ok(CliEvent::Banner(_)) => 0,
                                Ok(CliEvent::Defunct) | Err(_) => 3,
                                Ok(CliEvent::AgentSign(s)) => {
                                    s.skip().unwrap();
                                    0
                                }
                            }
                        };

                        if action == 1 && pending_io.is_none() {
                            let (io, _stderr) = client.open_session_nopty().await.unwrap();
                            pending_io = Some(io);
                        } else if action == 2 {
                            if send_immediate_eof {
                                if let Some(io) = pending_io.as_ref() {
                                    client.send_channel_eof(io.num()).await.unwrap();
                                }
                            }
                            *chan_slot.lock().await = pending_io.take();
                            ready.notify_one();
                        } else if action == 3 {
                            ready.notify_one();
                            break;
                        }
                    }
                } => {}
            }
        };

        let io_fut = async {
            ready.notified().await;
            let mut output = String::new();
            if let Some(mut io) = chan_slot.lock().await.take() {
                let mut buf = [0u8; 512];
                while let Ok(n) = io.read(&mut buf).await {
                    if n == 0 {
                        break;
                    }
                    output.push_str(&String::from_utf8_lossy(&buf[..n]));
                }
            }
            done.notify_waiters();
            output
        };

        let (_net_res, _prog_res, output) = tokio::join!(net_fut, progress_fut, io_fut);
        let exit_code = *exit_status_slot.lock().await;
        (output, exit_code)
    }

    #[tokio::test]
    async fn ssh_loopback_exec_and_interactive_shell_with_reflex_stream() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        let config = SshServerConfig::new(addr).unwrap();
        let (ctx, _exec, _reflex, _sys) = make_test_context(SysAdminTool::GetMemoryStats);
        let (event_tx, _) = broadcast::channel(16);

        let server_task = tokio::spawn({
            let ctx = ctx.clone();
            let event_tx = event_tx.clone();
            async move {
                let _ = serve_ssh_on_listener(listener, config, ctx, event_tx).await;
            }
        });

        // 1. Single-command `exec`: Tier-0 `!ping`
        let ping_out = tokio::time::timeout(
            Duration::from_secs(5),
            loopback_ssh_exec(addr, "!ping"),
        )
        .await
        .expect("ssh exec !ping timed out");
        assert!(ping_out.contains("PONG pid="), "unexpected exec output: {ping_out}");

        // 2. Single-command `exec`: Tier-1 plain-English query
        let llm_out = tokio::time::timeout(
            Duration::from_secs(5),
            loopback_ssh_exec(addr, "what is eating RAM?"),
        )
        .await
        .expect("ssh exec Tier-1 timed out");
        assert!(llm_out.contains("[gemma] "), "missing [gemma] header: {llm_out}");
        assert!(
            llm_out.contains("[ok] get_memory_stats"),
            "missing memory stats: {llm_out}"
        );

        // 3. Interactive `shell` + live `[reflex]` broadcast alert + clean `exit`
        let stream = TcpStream::connect(addr).await.unwrap();
        let (mut rsock, mut wsock) = tokio::io::split(stream);
        let client = SSHClient::new_owned();
        let done = Notify::new();
        let ready = Notify::new();
        let chan_slot: tokio::sync::Mutex<Option<ChanInOut<'_>>> = tokio::sync::Mutex::new(None);

        let net_fut = async {
            tokio::select! {
                res = client.run_tokio(&mut rsock, &mut wsock) => res,
                _ = done.notified() => Ok(()),
            }
        };

        let progress_fut = async {
            tokio::select! {
                _ = done.notified() => {}
                _ = async {
                    let mut pending_io: Option<ChanInOut<'_>> = None;
                    loop {
                        let action = {
                            let mut ph = ProgressHolder::new();
                            match client.progress(&mut ph).await {
                                Ok(CliEvent::Hostkey(h)) => {
                                    h.accept().unwrap();
                                    0
                                }
                                Ok(CliEvent::Username(u)) => {
                                    u.username("admin").unwrap();
                                    0
                                }
                                Ok(CliEvent::Authenticated) => 1,
                                Ok(CliEvent::SessionOpened(mut opener)) => {
                                    opener.shell().unwrap();
                                    2
                                }
                                Ok(CliEvent::PollAgain)
                                | Ok(CliEvent::Banner(_))
                                | Ok(CliEvent::SessionExit(_)) => 0,
                                Ok(CliEvent::Defunct) | Err(_) => 3,
                                _ => 0,
                            }
                        };
                        if action == 1 && pending_io.is_none() {
                            let (ch, _) = client.open_session_nopty().await.unwrap();
                            pending_io = Some(ch);
                        } else if action == 2 {
                            *chan_slot.lock().await = pending_io.take();
                            ready.notify_one();
                        } else if action == 3 {
                            break;
                        }
                    }
                } => {}
            }
        };

        let shell_session = async {
            ready.notified().await;
            let mut io = chan_slot.lock().await.take().unwrap();
            let mut collected = String::new();
            let mut buf = [0u8; 512];

            // Wait for initial prompt
            while !collected.contains("svc0# ") {
                let n = io.read(&mut buf).await.unwrap();
                assert!(n > 0);
                collected.push_str(&String::from_utf8_lossy(&buf[..n]));
            }

            // Broadcast a live KernelEvent alert and ensure SSH receives it
            event_tx
                .send(KernelEvent::PsiSpike {
                    resource: PsiResource::Cpu,
                    some_avg10: 88.5,
                    full_avg10: 0.0,
                })
                .unwrap();

            while !collected.contains("[reflex] PSI Cpu") {
                let n = io.read(&mut buf).await.unwrap();
                assert!(n > 0);
                collected.push_str(&String::from_utf8_lossy(&buf[..n]));
            }

            // Send !mem then exit
            io.write_all(b"!mem\n").await.unwrap();
            while !collected.contains("[ok] get_memory_stats") {
                let n = io.read(&mut buf).await.unwrap();
                assert!(n > 0);
                collected.push_str(&String::from_utf8_lossy(&buf[..n]));
            }

            io.write_all(b"exit\n").await.unwrap();
            while let Ok(n) = io.read(&mut buf).await {
                if n == 0 {
                    break;
                }
                collected.push_str(&String::from_utf8_lossy(&buf[..n]));
            }

            done.notify_waiters();
            collected
        };

        let (_net_res, _prog_res, shell_transcript) =
            tokio::time::timeout(Duration::from_secs(5), async {
                tokio::join!(net_fut, progress_fut, shell_session)
            })
            .await
            .expect("interactive ssh shell test timed out");

        assert!(shell_transcript.contains("[reflex] PSI Cpu"));
        assert!(shell_transcript.contains("[ok] get_memory_stats"));
        assert!(shell_transcript.contains("closing SSH session"));

        server_task.abort();
    }

    #[tokio::test]
    async fn ssh_loopback_pty_shell_line_editing_and_crlf() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        let config = SshServerConfig::new(addr).unwrap();
        let (ctx, _exec, _reflex, _sys) = make_test_context(SysAdminTool::GetMemoryStats);
        let (event_tx, _) = broadcast::channel(16);

        let server_task = tokio::spawn({
            let ctx = ctx.clone();
            async move {
                let _ = serve_ssh_on_listener(listener, config, ctx, event_tx).await;
            }
        });

        let stream = TcpStream::connect(addr).await.unwrap();
        let (mut rsock, mut wsock) = tokio::io::split(stream);
        let client = SSHClient::new_owned();
        let done = Notify::new();
        let ready = Notify::new();
        let chan_slot: tokio::sync::Mutex<Option<ChanInOut<'_>>> = tokio::sync::Mutex::new(None);

        let net_fut = async {
            tokio::select! {
                res = client.run_tokio(&mut rsock, &mut wsock) => res,
                _ = done.notified() => Ok(()),
            }
        };

        let progress_fut = async {
            tokio::select! {
                _ = done.notified() => {}
                _ = async {
                    let mut pending_io: Option<ChanInOut<'_>> = None;
                    loop {
                        let action = {
                            let mut ph = ProgressHolder::new();
                            match client.progress(&mut ph).await {
                                Ok(CliEvent::Hostkey(h)) => {
                                    h.accept().unwrap();
                                    0
                                }
                                Ok(CliEvent::Username(u)) => {
                                    u.username("root").unwrap();
                                    0
                                }
                                Ok(CliEvent::Authenticated) => 1,
                                Ok(CliEvent::SessionOpened(mut opener)) => {
                                    let pty: sunset::Pty = (&sunset::packets::PtyReq {
                                        term: "xterm-256color".into(),
                                        cols: 80,
                                        rows: 24,
                                        width: 0,
                                        height: 0,
                                        modes: sunset::sshwire::BinString(&[]),
                                    })
                                        .try_into()
                                        .unwrap();
                                    opener.pty(pty).unwrap();
                                    opener.shell().unwrap();
                                    2
                                }
                                Ok(CliEvent::PollAgain)
                                | Ok(CliEvent::Banner(_))
                                | Ok(CliEvent::SessionExit(_)) => 0,
                                Ok(CliEvent::Defunct) | Err(_) => 3,
                                _ => 0,
                            }
                        };
                        if action == 1 && pending_io.is_none() {
                            let ch = client.open_session_pty().await.unwrap();
                            pending_io = Some(ch);
                        } else if action == 2 {
                            *chan_slot.lock().await = pending_io.take();
                            ready.notify_one();
                        } else if action == 3 {
                            break;
                        }
                    }
                } => {}
            }
        };

        let pty_session = async {
            ready.notified().await;
            let mut io = chan_slot.lock().await.take().unwrap();
            let mut collected = String::new();
            let mut buf = [0u8; 512];

            while !collected.contains("svc0# ") {
                let n = io.read(&mut buf).await.unwrap();
                assert!(n > 0);
                collected.push_str(&String::from_utf8_lossy(&buf[..n]));
            }
            assert!(collected.contains("\r\n"));

            // Send backspace edit + CR
            io.write_all(b"!pinx\x7fg\r").await.unwrap();
            while !collected.contains("PONG pid=") {
                let n = io.read(&mut buf).await.unwrap();
                assert!(n > 0);
                collected.push_str(&String::from_utf8_lossy(&buf[..n]));
            }

            // Send Ctrl-C to discard partial line, then Ctrl-D on empty line to exit
            io.write_all(b"partial\x03\x04").await.unwrap();
            while let Ok(n) = io.read(&mut buf).await {
                if n == 0 {
                    break;
                }
                collected.push_str(&String::from_utf8_lossy(&buf[..n]));
            }

            done.notify_waiters();
            collected
        };

        let (_net_res, _prog_res, transcript) =
            tokio::time::timeout(Duration::from_secs(5), async {
                tokio::join!(net_fut, progress_fut, pty_session)
            })
            .await
            .expect("pty ssh shell test timed out");

        assert!(transcript.contains("PONG pid="));
        assert!(transcript.contains("^C\r\n"));
        assert!(transcript.contains("closing SSH session"));

        server_task.abort();
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn ssh_flood_oversized_line_is_bounded_and_recovers() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        let config = SshServerConfig::new(addr).unwrap();
        let (ctx, _exec, _reflex, _sys) = make_test_context(SysAdminTool::GetMemoryStats);
        let (event_tx, _) = broadcast::channel(16);

        let server_task = tokio::spawn({
            let ctx = ctx.clone();
            async move {
                let _ = serve_ssh_on_listener(listener, config, ctx, event_tx).await;
            }
        });

        let stream = TcpStream::connect(addr).await.unwrap();
        let (mut rsock, mut wsock) = tokio::io::split(stream);
        let client = SSHClient::new_owned();
        let done = Notify::new();
        let ready = Notify::new();
        let chan_slot: tokio::sync::Mutex<Option<ChanInOut<'_>>> = tokio::sync::Mutex::new(None);

        let net_fut = async {
            tokio::select! {
                res = client.run_tokio(&mut rsock, &mut wsock) => res,
                _ = done.notified() => Ok(()),
            }
        };

        let progress_fut = async {
            tokio::select! {
                _ = done.notified() => {}
                _ = async {
                    let mut pending_io: Option<ChanInOut<'_>> = None;
                    loop {
                        let action = {
                            let mut ph = ProgressHolder::new();
                            match client.progress(&mut ph).await {
                                Ok(CliEvent::Hostkey(h)) => {
                                    h.accept().unwrap();
                                    0
                                }
                                Ok(CliEvent::Username(u)) => {
                                    u.username("attacker").unwrap();
                                    0
                                }
                                Ok(CliEvent::Authenticated) => 1,
                                Ok(CliEvent::SessionOpened(mut opener)) => {
                                    opener.shell().unwrap();
                                    2
                                }
                                Ok(CliEvent::PollAgain)
                                | Ok(CliEvent::Banner(_))
                                | Ok(CliEvent::SessionExit(_)) => 0,
                                Ok(CliEvent::Defunct) | Err(_) => 3,
                                _ => 0,
                            }
                        };
                        if action == 1 && pending_io.is_none() {
                            let (ch, _) = client.open_session_nopty().await.unwrap();
                            pending_io = Some(ch);
                        } else if action == 2 {
                            *chan_slot.lock().await = pending_io.take();
                            ready.notify_one();
                        } else if action == 3 {
                            break;
                        }
                    }
                } => {}
            }
        };

        let flood_session = async {
            ready.notified().await;
            let mut io = chan_slot.lock().await.take().unwrap();
            let mut collected = String::new();
            let mut buf = [0u8; 4096];

            while !collected.contains("svc0# ") {
                let n = io.read(&mut buf).await.unwrap();
                assert!(n > 0);
                collected.push_str(&String::from_utf8_lossy(&buf[..n]));
            }

            // Stream 128 KiB without newline
            let chunk = vec![b'A'; 4096];
            for _ in 0..32 {
                io.write_all(&chunk).await.unwrap();
            }

            io.write_all(b"\n!ping\n").await.unwrap();
            while !collected.contains("PONG pid=") {
                let n = io.read(&mut buf).await.unwrap();
                assert!(n > 0);
                collected.push_str(&String::from_utf8_lossy(&buf[..n]));
            }

            io.write_all(b"exit\n").await.unwrap();
            while let Ok(n) = io.read(&mut buf).await {
                if n == 0 {
                    break;
                }
                collected.push_str(&String::from_utf8_lossy(&buf[..n]));
            }

            done.notify_waiters();
            collected
        };

        let (_net_res, _prog_res, transcript) =
            tokio::time::timeout(Duration::from_secs(10), async {
                tokio::join!(net_fut, progress_fut, flood_session)
            })
            .await
            .expect("ssh flood test timed out");

        assert!(transcript.contains("[console] line too long"));
        assert!(transcript.contains("PONG pid="));

        server_task.abort();
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn ssh_slowloris_preauth_timeout_releases_permits() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        let mut config = SshServerConfig::new(addr).unwrap();
        config.max_connections = 2;
        config.login_grace_time = Duration::from_millis(150);

        let (ctx, _exec, _reflex, _sys) = make_test_context(SysAdminTool::GetMemoryStats);
        let (event_tx, _) = broadcast::channel(16);

        let server_task = tokio::spawn({
            let ctx = ctx.clone();
            async move {
                let _ = serve_ssh_on_listener(listener, config, ctx, event_tx).await;
            }
        });

        // Hold 4 silent TCP sockets open simultaneously (exceeding max_connections=2).
        let mut held_sockets = Vec::new();
        for _ in 0..4 {
            held_sockets.push(TcpStream::connect(addr).await.unwrap());
        }

        // Wait past login_grace_time so idle pre-auth permits are reclaimed even while
        // the client keeps those sockets open.
        tokio::time::sleep(Duration::from_millis(300)).await;

        let ping_out = tokio::time::timeout(
            Duration::from_secs(5),
            loopback_ssh_exec(addr, "!ping"),
        )
        .await
        .expect("admin ssh_exec !ping timed out after slowloris grace period");
        assert!(ping_out.contains("PONG pid="), "unexpected output: {ping_out}");

        drop(held_sockets);
        server_task.abort();
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn ssh_exec_immediate_client_eof_delivers_output_and_exit_status_zero() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        let config = SshServerConfig::new(addr).unwrap();
        let (ctx, _exec, _reflex, _sys) = make_test_context(SysAdminTool::GetMemoryStats);
        let (event_tx, _) = broadcast::channel(16);

        let server_task = tokio::spawn({
            let ctx = ctx.clone();
            async move {
                let _ = serve_ssh_on_listener(listener, config, ctx, event_tx).await;
            }
        });

        for _ in 0..5 {
            let (out, exit) = tokio::time::timeout(
                Duration::from_secs(5),
                loopback_ssh_exec_inner(addr, "!ping", true),
            )
            .await
            .expect("ssh exec with immediate EOF timed out");
            assert!(out.contains("PONG pid="), "missing PONG output: {out:?}");
            assert_eq!(exit, Some(0), "expected exit-status 0, got {exit:?}");

            // Also test Tier-1 plain-English query with immediate client EOF
            let (llm_out, llm_exit) = tokio::time::timeout(
                Duration::from_secs(5),
                loopback_ssh_exec_inner(addr, "check memory", true),
            )
            .await
            .expect("ssh exec Tier-1 with immediate EOF timed out");
            assert!(llm_out.contains("[gemma] "), "missing [gemma] output: {llm_out:?}");
            assert!(
                llm_out.contains("[ok] get_memory_stats"),
                "missing memory stats: {llm_out:?}"
            );
            assert_eq!(llm_exit, Some(0));
        }

        server_task.abort();
    }
}

//! Raw UART console runner (`/dev/ttyS0`, `/dev/ttyAMA10`, `/dev/ttyAMA0`, `/dev/console`)
//! with live `[reflex]` kernel event interleaving and token streaming.

use std::fmt::Write as _;
use std::io::{self, BufRead, Write};
use std::path::Path;
use std::sync::Arc;

use abi_contract::{KernelEvent, ModelRuntimeInfo};
use rustix::fs::{open, Mode, OFlags};
use rustix::io::fcntl_getfd;
use rustix::stdio::{dup2_stderr, dup2_stdin, dup2_stdout, stderr, stdin, stdout};
use rustix::termios::isatty;
use tokio::sync::{broadcast, mpsc};

use crate::repl::{read_uptime_ms, ConsoleContext, ReplSession};

/// Maximum line length (in bytes) accepted on UART/SSH consoles before dropping
/// the line to protect PID 1 memory against unbounded newline-free floods.
pub const MAX_CONSOLE_LINE_BYTES: usize = 4096;

/// Ordered Linux serial/console device nodes probed at boot (including `/dev/ttyAMA10`
/// for the Raspberry Pi 5 RP1 debug UART).
pub const SERIAL_CONSOLE_CANDIDATES: [&str; 4] = [
    "/dev/ttyS0",
    "/dev/ttyAMA10",
    "/dev/ttyAMA0",
    "/dev/console",
];

/// Input read from a bounded line reader.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ConsoleLineInput {
    Line(String),
    TooLong,
}

/// Read at most `max_bytes` for a single `\n`-terminated line from `reader`,
/// draining any remaining bytes until `\n` or EOF on overflow without growing memory.
pub fn read_bounded_line<R: BufRead>(
    reader: &mut R,
    max_bytes: usize,
) -> io::Result<Option<ConsoleLineInput>> {
    let mut buf = Vec::new();
    let mut overflowed = false;

    loop {
        let available = reader.fill_buf()?;
        if available.is_empty() {
            if buf.is_empty() && !overflowed {
                return Ok(None);
            }
            return if overflowed {
                Ok(Some(ConsoleLineInput::TooLong))
            } else {
                Ok(Some(ConsoleLineInput::Line(
                    String::from_utf8_lossy(&buf).into_owned(),
                )))
            };
        }

        if let Some(nl_pos) = available.iter().position(|&b| b == b'\n') {
            let take = nl_pos + 1;
            if !overflowed {
                if buf.len() + take <= max_bytes {
                    buf.extend_from_slice(&available[..take]);
                } else {
                    overflowed = true;
                    buf.clear();
                }
            }
            reader.consume(take);
            return if overflowed {
                Ok(Some(ConsoleLineInput::TooLong))
            } else {
                Ok(Some(ConsoleLineInput::Line(
                    String::from_utf8_lossy(&buf).into_owned(),
                )))
            };
        }

        let avail_len = available.len();
        if !overflowed {
            if buf.len() + avail_len <= max_bytes {
                buf.extend_from_slice(available);
            } else {
                overflowed = true;
                buf.clear();
                buf.shrink_to(0);
            }
        }
        reader.consume(avail_len);
    }
}

/// Metadata rendered in the `svc0-os` boot banner prior to `SVC0_READY`.
#[derive(Debug, Clone)]
pub struct BootBannerInfo {
    pub mounted_vfs: Vec<String>,
    pub seccomp_status: String,
    pub model_info: ModelRuntimeInfo,
    pub ssh_listen_addr: Option<String>,
    pub ssh_authorized_keys: usize,
}

/// Format the boot banner, always ending with the `SVC0_READY` readiness marker.
pub fn format_boot_banner(info: &BootBannerInfo) -> String {
    let pid = std::process::id();
    let uptime_ms = read_uptime_ms();
    let model_state = if info.model_info.loaded {
        format!(
            "loaded ({} {} {})",
            info.model_info.arch, info.model_info.quantized_format, info.model_info.model_path
        )
    } else {
        "unloaded (Tier-0 only)".to_string()
    };

    let mut out = String::new();
    let _ = writeln!(out);
    let _ = writeln!(
        out,
        "================================================================"
    );
    let _ = writeln!(
        out,
        " svc0-os v0.2.0 | Pure-Rust Conversational Agent OS"
    );
    let _ = writeln!(
        out,
        " arch={} | pid={} | boot_uptime={}ms",
        std::env::consts::ARCH,
        pid,
        uptime_ms
    );
    let _ = writeln!(out, " vfs={:?}", info.mounted_vfs);
    let _ = writeln!(
        out,
        " seccomp={} | model={}",
        info.seccomp_status, model_state
    );
    if let Some(addr) = &info.ssh_listen_addr {
        let _ = writeln!(
            out,
            " ssh=sunset-ed25519://{addr} (authorized_keys={})",
            info.ssh_authorized_keys
        );
    }
    let _ = writeln!(
        out,
        "================================================================"
    );
    let _ = writeln!(out, "SVC0_READY");
    out
}

/// Detect the first present Linux serial/console device node.
pub fn detect_serial_device() -> Option<&'static str> {
    SERIAL_CONSOLE_CANDIDATES
        .into_iter()
        .find(|path| Path::new(path).exists())
}

/// Ensure PID 1's stdio (FDs 0, 1, 2) are attached to a live console/UART if not
/// already bound, trying `/dev/ttyS0`, `/dev/ttyAMA10`, `/dev/ttyAMA0`, and `/dev/console`.
pub fn ensure_console_stdio() -> Option<&'static str> {
    let stdin_ok = fcntl_getfd(stdin()).is_ok();
    let stdout_ok = fcntl_getfd(stdout()).is_ok();
    let stderr_ok = fcntl_getfd(stderr()).is_ok();
    let is_pid1_non_tty = std::process::id() == 1 && !isatty(stdin());

    if stdin_ok && stdout_ok && stderr_ok && !is_pid1_non_tty {
        return None;
    }

    for candidate in SERIAL_CONSOLE_CANDIDATES {
        if let Ok(fd) = open(
            candidate,
            OFlags::RDWR | OFlags::NOCTTY,
            Mode::empty(),
        ) {
            let _ = dup2_stdin(&fd);
            let _ = dup2_stdout(&fd);
            let _ = dup2_stderr(&fd);
            return Some(candidate);
        }
    }

    None
}

/// Drive an interactive console loop over an async line receiver and synchronous writer,
/// interleaving live `[reflex]` / `[rollback]` broadcast events immediately as they arrive.
pub async fn run_uart_session<W: Write>(
    mut line_rx: mpsc::UnboundedReceiver<Option<String>>,
    mut writer: W,
    ctx: Arc<ConsoleContext>,
    mut events: broadcast::Receiver<KernelEvent>,
) -> io::Result<()> {
    let mut repl = Some(ReplSession::new(ctx));

    let initial_prompt = repl.as_ref().map(|r| r.prompt()).unwrap_or("svc0# ");
    writer.write_all(initial_prompt.as_bytes())?;
    writer.flush()?;

    let mut events_open = true;

    loop {
        tokio::select! {
            ev = events.recv(), if events_open => {
                match ev {
                    Ok(kernel_event) => {
                        let prompt = repl.as_ref().map(|r| r.prompt()).unwrap_or("svc0# ");
                        write!(writer, "\r\n{kernel_event}\n{prompt}")?;
                        writer.flush()?;
                    }
                    Err(broadcast::error::RecvError::Lagged(skipped)) => {
                        let prompt = repl.as_ref().map(|r| r.prompt()).unwrap_or("svc0# ");
                        write!(writer, "\r\n[reflex] ({skipped} buffered events skipped)\n{prompt}")?;
                        writer.flush()?;
                    }
                    Err(broadcast::error::RecvError::Closed) => {
                        events_open = false;
                    }
                }
            }
            maybe_line = line_rx.recv() => {
                match maybe_line {
                    None | Some(None) => break,
                    Some(Some(line)) => {
                        if line.len() > MAX_CONSOLE_LINE_BYTES {
                            writeln!(
                                writer,
                                "[console] line too long (max {MAX_CONSOLE_LINE_BYTES} bytes); dropped"
                            )?;
                            let prompt = repl.as_ref().map(|r| r.prompt()).unwrap_or("svc0# ");
                            writer.write_all(prompt.as_bytes())?;
                            writer.flush()?;
                            continue;
                        }

                        let mut session = repl.take().expect("repl session present");
                        let trimmed = line.trim();
                        let run_inline = trimmed.is_empty()
                            || (trimmed.starts_with('!')
                                && !matches!(
                                    trimmed.split_whitespace().next(),
                                    Some(
                                        "!gov"
                                            | "!link"
                                            | "!sysctl"
                                            | "!pkg"
                                            | "!svc"
                                            | "!run"
                                            | "!write"
                                            | "!wifi"
                                            | "!gpio"
                                            | "!i2c"
                                            | "!ble"
                                            | "!script"
                                            | "!chaos"
                                            | "!prove-noshell"
                                            | "!reboot"
                                            | "!poweroff"
                                    )
                                ))
                            || (session.has_pending_confirmation()
                                && !trimmed.eq_ignore_ascii_case("y")
                                && !trimmed.eq_ignore_ascii_case("yes"));

                        let outcome = if run_inline {
                            let outcome = session.handle_line(&line);
                            repl = Some(session);
                            if !outcome.output.is_empty() {
                                writer.write_all(outcome.output.as_bytes())?;
                            }
                            outcome
                        } else {
                            let (chunk_tx, mut chunk_rx) = mpsc::unbounded_channel::<String>();
                            let handle = tokio::task::spawn_blocking(move || {
                                let outcome = session.handle_line_streaming(&line, |chunk| {
                                    if !chunk.is_empty() {
                                        let _ = chunk_tx.send(chunk.to_string());
                                    }
                                });
                                (session, outcome)
                            });

                            while let Some(chunk) = chunk_rx.recv().await {
                                writer.write_all(chunk.as_bytes())?;
                                writer.flush()?;
                            }

                            let (returned_session, outcome) = handle
                                .await
                                .map_err(|e| io::Error::other(format!("repl task join error: {e}")))?;
                            repl = Some(returned_session);
                            outcome
                        };

                        if outcome.should_exit {
                            writer.flush()?;
                            break;
                        }
                        let prompt = repl.as_ref().map(|r| r.prompt()).unwrap_or("svc0# ");
                        writer.write_all(prompt.as_bytes())?;
                        writer.flush()?;
                    }
                }
            }
        }
    }

    Ok(())
}

/// Run the primary UART/console REPL on process stdin/stdout, printing the boot banner
/// (`SVC0_READY`) and streaming live kernel reflex alerts.
pub async fn run_uart_repl(
    ctx: Arc<ConsoleContext>,
    events: broadcast::Receiver<KernelEvent>,
    boot: BootBannerInfo,
) -> io::Result<()> {
    let _ = ensure_console_stdio();

    let banner = format_boot_banner(&boot);
    {
        let mut out = io::stdout().lock();
        out.write_all(banner.as_bytes())?;
        out.flush()?;
    }

    // Use a dedicated blocking reader thread so stdin FD 0 is never put into O_NONBLOCK
    // (which would also set O_NONBLOCK on shared stdout/stderr FDs on /dev/console).
    let (tx, rx) = mpsc::unbounded_channel();
    let _ = std::thread::Builder::new()
        .name("uart-stdin".to_string())
        .spawn(move || {
            let stdin_handle = io::stdin();
            let mut locked = stdin_handle.lock();
            loop {
                match read_bounded_line(&mut locked, MAX_CONSOLE_LINE_BYTES) {
                    Ok(None) | Err(_) => {
                        let _ = tx.send(None);
                        break;
                    }
                    Ok(Some(ConsoleLineInput::Line(line))) => {
                        if tx.send(Some(line)).is_err() {
                            break;
                        }
                    }
                    Ok(Some(ConsoleLineInput::TooLong)) => {
                        // Trigger the bounded-line error message in `run_uart_session`.
                        let marker = "x".repeat(MAX_CONSOLE_LINE_BYTES + 1);
                        if tx.send(Some(marker)).is_err() {
                            break;
                        }
                    }
                }
            }
        });

    run_uart_session(rx, io::stdout(), ctx, events).await
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::repl::test_support::make_test_context;
    use abi_contract::{BleSensorTelemetry, PsiResource};
    use std::sync::{Arc, Mutex};

    #[derive(Clone)]
    struct SharedBuf(Arc<Mutex<Vec<u8>>>);

    impl Write for SharedBuf {
        fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
            self.0.lock().unwrap().extend_from_slice(buf);
            Ok(buf.len())
        }
        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    #[test]
    fn boot_banner_contains_svc0_ready_and_metadata() {
        let banner = format_boot_banner(&BootBannerInfo {
            mounted_vfs: vec!["/proc".into(), "/sys".into()],
            seccomp_status: "LOCKED (execve/execveat -> EPERM)".into(),
            model_info: ModelRuntimeInfo {
                loaded: true,
                arch: "gemma3".into(),
                model_path: "/models/model.gguf".into(),
                quantized_format: "Q8_0".into(),
                pinned_idle_cpus: vec![0, 1],
                system_kv_tokens: 120,
            },
            ssh_listen_addr: Some("0.0.0.0:22".into()),
            ssh_authorized_keys: 2,
        });
        assert!(banner.contains("svc0-os v0.2.0 | Pure-Rust Conversational Agent OS"));
        assert!(banner.contains("SVC0_READY"));
        assert!(banner.contains("gemma3"));
        assert!(banner.contains("sunset-ed25519://0.0.0.0:22 (authorized_keys=2)"));
    }

    #[test]
    fn serial_candidates_include_rpi5_ttyama10_before_ttyama0() {
        assert_eq!(
            SERIAL_CONSOLE_CANDIDATES,
            ["/dev/ttyS0", "/dev/ttyAMA10", "/dev/ttyAMA0", "/dev/console"]
        );
    }

    #[tokio::test]
    async fn uart_session_interleaves_reflex_alerts_and_commands() {
        let (ctx, _exec, _reflex, _sys) =
            make_test_context(abi_contract::SysAdminTool::GetMemoryStats);
        let (event_tx, event_rx) = broadcast::channel(16);
        let (line_tx, line_rx) = mpsc::unbounded_channel();
        let buf = SharedBuf(Arc::new(Mutex::new(Vec::new())));
        let buf_read = buf.clone();

        let task = tokio::spawn(async move {
            run_uart_session(line_rx, buf, ctx, event_rx)
                .await
                .unwrap();
        });

        // Give the task a tick to print prompt, then push a live KernelEvent alert
        tokio::task::yield_now().await;
        event_tx
            .send(KernelEvent::PsiSpike {
                resource: PsiResource::Memory,
                some_avg10: 42.0,
                full_avg10: 15.0,
            })
            .unwrap();
        tokio::task::yield_now().await;

        line_tx.send(Some("!ping\n".into())).unwrap();
        line_tx.send(Some("!poweroff\n".into())).unwrap();
        task.await.unwrap();

        let output = String::from_utf8(buf_read.0.lock().unwrap().clone()).unwrap();
        assert!(output.contains("svc0# "));
        assert!(output.contains("[reflex] PSI Memory pressure spike"));
        assert!(output.contains("PONG pid="));
        assert!(output.contains("PowerOff"));
    }

    #[tokio::test]
    async fn uart_session_streams_tier1_reply_without_duplication() {
        let (ctx, _exec, _reflex, _sys) =
            make_test_context(abi_contract::SysAdminTool::GetMemoryStats);
        let (_event_tx, event_rx) = broadcast::channel(16);
        let (line_tx, line_rx) = mpsc::unbounded_channel();
        let buf = SharedBuf(Arc::new(Mutex::new(Vec::new())));
        let buf_read = buf.clone();

        let task = tokio::spawn(async move {
            run_uart_session(line_rx, buf, ctx, event_rx)
                .await
                .unwrap();
        });

        line_tx.send(Some("check memory\n".into())).unwrap();
        line_tx.send(Some("!poweroff\n".into())).unwrap();
        task.await.unwrap();

        let output = String::from_utf8(buf_read.0.lock().unwrap().clone()).unwrap();
        assert_eq!(output.matches("[gemma] ").count(), 1);
        assert_eq!(output.matches("[reply] ").count(), 1);
    }

    #[test]
    fn uart_bounded_line_drops_oversized_input_and_recovers() {
        let mut payload = vec![b'A'; MAX_CONSOLE_LINE_BYTES * 4];
        payload.extend_from_slice(b"\n!ping\n");
        let mut cursor = io::Cursor::new(payload);

        assert_eq!(
            read_bounded_line(&mut cursor, MAX_CONSOLE_LINE_BYTES).unwrap(),
            Some(ConsoleLineInput::TooLong)
        );
        assert_eq!(
            read_bounded_line(&mut cursor, MAX_CONSOLE_LINE_BYTES).unwrap(),
            Some(ConsoleLineInput::Line("!ping\n".to_string()))
        );
        assert_eq!(
            read_bounded_line(&mut cursor, MAX_CONSOLE_LINE_BYTES).unwrap(),
            None
        );
    }

    #[tokio::test]
    async fn uart_session_streams_ble_reflex_alerts_and_executes_ble_status() {
        let (ctx, _exec, _reflex, _sys) =
            make_test_context(abi_contract::SysAdminTool::BleStatus);
        let (event_tx, event_rx) = broadcast::channel(16);
        let (line_tx, line_rx) = mpsc::unbounded_channel();
        let buf = SharedBuf(Arc::new(Mutex::new(Vec::new())));
        let buf_read = buf.clone();

        let task = tokio::spawn(async move {
            run_uart_session(line_rx, buf, ctx, event_rx)
                .await
                .unwrap();
        });

        tokio::task::yield_now().await;
        for ev in [
            KernelEvent::BleAdvertisement {
                bdaddr: "AA:BB:CC:DD:EE:FF".into(),
                rssi_dbm: -50,
                name: Some("bthome-th".into()),
                adv_hex: "020106".into(),
                sensor: Some(BleSensorTelemetry {
                    format: "BTHome v2".into(),
                    temperature_c: Some(22.5),
                    humidity_pct: None,
                    pressure_hpa: None,
                    battery_pct: None,
                    voltage_mv: None,
                    illuminance_lux: None,
                    motion: None,
                    contact_open: None,
                    button_event: None,
                    extra: None,
                }),
            },
            KernelEvent::BleGattNotification {
                bdaddr: "AA:BB:CC:DD:EE:FF".into(),
                uuid: "2a6e".into(),
                handle: 0x0012,
                value_hex: "ca08".into(),
            },
            KernelEvent::BleGattWrite {
                peer_bdaddr: "12:34:56:78:9A:BC".into(),
                uuid: "6e400002-b5a3-f393-e0a9-e50e24dcca9e".into(),
                value_hex: "6f6b".into(),
            },
            KernelEvent::BlePairingEvent {
                bdaddr: "AA:BB:CC:DD:EE:FF".into(),
                authenticated: true,
                status: "bonded (SC)".into(),
            },
        ] {
            event_tx.send(ev).unwrap();
        }
        tokio::task::yield_now().await;

        line_tx.send(Some("!ble\n".into())).unwrap();
        line_tx.send(Some("!ble status\n".into())).unwrap();
        line_tx.send(Some("!poweroff\n".into())).unwrap();
        task.await.unwrap();

        let output = String::from_utf8(buf_read.0.lock().unwrap().clone()).unwrap();
        assert!(output.contains("[reflex] ble-adv AA:BB:CC:DD:EE:FF (bthome-th, -50 dBm) [BTHome v2]"));
        assert!(output.contains("[reflex] ble-notify AA:BB:CC:DD:EE:FF 2a6e (0x0012) = 0xca08"));
        assert!(output.contains("[reflex] ble-write from 12:34:56:78:9A:BC"));
        assert!(output.contains("[reflex] ble-auth AA:BB:CC:DD:EE:FF (auth=true): bonded (SC)"));
        assert_eq!(output.matches("[ok] ble_status").count(), 2);
        assert!(output.contains("hci0: present=true"));
    }
}

//! Bare-kernel `PID 1` (`/init`) entrypoint for `svc0-os`.

mod chaos;
mod mounts;
mod seccomp;
mod signals;

use abi_contract::{ChaosKind, RebootMode, SystemControl};
use chaos::Pid1SystemControl;
use std::io::{self, BufRead, Write};
use std::path::Path;
use std::sync::Arc;
use syscall_tools::KernelSyscallExecutor;

fn read_uptime_ms() -> u64 {
    std::fs::read_to_string("/proc/uptime")
        .ok()
        .and_then(|s| s.split_whitespace().next()?.parse::<f64>().ok())
        .map(|secs| (secs * 1000.0) as u64)
        .unwrap_or(0)
}

fn parse_chaos_command(cmd: &str) -> Option<Result<ChaosKind, String>> {
    let rest = cmd.strip_prefix("!chaos")?.trim();
    if rest.is_empty() {
        return Some(Err(
            "usage: !chaos {memhog [mb]|netdrop|stop}".to_string(),
        ));
    }
    let mut parts = rest.split_whitespace();
    match parts.next()? {
        "memhog" => {
            let mb = match parts.next() {
                Some(raw) => match raw.parse::<usize>() {
                    Ok(v) => v,
                    Err(_) => return Some(Err(format!("invalid memhog size '{raw}'"))),
                },
                None => 64,
            };
            Some(Ok(ChaosKind::MemHog { megabytes: mb }))
        }
        "netdrop" => Some(Ok(ChaosKind::NetDrop)),
        "stop" => Some(Ok(ChaosKind::StopAll)),
        other => Some(Err(format!(
            "unknown chaos kind '{other}' (expected memhog|netdrop|stop)"
        ))),
    }
}

fn main() {
    let pid = std::process::id();
    let mounted = mounts::mount_vfs();

    if let Err(err) = signals::install_pid1_handlers() {
        eprintln!("[pid1] WARN: failed to install signal handlers (errno={err})");
    }
    if let Err(err) = signals::spawn_zombie_reaper() {
        eprintln!("[pid1] WARN: {err}");
    }

    let seccomp_status = match seccomp::install_execve_seccomp_lock() {
        Ok(()) => "LOCKED (execve/execveat -> EPERM)".to_string(),
        Err(e) => format!("WARN (errno={e})"),
    };

    let executor = Arc::new(KernelSyscallExecutor::new());
    let sys_ctrl = Pid1SystemControl::new(executor);

    let uptime_ms = read_uptime_ms();
    let model_present = Path::new("/models/model.gguf").exists();

    println!();
    println!("================================================================");
    println!(" svc0-os v0.1.0 | Pure-Rust Bare-Kernel Syscall Agent OS");
    println!(
        " arch={} | pid={} | boot_uptime={}ms",
        std::env::consts::ARCH,
        pid,
        uptime_ms
    );
    println!(" vfs={:?}", mounted);
    println!(
        " seccomp={} | model_mounted={}",
        seccomp_status, model_present
    );
    println!("================================================================");
    println!("SVC0_READY");

    let stdin = io::stdin();
    let mut stdout = io::stdout();
    loop {
        let _ = signals::reap_zombies();
        if let Some(sig) = signals::shutdown_requested() {
            println!("[svc0] received signal {sig}; shutting down cleanly...");
            let _ = sys_ctrl.request_shutdown(RebootMode::PowerOff);
            break;
        }

        print!("svc0# ");
        let _ = stdout.flush();
        let mut line = String::new();
        match stdin.lock().read_line(&mut line) {
            Ok(0) => break,
            Ok(_) => {
                let cmd = line.trim();
                if cmd.is_empty() {
                    continue;
                }
                match cmd {
                    "!ping" => println!(
                        "PONG pid={pid} uptime={}ms reaped={} chaos_active={}",
                        read_uptime_ms(),
                        signals::reaped_count(),
                        sys_ctrl.active_chaos_pids().len(),
                    ),
                    "!prove-noshell" => {
                        let proof = sys_ctrl.prove_no_shell();
                        println!("[noshell] {}", proof.summary);
                    }
                    "!poweroff" => {
                        println!("[svc0] syncing filesystems and powering off...");
                        if let Err(e) = sys_ctrl.request_shutdown(RebootMode::PowerOff) {
                            eprintln!("[svc0] poweroff error: {e}");
                        }
                        break;
                    }
                    "!reboot" => {
                        println!("[svc0] syncing filesystems and rebooting...");
                        if let Err(e) = sys_ctrl.request_shutdown(RebootMode::Restart) {
                            eprintln!("[svc0] reboot error: {e}");
                        }
                        break;
                    }
                    other => {
                        if let Some(chaos_res) = parse_chaos_command(other) {
                            match chaos_res {
                                Ok(kind) => match sys_ctrl.trigger_chaos(kind) {
                                    Ok(msg) => println!("[chaos] {msg}"),
                                    Err(e) => eprintln!("[chaos] error: {e}"),
                                },
                                Err(e) => eprintln!("[chaos] {e}"),
                            }
                        } else if let Some(tool) = console_io::parse_tier0_shortcut(other) {
                            println!("[tier0] parsed {:?}", tool);
                        } else {
                            println!(
                                "[stage-a] unknown input '{other}' (full Stage-B console/Gemma wiring pending)"
                            );
                        }
                    }
                }
            }
            Err(e) if e.kind() == io::ErrorKind::Interrupted => {
                if let Some(sig) = signals::shutdown_requested() {
                    println!("[svc0] received signal {sig}; shutting down cleanly...");
                    let _ = sys_ctrl.request_shutdown(RebootMode::PowerOff);
                    break;
                }
            }
            Err(_) => break,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_chaos_commands() {
        assert_eq!(
            parse_chaos_command("!chaos memhog 128"),
            Some(Ok(ChaosKind::MemHog { megabytes: 128 }))
        );
        assert_eq!(
            parse_chaos_command("!chaos memhog"),
            Some(Ok(ChaosKind::MemHog { megabytes: 64 }))
        );
        assert_eq!(parse_chaos_command("!chaos netdrop"), Some(Ok(ChaosKind::NetDrop)));
        assert_eq!(parse_chaos_command("!chaos stop"), Some(Ok(ChaosKind::StopAll)));
        assert!(matches!(parse_chaos_command("!chaos"), Some(Err(_))));
        assert_eq!(parse_chaos_command("!ps"), None);
    }
}

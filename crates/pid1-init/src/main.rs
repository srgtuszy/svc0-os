//! Bare-kernel `PID 1` (`/init`) entrypoint for `svc0-os`.

mod chaos;
mod llm_lazy;
mod mounts;
mod seccomp;
mod signals;

use abi_contract::{ChaosKind, KernelEvent, LlmConstrainedEngine, RebootMode, SystemControl};
use chaos::Pid1SystemControl;
use console_io::{BootBannerInfo, ConsoleContext, SshServerConfig};
use kernel_reflex::EpollReflexController;
use llm_lazy::LazyGemmaEngine;
use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Duration;
use syscall_tools::KernelSyscallExecutor;
use tokio::sync::broadcast;

fn main() {
    // Set thread pool caps while PID 1 is still single-threaded, before spawning any worker threads.
    if std::env::var_os("RAYON_NUM_THREADS").is_none() {
        std::env::set_var("RAYON_NUM_THREADS", "2");
    }
    if std::env::var_os("CANDLE_NUM_THREADS").is_none() {
        std::env::set_var("CANDLE_NUM_THREADS", "2");
    }

    let mounted = mounts::mount_vfs();
    let _ = console_io::ensure_console_stdio();

    if let Err(err) = signals::install_pid1_handlers() {
        eprintln!("[pid1] WARN: failed to install signal handlers (errno={err})");
    }

    let seccomp_status = match seccomp::install_execve_seccomp_lock() {
        Ok(()) => "LOCKED (execve/execveat -> EPERM)".to_string(),
        Err(e) => format!("WARN (errno={e})"),
    };

    // Fork the OOM-isolated `gemma-worker` child while PID 1 is still strictly single-threaded,
    // before starting the zombie reaper, rtnetlink, or Tokio threads.
    let lazy_gemma = Arc::new(LazyGemmaEngine::spawn_default());
    let llm_engine: Arc<dyn LlmConstrainedEngine> = lazy_gemma.clone();

    if let Err(err) = signals::spawn_zombie_reaper() {
        eprintln!("[pid1] WARN: {err}");
    }

    match syscall_tools::bring_up_default_networking() {
        Ok(summary) => eprintln!("[net] {summary}"),
        Err(err) => eprintln!("[net] WARN: {err}"),
    }

    let executor = Arc::new(KernelSyscallExecutor::new());
    let reflex = Arc::new(EpollReflexController::new());
    if let Err(err) = reflex.try_start_background_monitors() {
        eprintln!("[reflex] WARN: {err}");
    }

    let sys_ctrl = Arc::new(Pid1SystemControl::with_reflex(
        executor.clone(),
        reflex.clone(),
    ));

    let ssh_bind = SocketAddr::from(([0, 0, 0, 0], 22));
    let ssh_cfg = match SshServerConfig::new(ssh_bind) {
        Ok(cfg) => Some(cfg),
        Err(err) => {
            eprintln!("[ssh] WARN: host key initialization failed: {err}");
            None
        }
    };
    let ssh_listen_addr = ssh_cfg.as_ref().map(|c| c.bind_addr.to_string());

    let ctx = Arc::new(ConsoleContext::new(
        executor,
        llm_engine.clone(),
        reflex.clone(),
        sys_ctrl.clone(),
    ));

    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .thread_name("svc0-rt")
        .enable_all()
        .build()
        .expect("failed to build PID 1 tokio runtime");

    if let Some(cfg) = ssh_cfg {
        let (ssh_event_tx, _) = broadcast::channel::<KernelEvent>(64);
        let mut reflex_rx = reflex.subscribe();
        let ssh_tx_fwd = ssh_event_tx.clone();
        rt.spawn(async move {
            loop {
                match reflex_rx.recv().await {
                    Ok(ev) => {
                        let _ = ssh_tx_fwd.send(ev);
                    }
                    Err(broadcast::error::RecvError::Lagged(_)) => continue,
                    Err(broadcast::error::RecvError::Closed) => break,
                }
            }
        });

        let ssh_ctx = Arc::clone(&ctx);
        rt.spawn(async move {
            if let Err(err) = console_io::serve_ssh(cfg, ssh_ctx, ssh_event_tx).await {
                eprintln!("[ssh] server exited: {err}");
            }
        });
    }

    let boot_info = BootBannerInfo {
        mounted_vfs: mounted.into_iter().map(str::to_string).collect(),
        seccomp_status,
        model_info: llm_engine.model_info(),
        ssh_listen_addr,
    };

    let uart_res = rt.block_on(async {
        let mut sig_poll = tokio::time::interval(Duration::from_millis(100));
        tokio::select! {
            res = console_io::run_uart_repl(ctx, reflex.subscribe(), boot_info) => res,
            _ = async {
                loop {
                    sig_poll.tick().await;
                    if signals::shutdown_requested().is_some() {
                        break;
                    }
                }
            } => {
                let _ = sys_ctrl.request_shutdown(RebootMode::PowerOff);
                Ok(())
            }
        }
    });

    if let Err(err) = uart_res {
        eprintln!("[console] UART REPL exited with error: {err}");
    }

    lazy_gemma.shutdown();
    let _ = sys_ctrl.trigger_chaos(ChaosKind::StopAll);
    let _ = reflex.disarm_magic_close();
    rt.shutdown_timeout(Duration::from_millis(200));
}

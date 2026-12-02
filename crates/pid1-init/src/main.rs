//! Bare-kernel `PID 1` (`/init`) entrypoint for `svc0-os` `v0.2.0`.

mod ble;
mod chaos;
mod executor;
mod llm_lazy;
mod mounts;
mod seccomp;
mod signals;
mod ssh_auth;
mod wifi;

use abi_contract::{ChaosKind, KernelEvent, LlmConstrainedEngine, RebootMode, SystemControl};
use chaos::Pid1SystemControl;
use console_io::{BootBannerInfo, ConsoleContext, SshServerConfig};
use executor::CompositeSyscallExecutor;
use kernel_reflex::EpollReflexController;
use llm_lazy::LazyGemmaEngine;
use pkg_manager::{ApkConfig, ApkPackageManager};
use script_engine::{spawn_script_scheduler, ScriptEngine, ScriptEngineConfig};
use std::net::SocketAddr;
use std::path::Path;
use std::sync::Arc;
use std::time::Duration;
use svc_supervisor::{ServiceSupervisor, SupervisorConfig};
use syscall_tools::KernelSyscallExecutor;
use tokio::sync::broadcast;
use wifi::WifiManager;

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

    // Fork the OOM-isolated, `seccomp`-locked (`SYS_execve`/`SYS_execveat` -> `EPERM`)
    // `gemma-worker` child while PID 1 is still strictly single-threaded.
    let lazy_gemma = Arc::new(LazyGemmaEngine::spawn_default());
    let llm_engine: Arc<dyn LlmConstrainedEngine> = lazy_gemma.clone();
    let seccomp_status =
        "LOCKED (gemma-worker execve/execveat -> EPERM; supervisor verified-ELF)".to_string();

    if let Err(err) = signals::spawn_zombie_reaper() {
        eprintln!("[pid1] WARN: {err}");
    }

    match syscall_tools::bring_up_default_networking() {
        Ok(summary) => eprintln!("[net] {summary}"),
        Err(err) => eprintln!("[net] WARN: {err}"),
    }
    syscall_tools::spawn_background_dhcp_watcher();

    let pkg_manager = Arc::new(ApkPackageManager::new(ApkConfig::default()));
    let pkg_for_verifier = Arc::clone(&pkg_manager);
    let sup_cfg = SupervisorConfig {
        verifier: Some(Arc::new(move |path| {
            pkg_for_verifier.is_verified_binary(path)
        })),
        ..SupervisorConfig::default()
    };
    let supervisor = Arc::new(ServiceSupervisor::new(sup_cfg));
    for res in supervisor.autostart_enabled_services() {
        match res {
            Ok(msg) => eprintln!("[svc] autostart: {msg}"),
            Err(err) => eprintln!("[svc] WARN: autostart failed: {err}"),
        }
    }

    let wifi_manager = Arc::new(WifiManager::new());
    wifi_manager.bootstrap_from_bootfs(Arc::clone(&supervisor));

    let reflex = Arc::new(EpollReflexController::new());
    if let Err(err) = reflex.try_start_background_monitors() {
        eprintln!("[reflex] WARN: {err}");
    }
    ble::wire_ble_reflex_bridge(Arc::clone(&reflex));

    let pkg_for_plugin_verifier = Arc::clone(&pkg_manager);
    let pkg_for_plugin_bytes = Arc::clone(&pkg_manager);
    let plugin_registry = Arc::new(plugin_registry::PluginRegistry::new(
        plugin_registry::PluginRegistryConfig {
            manifest_verifier: Some(Arc::new(move |path| {
                pkg_for_plugin_verifier.verify_owned_file(path)
            })),
            manifest_bytes_verifier: Some(Arc::new(move |path, bytes| {
                pkg_for_plugin_bytes.verify_owned_file_bytes(path, bytes)
            })),
            ..plugin_registry::PluginRegistryConfig::default()
        },
    ));
    let plugin_host: Arc<dyn abi_contract::PluginHost> = plugin_registry.clone();
    let script_engine = Arc::new(ScriptEngine::with_plugin_host(
        ScriptEngineConfig::default(),
        Arc::clone(&plugin_host),
    ));
    let reflex_trait: Arc<dyn abi_contract::ReflexController> = reflex.clone();

    let executor = Arc::new(CompositeSyscallExecutor::with_plugin_registry(
        KernelSyscallExecutor::new(),
        Arc::clone(&pkg_manager),
        Arc::clone(&supervisor),
        Arc::clone(&wifi_manager),
        Arc::clone(&script_engine),
        Arc::clone(&llm_engine),
        Arc::clone(&reflex_trait),
        Arc::clone(&plugin_registry),
    ));
    ble::bootstrap_from_bootfs(executor.clone(), Arc::clone(&reflex_trait));

    let sys_ctrl = Arc::new(Pid1SystemControl::with_all_subsystems(
        executor.clone(),
        reflex.clone(),
        supervisor.clone(),
        lazy_gemma.clone(),
    ));

    let authorized_ssh_keys = ssh_auth::provision_authorized_keys();
    let ssh_authorized_keys = authorized_ssh_keys.len();
    let ssh_bind = SocketAddr::from(([0, 0, 0, 0], 22));
    let ssh_cfg = match SshServerConfig::with_persistent_host_key(
        ssh_bind,
        Path::new("/etc/ssh/ssh_host_ed25519_key"),
    ) {
        Ok(cfg) => Some(cfg.with_authorized_keys(authorized_ssh_keys)),
        Err(err) => {
            eprintln!("[ssh] WARN: host key initialization failed: {err}");
            None
        }
    };
    let ssh_listen_addr = ssh_cfg.as_ref().map(|c| c.bind_addr.to_string());

    let ctx = Arc::new(ConsoleContext::with_plugins(
        executor.clone(),
        llm_engine.clone(),
        reflex.clone(),
        sys_ctrl.clone(),
        Arc::clone(&script_engine),
        plugin_host,
    ));

    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .thread_name("svc0-rt")
        .enable_all()
        .build()
        .expect("failed to build PID 1 tokio runtime");

    let script_scheduler = spawn_script_scheduler(
        rt.handle(),
        Arc::clone(&script_engine),
        executor,
        llm_engine.clone(),
        reflex.clone(),
        sys_ctrl.clone(),
        reflex.subscribe(),
    );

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
        ssh_authorized_keys,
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

    script_scheduler.stop();
    lazy_gemma.shutdown();
    supervisor.stop_all();
    let _ = sys_ctrl.trigger_chaos(ChaosKind::StopAll);
    let _ = reflex.disarm_magic_close();
    rt.shutdown_timeout(Duration::from_millis(200));
}

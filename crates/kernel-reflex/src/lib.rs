//! Non-blocking `epoll` kernel event monitor (`/dev/kmsg`, PSI, uevent), 3-tier safety
//! gate, and `/dev/watchdog` dead-man's-switch rollback controller (`crates/kernel-reflex`).
//! Owned by `worker-reflex` during Phase 1 sprints.

pub mod epoll_monitor;
pub mod watchdog;

use abi_contract::{
    GuardedExecutionOutcome, KernelEvent, ReflexController, SysAdminTool, SyscallExecutor,
    ToolSafetyClass,
};
use epoll_monitor::{spawn_epoll_monitor, EpollMonitorHandle, EventHub};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::sync::broadcast;
use watchdog::{WatchdogDriver, DEFAULT_WATCHDOG_TIMEOUT_SECS};

/// Default settle delay after applying a `Reversible` tool before running `health_probe`.
pub const DEFAULT_REVERSIBLE_SETTLE_DELAY: Duration = Duration::from_millis(250);

/// `epoll`-backed kernel event monitor, 3-tier safety gate, and `/dev/watchdog` controller.
#[derive(Debug)]
pub struct EpollReflexController {
    hub: Arc<EventHub>,
    watchdog: Arc<WatchdogDriver>,
    monitor: Mutex<Option<EpollMonitorHandle>>,
    settle_delay: Mutex<Duration>,
}

impl Default for EpollReflexController {
    fn default() -> Self {
        Self::new()
    }
}

impl EpollReflexController {
    /// Construct a new controller backed by `/dev/watchdog` (or software fallback).
    pub fn new() -> Self {
        Self {
            hub: Arc::new(EventHub::new()),
            watchdog: Arc::new(WatchdogDriver::open_or_software(
                DEFAULT_WATCHDOG_TIMEOUT_SECS,
            )),
            monitor: Mutex::new(None),
            settle_delay: Mutex::new(DEFAULT_REVERSIBLE_SETTLE_DELAY),
        }
    }

    /// Construct a controller with a software-only watchdog (intended for unit tests).
    pub fn with_software_watchdog(timeout_secs: u32) -> Self {
        Self {
            hub: Arc::new(EventHub::new()),
            watchdog: Arc::new(WatchdogDriver::software_only(timeout_secs)),
            monitor: Mutex::new(None),
            settle_delay: Mutex::new(DEFAULT_REVERSIBLE_SETTLE_DELAY),
        }
    }

    /// Builder method to configure the settle delay before `health_probe` on `Reversible` tools.
    pub fn with_settle_delay(self, delay: Duration) -> Self {
        self.set_settle_delay(delay);
        self
    }

    /// Update the settle delay before `health_probe` on `Reversible` tools.
    pub fn set_settle_delay(&self, delay: Duration) {
        if let Ok(mut guard) = self.settle_delay.lock() {
            *guard = delay;
        }
    }

    /// Start the background `epoll` monitor thread if not already running.
    pub fn start_background_monitors(&self) {
        let Ok(mut guard) = self.monitor.lock() else {
            return;
        };
        if guard.is_some() {
            return;
        }
        if let Ok(handle) = spawn_epoll_monitor(Arc::clone(&self.hub)) {
            *guard = Some(handle);
        }
    }

    /// Subscribe to live [`KernelEvent`] broadcasts.
    pub fn subscribe(&self) -> broadcast::Receiver<KernelEvent> {
        self.hub.subscribe()
    }

    /// Push a synthetic or external [`KernelEvent`] into the ring buffer and broadcast channel.
    pub fn push_synthetic_or_external_event(&self, ev: KernelEvent) {
        self.hub.push(ev);
    }

    /// Access the underlying [`WatchdogDriver`].
    pub fn watchdog(&self) -> &WatchdogDriver {
        &self.watchdog
    }

    /// Disarm `/dev/watchdog` using Linux Magic Close (`'V'`) prior to clean poweroff/reboot.
    pub fn disarm_magic_close(&self) -> Result<(), String> {
        self.watchdog.disarm_magic_close()
    }

    fn settle_delay(&self) -> Duration {
        self.settle_delay
            .lock()
            .map(|d| *d)
            .unwrap_or(DEFAULT_REVERSIBLE_SETTLE_DELAY)
    }

    fn build_destructive_prompt(tool: &SysAdminTool, executor: &dyn SyscallExecutor) -> String {
        match tool {
            SysAdminTool::KillProcess { pid, signal } => match executor.describe_pid(*pid) {
                Some(info) => format!(
                    "Confirm {:?} to PID {} ({}, RSS {} KiB)? [y/N]",
                    signal, info.pid, info.name, info.rss_kib
                ),
                None => format!(
                    "Confirm {:?} to PID {} (process details unavailable)? [y/N]",
                    signal, pid
                ),
            },
            SysAdminTool::SystemReboot { mode } => {
                format!("Confirm system reboot ({:?})? [y/N]", mode)
            }
            _ => format!("Confirm destructive {}? [y/N]", tool.name()),
        }
    }
}

impl ReflexController for EpollReflexController {
    fn execute_guarded(
        &self,
        tool: &SysAdminTool,
        executor: &dyn SyscallExecutor,
        confirmed_destructive: bool,
    ) -> GuardedExecutionOutcome {
        if let Err(e) = tool.validate() {
            return GuardedExecutionOutcome::Rejected(e.to_string());
        }

        match tool.safety_class() {
            ToolSafetyClass::ReadOnly => GuardedExecutionOutcome::Executed(executor.execute(tool)),
            ToolSafetyClass::Destructive => {
                if !confirmed_destructive {
                    return GuardedExecutionOutcome::ConfirmationRequired {
                        tool: tool.clone(),
                        prompt: Self::build_destructive_prompt(tool, executor),
                    };
                }
                GuardedExecutionOutcome::Executed(executor.execute(tool))
            }
            ToolSafetyClass::Reversible => {
                let snapshot = match executor.snapshot_before(tool) {
                    Ok(snap) => snap,
                    Err(e) => {
                        return GuardedExecutionOutcome::Rejected(format!(
                            "pre-mutation snapshot failed: {e}"
                        ));
                    }
                };

                let _ = self.watchdog.pet();
                let attempted = executor.execute(tool);
                if !attempted.ok {
                    return GuardedExecutionOutcome::Executed(attempted);
                }

                if let Some(snap) = snapshot {
                    let delay = self.settle_delay();
                    if !delay.is_zero() {
                        std::thread::sleep(delay);
                    }

                    if let Err(probe_error) = executor.health_probe(&snap) {
                        let restored_summary = match executor.restore_snapshot(&snap) {
                            Ok(summary) => summary,
                            Err(restore_err) => format!("rollback failed: {restore_err}"),
                        };
                        let _ = self.watchdog.pet();
                        self.hub.push(KernelEvent::RollbackTriggered {
                            tool_name: tool.name().to_string(),
                            reason: probe_error.clone(),
                            restored_summary: restored_summary.clone(),
                        });
                        return GuardedExecutionOutcome::RolledBack {
                            attempted,
                            probe_error,
                            restored_summary,
                        };
                    }
                }

                GuardedExecutionOutcome::Executed(attempted)
            }
        }
    }

    fn recent_events(&self, limit: usize) -> Vec<KernelEvent> {
        self.hub.recent(limit)
    }

    fn pet_watchdog(&self) -> Result<(), String> {
        self.watchdog.pet()
    }
}

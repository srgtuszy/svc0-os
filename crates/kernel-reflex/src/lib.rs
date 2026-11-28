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
    last_monitor_error: Mutex<Option<String>>,
    settle_delay: Mutex<Duration>,
}

impl Default for EpollReflexController {
    fn default() -> Self {
        Self::new()
    }
}

impl EpollReflexController {
    /// Construct a new controller. `/dev/watchdog` is opened lazily inside
    /// [`EpollReflexController::start_background_monitors`] once the keepalive
    /// monitor thread is confirmed running.
    pub fn new() -> Self {
        Self {
            hub: Arc::new(EventHub::new()),
            watchdog: Arc::new(WatchdogDriver::lazy(DEFAULT_WATCHDOG_TIMEOUT_SECS)),
            monitor: Mutex::new(None),
            last_monitor_error: Mutex::new(None),
            settle_delay: Mutex::new(DEFAULT_REVERSIBLE_SETTLE_DELAY),
        }
    }

    /// Construct a controller with a software-only watchdog (intended for unit tests).
    pub fn with_software_watchdog(timeout_secs: u32) -> Self {
        Self {
            hub: Arc::new(EventHub::new()),
            watchdog: Arc::new(WatchdogDriver::software_only(timeout_secs)),
            monitor: Mutex::new(None),
            last_monitor_error: Mutex::new(None),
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

    /// Start the background `epoll` monitor thread if not already running, surfacing
    /// any startup failure as a [`KernelEvent::KernelLogAlert`] and via
    /// [`EpollReflexController::last_monitor_error`].
    pub fn start_background_monitors(&self) {
        if let Err(err) = self.try_start_background_monitors() {
            if let Ok(mut e) = self.last_monitor_error.lock() {
                *e = Some(err.clone());
            }
            self.hub.push(KernelEvent::KernelLogAlert {
                level: 3,
                seq: 0,
                message: format!("kernel-reflex monitor failed to start: {err}"),
            });
        }
    }

    /// Fallible variant of [`EpollReflexController::start_background_monitors`].
    /// Opens `/dev/watchdog` only after the `epoll` + `timerfd` monitor thread is running.
    pub fn try_start_background_monitors(&self) -> Result<(), String> {
        let mut guard = self
            .monitor
            .lock()
            .map_err(|_| "monitor mutex poisoned".to_string())?;
        if guard.is_some() {
            return Ok(());
        }
        let handle = spawn_epoll_monitor(Arc::clone(&self.hub), Some(Arc::clone(&self.watchdog)))?;
        *guard = Some(handle);
        drop(guard);
        if let Ok(mut e) = self.last_monitor_error.lock() {
            *e = None;
        }
        self.watchdog.ensure_opened()
    }

    /// Returns the most recent background monitor startup error, if any.
    pub fn last_monitor_error(&self) -> Option<String> {
        self.last_monitor_error
            .lock()
            .ok()
            .and_then(|g| g.clone())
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
            SysAdminTool::RemovePackage { name } => {
                format!("Confirm removing package '{name}'? [y/N]")
            }
            SysAdminTool::ControlService { service, action } => {
                format!("Confirm {action:?} on supervised service '{service}'? [y/N]")
            }
            SysAdminTool::RunPackageBinary { binary, args } => {
                format!("Confirm executing '{binary}' with args {args:?}? [y/N]")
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
                    let probe_result = {
                        let _pause_guard = self.watchdog.pause_background_petting();
                        let delay = self.settle_delay();
                        if !delay.is_zero() {
                            std::thread::sleep(delay);
                        }
                        executor.health_probe(&snap)
                    };

                    if let Err(probe_error) = probe_result {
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

#[cfg(test)]
mod tests {
    use super::*;
    use abi_contract::{ProcessSummary, RebootMode, SignalKind, StateSnapshot, ToolOutput, ToolResult};
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct MockExecutor {
        exec_ok: bool,
        health_probe_result: Result<(), String>,
        restore_result: Result<String, String>,
        exec_calls: AtomicUsize,
        snapshot_calls: AtomicUsize,
        probe_calls: AtomicUsize,
        restore_calls: AtomicUsize,
    }

    impl MockExecutor {
        fn new(exec_ok: bool, health_probe_result: Result<(), String>) -> Self {
            Self {
                exec_ok,
                health_probe_result,
                restore_result: Ok("eth0 restored to UP mtu 1500".to_string()),
                exec_calls: AtomicUsize::new(0),
                snapshot_calls: AtomicUsize::new(0),
                probe_calls: AtomicUsize::new(0),
                restore_calls: AtomicUsize::new(0),
            }
        }
    }

    impl SyscallExecutor for MockExecutor {
        fn execute(&self, tool: &SysAdminTool) -> ToolResult {
            self.exec_calls.fetch_add(1, Ordering::SeqCst);
            if self.exec_ok {
                ToolResult::success(
                    tool,
                    12,
                    ToolOutput::Mutated {
                        summary: format!("executed {}", tool.name()),
                    },
                )
            } else {
                ToolResult::failure(tool, 12, "simulated syscall failure")
            }
        }

        fn snapshot_before(&self, tool: &SysAdminTool) -> Result<Option<StateSnapshot>, String> {
            self.snapshot_calls.fetch_add(1, Ordering::SeqCst);
            match tool {
                SysAdminTool::SetLinkState { iface, .. } => Ok(Some(StateSnapshot::NetInterface {
                    iface: iface.clone(),
                    was_up: true,
                    mtu: 1500,
                    ipv4_addrs: vec!["10.0.2.15/24".into()],
                })),
                _ => Ok(None),
            }
        }

        fn restore_snapshot(&self, _snapshot: &StateSnapshot) -> Result<String, String> {
            self.restore_calls.fetch_add(1, Ordering::SeqCst);
            self.restore_result.clone()
        }

        fn health_probe(&self, _snapshot: &StateSnapshot) -> Result<(), String> {
            self.probe_calls.fetch_add(1, Ordering::SeqCst);
            self.health_probe_result.clone()
        }

        fn describe_pid(&self, pid: u32) -> Option<ProcessSummary> {
            if pid == 4242 {
                Some(ProcessSummary {
                    pid,
                    ppid: 1,
                    state: 'R',
                    rss_kib: 65536,
                    threads: 1,
                    name: "chaos-memhog".into(),
                })
            } else {
                None
            }
        }
    }

    #[test]
    fn pid_zero_and_one_are_rejected_without_execution() {
        let controller = EpollReflexController::with_software_watchdog(10)
            .with_settle_delay(Duration::ZERO);
        let exec = MockExecutor::new(true, Ok(()));

        for pid in [0, 1] {
            let outcome = controller.execute_guarded(
                &SysAdminTool::KillProcess {
                    pid,
                    signal: SignalKind::SIGKILL,
                },
                &exec,
                true,
            );
            assert!(matches!(outcome, GuardedExecutionOutcome::Rejected(_)));
        }
        assert_eq!(exec.exec_calls.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn readonly_executes_immediately() {
        let controller = EpollReflexController::with_software_watchdog(10);
        let exec = MockExecutor::new(true, Ok(()));

        let outcome = controller.execute_guarded(&SysAdminTool::GetMemoryStats, &exec, false);
        match outcome {
            GuardedExecutionOutcome::Executed(res) => assert!(res.ok),
            other => panic!("expected Executed, got {other:?}"),
        }
        assert_eq!(exec.exec_calls.load(Ordering::SeqCst), 1);
        assert_eq!(exec.snapshot_calls.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn destructive_requires_confirmation_and_includes_pid_details() {
        let controller = EpollReflexController::with_software_watchdog(10);
        let exec = MockExecutor::new(true, Ok(()));
        let kill_tool = SysAdminTool::KillProcess {
            pid: 4242,
            signal: SignalKind::SIGTERM,
        };

        let unconfirmed = controller.execute_guarded(&kill_tool, &exec, false);
        match unconfirmed {
            GuardedExecutionOutcome::ConfirmationRequired { prompt, .. } => {
                assert!(prompt.contains("4242"));
                assert!(prompt.contains("chaos-memhog"));
                assert!(prompt.contains("65536"));
                assert!(prompt.contains("[y/N]"));
            }
            other => panic!("expected ConfirmationRequired, got {other:?}"),
        }
        assert_eq!(exec.exec_calls.load(Ordering::SeqCst), 0);

        let reboot_unconfirmed = controller.execute_guarded(
            &SysAdminTool::SystemReboot {
                mode: RebootMode::Restart,
            },
            &exec,
            false,
        );
        match reboot_unconfirmed {
            GuardedExecutionOutcome::ConfirmationRequired { prompt, .. } => {
                assert!(prompt.contains("Restart"));
            }
            other => panic!("expected ConfirmationRequired, got {other:?}"),
        }

        let confirmed = controller.execute_guarded(&kill_tool, &exec, true);
        assert!(matches!(confirmed, GuardedExecutionOutcome::Executed(r) if r.ok));
        assert_eq!(exec.exec_calls.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn reversible_healthy_probe_commits_without_rollback() {
        let controller = EpollReflexController::with_software_watchdog(10)
            .with_settle_delay(Duration::ZERO);
        let exec = MockExecutor::new(true, Ok(()));
        let link_tool = SysAdminTool::SetLinkState {
            iface: "eth0".into(),
            up: true,
            mtu: Some(1400),
        };

        let outcome = controller.execute_guarded(&link_tool, &exec, false);
        assert!(matches!(outcome, GuardedExecutionOutcome::Executed(r) if r.ok));
        assert_eq!(exec.snapshot_calls.load(Ordering::SeqCst), 1);
        assert_eq!(exec.exec_calls.load(Ordering::SeqCst), 1);
        assert_eq!(exec.probe_calls.load(Ordering::SeqCst), 1);
        assert_eq!(exec.restore_calls.load(Ordering::SeqCst), 0);
        assert_eq!(controller.watchdog().pet_count(), 1);
        assert!(controller.recent_events(10).is_empty());
    }

    #[test]
    fn reversible_failed_execution_skips_probe_and_rollback() {
        let controller = EpollReflexController::with_software_watchdog(10)
            .with_settle_delay(Duration::ZERO);
        let exec = MockExecutor::new(false, Err("unreachable".into()));
        let link_tool = SysAdminTool::SetLinkState {
            iface: "eth0".into(),
            up: false,
            mtu: None,
        };

        let outcome = controller.execute_guarded(&link_tool, &exec, false);
        assert!(matches!(outcome, GuardedExecutionOutcome::Executed(r) if !r.ok));
        assert_eq!(exec.probe_calls.load(Ordering::SeqCst), 0);
        assert_eq!(exec.restore_calls.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn reversible_failed_health_probe_triggers_automatic_rollback_and_broadcast() {
        let controller = EpollReflexController::with_software_watchdog(10)
            .with_settle_delay(Duration::ZERO);
        let mut rx = controller.subscribe();
        let exec = MockExecutor::new(true, Err("carrier lost on eth0".into()));
        let link_tool = SysAdminTool::SetLinkState {
            iface: "eth0".into(),
            up: false,
            mtu: None,
        };

        let outcome = controller.execute_guarded(&link_tool, &exec, false);
        match outcome {
            GuardedExecutionOutcome::RolledBack {
                attempted,
                probe_error,
                restored_summary,
            } => {
                assert!(attempted.ok);
                assert_eq!(probe_error, "carrier lost on eth0");
                assert_eq!(restored_summary, "eth0 restored to UP mtu 1500");
            }
            other => panic!("expected RolledBack, got {other:?}"),
        }

        assert_eq!(exec.snapshot_calls.load(Ordering::SeqCst), 1);
        assert_eq!(exec.exec_calls.load(Ordering::SeqCst), 1);
        assert_eq!(exec.probe_calls.load(Ordering::SeqCst), 1);
        assert_eq!(exec.restore_calls.load(Ordering::SeqCst), 1);
        // Watchdog petted before execute and after rollback
        assert_eq!(controller.watchdog().pet_count(), 2);

        let expected_event = KernelEvent::RollbackTriggered {
            tool_name: "set_link_state".into(),
            reason: "carrier lost on eth0".into(),
            restored_summary: "eth0 restored to UP mtu 1500".into(),
        };
        assert_eq!(controller.recent_events(5), vec![expected_event.clone()]);
        assert_eq!(rx.try_recv().expect("broadcast received"), expected_event);
    }

    #[test]
    fn background_monitor_lifecycle_and_synthetic_events() {
        let controller = EpollReflexController::with_software_watchdog(10);
        let mut rx = controller.subscribe();
        controller
            .try_start_background_monitors()
            .expect("start monitor");
        // Idempotent second start
        controller.start_background_monitors();
        assert!(controller.last_monitor_error().is_none());

        let synthetic = KernelEvent::Uevent {
            action: "change".into(),
            subsystem: "net".into(),
            devpath: "/devices/virtual/net/eth0".into(),
        };
        controller.push_synthetic_or_external_event(synthetic.clone());
        assert!(controller.recent_events(10).contains(&synthetic));
        let received = rx.try_recv().expect("synthetic broadcast");
        assert_eq!(received, synthetic);
        // Dropping `controller` signals `stop_fd` and joins the epoll thread cleanly.
    }

    #[test]
    fn new_defers_watchdog_open_and_probe_pauses_background_petting() {
        struct ProbePauseCheckExecutor<'a> {
            controller: &'a EpollReflexController,
            paused_during_probe: std::sync::atomic::AtomicBool,
        }
        impl SyscallExecutor for ProbePauseCheckExecutor<'_> {
            fn execute(&self, tool: &SysAdminTool) -> ToolResult {
                ToolResult::success(tool, 1, ToolOutput::Mutated { summary: "ok".into() })
            }
            fn snapshot_before(&self, _t: &SysAdminTool) -> Result<Option<StateSnapshot>, String> {
                Ok(Some(StateSnapshot::Sysctl {
                    key: "net.ipv4.ip_forward".into(),
                    previous_value: "0".into(),
                }))
            }
            fn restore_snapshot(&self, _s: &StateSnapshot) -> Result<String, String> {
                Ok("restored".into())
            }
            fn health_probe(&self, _s: &StateSnapshot) -> Result<(), String> {
                let paused = self.controller.watchdog().is_background_petting_paused();
                self.paused_during_probe.store(paused, Ordering::SeqCst);
                Ok(())
            }
            fn describe_pid(&self, _pid: u32) -> Option<ProcessSummary> {
                None
            }
        }

        let lazy_ctl = EpollReflexController::new().with_settle_delay(Duration::ZERO);
        assert!(!lazy_ctl.watchdog().is_hardware());
        assert!(!lazy_ctl.watchdog().is_background_petting_paused());

        let exec = ProbePauseCheckExecutor {
            controller: &lazy_ctl,
            paused_during_probe: std::sync::atomic::AtomicBool::new(false),
        };
        let out = lazy_ctl.execute_guarded(
            &SysAdminTool::WriteSysctl {
                key: "net.ipv4.ip_forward".into(),
                value: "1".into(),
            },
            &exec,
            false,
        );
        assert!(matches!(out, GuardedExecutionOutcome::Executed(r) if r.ok));
        assert!(exec.paused_during_probe.load(Ordering::SeqCst));
        assert!(!lazy_ctl.watchdog().is_background_petting_paused());
    }
}

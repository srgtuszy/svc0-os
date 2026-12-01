//! Non-blocking `epoll` kernel event monitor (`/dev/kmsg`, PSI, uevent), 3-tier safety
//! gate, and `/dev/watchdog` dead-man's-switch rollback controller (`crates/kernel-reflex`).
//! Owned by `worker-reflex` during Phase 1 sprints.

pub mod epoll_monitor;
pub mod watchdog;

use abi_contract::{
    resolve_foreach_plan, GuardedExecutionOutcome, KernelEvent, ReflexController, SysAdminTool,
    SyscallExecutor, ToolSafetyClass,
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
            SysAdminTool::BleUnpairDevice { bdaddr } => {
                format!(
                    "Confirm unpairing BLE device '{bdaddr}' and purging stored LTK/IRK bond keys? [y/N]"
                )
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

        if let SysAdminTool::ForEach(spec) = tool {
            if spec.safety == ToolSafetyClass::Destructive {
                match resolve_foreach_plan(executor, spec) {
                    Ok(plan) => {
                        if plan.bound_tools.is_empty() {
                            return GuardedExecutionOutcome::Executed(executor.execute(tool));
                        }
                        if !confirmed_destructive {
                            let labels: Vec<&str> = plan
                                .bound_tools
                                .iter()
                                .take(8)
                                .map(|(it, _)| it.label.as_str())
                                .collect();
                            let prompt = format!(
                                "Confirm {} across {} matched item(s) in '{}' [{}]? [y/N]",
                                spec.format_do_pythonic(),
                                plan.bound_tools.len(),
                                spec.source,
                                labels.join(", ")
                            );
                            return GuardedExecutionOutcome::ConfirmationRequired {
                                tool: tool.clone(),
                                prompt,
                            };
                        }
                        return GuardedExecutionOutcome::Executed(executor.execute(tool));
                    }
                    Err(_) => {
                        // Fall back to standard destructive confirmation if executor lacks live preview
                    }
                }
            }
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
    use abi_contract::{
        BleAddrType, BleAdvPreset, BleGattPermission, BleIoCapability, BleScMode, BleSecurityLevel,
        BleSensorTelemetry, ProcessSummary, RebootMode, SignalKind, StateSnapshot, ToolOutput,
        ToolResult,
    };
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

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
                SysAdminTool::BleConfigureAdapter { .. } => {
                    Ok(Some(StateSnapshot::BleAdapterConfig {
                        previous_json: r#"{"powered":true}"#.into(),
                    }))
                }
                SysAdminTool::BleConfigureAdvertising { instance, .. } => {
                    Ok(Some(StateSnapshot::BleAdvertising {
                        instance: instance.unwrap_or(1),
                        previous_json: None,
                    }))
                }
                SysAdminTool::BlePairDevice { bdaddr, .. } => Ok(Some(StateSnapshot::BleBond {
                    bdaddr: bdaddr.clone(),
                    previous_bonds_json: None,
                    had_bond: false,
                })),
                SysAdminTool::BleGattWrite {
                    bdaddr,
                    target,
                    addr_type,
                    security,
                    ..
                } => Ok(Some(StateSnapshot::BleGattCharacteristic {
                    bdaddr: bdaddr.clone(),
                    addr_type: addr_type.unwrap_or(BleAddrType::Public),
                    security: security.unwrap_or(BleSecurityLevel::Low),
                    target: target.clone(),
                    previous_value_hex: Some("00".into()),
                })),
                SysAdminTool::BleConfigureGattServer { .. } => {
                    Ok(Some(StateSnapshot::BleLocalGattTable {
                        previous_json: r#"{"enabled":false}"#.into(),
                    }))
                }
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
                    age_sec: 0,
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

    #[test]
    fn ble_unpair_requires_confirmation_with_ltk_irk_warning_and_executes_when_confirmed() {
        let controller = EpollReflexController::with_software_watchdog(10)
            .with_settle_delay(Duration::ZERO);
        let exec = MockExecutor::new(true, Ok(()));
        let tool = SysAdminTool::BleUnpairDevice {
            bdaddr: "AA:BB:CC:DD:EE:FF".into(),
        };

        let unconfirmed = controller.execute_guarded(&tool, &exec, false);
        match unconfirmed {
            GuardedExecutionOutcome::ConfirmationRequired {
                tool: returned_tool,
                prompt,
            } => {
                assert_eq!(returned_tool, tool);
                assert_eq!(
                    prompt,
                    "Confirm unpairing BLE device 'AA:BB:CC:DD:EE:FF' and purging stored LTK/IRK bond keys? [y/N]"
                );
            }
            other => panic!("expected ConfirmationRequired, got {other:?}"),
        }
        assert_eq!(exec.exec_calls.load(Ordering::SeqCst), 0);
        assert_eq!(exec.snapshot_calls.load(Ordering::SeqCst), 0);

        let confirmed = controller.execute_guarded(&tool, &exec, true);
        assert!(matches!(confirmed, GuardedExecutionOutcome::Executed(r) if r.ok));
        assert_eq!(exec.exec_calls.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn invalid_ble_parameters_rejected_before_snapshot_or_execute() {
        let controller = EpollReflexController::with_software_watchdog(10)
            .with_settle_delay(Duration::ZERO);
        let exec = MockExecutor::new(true, Ok(()));

        let invalid_tools = [
            SysAdminTool::BleUnpairDevice {
                bdaddr: "invalid-mac".into(),
            },
            SysAdminTool::BlePairDevice {
                bdaddr: "AA:BB:CC:DD:EE".into(),
                addr_type: Some(BleAddrType::Public),
                security: Some(BleSecurityLevel::High),
                passkey: None,
            },
            SysAdminTool::BleConfigureAdvertising {
                enabled: true,
                instance: Some(1),
                preset: Some(BleAdvPreset::Custom),
                // Declared AD element length=0x05 exceeds remaining 3 bytes.
                raw_adv_hex: Some("05094142".into()),
                raw_scan_rsp_hex: None,
                beacon_target: None,
                interval_ms: None,
                tx_power_dbm: None,
                connectable: None,
                raw_unchecked: Some(false),
            },
            SysAdminTool::BleConfigureAdapter {
                powered: Some(true),
                name: None,
                connectable: None,
                bondable: None,
                sc_mode: None,
                io_cap: None,
                privacy: None,
                passkey: Some(1_000_000),
            },
            SysAdminTool::BleGattWrite {
                bdaddr: "AA:BB:CC:DD:EE:FF".into(),
                target: "180f".into(),
                value_hex: "abc".into(),
                with_response: None,
                addr_type: None,
                security: None,
            },
            SysAdminTool::BleConfigureGattServer {
                enabled: true,
                profile: None,
                service_uuid: None,
                char_uuid: None,
                value_hex: None,
                permissions: None,
                security: None,
            },
        ];

        for tool in &invalid_tools {
            let out = controller.execute_guarded(tool, &exec, true);
            assert!(
                matches!(out, GuardedExecutionOutcome::Rejected(_)),
                "expected Rejected for {tool:?}, got {out:?}"
            );
        }
        assert_eq!(exec.snapshot_calls.load(Ordering::SeqCst), 0);
        assert_eq!(exec.exec_calls.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn reversible_ble_tools_pause_watchdog_petting_and_auto_rollback_on_probe_failure() {
        struct BleRollbackExecutor<'a> {
            controller: &'a EpollReflexController,
            paused_during_probe: AtomicBool,
            probe_should_fail: AtomicBool,
            snapshot_calls: AtomicUsize,
            exec_calls: AtomicUsize,
            probe_calls: AtomicUsize,
            restore_calls: AtomicUsize,
            last_restored: Mutex<Option<StateSnapshot>>,
        }

        impl SyscallExecutor for BleRollbackExecutor<'_> {
            fn execute(&self, tool: &SysAdminTool) -> ToolResult {
                self.exec_calls.fetch_add(1, Ordering::SeqCst);
                ToolResult::success(
                    tool,
                    15,
                    ToolOutput::Mutated {
                        summary: format!("executed {}", tool.name()),
                    },
                )
            }

            fn snapshot_before(&self, tool: &SysAdminTool) -> Result<Option<StateSnapshot>, String> {
                self.snapshot_calls.fetch_add(1, Ordering::SeqCst);
                match tool {
                    SysAdminTool::BleConfigureAdvertising { instance, .. } => {
                        Ok(Some(StateSnapshot::BleAdvertising {
                            instance: instance.unwrap_or(1),
                            previous_json: None,
                        }))
                    }
                    SysAdminTool::BleConfigureAdapter { .. } => {
                        Ok(Some(StateSnapshot::BleAdapterConfig {
                            previous_json: r#"{"powered":true}"#.into(),
                        }))
                    }
                    SysAdminTool::BlePairDevice { bdaddr, .. } => Ok(Some(StateSnapshot::BleBond {
                        bdaddr: bdaddr.clone(),
                        previous_bonds_json: None,
                        had_bond: false,
                    })),
                    SysAdminTool::BleGattWrite {
                        bdaddr,
                        target,
                        addr_type,
                        security,
                        ..
                    } => Ok(Some(StateSnapshot::BleGattCharacteristic {
                        bdaddr: bdaddr.clone(),
                        addr_type: addr_type.unwrap_or(BleAddrType::Public),
                        security: security.unwrap_or(BleSecurityLevel::Medium),
                        target: target.clone(),
                        previous_value_hex: Some("01".into()),
                    })),
                    SysAdminTool::BleConfigureGattServer { .. } => {
                        Ok(Some(StateSnapshot::BleLocalGattTable {
                            previous_json: r#"{"enabled":false}"#.into(),
                        }))
                    }
                    other => Err(format!("unexpected snapshot request for {other:?}")),
                }
            }

            fn restore_snapshot(&self, snapshot: &StateSnapshot) -> Result<String, String> {
                self.restore_calls.fetch_add(1, Ordering::SeqCst);
                if let Ok(mut guard) = self.last_restored.lock() {
                    *guard = Some(snapshot.clone());
                }
                Ok(format!("restored {snapshot:?}"))
            }

            fn health_probe(&self, _snapshot: &StateSnapshot) -> Result<(), String> {
                self.probe_calls.fetch_add(1, Ordering::SeqCst);
                let paused = self.controller.watchdog().is_background_petting_paused();
                self.paused_during_probe.store(paused, Ordering::SeqCst);
                if self.probe_should_fail.load(Ordering::SeqCst) {
                    Err("ble controller health probe failed".into())
                } else {
                    Ok(())
                }
            }

            fn describe_pid(&self, _pid: u32) -> Option<ProcessSummary> {
                None
            }
        }

        let reversible_ble_tools = [
            SysAdminTool::BleConfigureAdvertising {
                enabled: true,
                instance: Some(1),
                preset: Some(BleAdvPreset::BthomeTelemetry),
                raw_adv_hex: None,
                raw_scan_rsp_hex: None,
                beacon_target: None,
                interval_ms: Some(1000),
                tx_power_dbm: Some(0),
                connectable: Some(false),
                raw_unchecked: None,
            },
            SysAdminTool::BleConfigureAdapter {
                powered: Some(true),
                name: Some("svc0-ble".into()),
                connectable: Some(true),
                bondable: Some(true),
                sc_mode: Some(BleScMode::Only),
                io_cap: Some(BleIoCapability::DisplayYesNo),
                privacy: Some(true),
                passkey: Some(123456),
            },
            SysAdminTool::BlePairDevice {
                bdaddr: "11:22:33:44:55:66".into(),
                addr_type: Some(BleAddrType::Random),
                security: Some(BleSecurityLevel::Fips),
                passkey: Some(654321),
            },
            SysAdminTool::BleGattWrite {
                bdaddr: "11:22:33:44:55:66".into(),
                target: "181a".into(),
                value_hex: "deadbeef".into(),
                with_response: Some(true),
                addr_type: Some(BleAddrType::Public),
                security: Some(BleSecurityLevel::Medium),
            },
            SysAdminTool::BleConfigureGattServer {
                enabled: true,
                profile: Some("env_telemetry".into()),
                service_uuid: None,
                char_uuid: None,
                value_hex: None,
                permissions: Some(BleGattPermission::ReadNotify),
                security: Some(BleSecurityLevel::High),
            },
        ];

        for tool in &reversible_ble_tools {
            let controller = EpollReflexController::with_software_watchdog(10)
                .with_settle_delay(Duration::ZERO);
            let mut rx = controller.subscribe();
            let exec = BleRollbackExecutor {
                controller: &controller,
                paused_during_probe: AtomicBool::new(false),
                probe_should_fail: AtomicBool::new(true),
                snapshot_calls: AtomicUsize::new(0),
                exec_calls: AtomicUsize::new(0),
                probe_calls: AtomicUsize::new(0),
                restore_calls: AtomicUsize::new(0),
                last_restored: Mutex::new(None),
            };

            let outcome = controller.execute_guarded(tool, &exec, false);
            match outcome {
                GuardedExecutionOutcome::RolledBack {
                    attempted,
                    probe_error,
                    restored_summary,
                } => {
                    assert!(attempted.ok);
                    assert_eq!(probe_error, "ble controller health probe failed");
                    assert!(restored_summary.starts_with("restored "));
                }
                other => panic!("expected RolledBack for {}, got {other:?}", tool.name()),
            }

            assert!(
                exec.paused_during_probe.load(Ordering::SeqCst),
                "watchdog background petting must be paused during health_probe for {}",
                tool.name()
            );
            assert!(!controller.watchdog().is_background_petting_paused());
            assert_eq!(exec.snapshot_calls.load(Ordering::SeqCst), 1);
            assert_eq!(exec.exec_calls.load(Ordering::SeqCst), 1);
            assert_eq!(exec.probe_calls.load(Ordering::SeqCst), 1);
            assert_eq!(exec.restore_calls.load(Ordering::SeqCst), 1);
            assert!(exec.last_restored.lock().unwrap().is_some());
            assert_eq!(controller.watchdog().pet_count(), 2);

            let ev = rx.try_recv().expect("RollbackTriggered broadcast");
            match &ev {
                KernelEvent::RollbackTriggered {
                    tool_name,
                    reason,
                    restored_summary,
                } => {
                    assert_eq!(tool_name, tool.name());
                    assert_eq!(reason, "ble controller health probe failed");
                    assert!(restored_summary.starts_with("restored "));
                }
                other => panic!("expected RollbackTriggered, got {other:?}"),
            }
            assert_eq!(controller.recent_events(5), vec![ev]);
        }
    }

    #[test]
    fn external_ble_events_broadcast_and_store_in_event_hub() {
        let controller = EpollReflexController::with_software_watchdog(10);
        let mut rx = controller.subscribe();

        let ble_events = vec![
            KernelEvent::BleAdvertisement {
                bdaddr: "A4:C1:38:01:02:03".into(),
                rssi_dbm: -54,
                name: Some("ATC_010203".into()),
                adv_hex: "0201060b16d2fc4002c4090164".into(),
                sensor: Some(BleSensorTelemetry {
                    format: "bthome_v2".into(),
                    temperature_c: Some(25.0),
                    humidity_pct: None,
                    pressure_hpa: None,
                    battery_pct: Some(100),
                    voltage_mv: None,
                    illuminance_lux: None,
                    motion: None,
                    contact_open: None,
                    button_event: None,
                    extra: None,
                }),
            },
            KernelEvent::BleGattNotification {
                bdaddr: "A4:C1:38:01:02:03".into(),
                uuid: "2a6e".into(),
                handle: 0x0012,
                value_hex: "c409".into(),
            },
            KernelEvent::BleGattWrite {
                peer_bdaddr: "12:34:56:78:9A:BC".into(),
                uuid: "6e400002-b5a3-f393-e0a9-e50e24dcca9e".into(),
                value_hex: "68656c6c6f".into(),
            },
            KernelEvent::BlePairingEvent {
                bdaddr: "12:34:56:78:9A:BC".into(),
                authenticated: true,
                status: "bonded_sc_mitm".into(),
            },
        ];

        for ev in &ble_events {
            controller.push_synthetic_or_external_event(ev.clone());
        }

        for expected in &ble_events {
            let received = rx.try_recv().expect("BLE event broadcast received");
            assert_eq!(&received, expected);
        }
        assert_eq!(controller.recent_events(10), ble_events);
    }

    #[test]
    fn foreach_zero_match_short_circuits_and_batch_gate_skips_protected_items() {
        use abi_contract::{
            execute_foreach_on_executor, FilterOp, ForEachAction, ForEachSpec, IterableItem,
            PluginCall, PluginValue,
        };
        use std::collections::BTreeMap;

        struct IterableMockExec {
            items: Vec<IterableItem>,
            killed: Mutex<Vec<u32>>,
        }

        impl SyscallExecutor for IterableMockExec {
            fn execute(&self, tool: &SysAdminTool) -> ToolResult {
                match tool {
                    SysAdminTool::ForEach(spec) => match execute_foreach_on_executor(self, spec) {
                        Ok(out) => ToolResult::success(tool, 5, out),
                        Err(e) => ToolResult::failure(tool, 5, e),
                    },
                    SysAdminTool::KillProcess { pid, signal } => {
                        self.killed.lock().unwrap().push(*pid);
                        ToolResult::success(
                            tool,
                            3,
                            ToolOutput::Mutated {
                                summary: format!("sent {signal:?} to {pid}"),
                            },
                        )
                    }
                    _ => ToolResult::failure(tool, 1, "unexpected tool"),
                }
            }

            fn snapshot_before(&self, _tool: &SysAdminTool) -> Result<Option<StateSnapshot>, String> {
                Ok(None)
            }

            fn restore_snapshot(&self, _snapshot: &StateSnapshot) -> Result<String, String> {
                Ok("restored".into())
            }

            fn health_probe(&self, _snapshot: &StateSnapshot) -> Result<(), String> {
                Ok(())
            }

            fn describe_pid(&self, _pid: u32) -> Option<ProcessSummary> {
                None
            }

            fn collect_iterable_items(&self, source: &str) -> Result<Vec<IterableItem>, String> {
                assert_eq!(source, "processes");
                Ok(self.items.clone())
            }

            fn bind_foreach_call(
                &self,
                source: &str,
                plugin: &str,
                unbound_args: &BTreeMap<String, PluginValue>,
                item_id: PluginValue,
            ) -> Result<SysAdminTool, String> {
                assert_eq!(source, "processes");
                let mut args = unbound_args.clone();
                args.insert("pid".into(), item_id);
                SysAdminTool::from_plugin_call(
                    &PluginCall {
                        name: plugin.to_string(),
                        args,
                    },
                    None,
                )
            }
        }

        let exec = IterableMockExec {
            items: vec![
                IterableItem {
                    id: "1".into(),
                    id_is_int: true,
                    label: "init(pid=1)".into(),
                    fields: BTreeMap::from([
                        ("name".into(), PluginValue::Str("init".into())),
                        ("pid".into(), PluginValue::Uint(1)),
                        ("ppid".into(), PluginValue::Uint(0)),
                        ("rss_kib".into(), PluginValue::Uint(8192)),
                        ("state".into(), PluginValue::Str("S".into())),
                    ]),
                    protected_from_mutation: true,
                },
                IterableItem {
                    id: "2".into(),
                    id_is_int: true,
                    label: "gemma-worker(pid=2)".into(),
                    fields: BTreeMap::from([
                        ("name".into(), PluginValue::Str("gemma-worker".into())),
                        ("pid".into(), PluginValue::Uint(2)),
                        ("ppid".into(), PluginValue::Uint(1)),
                        ("rss_kib".into(), PluginValue::Uint(104856)),
                        ("state".into(), PluginValue::Str("S".into())),
                    ]),
                    protected_from_mutation: true,
                },
                IterableItem {
                    id: "2718".into(),
                    id_is_int: true,
                    label: "nginx-worker(pid=2718)".into(),
                    fields: BTreeMap::from([
                        ("name".into(), PluginValue::Str("nginx-worker".into())),
                        ("pid".into(), PluginValue::Uint(2718)),
                        ("ppid".into(), PluginValue::Uint(1)),
                        ("rss_kib".into(), PluginValue::Uint(49152)),
                        ("state".into(), PluginValue::Str("S".into())),
                    ]),
                    protected_from_mutation: false,
                },
                IterableItem {
                    id: "3141".into(),
                    id_is_int: true,
                    label: "python-worker(pid=3141)".into(),
                    fields: BTreeMap::from([
                        ("name".into(), PluginValue::Str("python-worker".into())),
                        ("pid".into(), PluginValue::Uint(3141)),
                        ("ppid".into(), PluginValue::Uint(1)),
                        ("rss_kib".into(), PluginValue::Uint(32768)),
                        ("state".into(), PluginValue::Str("R".into())),
                    ]),
                    protected_from_mutation: false,
                },
            ],
            killed: Mutex::new(Vec::new()),
        };

        let controller = EpollReflexController::with_software_watchdog(10);

        // 0-match destructive for_each executes immediately without prompting [y/N]
        let zero_tool = SysAdminTool::ForEach(ForEachSpec {
            source: "processes".into(),
            field: "name".into(),
            op: FilterOp::Prefix,
            val: "nonexistent".into(),
            action: ForEachAction::Call {
                plugin: "kill_process".into(),
                args: BTreeMap::from([("signal".into(), PluginValue::Str("SIGTERM".into()))]),
            },
            safety: ToolSafetyClass::Destructive,
        });
        match controller.execute_guarded(&zero_tool, &exec, false) {
            GuardedExecutionOutcome::Executed(res) => {
                assert!(res.ok);
                assert!(res.concise_summary().contains("0 actionable item(s)"));
            }
            other => panic!("expected immediate Executed on 0-match, got {other:?}"),
        }
        assert!(exec.killed.lock().unwrap().is_empty());

        // suffix="-worker" matches gemma-worker, nginx-worker, python-worker,
        // skips gemma-worker, and prompts once for the 2 actionable workers!
        let worker_tool = SysAdminTool::ForEach(ForEachSpec {
            source: "processes".into(),
            field: "name".into(),
            op: FilterOp::Suffix,
            val: "-worker".into(),
            action: ForEachAction::Call {
                plugin: "kill_process".into(),
                args: BTreeMap::from([("signal".into(), PluginValue::Str("SIGTERM".into()))]),
            },
            safety: ToolSafetyClass::Destructive,
        });
        match controller.execute_guarded(&worker_tool, &exec, false) {
            GuardedExecutionOutcome::ConfirmationRequired { prompt, .. } => {
                assert!(prompt.contains("2 matched item(s)"));
                assert!(prompt.contains("nginx-worker(pid=2718)"));
                assert!(prompt.contains("python-worker(pid=3141)"));
                assert!(!prompt.contains("gemma-worker"));
            }
            other => panic!("expected ConfirmationRequired, got {other:?}"),
        }
        assert!(exec.killed.lock().unwrap().is_empty());

        match controller.execute_guarded(&worker_tool, &exec, true) {
            GuardedExecutionOutcome::Executed(res) => {
                assert!(res.ok);
                assert!(res.concise_summary().contains("skipped 1 protected [gemma-worker(pid=2)]"));
            }
            other => panic!("expected Executed after confirm, got {other:?}"),
        }
        assert_eq!(*exec.killed.lock().unwrap(), vec![2718, 3141]);
    }
}

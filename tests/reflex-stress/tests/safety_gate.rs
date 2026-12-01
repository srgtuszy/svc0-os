//! Adversarial 3-tier safety gate + rollback checks against a recording mock executor.

use abi_contract::{
    CpuGovernor, GuardedExecutionOutcome, KernelEvent, ProcessSummary, RebootMode,
    ReflexController, SignalKind, StateSnapshot, SysAdminTool, SyscallExecutor, ToolOutput,
    ToolResult,
};
use kernel_reflex::epoll_monitor::{EventHub, EVENT_RING_CAPACITY};
use kernel_reflex::EpollReflexController;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

#[derive(Default)]
struct Mock {
    log: Mutex<Vec<&'static str>>,
    exec_ok: bool,
    snapshot: Option<Result<Option<StateSnapshot>, String>>,
    probe: Option<Result<(), String>>,
    restore: Option<Result<String, String>>,
}

impl Mock {
    fn calls(&self) -> Vec<&'static str> {
        self.log.lock().unwrap().clone()
    }
    fn rec(&self, s: &'static str) {
        self.log.lock().unwrap().push(s);
    }
}

fn net_snap() -> StateSnapshot {
    StateSnapshot::NetInterface {
        iface: "eth0".into(),
        was_up: true,
        mtu: 1500,
        ipv4_addrs: vec!["10.0.2.15/24".into()],
    }
}

impl SyscallExecutor for Mock {
    fn execute(&self, tool: &SysAdminTool) -> ToolResult {
        self.rec("execute");
        if self.exec_ok {
            ToolResult::success(tool, 1, ToolOutput::Mutated { summary: "ok".into() })
        } else {
            ToolResult::failure(tool, 1, "boom")
        }
    }
    fn snapshot_before(&self, _t: &SysAdminTool) -> Result<Option<StateSnapshot>, String> {
        self.rec("snapshot");
        self.snapshot.clone().unwrap_or(Ok(Some(net_snap())))
    }
    fn restore_snapshot(&self, _s: &StateSnapshot) -> Result<String, String> {
        self.rec("restore");
        self.restore.clone().unwrap_or(Ok("restored".into()))
    }
    fn health_probe(&self, _s: &StateSnapshot) -> Result<(), String> {
        self.rec("probe");
        self.probe.clone().unwrap_or(Ok(()))
    }
    fn describe_pid(&self, pid: u32) -> Option<ProcessSummary> {
        self.rec("describe");
        Some(ProcessSummary {
            pid,
            ppid: 1,
            state: 'S',
            rss_kib: 1,
            threads: 1,
            name: "victim".into(),
            age_sec: 0,
        })
    }
}

fn ctl() -> EpollReflexController {
    EpollReflexController::with_software_watchdog(10).with_settle_delay(Duration::ZERO)
}

fn link_down() -> SysAdminTool {
    SysAdminTool::SetLinkState {
        iface: "eth0".into(),
        up: false,
        mtu: None,
    }
}

#[test]
fn invalid_reversible_tools_are_rejected_before_any_side_effect() {
    let c = ctl();
    let bad = [
        SysAdminTool::WriteSysctl {
            key: "../../etc/passwd".into(),
            value: "x".into(),
        },
        SysAdminTool::WriteSysctl {
            key: "/proc/sys/vm/swappiness".into(),
            value: "1".into(),
        },
        SysAdminTool::SetLinkState {
            iface: "eth0".into(),
            up: true,
            mtu: Some(67),
        },
        SysAdminTool::SetLinkState {
            iface: "../eth0".into(),
            up: true,
            mtu: None,
        },
        SysAdminTool::SetLinkState {
            iface: String::new(),
            up: true,
            mtu: None,
        },
    ];
    for tool in bad {
        let m = Mock {
            exec_ok: true,
            ..Default::default()
        };
        let out = c.execute_guarded(&tool, &m, true);
        assert!(matches!(out, GuardedExecutionOutcome::Rejected(_)), "{tool:?} -> {out:?}");
        assert!(m.calls().is_empty(), "{tool:?} touched executor: {:?}", m.calls());
    }
    assert_eq!(c.watchdog().pet_count(), 0);
}

#[test]
fn protected_pids_rejected_even_when_confirmed() {
    let c = ctl();
    for pid in [0u32, 1] {
        for signal in [SignalKind::SIGTERM, SignalKind::SIGKILL] {
            let m = Mock::default();
            let out = c.execute_guarded(&SysAdminTool::KillProcess { pid, signal }, &m, true);
            assert!(matches!(out, GuardedExecutionOutcome::Rejected(_)));
            assert!(m.calls().is_empty());
        }
    }
}

#[test]
fn unconfirmed_destructive_never_executes_or_snapshots() {
    let c = ctl();
    let m = Mock::default();
    for tool in [
        SysAdminTool::KillProcess {
            pid: 999,
            signal: SignalKind::SIGKILL,
        },
        SysAdminTool::SystemReboot {
            mode: RebootMode::PowerOff,
        },
    ] {
        match c.execute_guarded(&tool, &m, false) {
            GuardedExecutionOutcome::ConfirmationRequired { tool: t, prompt } => {
                assert_eq!(t, tool);
                assert!(prompt.contains("[y/N]"));
            }
            other => panic!("expected confirmation, got {other:?}"),
        }
    }
    let calls = m.calls();
    assert!(!calls.contains(&"execute") && !calls.contains(&"snapshot"), "{calls:?}");
}

#[test]
fn readonly_ignores_confirmation_flag_and_never_snapshots() {
    let c = ctl();
    for confirmed in [false, true] {
        let m = Mock {
            exec_ok: true,
            ..Default::default()
        };
        let out = c.execute_guarded(&SysAdminTool::ListProcesses { limit: Some(500) }, &m, confirmed);
        assert!(matches!(out, GuardedExecutionOutcome::Executed(ref r) if r.ok));
        assert_eq!(m.calls(), vec!["execute"]);
    }
}

#[test]
fn snapshot_failure_blocks_mutation() {
    let c = ctl();
    let m = Mock {
        exec_ok: true,
        snapshot: Some(Err("netlink EPERM".into())),
        ..Default::default()
    };
    let out = c.execute_guarded(&link_down(), &m, false);
    assert!(matches!(out, GuardedExecutionOutcome::Rejected(ref s) if s.contains("netlink EPERM")));
    assert_eq!(m.calls(), vec!["snapshot"]);
}

#[test]
fn reversible_call_order_is_snapshot_execute_probe_restore() {
    let c = ctl();
    let mut rx = c.subscribe();
    let m = Mock {
        exec_ok: true,
        probe: Some(Err("no carrier".into())),
        ..Default::default()
    };
    let out = c.execute_guarded(&link_down(), &m, false);
    assert!(matches!(out, GuardedExecutionOutcome::RolledBack { .. }), "{out:?}");
    assert_eq!(m.calls(), vec!["snapshot", "execute", "probe", "restore"]);
    assert!(matches!(rx.try_recv(), Ok(KernelEvent::RollbackTriggered { .. })));
}

#[test]
fn failed_restore_is_reported_not_swallowed() {
    let c = ctl();
    let mut rx = c.subscribe();
    let m = Mock {
        exec_ok: true,
        probe: Some(Err("probe timeout".into())),
        restore: Some(Err("RTM_NEWLINK EBUSY".into())),
        ..Default::default()
    };
    match c.execute_guarded(&link_down(), &m, false) {
        GuardedExecutionOutcome::RolledBack {
            probe_error,
            restored_summary,
            ..
        } => {
            assert_eq!(probe_error, "probe timeout");
            assert!(restored_summary.contains("RTM_NEWLINK EBUSY"), "{restored_summary}");
            assert!(restored_summary.contains("fail"), "{restored_summary}");
        }
        other => panic!("expected RolledBack, got {other:?}"),
    }
    match rx.try_recv() {
        Ok(KernelEvent::RollbackTriggered {
            restored_summary, ..
        }) => assert!(restored_summary.contains("RTM_NEWLINK EBUSY")),
        other => panic!("expected RollbackTriggered broadcast, got {other:?}"),
    }
}

#[test]
fn reversible_without_snapshot_executes_without_probe() {
    let c = ctl();
    let m = Mock {
        exec_ok: true,
        snapshot: Some(Ok(None)),
        probe: Some(Err("must not be called".into())),
        ..Default::default()
    };
    let out = c.execute_guarded(
        &SysAdminTool::SetCpuGovernor {
            governor: CpuGovernor::Powersave,
        },
        &m,
        false,
    );
    assert!(matches!(out, GuardedExecutionOutcome::Executed(ref r) if r.ok));
    assert_eq!(m.calls(), vec!["snapshot", "execute"]);
}

#[test]
fn settle_delay_is_honoured_before_probe() {
    let c = EpollReflexController::with_software_watchdog(10)
        .with_settle_delay(Duration::from_millis(120));
    let m = Mock {
        exec_ok: true,
        ..Default::default()
    };
    let t = Instant::now();
    let out = c.execute_guarded(&link_down(), &m, false);
    assert!(matches!(out, GuardedExecutionOutcome::Executed(_)));
    assert!(t.elapsed() >= Duration::from_millis(120), "{:?}", t.elapsed());
}

#[test]
fn disarmed_watchdog_reports_error_and_is_idempotent() {
    let c = ctl();
    c.pet_watchdog().expect("software pet ok");
    c.disarm_magic_close().expect("disarm");
    c.disarm_magic_close().expect("disarm idempotent");
    assert!(c.pet_watchdog().is_err());
    assert!(c.watchdog().is_disarmed());
    // Out-of-range timeouts must error rather than panic or wrap.
    let c2 = ctl();
    assert!(c2.watchdog().set_timeout(u32::MAX).is_err());
}

#[test]
fn event_hub_concurrent_producers_respect_cap_without_deadlock() {
    let hub = Arc::new(EventHub::new());
    let _slow_rx = hub.subscribe(); // never drained: senders must not block
    let mut handles = Vec::new();
    for t in 0..8u64 {
        let h = Arc::clone(&hub);
        handles.push(std::thread::spawn(move || {
            for i in 0..2_000u64 {
                h.push(KernelEvent::KernelLogAlert {
                    level: 3,
                    seq: t * 10_000 + i,
                    message: String::new(),
                });
                if i % 97 == 0 {
                    let _ = h.recent(usize::MAX);
                }
            }
        }));
    }
    let deadline = Instant::now() + Duration::from_secs(20);
    for h in handles {
        h.join().unwrap();
    }
    assert!(Instant::now() < deadline, "producers took too long (contention/deadlock)");
    assert_eq!(hub.recent(usize::MAX).len(), EVENT_RING_CAPACITY);
}

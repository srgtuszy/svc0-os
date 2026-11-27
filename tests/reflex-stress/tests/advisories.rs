//! Regression checks for the #17 advisories: lazy watchdog open, probe-time pet pause,
//! and CPU-vs-memory PSI thresholds.

use abi_contract::{
    GuardedExecutionOutcome, ProcessSummary, PsiResource, ReflexController, StateSnapshot,
    SysAdminTool, SyscallExecutor, ToolOutput, ToolResult,
};
use kernel_reflex::epoll_monitor::{PsiSample, PsiTracker, CPU_PSI_SOME_AVG10_THRESHOLD};
use kernel_reflex::EpollReflexController;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

struct ProbeExec<'a> {
    ctl: &'a EpollReflexController,
    paused_seen: AtomicBool,
    mode: u8, // 0 = ok, 1 = err, 2 = panic
}

impl SyscallExecutor for ProbeExec<'_> {
    fn execute(&self, t: &SysAdminTool) -> ToolResult {
        ToolResult::success(t, 1, ToolOutput::Mutated { summary: "ok".into() })
    }
    fn snapshot_before(&self, _t: &SysAdminTool) -> Result<Option<StateSnapshot>, String> {
        Ok(Some(StateSnapshot::Sysctl { key: "vm.swappiness".into(), previous_value: "60".into() }))
    }
    fn restore_snapshot(&self, _s: &StateSnapshot) -> Result<String, String> {
        // Restore must not run with background petting still paused by the probe.
        assert!(!self.ctl.watchdog().is_background_petting_paused(), "pet pause leaked into restore");
        Ok("restored".into())
    }
    fn health_probe(&self, _s: &StateSnapshot) -> Result<(), String> {
        self.paused_seen.store(self.ctl.watchdog().is_background_petting_paused(), Ordering::SeqCst);
        match self.mode {
            0 => Ok(()),
            1 => Err("probe failed".into()),
            _ => panic!("probe panicked"),
        }
    }
    fn describe_pid(&self, _p: u32) -> Option<ProcessSummary> {
        None
    }
}

fn sysctl_tool() -> SysAdminTool {
    SysAdminTool::WriteSysctl { key: "vm.swappiness".into(), value: "10".into() }
}

#[test]
fn new_does_not_arm_hardware_watchdog_before_monitors_start() {
    let c = EpollReflexController::new();
    assert!(!c.watchdog().is_hardware(), "new() must not open /dev/watchdog");
    assert!(c.last_monitor_error().is_none());
}

#[test]
fn pet_pause_is_scoped_to_probe_on_success_failure_and_panic() {
    for mode in [0u8, 1, 2] {
        let c = EpollReflexController::with_software_watchdog(10).with_settle_delay(Duration::from_millis(20));
        let ex = ProbeExec { ctl: &c, paused_seen: AtomicBool::new(false), mode };
        let res = catch_unwind(AssertUnwindSafe(|| c.execute_guarded(&sysctl_tool(), &ex, false)));
        assert!(ex.paused_seen.load(Ordering::SeqCst), "mode {mode}: petting not paused during probe");
        assert!(!c.watchdog().is_background_petting_paused(), "mode {mode}: pause leaked after return/unwind");
        match (mode, res) {
            (0, Ok(GuardedExecutionOutcome::Executed(r))) => assert!(r.ok),
            (1, Ok(GuardedExecutionOutcome::RolledBack { .. })) => {}
            (2, Err(_)) => {}
            (m, other) => panic!("mode {m}: unexpected {other:?}"),
        }
        // Watchdog stays usable afterwards.
        c.pet_watchdog().expect("pet after probe");
    }
}

#[test]
fn concurrent_probes_keep_pause_until_last_guard_drops() {
    let c = std::sync::Arc::new(
        EpollReflexController::with_software_watchdog(10).with_settle_delay(Duration::from_millis(150)),
    );
    let c2 = c.clone();
    let t = std::thread::spawn(move || {
        let ex = ProbeExec { ctl: &c2, paused_seen: AtomicBool::new(false), mode: 0 };
        c2.execute_guarded(&sysctl_tool(), &ex, false);
    });
    std::thread::sleep(Duration::from_millis(50));
    let fast = EpollReflexController::with_software_watchdog(10);
    drop(fast);
    assert!(c.watchdog().is_background_petting_paused(), "pause must be held during the other thread's settle");
    t.join().unwrap();
    assert!(!c.watchdog().is_background_petting_paused());
}

#[test]
fn cpu_psi_threshold_raised_but_memory_stays_sensitive() {
    let t0 = Instant::now();
    let mut tr = PsiTracker::default();
    let s = |avg: f32, total: u64| PsiSample { some_avg10: avg, full_avg10: 0.0, some_total_us: total };
    // Inference-level CPU pressure (just under the CPU threshold) is quiet.
    assert!(tr.observe_sample(PsiResource::Cpu, s(CPU_PSI_SOME_AVG10_THRESHOLD - 0.01, 0), t0).is_none());
    assert!(tr.observe_sample(PsiResource::Cpu, s(4.0, 200_000), t0).is_none());
    // Memory at 0.5% still alerts.
    assert!(tr.observe_sample(PsiResource::Memory, s(0.5, 0), t0).is_some());
    // CPU at threshold alerts, then is deduplicated for the long CPU cooldown.
    assert!(tr.observe_sample(PsiResource::Cpu, s(CPU_PSI_SOME_AVG10_THRESHOLD, 200_000), t0).is_some());
    assert!(tr
        .observe_sample(PsiResource::Cpu, s(50.0, 200_000), t0 + Duration::from_secs(3))
        .is_none());
}

//! BLE extension of the 3-tier safety gate: `BleUnpairDevice` is Destructive (`[y/N]`, zero side
//! effects until confirmed), all 5 Reversible BLE tools go snapshot -> execute -> probe and are
//! auto-rolled back with the exact `StateSnapshot::Ble*` captured, and ReadOnly BLE tools never
//! snapshot.

use std::sync::Mutex;
use std::time::Duration;

use abi_contract::{
    BleAddrType, BleAdvPreset, BleGattPermission, BleIoCapability, BleScMode, BleSecurityLevel,
    GuardedExecutionOutcome, ProcessSummary, ReflexController, StateSnapshot, SysAdminTool,
    SyscallExecutor, ToolOutput, ToolResult,
};
use kernel_reflex::EpollReflexController;

const PEER: &str = "C0:FF:EE:77:88:99";

#[derive(Default)]
struct BleMock {
    calls: Mutex<Vec<String>>,
    restored: Mutex<Vec<StateSnapshot>>,
    probe_fails: bool,
}

impl BleMock {
    fn calls(&self) -> Vec<String> {
        self.calls.lock().unwrap().clone()
    }
}

fn snapshot_for(tool: &SysAdminTool) -> Option<StateSnapshot> {
    match tool {
        SysAdminTool::BleConfigureAdapter { .. } => Some(StateSnapshot::BleAdapterConfig {
            previous_json: r#"{"name":"svc0-ble"}"#.into(),
        }),
        SysAdminTool::BleConfigureAdvertising { instance, .. } => Some(StateSnapshot::BleAdvertising {
            instance: instance.unwrap_or(1),
            previous_json: None,
        }),
        SysAdminTool::BlePairDevice { bdaddr, .. } => Some(StateSnapshot::BleBond {
            bdaddr: bdaddr.clone(),
            previous_bonds_json: None,
            had_bond: false,
        }),
        SysAdminTool::BleGattWrite { bdaddr, target, .. } => Some(StateSnapshot::BleGattCharacteristic {
            bdaddr: bdaddr.clone(),
            addr_type: BleAddrType::Public,
            security: BleSecurityLevel::Low,
            target: target.clone(),
            previous_value_hex: Some("69646c65".into()),
        }),
        SysAdminTool::BleConfigureGattServer { .. } => Some(StateSnapshot::BleLocalGattTable {
            previous_json: "{}".into(),
        }),
        _ => None,
    }
}

impl SyscallExecutor for BleMock {
    fn execute(&self, tool: &SysAdminTool) -> ToolResult {
        self.calls.lock().unwrap().push(format!("execute:{}", tool.name()));
        ToolResult::success(tool, 1, ToolOutput::Mutated { summary: "ok".into() })
    }
    fn snapshot_before(&self, tool: &SysAdminTool) -> Result<Option<StateSnapshot>, String> {
        self.calls.lock().unwrap().push(format!("snapshot:{}", tool.name()));
        Ok(snapshot_for(tool))
    }
    fn restore_snapshot(&self, s: &StateSnapshot) -> Result<String, String> {
        self.calls.lock().unwrap().push("restore".into());
        self.restored.lock().unwrap().push(s.clone());
        Ok("restored".into())
    }
    fn health_probe(&self, _s: &StateSnapshot) -> Result<(), String> {
        self.calls.lock().unwrap().push("probe".into());
        if self.probe_fails {
            Err("hci0 unreachable after mutation".into())
        } else {
            Ok(())
        }
    }
    fn describe_pid(&self, _pid: u32) -> Option<ProcessSummary> {
        self.calls.lock().unwrap().push("describe".into());
        None
    }
}

fn ctl() -> EpollReflexController {
    EpollReflexController::with_software_watchdog(10).with_settle_delay(Duration::ZERO)
}

fn reversible_tools() -> Vec<SysAdminTool> {
    vec![
        SysAdminTool::BleConfigureAdapter {
            powered: Some(false),
            name: None,
            connectable: None,
            bondable: None,
            sc_mode: Some(BleScMode::Off),
            io_cap: Some(BleIoCapability::NoInputNoOutput),
            privacy: None,
            passkey: None,
        },
        SysAdminTool::BleConfigureAdvertising {
            enabled: true,
            instance: Some(4),
            preset: Some(BleAdvPreset::Ibeacon),
            raw_adv_hex: None,
            raw_scan_rsp_hex: None,
            beacon_target: None,
            interval_ms: None,
            tx_power_dbm: None,
            connectable: None,
            raw_unchecked: None,
        },
        SysAdminTool::BlePairDevice {
            bdaddr: PEER.into(),
            addr_type: None,
            security: Some(BleSecurityLevel::High),
            passkey: None,
        },
        SysAdminTool::BleGattWrite {
            bdaddr: PEER.into(),
            target: "nus_rx".into(),
            value_hex: "00".into(),
            with_response: Some(false),
            addr_type: None,
            security: None,
        },
        SysAdminTool::BleConfigureGattServer {
            enabled: true,
            profile: Some("env_telemetry".into()),
            service_uuid: None,
            char_uuid: None,
            value_hex: None,
            permissions: Some(BleGattPermission::Read),
            security: None,
        },
    ]
}

#[test]
fn ble_unpair_requires_confirmation_and_has_zero_side_effects_until_yes() {
    let c = ctl();
    let tool = SysAdminTool::BleUnpairDevice { bdaddr: PEER.into() };
    let m = BleMock::default();
    match c.execute_guarded(&tool, &m, false) {
        GuardedExecutionOutcome::ConfirmationRequired { tool: t, prompt } => {
            assert_eq!(t, tool);
            assert!(prompt.contains(PEER), "{prompt}");
            assert!(prompt.contains("[y/N]"), "{prompt}");
        }
        other => panic!("unconfirmed unpair must require confirmation, got {other:?}"),
    }
    assert!(
        m.calls().iter().all(|c| !c.starts_with("execute") && !c.starts_with("snapshot")),
        "{:?}",
        m.calls()
    );

    let m2 = BleMock::default();
    let out = c.execute_guarded(&tool, &m2, true);
    assert!(matches!(out, GuardedExecutionOutcome::Executed(ref r) if r.ok), "{out:?}");
    assert_eq!(m2.calls(), vec!["execute:ble_unpair_device".to_string()]);
}

#[test]
fn malformed_ble_targets_are_rejected_even_when_confirmed() {
    let c = ctl();
    let bad = [
        SysAdminTool::BleUnpairDevice { bdaddr: "C0:FF:EE:77:88".into() },
        SysAdminTool::BleUnpairDevice { bdaddr: "/var/lib/svc0/ble/bonds.json".into() },
        SysAdminTool::BleUnpairDevice { bdaddr: "C0:FF:EE:77:88:99\n!reboot".into() },
        SysAdminTool::BlePairDevice {
            bdaddr: PEER.into(),
            addr_type: None,
            security: None,
            passkey: Some(1_000_000),
        },
        SysAdminTool::BleGattWrite {
            bdaddr: PEER.into(),
            target: "nus_rx".into(),
            value_hex: "abc".into(),
            with_response: None,
            addr_type: None,
            security: None,
        },
        SysAdminTool::BleConfigureAdvertising {
            enabled: true,
            instance: Some(1),
            preset: Some(BleAdvPreset::Custom),
            raw_adv_hex: Some("0509ff".into()),
            raw_scan_rsp_hex: None,
            beacon_target: None,
            interval_ms: None,
            tx_power_dbm: None,
            connectable: None,
            raw_unchecked: None,
        },
    ];
    for tool in bad {
        let m = BleMock::default();
        let out = c.execute_guarded(&tool, &m, true);
        assert!(matches!(out, GuardedExecutionOutcome::Rejected(_)), "{tool:?} -> {out:?}");
        assert!(m.calls().is_empty(), "{tool:?} caused side effects {:?}", m.calls());
    }
}

#[test]
fn reversible_ble_tools_snapshot_execute_probe_and_commit_when_healthy() {
    let c = ctl();
    for tool in reversible_tools() {
        let m = BleMock::default();
        let out = c.execute_guarded(&tool, &m, false);
        assert!(matches!(out, GuardedExecutionOutcome::Executed(ref r) if r.ok), "{tool:?} -> {out:?}");
        let calls = m.calls();
        assert_eq!(calls[0], format!("snapshot:{}", tool.name()), "{calls:?}");
        assert_eq!(calls[1], format!("execute:{}", tool.name()), "{calls:?}");
        assert!(calls.contains(&"probe".to_string()), "{calls:?}");
        assert!(!calls.contains(&"restore".to_string()), "{calls:?}");
    }
}

#[test]
fn reversible_ble_tools_auto_roll_back_with_the_captured_snapshot_on_probe_failure() {
    let c = ctl();
    for tool in reversible_tools() {
        let m = BleMock {
            probe_fails: true,
            ..Default::default()
        };
        let out = c.execute_guarded(&tool, &m, false);
        match out {
            GuardedExecutionOutcome::RolledBack { probe_error, .. } => {
                assert!(probe_error.contains("hci0 unreachable"), "{probe_error}");
            }
            other => panic!("{tool:?} must roll back on failed probe, got {other:?}"),
        }
        let restored = m.restored.lock().unwrap().clone();
        assert_eq!(restored, vec![snapshot_for(&tool).unwrap()], "{tool:?}");
        let calls = m.calls();
        let exec_idx = calls.iter().position(|c| c.starts_with("execute")).unwrap();
        let restore_idx = calls.iter().position(|c| c == "restore").unwrap();
        assert!(exec_idx < restore_idx, "{calls:?}");
    }
}

#[test]
fn readonly_ble_tools_never_snapshot_or_probe() {
    let c = ctl();
    for tool in [
        SysAdminTool::BleStatus,
        SysAdminTool::BleScan { duration_ms: Some(500), filter: None, decode_iot: Some(true) },
        SysAdminTool::BleGattInspect { bdaddr: PEER.into(), addr_type: None, security: None },
        SysAdminTool::BleGattRead {
            bdaddr: PEER.into(),
            target: "battery_level".into(),
            addr_type: None,
            security: None,
        },
    ] {
        let m = BleMock::default();
        let out = c.execute_guarded(&tool, &m, false);
        assert!(matches!(out, GuardedExecutionOutcome::Executed(_)), "{out:?}");
        assert_eq!(m.calls(), vec![format!("execute:{}", tool.name())]);
    }
}

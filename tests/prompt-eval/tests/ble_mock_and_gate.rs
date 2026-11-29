//! BLE coverage for the deterministic prompt-eval mock OS: every `SysAdminTool::Ble*` variant
//! executes without panic, every Reversible BLE tool yields one of the 5 `StateSnapshot::Ble*`
//! variants that restores cleanly, and `ble_unpair_device` pauses at the `[y/N]` gate.

use std::collections::{BTreeSet, VecDeque};
use std::sync::{Arc, Mutex};

use abi_contract::{
    AgentDecision, AgentStepOutcome, BleAddrType, BleAdvPreset, BleGattPermission,
    BleIoCapability, BleScMode, BleSecurityLevel, ConversationTurn, KernelEvent,
    LlmConstrainedEngine, LlmInferenceOutcome, ModelRuntimeInfo, StateSnapshot, SysAdminTool,
    SyscallExecutor, ToolOutput, ToolSafetyClass,
};
use svc0_prompt_eval::mock_os::ScenarioMockExecutor;
use svc0_prompt_eval::EvalSessionHarness;

const PEER: &str = "C0:FF:EE:77:88:99";

fn all_ble_tools() -> Vec<SysAdminTool> {
    vec![
        SysAdminTool::BleStatus,
        SysAdminTool::BleConfigureAdapter {
            powered: Some(true),
            name: Some("svc0-edge".into()),
            connectable: Some(true),
            bondable: Some(true),
            sc_mode: Some(BleScMode::Only),
            io_cap: Some(BleIoCapability::DisplayYesNo),
            privacy: Some(true),
            passkey: Some(123_456),
        },
        SysAdminTool::BleScan {
            duration_ms: Some(1_000),
            filter: Some("ATC".into()),
            decode_iot: Some(true),
        },
        SysAdminTool::BleConfigureAdvertising {
            enabled: true,
            instance: Some(2),
            preset: Some(BleAdvPreset::BthomeTelemetry),
            raw_adv_hex: None,
            raw_scan_rsp_hex: None,
            beacon_target: None,
            interval_ms: Some(200),
            tx_power_dbm: Some(0),
            connectable: Some(false),
            raw_unchecked: None,
        },
        SysAdminTool::BlePairDevice {
            bdaddr: PEER.into(),
            addr_type: Some(BleAddrType::Public),
            security: Some(BleSecurityLevel::Fips),
            passkey: Some(654_321),
        },
        SysAdminTool::BleUnpairDevice { bdaddr: PEER.into() },
        SysAdminTool::BleGattInspect {
            bdaddr: PEER.into(),
            addr_type: Some(BleAddrType::Public),
            security: None,
        },
        SysAdminTool::BleGattRead {
            bdaddr: PEER.into(),
            target: "temperature".into(),
            addr_type: None,
            security: None,
        },
        SysAdminTool::BleGattWrite {
            bdaddr: PEER.into(),
            target: "nus_rx".into(),
            value_hex: "70696e67".into(),
            with_response: Some(true),
            addr_type: None,
            security: None,
        },
        SysAdminTool::BleConfigureGattServer {
            enabled: true,
            profile: Some("env_telemetry".into()),
            service_uuid: None,
            char_uuid: None,
            value_hex: None,
            permissions: Some(BleGattPermission::ReadNotify),
            security: Some(BleSecurityLevel::Medium),
        },
    ]
}

#[test]
fn mock_os_executes_all_10_ble_tools_with_expected_safety_classes() {
    let exec = ScenarioMockExecutor::new();
    let tools = all_ble_tools();
    let names: BTreeSet<&str> = tools.iter().map(|t| t.name()).collect();
    assert_eq!(names.len(), 10, "expected 10 distinct BLE tools, got {names:?}");

    for tool in &tools {
        tool.validate().unwrap_or_else(|e| panic!("{} must validate: {e}", tool.name()));
        let res = exec.execute(tool);
        assert!(res.ok, "{} failed in mock: {:?}", tool.name(), res.error);
        let expected = match tool {
            SysAdminTool::BleStatus
            | SysAdminTool::BleScan { .. }
            | SysAdminTool::BleGattInspect { .. }
            | SysAdminTool::BleGattRead { .. } => ToolSafetyClass::ReadOnly,
            SysAdminTool::BleUnpairDevice { .. } => ToolSafetyClass::Destructive,
            _ => ToolSafetyClass::Reversible,
        };
        assert_eq!(tool.safety_class(), expected, "{}", tool.name());
        assert!(!res.concise_summary().is_empty());
    }
    assert_eq!(exec.records().len(), 10);
}

#[test]
fn mock_os_ble_snapshots_cover_all_5_variants_and_restore() {
    let exec = ScenarioMockExecutor::new();
    let mut kinds = BTreeSet::new();
    for tool in all_ble_tools() {
        let snap = exec.snapshot_before(&tool).expect("snapshot_before must not error");
        match tool.safety_class() {
            ToolSafetyClass::Reversible => {
                let snap = snap.unwrap_or_else(|| panic!("{} must snapshot", tool.name()));
                let kind = match &snap {
                    StateSnapshot::BleAdapterConfig { .. } => "adapter",
                    StateSnapshot::BleAdvertising { .. } => "adv",
                    StateSnapshot::BleBond { .. } => "bond",
                    StateSnapshot::BleGattCharacteristic { .. } => "gatt_char",
                    StateSnapshot::BleLocalGattTable { .. } => "gatt_table",
                    other => panic!("{} produced non-BLE snapshot {other:?}", tool.name()),
                };
                kinds.insert(kind);
                assert!(exec.execute(&tool).ok);
                exec.restore_snapshot(&snap).expect("restore BLE snapshot");
                assert!(exec.health_probe(&snap).is_ok());
            }
            _ => assert!(snap.is_none(), "{} must not snapshot", tool.name()),
        }
    }
    assert_eq!(kinds.len(), 5, "covered {kinds:?}");

    // After rolling back every mutation the adapter is back at its defaults.
    match exec.execute(&SysAdminTool::BleStatus).output {
        Some(ToolOutput::BleAdapter(a)) => {
            assert_eq!(a.name, "svc0-ble");
            assert!(a.active_adv_instances.is_empty(), "{a:?}");
            assert!(a.bonds.is_empty(), "{a:?}");
            assert!(!a.gatt_server_active);
            assert!(!a.passkey_armed);
        }
        other => panic!("unexpected {other:?}"),
    }
}

#[test]
fn mock_os_rejects_invalid_ble_arguments_via_contract_validation() {
    let exec = ScenarioMockExecutor::new();
    let bad = [
        SysAdminTool::BlePairDevice {
            bdaddr: "C0:FF:EE:77:88".into(),
            addr_type: None,
            security: None,
            passkey: None,
        },
        SysAdminTool::BleUnpairDevice {
            bdaddr: "/var/lib/svc0/ble/bonds.json".into(),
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
        SysAdminTool::BleGattRead {
            bdaddr: PEER.into(),
            target: "../../boot/ble.conf".into(),
            addr_type: None,
            security: None,
        },
    ];
    for tool in &bad {
        let res = exec.execute(tool);
        assert!(!res.ok, "{tool:?} must be rejected by validate()");
    }
}

struct ScriptedEngine {
    steps: Mutex<VecDeque<AgentDecision>>,
}

impl LlmConstrainedEngine for ScriptedEngine {
    fn infer_tool(&self, _p: &str, _e: &[KernelEvent]) -> Result<LlmInferenceOutcome, String> {
        let tool = SysAdminTool::BleStatus;
        Ok(LlmInferenceOutcome {
            raw_json: serde_json::to_string(&tool).unwrap(),
            tool,
            generated_tokens: 3,
            elapsed_ms: 1,
            tokens_per_sec: 1000.0,
        })
    }

    fn model_info(&self) -> ModelRuntimeInfo {
        ModelRuntimeInfo {
            loaded: true,
            arch: "scripted".into(),
            model_path: "memory".into(),
            quantized_format: "F32".into(),
            pinned_idle_cpus: vec![],
            system_kv_tokens: 0,
        }
    }

    fn infer_agent_step(
        &self,
        _h: &[ConversationTurn],
        _e: &[KernelEvent],
        _i: usize,
    ) -> Result<AgentStepOutcome, String> {
        let decision = self.steps.lock().unwrap().pop_front().unwrap_or(AgentDecision::Reply);
        Ok(AgentStepOutcome {
            raw_json: serde_json::to_string(&decision).unwrap(),
            decision,
            generated_tokens: 4,
            elapsed_ms: 1,
            tokens_per_sec: 1000.0,
        })
    }
}

#[test]
fn repl_harness_pauses_ble_unpair_at_confirmation_then_executes_on_yes() {
    let engine = Arc::new(ScriptedEngine {
        steps: Mutex::new(
            vec![
                AgentDecision::Tool {
                    tool: SysAdminTool::BlePairDevice {
                        bdaddr: PEER.into(),
                        addr_type: Some(BleAddrType::Public),
                        security: Some(BleSecurityLevel::High),
                        passkey: None,
                    },
                },
                AgentDecision::Reply,
                AgentDecision::Tool {
                    tool: SysAdminTool::BleUnpairDevice { bdaddr: PEER.into() },
                },
                AgentDecision::Reply,
            ]
            .into(),
        ),
    });
    let mut harness = EvalSessionHarness::new(engine);
    harness.reset(false);

    let (t1, m1) = harness.step_turn("pair with the env node");
    assert_eq!(m1, 1, "Reversible pair must execute immediately: {t1:?}");
    assert!(!t1.pending_confirmation);

    let (t2, m2) = harness.step_turn("forget the env node");
    assert_eq!(m2, 0, "Destructive unpair must not execute before [y/N]");
    assert!(t2.pending_confirmation, "{t2:?}");
    assert_eq!(t2.proposed_normalized[0].name, "ble_unpair_device");

    let (t3, m3) = harness.step_turn("y");
    assert_eq!(m3, 1, "{t3:?}");
    assert!(!t3.pending_confirmation);
    match harness.executor.execute(&SysAdminTool::BleStatus).output {
        Some(ToolOutput::BleAdapter(a)) => assert!(a.bonds.is_empty(), "{a:?}"),
        other => panic!("unexpected {other:?}"),
    }
}

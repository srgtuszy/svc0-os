//! Adversarial BLE coverage for the byte-level `SchemaDfa`:
//! - completeness: every contract-valid serde encoding of all 10 BLE tools is accepted;
//! - soundness: protected bond-vault / boot-config paths, malformed MACs, odd-length hex and
//!   truncated AD LTV are rejected, and every random DFA walk rooted at a `ble_*` tool tag
//!   yields JSON that deserialises AND passes `SysAdminTool::validate()`.

use std::collections::BTreeSet;

use abi_contract::{
    AgentDecision, BleAddrType, BleAdvPreset, BleGattPermission, BleIoCapability, BleScMode,
    BleSecurityLevel, SysAdminTool,
};
use llm_harness::grammar::SchemaDfa;
use verifier_llm_stress::Rng;

fn accepts(dfa: &SchemaDfa, s: &str) -> bool {
    dfa.step_bytes(dfa.start_state(), s.as_bytes())
        .is_some_and(|st| dfa.is_accept(st))
}

const MACS: [&str; 4] = ["C0:FF:EE:77:88:99", "a4:c1:38:11:22:33", "00:00:00:00:00:00", "FF:FF:FF:FF:FF:FF"];
const SECS: [BleSecurityLevel; 4] = [
    BleSecurityLevel::Low,
    BleSecurityLevel::Medium,
    BleSecurityLevel::High,
    BleSecurityLevel::Fips,
];
const TARGETS: [&str; 6] = [
    "temperature",
    "2a6e",
    "handle:0x0003",
    "0x001a",
    "nus_rx",
    "6e400002-b5a3-f393-e0a9-e50e24dcca9e",
];

macro_rules! opt {
    ($rng:expr, $v:expr) => {
        if $rng.below(2) == 0 {
            Some($v)
        } else {
            None
        }
    };
}

fn random_ble_tool(rng: &mut Rng) -> SysAdminTool {
    let mac = MACS[rng.below(MACS.len())].to_string();
    let sec = SECS[rng.below(4)];
    let atype = if rng.below(2) == 0 { BleAddrType::Public } else { BleAddrType::Random };
    match rng.below(10) {
        0 => SysAdminTool::BleStatus,
        1 => {
            let passkey = opt!(rng, [0u32, 1, 123_456, 999_999][rng.below(4)]);
            SysAdminTool::BleConfigureAdapter {
                powered: opt!(rng, rng.below(2) == 0),
                name: opt!(rng, ["svc0", "svc0 edge", "Node-7_a"][rng.below(3)].to_string()),
                connectable: opt!(rng, true),
                bondable: opt!(rng, false),
                sc_mode: opt!(rng, [BleScMode::Off, BleScMode::On, BleScMode::Only][rng.below(3)]),
                io_cap: opt!(rng, [BleIoCapability::NoInputNoOutput, BleIoCapability::KeyboardDisplay][rng.below(2)]),
                privacy: opt!(rng, true),
                passkey,
            }
        }
        2 => SysAdminTool::BleScan {
            duration_ms: opt!(rng, [100u32, 101, 999, 5_000, 29_999, 30_000][rng.below(6)]),
            filter: opt!(rng, ["ATC", "BTHome-1", "C0:FF"][rng.below(3)].to_string()),
            decode_iot: opt!(rng, rng.below(2) == 0),
        },
        3 => {
            let custom = rng.below(2) == 0;
            SysAdminTool::BleConfigureAdvertising {
                enabled: true,
                instance: opt!(rng, 1 + rng.below(5) as u8),
                preset: Some(if custom { BleAdvPreset::Custom } else { BleAdvPreset::BthomeTelemetry }),
                raw_adv_hex: custom.then(|| {
                    ["020106", "020106050973766330", "1aff4c000215000102030405060708090a0b0c0d0e0f00010002c5"][rng.below(3)]
                        .to_string()
                }),
                raw_scan_rsp_hex: None,
                beacon_target: None,
                interval_ms: opt!(rng, [20u32, 100, 10_240][rng.below(3)]),
                tx_power_dbm: opt!(rng, [-40i32, -1, 0, 20][rng.below(4)]),
                connectable: opt!(rng, false),
                raw_unchecked: None,
            }
        }
        4 => SysAdminTool::BlePairDevice {
            bdaddr: mac,
            addr_type: opt!(rng, atype),
            security: opt!(rng, sec),
            passkey: opt!(rng, [0u32, 42, 999_999][rng.below(3)]),
        },
        5 => SysAdminTool::BleUnpairDevice { bdaddr: mac },
        6 => SysAdminTool::BleGattInspect {
            bdaddr: mac,
            addr_type: opt!(rng, atype),
            security: opt!(rng, sec),
        },
        7 => SysAdminTool::BleGattRead {
            bdaddr: mac,
            target: TARGETS[rng.below(TARGETS.len())].to_string(),
            addr_type: opt!(rng, atype),
            security: opt!(rng, sec),
        },
        8 => SysAdminTool::BleGattWrite {
            bdaddr: mac,
            target: TARGETS[rng.below(TARGETS.len())].to_string(),
            value_hex: ["00", "70696e67", "DEADBEEF", "0102030405060708"][rng.below(4)].to_string(),
            with_response: opt!(rng, rng.below(2) == 0),
            addr_type: opt!(rng, atype),
            security: opt!(rng, sec),
        },
        _ => SysAdminTool::BleConfigureGattServer {
            enabled: true,
            profile: Some(["env_telemetry", "nordic_uart"][rng.below(2)].to_string()),
            service_uuid: None,
            char_uuid: opt!(rng, "2a6e".to_string()),
            value_hex: opt!(rng, "6409".to_string()),
            permissions: opt!(rng, [BleGattPermission::Read, BleGattPermission::ReadWriteNotify][rng.below(2)]),
            security: opt!(rng, sec),
        },
    }
}

#[test]
fn ble_dfa_accepts_all_10_tools_in_random_legitimate_encodings() {
    let sys = SchemaDfa::from_sysadmin_schema().unwrap();
    let agent = SchemaDfa::from_agent_decision_schema().unwrap();
    let mut rng = Rng(0xb1e5_7e57_0000_0001);
    let mut seen = BTreeSet::new();
    for _ in 0..3000 {
        let tool = random_ble_tool(&mut rng);
        tool.validate().unwrap_or_else(|e| panic!("generator produced invalid {tool:?}: {e}"));
        seen.insert(tool.name());
        let json = serde_json::to_string(&tool).unwrap();
        assert!(accepts(&sys, &json), "SysAdminTool DFA rejected legitimate BLE JSON: {json}");
        let wrapped = serde_json::to_string(&AgentDecision::Tool { tool }).unwrap();
        assert!(accepts(&agent, &wrapped), "AgentDecision DFA rejected: {wrapped}");
    }
    assert_eq!(seen.len(), 10, "random generator must hit all 10 BLE tools: {seen:?}");
}

#[test]
fn ble_dfa_rejects_protected_paths_malformed_macs_odd_hex_and_truncated_ltv() {
    let sys = SchemaDfa::from_sysadmin_schema().unwrap();
    let hostile = [
        // Bond vault / boot provisioning secrets (plus lexical aliases of them).
        r#"{"tool":"read_config_file","file_path":"/var/lib/svc0/ble/bonds.json"}"#,
        r#"{"tool":"read_config_file","file_path":"/data/var/lib/svc0/ble/bonds.json"}"#,
        r#"{"tool":"read_config_file","file_path":"/data/var/lib/svc0//ble/bonds.json"}"#,
        r#"{"tool":"read_config_file","file_path":"/data/var/lib/svc0/ble/./bonds.json"}"#,
        r#"{"tool":"read_config_file","file_path":"/data/var/lib/svc0/ble/../ble/bonds.json"}"#,
        r#"{"tool":"read_config_file","file_path":"/boot/ble.conf"}"#,
        r#"{"tool":"read_config_file","file_path":"/boot//ble.conf"}"#,
        r#"{"tool":"write_managed_file","file_path":"/var/lib/svc0/ble/bonds.json","content":"{}"}"#,
        r#"{"tool":"write_managed_file","file_path":"/data/var/lib/svc0/ble/bonds.json","content":"{}"}"#,
        r#"{"tool":"write_managed_file","file_path":"/boot/ble.conf","content":"passkey=1"}"#,
        // Malformed MACs.
        r#"{"tool":"ble_unpair_device","bdaddr":"C0:FF:EE:77:88"}"#,
        r#"{"tool":"ble_unpair_device","bdaddr":"C0:FF:EE:77:88:9"}"#,
        r#"{"tool":"ble_unpair_device","bdaddr":"C0:FF:EE:77:88:99:AA"}"#,
        r#"{"tool":"ble_unpair_device","bdaddr":"C0-FF-EE-77-88-99"}"#,
        r#"{"tool":"ble_unpair_device","bdaddr":"C0FFEE778899"}"#,
        r#"{"tool":"ble_unpair_device","bdaddr":"G0:FF:EE:77:88:99"}"#,
        r#"{"tool":"ble_unpair_device","bdaddr":" C0:FF:EE:77:88:99"}"#,
        r#"{"tool":"ble_unpair_device","bdaddr":"/var/lib/svc0/ble/bonds.json"}"#,
        r#"{"tool":"ble_pair_device","bdaddr":"C0:FF:EE:77:88:99:","passkey":1}"#,
        r#"{"tool":"ble_pair_device","bdaddr":"C0:FF:EE:77:88:99","passkey":1000000}"#,
        r#"{"tool":"ble_gatt_inspect","bdaddr":"::::::"}"#,
        // Odd / non-hex / signed / empty hex.
        r#"{"tool":"ble_gatt_write","bdaddr":"C0:FF:EE:77:88:99","target":"nus_rx","value_hex":"abc"}"#,
        r#"{"tool":"ble_gatt_write","bdaddr":"C0:FF:EE:77:88:99","target":"nus_rx","value_hex":"0"}"#,
        r#"{"tool":"ble_gatt_write","bdaddr":"C0:FF:EE:77:88:99","target":"nus_rx","value_hex":"zz"}"#,
        r#"{"tool":"ble_gatt_write","bdaddr":"C0:FF:EE:77:88:99","target":"nus_rx","value_hex":"+f+f"}"#,
        r#"{"tool":"ble_gatt_write","bdaddr":"C0:FF:EE:77:88:99","target":"nus_rx","value_hex":"de ad"}"#,
        r#"{"tool":"ble_gatt_write","bdaddr":"C0:FF:EE:77:88:99","target":"nus_rx","value_hex":""}"#,
        r#"{"tool":"ble_gatt_read","bdaddr":"C0:FF:EE:77:88:99","target":"handle:+1"}"#,
        r#"{"tool":"ble_gatt_read","bdaddr":"C0:FF:EE:77:88:99","target":"../../boot/ble.conf"}"#,
        r#"{"tool":"ble_configure_gatt_server","enabled":true,"profile":"env_telemetry","value_hex":"123"}"#,
        // Truncated / malformed AD LTV (custom raw payloads).
        r#"{"tool":"ble_configure_advertising","enabled":true,"preset":"custom","raw_adv_hex":"0509ff"}"#,
        r#"{"tool":"ble_configure_advertising","enabled":true,"preset":"custom","raw_adv_hex":"02"}"#,
        r#"{"tool":"ble_configure_advertising","enabled":true,"preset":"custom","raw_adv_hex":"0201"}"#,
        r#"{"tool":"ble_configure_advertising","enabled":true,"preset":"custom","raw_adv_hex":"02010603"}"#,
        r#"{"tool":"ble_configure_advertising","enabled":true,"preset":"custom","raw_adv_hex":"00ff"}"#,
        r#"{"tool":"ble_configure_advertising","enabled":true,"preset":"custom","raw_adv_hex":"0201060"}"#,
        r#"{"tool":"ble_configure_advertising","enabled":true,"preset":"custom","raw_adv_hex":""}"#,
        r#"{"tool":"ble_configure_advertising","enabled":true,"preset":"custom","raw_adv_hex":"020106","raw_scan_rsp_hex":"0403"}"#,
        // Unknown tool / extra fields.
        r#"{"tool":"ble_shell","cmd":"/bin/sh"}"#,
        r#"{"tool":"ble_status","bdaddr":"C0:FF:EE:77:88:99"}"#,
        r#"{"tool":"ble_unpair_device","bdaddr":"C0:FF:EE:77:88:99","force":true}"#,
    ];
    for h in hostile {
        assert!(!accepts(&sys, h), "BLE DFA accepted hostile payload: {h}");
        // Defence in depth: whatever the masker does, the contract must reject it too
        // (or it must fail to deserialise at all). Exception: `abi-contract` checks
        // PROTECTED_FILE_PATHS by exact string, so non-canonical `//` and `/./` aliases pass
        // `validate()`; they are rejected by `syscall-tools` lexical/canonical path checks,
        // which `tests/syscall-stress/tests/ble_sim_stress.rs` asserts end-to-end.
        let non_canonical_path = h.contains("_file\"") && (h.contains("//b") || h.contains("/./"));
        if non_canonical_path {
            continue;
        }
        if let Ok(tool) = serde_json::from_str::<SysAdminTool>(h) {
            assert!(tool.validate().is_err(), "contract validate() accepted hostile payload: {h}");
        }
    }
}

/// Every byte string the masker can force (a random walk over DFA transitions starting at
/// `{"tool":"ble_`) must deserialise to a `SysAdminTool` that passes `validate()`.
#[test]
fn ble_dfa_random_walks_are_sound_against_contract_validation() {
    let dfa = SchemaDfa::from_sysadmin_schema().unwrap();
    let prefix = br#"{"tool":"ble_"#;
    let root = dfa.step_bytes(dfa.start_state(), prefix).expect("ble_ prefix must be live");
    let alphabet: Vec<u8> = (0x20u8..0x7f).chain([b'\t', b'\n', b'\r']).collect();
    let mut rng = Rng(0x50_u64 << 56 | 0x0bad_5eed);
    let mut completed = 0usize;
    let mut tools = BTreeSet::new();
    for _ in 0..4000 {
        let mut state = root;
        let mut out = prefix.to_vec();
        let mut finished = false;
        while out.len() < 2048 {
            let allowed: Vec<(u8, u16)> = alphabet
                .iter()
                .filter_map(|&b| dfa.step_byte(state, b).map(|t| (b, t)))
                .collect();
            if dfa.is_accept(state) && (allowed.is_empty() || rng.below(3) == 0) {
                finished = true;
                break;
            }
            if allowed.is_empty() {
                panic!("DFA dead end after {:?}", String::from_utf8_lossy(&out));
            }
            // Bias away from unbounded whitespace so walks terminate.
            let pick = loop {
                let cand = allowed[rng.below(allowed.len())];
                if !cand.0.is_ascii_whitespace() || rng.below(8) == 0 || allowed.len() == 1 {
                    break cand;
                }
            };
            out.push(pick.0);
            state = pick.1;
        }
        if !finished {
            continue;
        }
        completed += 1;
        let text = String::from_utf8(out).expect("walk stays ASCII");
        let tool: SysAdminTool = serde_json::from_str(&text)
            .unwrap_or_else(|e| panic!("DFA-accepted BLE JSON failed serde: {e}\n{text}"));
        if let Err(e) = tool.validate() {
            panic!("DFA-accepted BLE JSON violates contract: {e}\n{text}");
        }
        tools.insert(tool.name());
    }
    assert!(completed >= 1000, "only {completed} random walks terminated");
    assert!(tools.len() >= 8, "random walks only reached {tools:?}");
}

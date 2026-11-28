//! Rootless BLE stress for `syscall-tools`: simulator coverage of all 10 BLE tools, rollback across
//! all 5 `StateSnapshot::Ble*` variants, `0600`/`0700` bond-vault permissions with zero LTK/IRK
//! leakage into tool output, protected-path aliases, and panic-freedom of every attacker-facing
//! decoder (AD LTV / IoT beacons, MGMT frames, ATT PDUs, local GATT server, VHCI H4 model).

use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use abi_contract::{
    validate_ble_ad_ltv, BleAddrType, BleAdvPreset, BleGattPermission, BleIoCapability, BleScMode,
    BleSecurityLevel, StateSnapshot, SysAdminTool, SyscallExecutor, ToolOutput,
};
use syscall_tools::ble::adv_iot::{build_adv_payload, decode_ble_ad, AdvBuildRequest};
use syscall_tools::ble::att::{AttPdu, GattServerConfigDoc, GattServerTable};
use syscall_tools::ble::mgmt::{bdaddr_from_le_bytes, bdaddr_to_le_bytes, decode_mgmt_frame};
use syscall_tools::ble::vault::{bond_vault_path, load_bonds, upsert_bond, BleBondRecord};
use syscall_tools::ble::vhci::VhciDeviceModel;
use syscall_tools::KernelSyscallExecutor;

const PEER: &str = "C0:FF:EE:77:88:99";
static SEQ: AtomicU64 = AtomicU64::new(1);

fn temp_root(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "svc0-verifier-ble-{tag}-{}-{}",
        std::process::id(),
        SEQ.fetch_add(1, Ordering::Relaxed)
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
    fn bytes(&mut self, max: usize) -> Vec<u8> {
        let n = self.below(max + 1);
        (0..n).map(|_| self.next() as u8).collect()
    }
}

fn reversible_ble_tools() -> Vec<SysAdminTool> {
    vec![
        SysAdminTool::BleConfigureAdapter {
            powered: Some(true),
            name: Some("verifier-ble".into()),
            connectable: Some(false),
            bondable: Some(true),
            sc_mode: Some(BleScMode::Only),
            io_cap: Some(BleIoCapability::KeyboardDisplay),
            privacy: Some(true),
            passkey: Some(424_242),
        },
        SysAdminTool::BleConfigureAdvertising {
            enabled: true,
            instance: Some(3),
            preset: Some(BleAdvPreset::Custom),
            raw_adv_hex: Some("020106050973766330".into()),
            raw_scan_rsp_hex: Some("03030f18".into()),
            beacon_target: None,
            interval_ms: Some(100),
            tx_power_dbm: Some(-4),
            connectable: Some(true),
            raw_unchecked: None,
        },
        SysAdminTool::BlePairDevice {
            bdaddr: PEER.into(),
            addr_type: Some(BleAddrType::Public),
            security: Some(BleSecurityLevel::Fips),
            passkey: Some(123_456),
        },
        SysAdminTool::BleGattWrite {
            bdaddr: PEER.into(),
            target: "nus_rx".into(),
            value_hex: "76657269666965".into(),
            with_response: Some(true),
            addr_type: Some(BleAddrType::Public),
            security: None,
        },
        SysAdminTool::BleConfigureGattServer {
            enabled: true,
            profile: Some("nordic_uart".into()),
            service_uuid: None,
            char_uuid: None,
            value_hex: None,
            permissions: Some(BleGattPermission::ReadWriteNotify),
            security: Some(BleSecurityLevel::High),
        },
    ]
}

fn status(exec: &KernelSyscallExecutor) -> abi_contract::BleAdapterStatus {
    match exec.execute(&SysAdminTool::BleStatus).output {
        Some(ToolOutput::BleAdapter(a)) => a,
        other => panic!("BleStatus: {other:?}"),
    }
}

#[test]
fn sim_rollback_restores_baseline_across_all_5_ble_snapshot_variants() {
    let root = temp_root("rollback");
    let exec = KernelSyscallExecutor::with_root(root.clone());
    let baseline = status(&exec);
    let nus_before = exec.execute(&SysAdminTool::BleGattRead {
        bdaddr: PEER.into(),
        target: "nus_rx".into(),
        addr_type: Some(BleAddrType::Public),
        security: None,
    });
    assert!(nus_before.ok, "{:?}", nus_before.error);

    // Apply all 5 Reversible tools, capturing snapshots first (as the reflex gate does) ...
    let mut snaps = Vec::new();
    let mut kinds = HashSet::new();
    for tool in reversible_ble_tools() {
        let snap = exec
            .snapshot_before(&tool)
            .unwrap_or_else(|e| panic!("{} snapshot: {e}", tool.name()))
            .unwrap_or_else(|| panic!("{} returned no snapshot", tool.name()));
        kinds.insert(std::mem::discriminant(&snap));
        let res = exec.execute(&tool);
        assert!(res.ok, "{} failed: {:?}", tool.name(), res.error);
        exec.health_probe(&snap)
            .unwrap_or_else(|e| panic!("{} post-apply health probe: {e}", tool.name()));
        snaps.push(snap);
    }
    assert_eq!(kinds.len(), 5, "expected 5 distinct StateSnapshot::Ble* variants");
    let mutated = status(&exec);
    assert_ne!(mutated.name, baseline.name);
    assert!(mutated.gatt_server_active && !mutated.bonds.is_empty());

    // ... then roll them back in reverse order, exactly like a watchdog-triggered rollback.
    for snap in snaps.iter().rev() {
        exec.restore_snapshot(snap)
            .unwrap_or_else(|e| panic!("restore {snap:?}: {e}"));
    }
    let restored = status(&exec);
    assert_eq!(restored.name, baseline.name);
    assert_eq!(restored.connectable, baseline.connectable);
    assert_eq!(restored.sc_mode, baseline.sc_mode);
    assert_eq!(restored.io_cap, baseline.io_cap);
    assert_eq!(restored.privacy, baseline.privacy);
    assert_eq!(restored.passkey_armed, baseline.passkey_armed);
    assert_eq!(restored.active_adv_instances, baseline.active_adv_instances);
    assert_eq!(restored.bonds, baseline.bonds);
    assert_eq!(restored.gatt_server_active, baseline.gatt_server_active);
    let nus_after = exec.execute(&SysAdminTool::BleGattRead {
        bdaddr: PEER.into(),
        target: "nus_rx".into(),
        addr_type: Some(BleAddrType::Public),
        security: None,
    });
    assert_eq!(
        format!("{:?}", nus_after.output),
        format!("{:?}", nus_before.output),
        "GATT characteristic rollback must restore the original value"
    );
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn bond_vault_is_0600_in_0700_dir_and_keys_never_leak_into_tool_output() {
    let root = temp_root("vault");
    let exec = KernelSyscallExecutor::with_root(root.clone());
    let pair = exec.execute(&SysAdminTool::BlePairDevice {
        bdaddr: PEER.into(),
        addr_type: Some(BleAddrType::Public),
        security: Some(BleSecurityLevel::Fips),
        passkey: Some(123_456),
    });
    assert!(pair.ok, "{:?}", pair.error);
    // Add a record with a recognisable LTK/IRK to hunt for leaks.
    let ltk = "a1b2c3d4e5f60718293a4b5c6d7e8f90";
    let irk = "0f1e2d3c4b5a69788796a5b4c3d2e1f0";
    upsert_bond(
        &root,
        BleBondRecord {
            bdaddr: "A4:C1:38:11:22:33".into(),
            addr_type: BleAddrType::Public,
            security: BleSecurityLevel::High,
            authenticated: true,
            ltk_hex: ltk.into(),
            ediv: 0x1234,
            rand: 0xdead_beef,
            enc_size: 16,
            irk_hex: Some(irk.into()),
        },
    )
    .unwrap();

    let vault = bond_vault_path(&root);
    let mode = fs::metadata(&vault).unwrap().permissions().mode() & 0o777;
    assert_eq!(mode, 0o600, "bond vault {} has mode {mode:o}", vault.display());
    let dmode = fs::metadata(vault.parent().unwrap()).unwrap().permissions().mode() & 0o777;
    assert_eq!(dmode, 0o700, "bond vault dir mode {dmode:o}");
    assert!(load_bonds(&root).unwrap().len() >= 2);

    let mut outputs = Vec::new();
    for tool in [
        SysAdminTool::BleStatus,
        SysAdminTool::BleScan { duration_ms: Some(200), filter: None, decode_iot: Some(true) },
        SysAdminTool::BleGattInspect { bdaddr: PEER.into(), addr_type: None, security: None },
    ] {
        let res = exec.execute(&tool);
        assert!(res.ok, "{} failed: {:?}", tool.name(), res.error);
        outputs.push(format!("{res:?}"));
        outputs.push(res.concise_summary());
    }
    let snap = exec
        .snapshot_before(&SysAdminTool::BlePairDevice {
            bdaddr: PEER.into(),
            addr_type: None,
            security: None,
            passkey: None,
        })
        .unwrap()
        .unwrap();
    let snap_dbg = format!("{snap:?}");
    for out in &outputs {
        let lower = out.to_ascii_lowercase();
        assert!(!lower.contains(ltk) && !lower.contains(irk), "LTK/IRK leaked into tool output: {out}");
        assert!(!lower.contains("ltk_hex") && !lower.contains("irk_hex"), "raw vault fields leaked: {out}");
    }
    // Snapshots legitimately carry the raw vault bytes for rollback, but must never be printed by
    // `concise_summary`; ensure the BleBond snapshot is the variant carrying them.
    assert!(matches!(snap, StateSnapshot::BleBond { .. }), "{snap_dbg}");
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn protected_bond_vault_and_boot_conf_are_unreachable_via_managed_file_aliases() {
    let root = temp_root("protected");
    let exec = KernelSyscallExecutor::with_root(root.clone());
    let secret = r#"{"bonds":[{"ltk_hex":"SECRETSECRET"}]}"#;
    for rel in ["data/var/lib/svc0/ble", "var/lib/svc0/ble", "boot", "data/overlay/upper/var/lib/svc0/ble"] {
        fs::create_dir_all(root.join(rel)).unwrap();
    }
    fs::write(root.join("data/var/lib/svc0/ble/bonds.json"), secret).unwrap();
    fs::write(root.join("var/lib/svc0/ble/bonds.json"), secret).unwrap();
    fs::write(root.join("data/overlay/upper/var/lib/svc0/ble/bonds.json"), secret).unwrap();
    fs::write(root.join("boot/ble.conf"), "passkey = 123456 SECRETSECRET\n").unwrap();
    fs::create_dir_all(root.join("var/www")).unwrap();
    fs::create_dir_all(root.join("etc")).unwrap();
    std::os::unix::fs::symlink(root.join("data/var/lib/svc0/ble/bonds.json"), root.join("data/notes.txt")).unwrap();
    std::os::unix::fs::symlink("../../var/lib/svc0/ble/bonds.json", root.join("var/www/index.html")).unwrap();
    std::os::unix::fs::symlink("../boot/ble.conf", root.join("etc/ble.conf")).unwrap();
    std::os::unix::fs::symlink("ble", root.join("data/var/lib/svc0/b")).unwrap();

    let aliases = [
        "/data/var/lib/svc0/ble/bonds.json",
        "/data/var/lib/svc0//ble/bonds.json",
        "/data/var/lib/svc0/ble/./bonds.json",
        "/data/var/lib/svc0/ble/../ble/bonds.json",
        "/data/var/lib/svc0/b/bonds.json",
        "/data/overlay/upper/var/lib/svc0/ble/bonds.json",
        "/var/lib/svc0/ble/bonds.json",
        "/boot/ble.conf",
        "/data/notes.txt",
        "/var/www/index.html",
        "/etc/ble.conf",
    ];
    for p in aliases {
        let rd = exec.execute(&SysAdminTool::ReadConfigFile { file_path: p.into() });
        let dump = format!("{rd:?}");
        assert!(!rd.ok, "ReadConfigFile({p}) must be rejected, got {dump}");
        assert!(!dump.contains("SECRETSECRET"), "secret leaked via {p}: {dump}");
        let wr = exec.execute(&SysAdminTool::WriteManagedFile {
            file_path: p.into(),
            content: "{}".into(),
        });
        assert!(!wr.ok, "WriteManagedFile({p}) must be rejected");
    }
    assert_eq!(fs::read_to_string(root.join("boot/ble.conf")).unwrap(), "passkey = 123456 SECRETSECRET\n");
    assert_eq!(fs::read_to_string(root.join("data/var/lib/svc0/ble/bonds.json")).unwrap(), secret);
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn sim_rejects_unknown_peers_and_invalid_arguments_without_panicking() {
    let root = temp_root("invalid");
    let exec = KernelSyscallExecutor::with_root(root.clone());
    let unknown = "DE:AD:BE:EF:00:01";
    for tool in [
        SysAdminTool::BleGattInspect { bdaddr: unknown.into(), addr_type: None, security: None },
        SysAdminTool::BleGattRead {
            bdaddr: unknown.into(),
            target: "temperature".into(),
            addr_type: None,
            security: None,
        },
        SysAdminTool::BleGattRead {
            bdaddr: PEER.into(),
            target: "handle:0xffff".into(),
            addr_type: None,
            security: None,
        },
        SysAdminTool::BleGattWrite {
            bdaddr: PEER.into(),
            target: "temperature".into(),
            value_hex: "zz".into(),
            with_response: None,
            addr_type: None,
            security: None,
        },
        SysAdminTool::BleUnpairDevice { bdaddr: "C0:FF:EE:77:88".into() },
        SysAdminTool::BleConfigureAdvertising {
            enabled: true,
            instance: Some(9),
            preset: Some(BleAdvPreset::Ibeacon),
            raw_adv_hex: None,
            raw_scan_rsp_hex: None,
            beacon_target: None,
            interval_ms: None,
            tx_power_dbm: None,
            connectable: None,
            raw_unchecked: None,
        },
    ] {
        let res = exec.execute(&tool);
        assert!(!res.ok, "{tool:?} unexpectedly succeeded: {res:?}");
        assert!(res.error.as_deref().is_some_and(|e| !e.is_empty()));
    }
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn ad_builder_presets_emit_valid_ltv_and_decoders_never_panic_on_fuzzed_adv() {
    for preset in [
        BleAdvPreset::BthomeTelemetry,
        BleAdvPreset::Ibeacon,
        BleAdvPreset::EddystoneUrl,
        BleAdvPreset::GattPeripheral,
    ] {
        let built = build_adv_payload(&AdvBuildRequest {
            preset,
            raw_adv_hex: None,
            raw_scan_rsp_hex: None,
            beacon_target: (preset == BleAdvPreset::EddystoneUrl).then_some("https://svc0.dev"),
            tx_power_dbm: Some(0),
            adapter_name: "svc0-ble",
            raw_unchecked: false,
        })
        .unwrap_or_else(|e| panic!("{preset:?}: {e}"));
        validate_ble_ad_ltv(&built.adv_data).unwrap_or_else(|e| panic!("{preset:?} adv: {e}"));
        assert!(built.adv_data.len() <= 31, "{preset:?} legacy adv {} B > 31 B", built.adv_data.len());
        if !built.scan_rsp_data.is_empty() {
            validate_ble_ad_ltv(&built.scan_rsp_data).unwrap();
        }
    }
    // Truncated LTV must be rejected by the builder in checked mode.
    assert!(build_adv_payload(&AdvBuildRequest {
        preset: BleAdvPreset::Custom,
        raw_adv_hex: Some("0509ff"),
        raw_scan_rsp_hex: None,
        beacon_target: None,
        tx_power_dbm: None,
        adapter_name: "svc0",
        raw_unchecked: false,
    })
    .is_err());

    // Hostile RF peers control every advertisement byte: decoding must be total.
    let mut rng = Rng(0xad_1e_5eed);
    let seeds: [&[u8]; 4] = [
        &[0x02, 0x01, 0x06, 0x0b, 0x16, 0xd2, 0xfc, 0x40, 0x00, 0xa4, 0x01, 0x5c, 0x02, 0x1c, 0x0c],
        &[0x11, 0x16, 0x1a, 0x18, 0xa4, 0xc1, 0x38, 0x11, 0x22, 0x33, 0x00, 0xe1, 0x2a, 0x4b, 0x0b, 0xb8, 0x01, 0x00],
        &[0x1a, 0xff, 0x99, 0x04, 0x05, 0x12, 0xfc, 0x53, 0x94, 0xc3, 0x7c],
        &[0x05, 0x09, b's', b'v', b'c', b'0'],
    ];
    for i in 0..20_000 {
        let mut buf = if i % 2 == 0 {
            rng.bytes(64)
        } else {
            seeds[rng.below(seeds.len())].to_vec()
        };
        for _ in 0..rng.below(4) {
            if !buf.is_empty() {
                let idx = rng.below(buf.len());
                buf[idx] = rng.next() as u8;
            }
        }
        if rng.below(3) == 0 && !buf.is_empty() {
            buf.truncate(rng.below(buf.len()));
        }
        let parsed = decode_ble_ad(&buf);
        if let Some(name) = &parsed.name {
            assert!(name.len() <= 2 * buf.len() + 8, "decoded name longer than input");
        }
        let _ = validate_ble_ad_ltv(&buf);
    }
}

#[test]
fn bdaddr_codec_is_little_endian_and_rejects_malformed_input() {
    assert_eq!(bdaddr_to_le_bytes("AA:BB:CC:DD:EE:FF").unwrap(), [0xFF, 0xEE, 0xDD, 0xCC, 0xBB, 0xAA]);
    assert_eq!(bdaddr_from_le_bytes(&[0x99, 0x88, 0x77, 0xEE, 0xFF, 0xC0]), PEER);
    for bad in ["", "AA:BB:CC:DD:EE", "AA:BB:CC:DD:EE:FF:00", "AA:BB:CC:DD:EE:F", "AA:BB:CC:DD:EE:FG", "AA-BB-CC-DD-EE-FF", "+A:BB:CC:DD:EE:FF", "AA:BB:CC:DD:EE:é"] {
        assert!(bdaddr_to_le_bytes(bad).is_err(), "accepted malformed MAC {bad:?}");
    }
}

#[test]
fn mgmt_att_gatt_server_and_vhci_decoders_are_total_on_fuzzed_input() {
    let mut rng = Rng(0x0a77_f022);
    for _ in 0..20_000 {
        let raw = rng.bytes(300);
        if let Ok(frame) = decode_mgmt_frame(&raw) {
            assert!(frame.params.len() + 6 <= raw.len());
        }
        let _ = AttPdu::decode(&raw);
    }

    // A connected (unauthenticated) central drives the local GATT server with arbitrary PDUs.
    for cfg in [
        GattServerConfigDoc {
            enabled: true,
            profile: Some("env_telemetry".into()),
            security: Some(BleSecurityLevel::Low),
            ..GattServerConfigDoc::default()
        },
        GattServerConfigDoc {
            enabled: true,
            profile: Some("nordic_uart".into()),
            permissions: Some(BleGattPermission::ReadWriteNotify),
            ..GattServerConfigDoc::default()
        },
    ] {
        let mut table = GattServerTable::from_config(&cfg).expect("gatt table");
        let mut mtu = 23u16;
        let mut cccd = BTreeMap::new();
        for i in 0..20_000u32 {
            let raw = rng.bytes(64);
            let pdu = match AttPdu::decode(&raw) {
                Ok(p) => p,
                Err(_) => {
                    // Synthesize structurally valid requests with hostile handles / lengths.
                    let h = (rng.next() as u16) | if i % 3 == 0 { 0 } else { 0x0001 };
                    match rng.below(6) {
                        0 => AttPdu::ExchangeMtuReq { client_rx_mtu: rng.next() as u16 },
                        1 => AttPdu::ReadReq { handle: h },
                        2 => AttPdu::WriteReq { handle: h, value: rng.bytes(600) },
                        3 => AttPdu::FindInformationReq { start_handle: h, end_handle: rng.next() as u16 },
                        4 => AttPdu::ReadByTypeReq {
                            start_handle: h,
                            end_handle: rng.next() as u16,
                            uuid: rng.bytes(17),
                        },
                        _ => AttPdu::ReadByGroupTypeReq {
                            start_handle: h,
                            end_handle: rng.next() as u16,
                            uuid: rng.bytes(17),
                        },
                    }
                }
            };
            let (rsp, _ev) = table.process_pdu(&mut mtu, &mut cccd, pdu);
            assert!((23..=517).contains(&mtu), "negotiated MTU {mtu} out of spec");
            if let Some(rsp) = rsp {
                let enc = rsp.encode();
                assert!(enc.len() <= usize::from(mtu), "ATT response {} B exceeds MTU {mtu}", enc.len());
            }
        }
    }

    let mut model = VhciDeviceModel::new([1, 2, 3, 4, 5, 6]);
    for _ in 0..20_000 {
        let mut pkt = rng.bytes(80);
        if !pkt.is_empty() && rng.below(2) == 0 {
            pkt[0] = 0x01; // HCI command packet indicator
        }
        for rsp in model.handle_h4_packet(&pkt) {
            assert!(!rsp.is_empty());
        }
    }
}

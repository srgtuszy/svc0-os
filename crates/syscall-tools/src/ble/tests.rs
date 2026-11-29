use std::collections::BTreeMap;
use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use abi_contract::{
    validate_ble_ad_ltv, BleAddrType, BleAdvPreset, BleIoCapability, BleScMode,
    BleSecurityLevel, KernelEvent, StateSnapshot, SysAdminTool, SyscallExecutor, ToolOutput,
};

use crate::ble::adv_iot::{build_adv_payload, decode_ble_ad, AdvBuildRequest};
use crate::ble::att::{
    decode_characteristic_value, encode_att_uuid, parse_att_uuid, resolve_gatt_target_uuid,
    step_characteristics_rsp, step_primary_services_rsp, AttPdu, GattServerConfigDoc,
    GattServerTable, MAX_DISCOVERED_CHARS_PER_SERVICE, MAX_DISCOVERED_SERVICES, NUS_RX_UUID,
    NUS_SVC_UUID,
};
use crate::ble::mgmt::{
    bdaddr_from_le_bytes, bdaddr_to_le_bytes, decode_mgmt_frame, encode_mgmt_frame,
    should_accept_user_confirm,
};
use crate::ble::vault::{
    bond_vault_path, load_bonds, remove_bond, upsert_bond, BleBondRecord,
};
use crate::ble::vhci::VhciDeviceModel;
use crate::{register_ble_event_sink, KernelSyscallExecutor};

static BLE_TEST_SEQ: AtomicU64 = AtomicU64::new(1);

fn temp_ble_root() -> PathBuf {
    let seq = BLE_TEST_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("svc0-ble-test-{}-{seq}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp ble test root");
    dir
}

#[test]
fn bdaddr_le_byte_order_roundtrip() {
    let le = bdaddr_to_le_bytes("AA:BB:CC:DD:EE:FF").expect("valid mac");
    assert_eq!(le, [0xFF, 0xEE, 0xDD, 0xCC, 0xBB, 0xAA]);
    assert_eq!(bdaddr_from_le_bytes(&le), "AA:BB:CC:DD:EE:FF");
    assert!(bdaddr_to_le_bytes("AA:BB:CC:DD:EE").is_err());
    assert!(bdaddr_to_le_bytes("ZZ:BB:CC:DD:EE:FF").is_err());
}

#[test]
fn mgmt_frame_encode_decode_roundtrip() {
    let frame = encode_mgmt_frame(0x0019, 0, &[1, 2, 3, 4]).expect("encode");
    assert_eq!(&frame[..6], &[0x19, 0x00, 0x00, 0x00, 0x04, 0x00]);
    let dec = decode_mgmt_frame(&frame).expect("decode");
    assert_eq!(dec.event, 0x0019);
    assert_eq!(dec.index, 0);
    assert_eq!(dec.params, vec![1, 2, 3, 4]);
}

#[test]
fn ad_builder_presets_produce_valid_ltv_and_roundtrip_decode() {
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
            beacon_target: match preset {
                BleAdvPreset::Ibeacon => Some("e2c56db5-dffb-48d2-b060-d0f5a71096e0:7:42"),
                BleAdvPreset::EddystoneUrl => Some("https://svc0.org/edge"),
                _ => None,
            },
            tx_power_dbm: Some(-55),
            adapter_name: "svc0-node",
            raw_unchecked: false,
        })
        .expect("build preset");

        assert!(
            built.adv_data.len() <= 31,
            "{preset:?} adv len {} > 31",
            built.adv_data.len()
        );
        validate_ble_ad_ltv(&built.adv_data).expect("valid adv LTV");
        if !built.scan_rsp_data.is_empty() {
            assert!(built.scan_rsp_data.len() <= 31);
            validate_ble_ad_ltv(&built.scan_rsp_data).expect("valid scan_rsp LTV");
        }

        let mut combined = built.adv_data.clone();
        combined.extend_from_slice(&built.scan_rsp_data);
        let parsed = decode_ble_ad(&combined);
        assert_eq!(parsed.name.as_deref(), Some("svc0-node"));

        match preset {
            BleAdvPreset::BthomeTelemetry => {
                let s = parsed.sensor.expect("BTHome sensor");
                assert_eq!(s.format, "BTHome v2");
                assert!(s.temperature_c.is_some());
                assert!(s.battery_pct.is_some());
            }
            BleAdvPreset::Ibeacon => {
                let s = parsed.sensor.expect("iBeacon sensor");
                assert_eq!(s.format, "iBeacon");
                assert_eq!(parsed.manufacturer_id, Some(0x004C));
                let ex = s.extra.unwrap();
                assert!(ex.contains("major=7 minor=42"));
            }
            BleAdvPreset::EddystoneUrl => {
                let s = parsed.sensor.expect("Eddystone sensor");
                assert_eq!(s.format, "Eddystone-URL");
                let ex = s.extra.unwrap();
                assert!(ex.contains("https://svc0.org/edge"));
            }
            BleAdvPreset::GattPeripheral => {
                assert!(parsed.service_uuids.contains(&"181a".to_string()));
                assert!(parsed.service_uuids.contains(&"180f".to_string()));
            }
            BleAdvPreset::Custom => unreachable!(),
        }
    }
}

#[test]
fn iot_decoders_handle_bthome_atc_pvvx_ruuvi_and_eddystone_tlm() {
    // BTHome v2 rich packet: battery, -12.34 C, hum 65.50%, press 1013.25 hPa, lux 123.45,
    // voltage 3120 mV, door open, motion, button press=2
    let temp_le = (-1234i16).to_le_bytes();
    let hum_le = 6550u16.to_le_bytes();
    let press_le = 101_325u32.to_le_bytes();
    let lux_le = 12_345u32.to_le_bytes();
    let volt_le = 3120u16.to_le_bytes();
    let mut bthome_data = vec![
        0xD2, 0xFC, 0x40, 0x01, 87, 0x02, temp_le[0], temp_le[1], 0x03, hum_le[0], hum_le[1],
        0x04, press_le[0], press_le[1], press_le[2], 0x05, lux_le[0], lux_le[1], lux_le[2],
        0x0C, volt_le[0], volt_le[1], 0x1A, 0x01, 0x21, 0x01, 0x3A, 0x02,
    ];
    let mut bthome_ad = vec![(1 + bthome_data.len()) as u8, 0x16];
    bthome_ad.append(&mut bthome_data);
    let p1 = decode_ble_ad(&bthome_ad);
    let s1 = p1.sensor.expect("BTHome rich");
    assert_eq!(s1.format, "BTHome v2");
    assert_eq!(s1.battery_pct, Some(87));
    assert!((s1.temperature_c.unwrap() + 12.34).abs() < 0.02);
    assert!((s1.humidity_pct.unwrap() - 65.50).abs() < 0.02);
    assert!((s1.pressure_hpa.unwrap() - 1013.25).abs() < 0.05);
    assert!((s1.illuminance_lux.unwrap() - 123.45).abs() < 0.05);
    assert_eq!(s1.voltage_mv, Some(3120));
    assert_eq!(s1.contact_open, Some(true));
    assert_eq!(s1.motion, Some(true));
    assert_eq!(s1.button_event, Some(2));

    // ATC1441 (13B BE)
    let mut atc = vec![16, 0x16, 0x1A, 0x18, 0xAA, 0xBB, 0xCC, 0x11, 0x22, 0x33];
    atc.extend_from_slice(&225i16.to_be_bytes()); // 22.5 C
    atc.push(55); // 55%
    atc.push(91); // 91% bat
    atc.extend_from_slice(&2980u16.to_be_bytes());
    atc.push(1);
    let s2 = decode_ble_ad(&atc).sensor.expect("ATC1441");
    assert_eq!(s2.format, "ATC1441");
    assert!((s2.temperature_c.unwrap() - 22.5).abs() < 0.05);
    assert_eq!(s2.humidity_pct, Some(55.0));
    assert_eq!(s2.battery_pct, Some(91));
    assert_eq!(s2.voltage_mv, Some(2980));

    // PVVX (15B LE)
    let mut pvvx = vec![18, 0x16, 0x1A, 0x18, 0x33, 0x22, 0x11, 0xCC, 0xBB, 0xAA];
    pvvx.extend_from_slice(&2345i16.to_le_bytes()); // 23.45 C
    pvvx.extend_from_slice(&4812u16.to_le_bytes()); // 48.12%
    pvvx.extend_from_slice(&3010u16.to_le_bytes()); // 3010 mV
    pvvx.push(95);
    pvvx.push(2);
    pvvx.push(0x04);
    let s3 = decode_ble_ad(&pvvx).sensor.expect("PVVX");
    assert_eq!(s3.format, "PVVX");
    assert!((s3.temperature_c.unwrap() - 23.45).abs() < 0.02);
    assert!((s3.humidity_pct.unwrap() - 48.12).abs() < 0.02);
    assert_eq!(s3.voltage_mv, Some(3010));
    assert_eq!(s3.battery_pct, Some(95));

    // Eddystone-TLM (frame 0x20)
    let mut tlm = vec![17, 0x16, 0xAA, 0xFE, 0x20, 0x00];
    tlm.extend_from_slice(&3050u16.to_be_bytes());
    tlm.extend_from_slice(&(25i16 * 256).to_be_bytes()); // 25.0 C
    tlm.extend_from_slice(&1200u32.to_be_bytes());
    tlm.extend_from_slice(&3600u32.to_be_bytes()); // 360.0s
    let s4 = decode_ble_ad(&tlm).sensor.expect("Eddystone-TLM");
    assert_eq!(s4.format, "Eddystone-TLM");
    assert_eq!(s4.voltage_mv, Some(3050));
    assert!((s4.temperature_c.unwrap() - 25.0).abs() < 0.01);
    assert!(s4.extra.unwrap().contains("uptime=360.0s"));

    // 128-bit UUID LE decoding
    let mut u128_le = encode_att_uuid(NUS_SVC_UUID).expect("encode 128-bit uuid");
    let mut ad_u128 = vec![(1 + u128_le.len()) as u8, 0x07];
    ad_u128.append(&mut u128_le);
    let p5 = decode_ble_ad(&ad_u128);
    assert_eq!(p5.service_uuids, vec![NUS_SVC_UUID.to_string()]);
}

#[test]
fn att_pdu_codec_and_local_gatt_table_roundtrip() {
    assert_eq!(resolve_gatt_target_uuid("temperature").as_deref(), Some("2a6e"));
    assert_eq!(
        resolve_gatt_target_uuid("nordic_uart").as_deref(),
        Some(NUS_SVC_UUID)
    );
    assert_eq!(
        parse_att_uuid(&encode_att_uuid(NUS_RX_UUID).unwrap()).unwrap(),
        NUS_RX_UUID
    );

    let (_, temp_dec) = decode_characteristic_value("2a6e", &2350i16.to_le_bytes());
    assert_eq!(temp_dec.as_deref(), Some("23.50 C"));
    let (_, bat_dec) = decode_characteristic_value("2a19", &[87]);
    assert_eq!(bat_dec.as_deref(), Some("87%"));

    for pdu in [
        AttPdu::ErrorResponse {
            req_opcode: 0x0A,
            handle: 0x0003,
            error_code: 0x02,
        },
        AttPdu::ExchangeMtuReq { client_rx_mtu: 247 },
        AttPdu::ExchangeMtuRsp { server_rx_mtu: 247 },
        AttPdu::ReadByGroupTypeReq {
            start_handle: 1,
            end_handle: 0xFFFF,
            uuid: vec![0x00, 0x28],
        },
        AttPdu::ReadReq { handle: 0x0003 },
        AttPdu::ReadRsp {
            value: vec![0x2E, 0x09],
        },
        AttPdu::WriteReq {
            handle: 0x0003,
            value: vec![1, 2, 3],
        },
        AttPdu::WriteRsp,
        AttPdu::WriteCmd {
            handle: 0x0003,
            value: vec![4, 5],
        },
        AttPdu::HandleValueNotification {
            handle: 0x0003,
            value: vec![88],
        },
    ] {
        let enc = pdu.encode();
        let dec = AttPdu::decode(&enc).expect("decode ATT PDU");
        assert_eq!(dec, pdu);
    }

    let mut tbl = GattServerTable::from_config(&GattServerConfigDoc {
        enabled: true,
        profile: Some("nordic_uart".to_string()),
        service_uuid: None,
        char_uuid: None,
        value_hex: None,
        permissions: None,
        security: Some(BleSecurityLevel::Medium),
    })
    .expect("build nordic_uart table");

    let mut mtu = 23u16;
    let mut cccd = BTreeMap::new();
    let (rsp, _) = tbl.process_pdu(&mut mtu, &mut cccd, AttPdu::ExchangeMtuReq { client_rx_mtu: 247 });
    assert_eq!(rsp, Some(AttPdu::ExchangeMtuRsp { server_rx_mtu: 247 }));
    assert_eq!(mtu, 247);

    let rep = tbl.to_inspect_report("B8:27:EB:00:5A:01");
    assert_eq!(rep.services.len(), 1);
    let rx_h = rep.services[0].characteristics[0].value_handle;
    let tx_cccd = rep.services[0].characteristics[1].cccd_handle.expect("tx cccd");

    let (w_rsp, evt) = tbl.process_pdu(
        &mut mtu,
        &mut cccd,
        AttPdu::WriteReq {
            handle: rx_h,
            value: b"hello".to_vec(),
        },
    );
    assert_eq!(w_rsp, Some(AttPdu::WriteRsp));
    assert_eq!(evt, Some((NUS_RX_UUID.to_string(), b"hello".to_vec())));

    let _ = tbl.process_pdu(
        &mut mtu,
        &mut cccd,
        AttPdu::WriteReq {
            handle: tx_cccd,
            value: vec![0x01, 0x00],
        },
    );
    let tx_h = rep.services[0].characteristics[1].value_handle;
    assert_eq!(cccd.get(&tx_cccd), None);
    assert_eq!(cccd.get(&tx_h), Some(&true));
}

#[test]
fn bond_vault_enforces_0600_and_merges_ltk_irk() {
    let root = temp_ble_root();
    upsert_bond(
        &root,
        BleBondRecord {
            bdaddr: "aa:bb:cc:11:22:33".to_string(),
            addr_type: BleAddrType::Random,
            security: BleSecurityLevel::Fips,
            authenticated: true,
            ltk_hex: "00112233445566778899aabbccddeeff".to_string(),
            ediv: 12,
            rand: 99,
            enc_size: 16,
            irk_hex: None,
        },
    )
    .expect("upsert LTK");

    upsert_bond(
        &root,
        BleBondRecord {
            bdaddr: "AA:BB:CC:11:22:33".to_string(),
            addr_type: BleAddrType::Random,
            security: BleSecurityLevel::Fips,
            authenticated: true,
            ltk_hex: String::new(),
            ediv: 0,
            rand: 0,
            enc_size: 16,
            irk_hex: Some("ffeeddccbbaa99887766554433221100".to_string()),
        },
    )
    .expect("merge IRK");

    let bonds = load_bonds(&root).expect("load bonds");
    assert_eq!(bonds.len(), 1);
    assert_eq!(bonds[0].bdaddr, "AA:BB:CC:11:22:33");
    assert_eq!(bonds[0].ltk_hex, "00112233445566778899aabbccddeeff");
    assert_eq!(
        bonds[0].irk_hex.as_deref(),
        Some("ffeeddccbbaa99887766554433221100")
    );

    let mode = fs::metadata(bond_vault_path(&root))
        .expect("vault metadata")
        .permissions()
        .mode()
        & 0o777;
    assert_eq!(mode, 0o600);

    assert!(remove_bond(&root, "AA:BB:CC:11:22:33").expect("remove"));
    assert!(load_bonds(&root).unwrap().is_empty());

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn vhci_device_model_handles_hci_init_and_flushes_synthetic_adv() {
    let mut dev = VhciDeviceModel::new([0x04, 0x03, 0x02, 0x01, 0xAA, 0x00]);
    dev.queue_le_adv_report(
        [0x33, 0x22, 0x11, 0x38, 0xC1, 0xA4],
        BleAddrType::Random,
        -49,
        &[0x02, 0x01, 0x06, 0x06, 0x16, 0xD2, 0xFC, 0x40, 0x01, 90],
    );

    // HCI Reset (0x0C03)
    let r1 = dev.handle_h4_packet(&[0x01, 0x03, 0x0C, 0x00]);
    assert_eq!(r1.len(), 1);
    assert_eq!(&r1[0][..7], &[0x04, 0x0E, 0x04, 0x01, 0x03, 0x0C, 0x00]);

    // Read BD_ADDR (0x1009)
    let r2 = dev.handle_h4_packet(&[0x01, 0x09, 0x10, 0x00]);
    assert_eq!(&r2[0][7..13], &[0x04, 0x03, 0x02, 0x01, 0xAA, 0x00]);

    // LE Set Scan Enable (0x200C, enable=1) -> Command Complete + queued LE Advertising Report
    let r3 = dev.handle_h4_packet(&[0x01, 0x0C, 0x20, 0x02, 0x01, 0x00]);
    assert_eq!(r3.len(), 2);
    assert_eq!(r3[1][1], 0x3E); // LE Meta Event
    assert_eq!(r3[1][3], 0x02); // LE Advertising Report

    let _ = dev.commands_seen.len();
}

#[test]
fn simulated_ble_tools_and_snapshot_rollbacks_roundtrip() {
    let root = temp_ble_root();
    let exec = KernelSyscallExecutor::with_root(root.clone());

    let events: Arc<Mutex<Vec<KernelEvent>>> = Arc::new(Mutex::new(Vec::new()));
    let events_sink = Arc::clone(&events);
    register_ble_event_sink(Arc::new(move |ev| {
        if let Ok(mut g) = events_sink.lock() {
            g.push(ev);
        }
    }));

    // 1. BleStatus
    let st = exec.execute(&SysAdminTool::BleStatus);
    assert!(st.ok, "BleStatus failed: {:?}", st.error);
    match st.output {
        Some(ToolOutput::BleAdapter(a)) => {
            assert!(a.present && a.powered && a.backend == "ble-sim");
        }
        other => panic!("unexpected BleStatus output: {other:?}"),
    }

    // 2. BleConfigureAdapter + snapshot/rollback
    let cfg_tool = SysAdminTool::BleConfigureAdapter {
        powered: Some(true),
        name: Some("svc0-edge-ble".to_string()),
        connectable: Some(true),
        bondable: Some(true),
        sc_mode: Some(BleScMode::Only),
        io_cap: Some(BleIoCapability::KeyboardDisplay),
        privacy: Some(true),
        passkey: Some(654321),
    };
    let snap_cfg = exec.snapshot_before(&cfg_tool).unwrap().unwrap();
    assert!(exec.execute(&cfg_tool).ok);
    assert!(exec.health_probe(&snap_cfg).is_ok());

    let st2 = exec.execute(&SysAdminTool::BleStatus);
    match st2.output {
        Some(ToolOutput::BleAdapter(a)) => {
            assert_eq!(a.name, "svc0-edge-ble");
            assert_eq!(a.sc_mode, BleScMode::Only);
            assert!(a.privacy && a.passkey_armed);
        }
        other => panic!("unexpected BleStatus output: {other:?}"),
    }
    exec.restore_snapshot(&snap_cfg).expect("restore adapter");
    match exec.execute(&SysAdminTool::BleStatus).output {
        Some(ToolOutput::BleAdapter(a)) => assert_eq!(a.name, "svc0-ble"),
        other => panic!("unexpected BleStatus output: {other:?}"),
    }

    // 3. BleScan (IoT decode + filter + RSSI sort)
    let scan = exec.execute(&SysAdminTool::BleScan {
        duration_ms: Some(250),
        filter: None,
        decode_iot: Some(true),
    });
    assert!(scan.ok, "BleScan failed: {:?}", scan.error);
    match scan.output {
        Some(ToolOutput::BleDevices(devs)) => {
            assert_eq!(devs.len(), 3);
            assert!(devs[0].rssi_dbm >= devs[1].rssi_dbm);
            assert!(devs.iter().any(|d| {
                d.sensor
                    .as_ref()
                    .is_some_and(|s| s.format == "BTHome v2" && s.battery_pct == Some(92))
            }));
            assert!(devs.iter().any(|d| {
                d.sensor
                    .as_ref()
                    .is_some_and(|s| s.format == "RuuviTag RAWv2")
            }));
        }
        other => panic!("unexpected BleScan output: {other:?}"),
    }

    // 4. BleConfigureAdvertising + snapshot/rollback
    let adv_tool = SysAdminTool::BleConfigureAdvertising {
        enabled: true,
        instance: Some(1),
        preset: Some(BleAdvPreset::BthomeTelemetry),
        raw_adv_hex: None,
        raw_scan_rsp_hex: None,
        beacon_target: None,
        interval_ms: Some(200),
        tx_power_dbm: Some(0),
        connectable: Some(false),
        raw_unchecked: Some(false),
    };
    let snap_adv = exec.snapshot_before(&adv_tool).unwrap().unwrap();
    assert!(exec.execute(&adv_tool).ok);
    assert!(exec.health_probe(&snap_adv).is_ok());
    exec.restore_snapshot(&snap_adv).expect("restore adv");
    match exec.execute(&SysAdminTool::BleStatus).output {
        Some(ToolOutput::BleAdapter(a)) => assert!(a.active_adv_instances.is_empty()),
        other => panic!("unexpected BleStatus output: {other:?}"),
    }

    // 5. BlePairDevice + snapshot/rollback + BleUnpairDevice
    let pair_tool = SysAdminTool::BlePairDevice {
        bdaddr: "C0:FF:EE:77:88:99".to_string(),
        addr_type: Some(BleAddrType::Public),
        security: Some(BleSecurityLevel::Fips),
        passkey: Some(123456),
    };
    let snap_bond = exec.snapshot_before(&pair_tool).unwrap().unwrap();
    assert!(exec.execute(&pair_tool).ok);
    assert!(exec.health_probe(&snap_bond).is_ok());
    exec.restore_snapshot(&snap_bond).expect("rollback bond");
    assert!(exec.health_probe(&snap_bond).is_err());

    assert!(exec.execute(&pair_tool).ok);
    assert!(
        exec.execute(&SysAdminTool::BleUnpairDevice {
            bdaddr: "C0:FF:EE:77:88:99".to_string()
        })
        .ok
    );

    // 6. BleGattInspect + BleGattRead + BleGattWrite + rollback
    let insp = exec.execute(&SysAdminTool::BleGattInspect {
        bdaddr: "C0:FF:EE:77:88:99".to_string(),
        addr_type: Some(BleAddrType::Public),
        security: None,
    });
    assert!(insp.ok, "BleGattInspect failed: {:?}", insp.error);

    let rd = exec.execute(&SysAdminTool::BleGattRead {
        bdaddr: "C0:FF:EE:77:88:99".to_string(),
        target: "temperature".to_string(),
        addr_type: Some(BleAddrType::Public),
        security: None,
    });
    assert!(rd.ok, "BleGattRead failed: {:?}", rd.error);
    match rd.output {
        Some(ToolOutput::BleGattValue(v)) => {
            assert_eq!(v.decoded_summary.as_deref(), Some("24.10 C"));
        }
        other => panic!("unexpected BleGattRead output: {other:?}"),
    }

    let wr_tool = SysAdminTool::BleGattWrite {
        bdaddr: "C0:FF:EE:77:88:99".to_string(),
        target: "nus_rx".to_string(),
        value_hex: "70696e67".to_string(), // "ping"
        with_response: Some(true),
        addr_type: Some(BleAddrType::Public),
        security: None,
    };
    let snap_gatt = exec.snapshot_before(&wr_tool).unwrap().unwrap();
    assert!(exec.execute(&wr_tool).ok);
    assert!(exec.health_probe(&snap_gatt).is_ok());

    match exec
        .execute(&SysAdminTool::BleGattRead {
            bdaddr: "C0:FF:EE:77:88:99".to_string(),
            target: "nus_rx".to_string(),
            addr_type: Some(BleAddrType::Public),
            security: None,
        })
        .output
    {
        Some(ToolOutput::BleGattValue(v)) => assert_eq!(v.utf8_lossy.as_deref(), Some("ping")),
        other => panic!("unexpected BleGattRead output: {other:?}"),
    }
    exec.restore_snapshot(&snap_gatt).expect("restore gatt write");
    match exec
        .execute(&SysAdminTool::BleGattRead {
            bdaddr: "C0:FF:EE:77:88:99".to_string(),
            target: "nus_rx".to_string(),
            addr_type: Some(BleAddrType::Public),
            security: None,
        })
        .output
    {
        Some(ToolOutput::BleGattValue(v)) => assert_eq!(v.utf8_lossy.as_deref(), Some("idle")),
        other => panic!("unexpected BleGattRead output: {other:?}"),
    }

    // 7. BleConfigureGattServer + rollback
    let srv_tool = SysAdminTool::BleConfigureGattServer {
        enabled: true,
        profile: Some("env_telemetry".to_string()),
        service_uuid: None,
        char_uuid: None,
        value_hex: None,
        permissions: None,
        security: Some(BleSecurityLevel::Medium),
    };
    let snap_srv = exec.snapshot_before(&srv_tool).unwrap().unwrap();
    assert!(exec.execute(&srv_tool).ok);
    assert!(exec.health_probe(&snap_srv).is_ok());
    match exec.execute(&SysAdminTool::BleStatus).output {
        Some(ToolOutput::BleAdapter(a)) => assert!(a.gatt_server_active),
        other => panic!("unexpected BleStatus output: {other:?}"),
    }
    exec.restore_snapshot(&snap_srv).expect("restore gatt server");
    match exec.execute(&SysAdminTool::BleStatus).output {
        Some(ToolOutput::BleAdapter(a)) => assert!(!a.gatt_server_active),
        other => panic!("unexpected BleStatus output: {other:?}"),
    }

    // Verify snapshot fails cleanly if adapter is powered off during advertising probe
    let _ = exec.execute(&SysAdminTool::BleConfigureAdvertising {
        enabled: true,
        instance: Some(2),
        preset: Some(BleAdvPreset::EddystoneUrl),
        raw_adv_hex: None,
        raw_scan_rsp_hex: None,
        beacon_target: Some("https://svc0.dev".to_string()),
        interval_ms: None,
        tx_power_dbm: None,
        connectable: None,
        raw_unchecked: None,
    });
    let _ = exec.execute(&SysAdminTool::BleConfigureAdapter {
        powered: Some(false),
        name: None,
        connectable: None,
        bondable: None,
        sc_mode: None,
        io_cap: None,
        privacy: None,
        passkey: None,
    });
    assert!(exec
        .health_probe(&StateSnapshot::BleAdvertising {
            instance: 2,
            previous_json: None,
        })
        .is_err());

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn strips_control_chars_from_untrusted_rf_strings() {
    for payload in [
        b"\x1b[2J\x1b]0;pwn\x07".as_slice(),
        b"ok\r\n[reflex] fake".as_slice(),
    ] {
        let mut ad = vec![(1 + payload.len()) as u8, 0x09];
        ad.extend_from_slice(payload);
        let parsed = decode_ble_ad(&ad);
        if let Some(decoded) = parsed.name {
            assert!(
                !decoded.chars().any(|c| c.is_control()),
                "control char leaked into AD name: {decoded:?}"
            );
        }

        let (utf8, dec) = decode_characteristic_value(NUS_RX_UUID, payload);
        if let Some(u) = utf8 {
            assert!(!u.chars().any(|c| c.is_control()), "control char in utf8: {u:?}");
        }
        if let Some(d) = dec {
            assert!(!d.chars().any(|c| c.is_control()), "control char in decoded: {d:?}");
        }
    }
}

#[test]
fn att_discovery_rejects_non_monotonic_handles_and_enforces_caps() {
    let mut svcs = Vec::new();
    // Regressing start_handle (0x0003 < cur_start 0x0005)
    let bad_svc = [0x03, 0x00, 0x08, 0x00, 0x1A, 0x18];
    assert_eq!(
        step_primary_services_rsp(0x0005, 6, &bad_svc, &mut svcs).unwrap(),
        None
    );
    assert!(svcs.is_empty());

    // Inverted range (end < start)
    let inv_svc = [0x0A, 0x00, 0x05, 0x00, 0x1A, 0x18];
    assert_eq!(
        step_primary_services_rsp(0x0005, 6, &inv_svc, &mut svcs).unwrap(),
        None
    );

    // Service count cap <= MAX_DISCOVERED_SERVICES
    for i in 0..=MAX_DISCOVERED_SERVICES {
        let s = (i as u16) * 2 + 1;
        let e = s + 1;
        let mut data = Vec::new();
        data.extend_from_slice(&s.to_le_bytes());
        data.extend_from_slice(&e.to_le_bytes());
        data.extend_from_slice(&[0x1A, 0x18]);
        let next = step_primary_services_rsp(s, 6, &data, &mut svcs).unwrap();
        if svcs.len() >= MAX_DISCOVERED_SERVICES {
            assert_eq!(next, None);
            break;
        }
    }
    assert_eq!(svcs.len(), MAX_DISCOVERED_SERVICES);

    // Non-monotonic characteristic handles & cap <= MAX_DISCOVERED_CHARS_PER_SERVICE
    let mut chars = Vec::new();
    let bad_ch = [0x04, 0x00, 0x02, 0x05, 0x00, 0x6E, 0x2A];
    assert_eq!(
        step_characteristics_rsp(0x0006, 0x0020, 7, &bad_ch, &mut chars).unwrap(),
        None
    );
    for i in 0..=MAX_DISCOVERED_CHARS_PER_SERVICE {
        let h = (i as u16) + 1;
        let mut data = Vec::new();
        data.extend_from_slice(&h.to_le_bytes());
        data.push(0x02);
        data.extend_from_slice(&(h + 100).to_le_bytes());
        data.extend_from_slice(&[0x6E, 0x2A]);
        let next = step_characteristics_rsp(h, 0x1000, 7, &data, &mut chars).unwrap();
        if chars.len() >= MAX_DISCOVERED_CHARS_PER_SERVICE {
            assert_eq!(next, None);
            break;
        }
    }
    assert_eq!(chars.len(), MAX_DISCOVERED_CHARS_PER_SERVICE);
}

#[test]
fn smp_user_confirm_and_strict_bdaddr_checks() {
    assert!(bdaddr_to_le_bytes("+A:BB:CC:DD:EE:FF").is_err());
    // Unsolicited confirm_hint == 0 (MITM numeric comparison) must NEVER auto-accept.
    assert!(!should_accept_user_confirm(0, BleScMode::On, false));
    assert!(!should_accept_user_confirm(0, BleScMode::Only, false));
    // Just-Works confirm_hint != 0 is rejected under BleScMode::Only unless explicit pairing.
    assert!(!should_accept_user_confirm(1, BleScMode::Only, false));
    assert!(should_accept_user_confirm(1, BleScMode::On, false));
    // Explicit active pairing session is allowed.
    assert!(should_accept_user_confirm(0, BleScMode::Only, true));
}

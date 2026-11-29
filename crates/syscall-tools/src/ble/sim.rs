//! Deterministic rootless BLE simulator (`<root>/run/svc0-ble-sim/`) used whenever
//! `KernelSyscallExecutor` operates against a non-`/` test sysroot (`with_root(tmp)`).
//!
//! Zero `unsafe`: exercises the exact AD LTV codecs (`adv_iot`), `0600` bond vault (`vault`),
//! GATT attribute resolution (`att`), and `StateSnapshot` rollback paths without root or HCI hardware.

use std::collections::BTreeMap;
use std::fs;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};

use abi_contract::{
    decode_valid_hex, validate_ble_ad_ltv, BleAdapterStatus, BleAddrType, BleAdvPreset,
    BleDeviceSummary, BleGattCharSummary, BleGattInspectReport, BleGattReadData,
    BleGattServiceSummary, BleIoCapability, BleScMode, BleSecurityLevel, KernelEvent,
    StateSnapshot, MAX_BLE_GATT_HEX_CHARS, MAX_BLE_SCAN_ROWS,
};
use serde::{Deserialize, Serialize};

use crate::ble::adv_iot::{build_adv_payload, decode_ble_ad, AdvBuildRequest};
use crate::ble::att::{
    alias_for_uuid, decode_characteristic_value, parse_handle_target, resolve_gatt_target_uuid,
    GattServerConfigDoc, GattServerTable, NUS_RX_UUID, NUS_SVC_UUID, NUS_TX_UUID,
};
use crate::ble::mgmt::{encode_hex, AdapterSnapshotDoc};
use crate::ble::vault::{
    find_bond, load_bonds, normalize_bdaddr, project_bond_summaries, read_raw_vault_bytes,
    remove_bond, restore_raw_vault_bytes, upsert_bond, BleBondRecord,
};
use crate::emit_ble_event;

fn sim_dir(root: &Path) -> PathBuf {
    root.join("run/svc0-ble-sim")
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SimAdvState {
    pub instance: u8,
    pub adv_hex: String,
    pub scan_rsp_hex: String,
    pub interval_ms: u32,
    pub tx_power_dbm: i32,
    pub connectable: bool,
    pub raw_unchecked: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SimAdapterState {
    pub controller_index: u16,
    pub present: bool,
    pub bdaddr: String,
    pub name: String,
    pub powered: bool,
    pub le_enabled: bool,
    pub connectable: bool,
    pub bondable: bool,
    pub sc_mode: BleScMode,
    pub io_cap: BleIoCapability,
    pub privacy: bool,
    pub passkey: Option<u32>,
    pub active_adv: BTreeMap<u8, SimAdvState>,
    pub connected_peers: Vec<String>,
}

impl Default for SimAdapterState {
    fn default() -> Self {
        Self {
            controller_index: 0,
            present: true,
            bdaddr: "B8:27:EB:00:5A:01".to_string(),
            name: "svc0-ble".to_string(),
            powered: true,
            le_enabled: true,
            connectable: true,
            bondable: true,
            sc_mode: BleScMode::On,
            io_cap: BleIoCapability::NoInputNoOutput,
            privacy: false,
            passkey: None,
            active_adv: BTreeMap::new(),
            connected_peers: Vec::new(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SimGattChar {
    pub handle: u16,
    pub value_handle: u16,
    pub uuid: String,
    pub properties: Vec<String>,
    pub cccd_handle: Option<u16>,
    pub value_hex: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SimGattService {
    pub start_handle: u16,
    pub end_handle: u16,
    pub uuid: String,
    pub characteristics: Vec<SimGattChar>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SimPeerDevice {
    pub bdaddr: String,
    pub addr_type: BleAddrType,
    pub rssi_dbm: i8,
    pub connectable: bool,
    pub adv_hex: String,
    pub services: Vec<SimGattService>,
}

fn load_adapter(root: &Path) -> Result<SimAdapterState, String> {
    let dir = sim_dir(root);
    fs::create_dir_all(&dir)
        .map_err(|e| format!("failed creating BLE sim dir '{}': {e}", dir.display()))?;
    let path = dir.join("adapter.json");
    match fs::read_to_string(&path) {
        Ok(raw) => serde_json::from_str(&raw)
            .map_err(|e| format!("corrupt sim adapter '{}': {e}", path.display())),
        Err(e) if e.kind() == ErrorKind::NotFound => {
            let st = SimAdapterState::default();
            save_adapter(root, &st)?;
            Ok(st)
        }
        Err(e) => Err(format!("failed reading sim adapter '{}': {e}", path.display())),
    }
}

fn save_adapter(root: &Path, st: &SimAdapterState) -> Result<(), String> {
    let dir = sim_dir(root);
    fs::create_dir_all(&dir)
        .map_err(|e| format!("failed creating BLE sim dir '{}': {e}", dir.display()))?;
    let json = serde_json::to_string_pretty(st)
        .map_err(|e| format!("failed serializing BLE sim adapter: {e}"))?;
    fs::write(dir.join("adapter.json"), json)
        .map_err(|e| format!("failed writing BLE sim adapter: {e}"))
}

fn default_sim_devices() -> Vec<SimPeerDevice> {
    // 1. BTHome v2 sensor: Flags + Name "BTHome-Env" + BTHome v2 (bat 92%, temp 23.45C, hum 48.20%)
    let mut bthome_adv = vec![0x02, 0x01, 0x06, 0x0B, 0x09];
    bthome_adv.extend_from_slice(b"BTHome-Env");
    bthome_adv.extend_from_slice(&[
        0x0C, 0x16, 0xD2, 0xFC, 0x40, // BTHome v2 unencrypted
        0x01, 92, // battery 92%
        0x02, 0x29, 0x09, // temp 2345 (23.45 C)
        0x03, 0xD4, 0x12, // hum 4820 (48.20 %)
    ]);

    // 2. RuuviTag RAWv2: Flags + Name "Ruuvi 5566" + Mfg 0x0499 fmt 0x05 (21.50C, 50.00%, 1013.25hPa, 2950mV)
    let mut ruuvi_adv = vec![0x02, 0x01, 0x06, 0x0B, 0x09];
    ruuvi_adv.extend_from_slice(b"Ruuvi 5566");
    let temp_be = 4300i16.to_be_bytes(); // 4300 * 0.005 = 21.50 C
    let hum_be = 20_000u16.to_be_bytes(); // 20000 * 0.0025 = 50.00 %
    let press_be = 51_325u16.to_be_bytes(); // (51325 + 50000) / 100 = 1013.25 hPa
    let power_be = (((2950u16 - 1600) << 5) | 0x04).to_be_bytes();
    ruuvi_adv.extend_from_slice(&[
        27, 0xFF, 0x99, 0x04, 0x05, temp_be[0], temp_be[1], hum_be[0], hum_be[1], press_be[0],
        press_be[1], 0x00, 0x00, 0x00, 0x00, 0x03, 0xE8, power_be[0], power_be[1], 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    ]);

    // 3. Connectable GATT Peripheral ("svc0-sensor")
    let mut gatt_adv = vec![0x02, 0x01, 0x06, 0x05, 0x03, 0x1A, 0x18, 0x0F, 0x18, 0x0C, 0x09];
    gatt_adv.extend_from_slice(b"svc0-sensor");

    vec![
        SimPeerDevice {
            bdaddr: "A4:C1:38:11:22:33".to_string(),
            addr_type: BleAddrType::Random,
            rssi_dbm: -52,
            connectable: false,
            adv_hex: encode_hex(&bthome_adv),
            services: Vec::new(),
        },
        SimPeerDevice {
            bdaddr: "D8:A0:1D:44:55:66".to_string(),
            addr_type: BleAddrType::Random,
            rssi_dbm: -64,
            connectable: false,
            adv_hex: encode_hex(&ruuvi_adv),
            services: Vec::new(),
        },
        SimPeerDevice {
            bdaddr: "C0:FF:EE:77:88:99".to_string(),
            addr_type: BleAddrType::Public,
            rssi_dbm: -48,
            connectable: true,
            adv_hex: encode_hex(&gatt_adv),
            services: vec![
                SimGattService {
                    start_handle: 0x0001,
                    end_handle: 0x0007,
                    uuid: "181a".to_string(),
                    characteristics: vec![
                        SimGattChar {
                            handle: 0x0002,
                            value_handle: 0x0003,
                            uuid: "2a6e".to_string(),
                            properties: vec!["read".to_string(), "notify".to_string()],
                            cccd_handle: Some(0x0004),
                            value_hex: encode_hex(&2410i16.to_le_bytes()),
                        },
                        SimGattChar {
                            handle: 0x0005,
                            value_handle: 0x0006,
                            uuid: "2a6f".to_string(),
                            properties: vec!["read".to_string(), "notify".to_string()],
                            cccd_handle: Some(0x0007),
                            value_hex: encode_hex(&4500u16.to_le_bytes()),
                        },
                    ],
                },
                SimGattService {
                    start_handle: 0x0008,
                    end_handle: 0x000B,
                    uuid: "180f".to_string(),
                    characteristics: vec![SimGattChar {
                        handle: 0x0009,
                        value_handle: 0x000A,
                        uuid: "2a19".to_string(),
                        properties: vec!["read".to_string(), "notify".to_string()],
                        cccd_handle: Some(0x000B),
                        value_hex: "58".to_string(), // 88%
                    }],
                },
                SimGattService {
                    start_handle: 0x000C,
                    end_handle: 0x0010,
                    uuid: "180a".to_string(),
                    characteristics: vec![
                        SimGattChar {
                            handle: 0x000D,
                            value_handle: 0x000E,
                            uuid: "2a00".to_string(),
                            properties: vec!["read".to_string()],
                            cccd_handle: None,
                            value_hex: encode_hex(b"svc0-sensor"),
                        },
                        SimGattChar {
                            handle: 0x000F,
                            value_handle: 0x0010,
                            uuid: "2a26".to_string(),
                            properties: vec!["read".to_string()],
                            cccd_handle: None,
                            value_hex: encode_hex(b"0.2.0"),
                        },
                    ],
                },
                SimGattService {
                    start_handle: 0x0011,
                    end_handle: 0x0016,
                    uuid: NUS_SVC_UUID.to_string(),
                    characteristics: vec![
                        SimGattChar {
                            handle: 0x0012,
                            value_handle: 0x0013,
                            uuid: NUS_RX_UUID.to_string(),
                            properties: vec!["read".to_string(), "write".to_string(), "write_cmd".to_string()],
                            cccd_handle: None,
                            value_hex: encode_hex(b"idle"),
                        },
                        SimGattChar {
                            handle: 0x0014,
                            value_handle: 0x0015,
                            uuid: NUS_TX_UUID.to_string(),
                            properties: vec!["read".to_string(), "notify".to_string()],
                            cccd_handle: Some(0x0016),
                            value_hex: encode_hex(b"ready"),
                        },
                    ],
                },
            ],
        },
    ]
}

pub fn seed_or_load_devices(root: &Path) -> Result<Vec<SimPeerDevice>, String> {
    let dir = sim_dir(root);
    fs::create_dir_all(&dir)
        .map_err(|e| format!("failed creating BLE sim dir '{}': {e}", dir.display()))?;
    let path = dir.join("devices.json");
    match fs::read_to_string(&path) {
        Ok(raw) => serde_json::from_str(&raw)
            .map_err(|e| format!("corrupt sim devices '{}': {e}", path.display())),
        Err(e) if e.kind() == ErrorKind::NotFound => {
            let devs = default_sim_devices();
            save_devices(root, &devs)?;
            Ok(devs)
        }
        Err(e) => Err(format!("failed reading sim devices '{}': {e}", path.display())),
    }
}

pub fn save_devices(root: &Path, devs: &[SimPeerDevice]) -> Result<(), String> {
    let dir = sim_dir(root);
    fs::create_dir_all(&dir)
        .map_err(|e| format!("failed creating BLE sim dir '{}': {e}", dir.display()))?;
    let json = serde_json::to_string_pretty(devs)
        .map_err(|e| format!("failed serializing BLE sim devices: {e}"))?;
    fs::write(dir.join("devices.json"), json)
        .map_err(|e| format!("failed writing BLE sim devices: {e}"))
}

fn load_gatt_server(root: &Path) -> Result<GattServerConfigDoc, String> {
    let dir = sim_dir(root);
    fs::create_dir_all(&dir)
        .map_err(|e| format!("failed creating BLE sim dir '{}': {e}", dir.display()))?;
    let path = dir.join("gatt_server.json");
    match fs::read_to_string(&path) {
        Ok(raw) => serde_json::from_str(&raw)
            .map_err(|e| format!("corrupt sim gatt_server '{}': {e}", path.display())),
        Err(e) if e.kind() == ErrorKind::NotFound => Ok(GattServerConfigDoc::default()),
        Err(e) => Err(format!("failed reading sim gatt_server '{}': {e}", path.display())),
    }
}

fn save_gatt_server(root: &Path, cfg: &GattServerConfigDoc) -> Result<(), String> {
    let dir = sim_dir(root);
    fs::create_dir_all(&dir)
        .map_err(|e| format!("failed creating BLE sim dir '{}': {e}", dir.display()))?;
    let json = serde_json::to_string_pretty(cfg)
        .map_err(|e| format!("failed serializing sim gatt_server: {e}"))?;
    fs::write(dir.join("gatt_server.json"), json)
        .map_err(|e| format!("failed writing sim gatt_server: {e}"))
}

// ---------------------------------------------------------------------------
// Simulated Tool Execution
// ---------------------------------------------------------------------------

pub fn sim_ble_status(root: &Path) -> Result<BleAdapterStatus, String> {
    let st = load_adapter(root)?;
    let bonds = project_bond_summaries(&load_bonds(root)?);
    let gatt_srv = load_gatt_server(root)?;
    Ok(BleAdapterStatus {
        controller_index: st.controller_index,
        present: st.present,
        bdaddr: st.bdaddr,
        name: st.name,
        powered: st.powered,
        le_enabled: st.le_enabled,
        connectable: st.connectable,
        bondable: st.bondable,
        sc_mode: st.sc_mode,
        io_cap: st.io_cap,
        privacy: st.privacy,
        passkey_armed: st.passkey.is_some(),
        active_adv_instances: st.active_adv.keys().copied().collect(),
        connected_peers: st.connected_peers,
        bonds,
        gatt_server_active: gatt_srv.enabled,
        backend: "ble-sim".to_string(),
    })
}

#[allow(clippy::too_many_arguments)]
pub fn sim_configure_adapter(
    root: &Path,
    powered: Option<bool>,
    name: Option<&str>,
    connectable: Option<bool>,
    bondable: Option<bool>,
    sc_mode: Option<BleScMode>,
    io_cap: Option<BleIoCapability>,
    privacy: Option<bool>,
    passkey: Option<u32>,
) -> Result<String, String> {
    let mut st = load_adapter(root)?;
    if let Some(p) = powered {
        st.powered = p;
    }
    if let Some(n) = name {
        st.name = n.to_string();
    }
    if let Some(c) = connectable {
        st.connectable = c;
    }
    if let Some(b) = bondable {
        st.bondable = b;
    }
    if let Some(sc) = sc_mode {
        st.sc_mode = sc;
    }
    if let Some(cap) = io_cap {
        st.io_cap = cap;
    }
    if let Some(pr) = privacy {
        st.privacy = pr;
    }
    if let Some(pk) = passkey {
        st.passkey = Some(pk);
    }
    save_adapter(root, &st)?;
    Ok(format!(
        "configured simulated BLE hci{} (powered={}, name={:?}, sc={:?}, io={:?}, privacy={})",
        st.controller_index, st.powered, st.name, st.sc_mode, st.io_cap, st.privacy
    ))
}

pub fn sim_ble_scan(
    root: &Path,
    _duration_ms: Option<u32>,
    filter: Option<&str>,
    decode_iot: Option<bool>,
) -> Result<Vec<BleDeviceSummary>, String> {
    let st = load_adapter(root)?;
    if !st.present || !st.powered {
        return Err("simulated BLE controller hci0 is powered off".to_string());
    }
    let want_iot = decode_iot.unwrap_or(true);
    let filter_lc = filter.map(|f| f.to_ascii_lowercase());
    let devs = seed_or_load_devices(root)?;

    let mut out = Vec::new();
    for d in devs {
        let raw = decode_valid_hex(&d.adv_hex, MAX_BLE_GATT_HEX_CHARS).unwrap_or_default();
        let parsed = decode_ble_ad(&raw);
        if let Some(ref f) = filter_lc {
            let name_match = parsed
                .name
                .as_ref()
                .is_some_and(|n| n.to_ascii_lowercase().contains(f));
            let mac_match = d.bdaddr.to_ascii_lowercase().contains(f);
            let fmt_match = parsed
                .sensor
                .as_ref()
                .is_some_and(|s| s.format.to_ascii_lowercase().contains(f));
            if !name_match && !mac_match && !fmt_match {
                continue;
            }
        }
        out.push(BleDeviceSummary {
            bdaddr: d.bdaddr,
            addr_type: d.addr_type,
            rssi_dbm: d.rssi_dbm,
            name: parsed.name,
            connectable: d.connectable,
            service_uuids: parsed.service_uuids,
            manufacturer_id: parsed.manufacturer_id,
            adv_hex: d.adv_hex,
            sensor: if want_iot { parsed.sensor } else { None },
        });
    }
    out.sort_by(|a, b| b.rssi_dbm.cmp(&a.rssi_dbm).then(a.bdaddr.cmp(&b.bdaddr)));
    out.truncate(MAX_BLE_SCAN_ROWS);
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
pub fn sim_configure_advertising(
    root: &Path,
    enabled: bool,
    instance: Option<u8>,
    preset: Option<BleAdvPreset>,
    raw_adv_hex: Option<&str>,
    raw_scan_rsp_hex: Option<&str>,
    beacon_target: Option<&str>,
    interval_ms: Option<u32>,
    tx_power_dbm: Option<i32>,
    connectable: Option<bool>,
    raw_unchecked: Option<bool>,
) -> Result<String, String> {
    let mut st = load_adapter(root)?;
    if !st.present || !st.powered {
        return Err("simulated BLE controller hci0 is powered off".to_string());
    }
    let inst = instance.unwrap_or(1);
    if !enabled {
        st.active_adv.remove(&inst);
        save_adapter(root, &st)?;
        return Ok(format!(
            "stopped simulated BLE advertising instance {inst} on hci0"
        ));
    }

    let chosen = preset.unwrap_or(if raw_adv_hex.is_some() {
        BleAdvPreset::Custom
    } else {
        BleAdvPreset::BthomeTelemetry
    });
    let unchecked = raw_unchecked.unwrap_or(false);
    let built = build_adv_payload(&AdvBuildRequest {
        preset: chosen,
        raw_adv_hex,
        raw_scan_rsp_hex,
        beacon_target,
        tx_power_dbm,
        adapter_name: &st.name,
        raw_unchecked: unchecked,
    })?;

    let is_conn = connectable.unwrap_or(matches!(
        chosen,
        BleAdvPreset::GattPeripheral | BleAdvPreset::Custom
    ));
    let iv = interval_ms.unwrap_or(250);
    let tx = tx_power_dbm.unwrap_or(0);
    let adv_len = built.adv_data.len();
    let rsp_len = built.scan_rsp_data.len();

    st.active_adv.insert(
        inst,
        SimAdvState {
            instance: inst,
            adv_hex: encode_hex(&built.adv_data),
            scan_rsp_hex: encode_hex(&built.scan_rsp_data),
            interval_ms: iv,
            tx_power_dbm: tx,
            connectable: is_conn,
            raw_unchecked: unchecked,
        },
    );
    save_adapter(root, &st)?;

    Ok(format!(
        "enabled simulated BLE advertising instance {inst} ({adv_len} B adv, {rsp_len} B scan_rsp, interval={iv} ms)"
    ))
}

pub fn sim_pair_device(
    root: &Path,
    bdaddr: &str,
    addr_type: Option<BleAddrType>,
    security: Option<BleSecurityLevel>,
    passkey: Option<u32>,
) -> Result<String, String> {
    let st = load_adapter(root)?;
    if !st.present || !st.powered {
        return Err("simulated BLE controller hci0 is powered off".to_string());
    }
    let norm = normalize_bdaddr(bdaddr);
    let atype = addr_type.unwrap_or(BleAddrType::Random);
    let sec = security.unwrap_or(BleSecurityLevel::Medium);
    let authenticated = matches!(sec, BleSecurityLevel::High | BleSecurityLevel::Fips)
        || passkey.is_some()
        || st.passkey.is_some();

    let rec = BleBondRecord {
        bdaddr: norm.clone(),
        addr_type: atype,
        security: sec,
        authenticated,
        ltk_hex: "0123456789abcdef0123456789abcdef".to_string(),
        ediv: 0x0042,
        rand: 0x1122_3344_5566_7788,
        enc_size: 16,
        irk_hex: Some("fedcba9876543210fedcba9876543210".to_string()),
    };
    upsert_bond(root, rec)?;
    emit_ble_event(KernelEvent::BlePairingEvent {
        bdaddr: norm.clone(),
        authenticated,
        status: format!("sim_paired({sec:?})"),
    });
    Ok(format!(
        "paired simulated peer {norm} ({atype:?}, {sec:?}, auth={authenticated})"
    ))
}

pub fn sim_unpair_device(root: &Path, bdaddr: &str) -> Result<String, String> {
    let norm = normalize_bdaddr(bdaddr);
    let removed = remove_bond(root, &norm)?;
    let mut st = load_adapter(root)?;
    st.connected_peers.retain(|p| !p.eq_ignore_ascii_case(&norm));
    save_adapter(root, &st)?;
    Ok(format!(
        "unpaired simulated peer {norm} (vault_removed={removed})"
    ))
}

fn find_sim_peer<'a>(devs: &'a [SimPeerDevice], bdaddr: &str) -> Result<&'a SimPeerDevice, String> {
    let norm = normalize_bdaddr(bdaddr);
    devs.iter()
        .find(|d| d.bdaddr.eq_ignore_ascii_case(&norm))
        .ok_or_else(|| format!("simulated BLE peer {norm} not found"))
}

fn find_sim_peer_mut<'a>(
    devs: &'a mut [SimPeerDevice],
    bdaddr: &str,
) -> Result<&'a mut SimPeerDevice, String> {
    let norm = normalize_bdaddr(bdaddr);
    devs.iter_mut()
        .find(|d| d.bdaddr.eq_ignore_ascii_case(&norm))
        .ok_or_else(|| format!("simulated BLE peer {norm} not found"))
}

fn find_sim_char<'a>(peer: &'a SimPeerDevice, target: &str) -> Result<&'a SimGattChar, String> {
    if let Some(h) = parse_handle_target(target) {
        for svc in &peer.services {
            if let Some(ch) = svc
                .characteristics
                .iter()
                .find(|c| c.value_handle == h || c.handle == h)
            {
                return Ok(ch);
            }
        }
        return Err(format!("GATT handle 0x{h:04x} not found on {}", peer.bdaddr));
    }
    let want = resolve_gatt_target_uuid(target)
        .ok_or_else(|| format!("unknown BLE GATT target '{target}'"))?;
    for svc in &peer.services {
        if let Some(ch) = svc
            .characteristics
            .iter()
            .find(|c| c.uuid.eq_ignore_ascii_case(&want))
        {
            return Ok(ch);
        }
    }
    Err(format!(
        "GATT characteristic '{target}' (uuid={want}) not found on {}",
        peer.bdaddr
    ))
}

fn find_sim_char_mut<'a>(
    peer: &'a mut SimPeerDevice,
    target: &str,
) -> Result<&'a mut SimGattChar, String> {
    if let Some(h) = parse_handle_target(target) {
        for svc in &mut peer.services {
            if let Some(ch) = svc
                .characteristics
                .iter_mut()
                .find(|c| c.value_handle == h || c.handle == h)
            {
                return Ok(ch);
            }
        }
        return Err(format!("GATT handle 0x{h:04x} not found on {}", peer.bdaddr));
    }
    let want = resolve_gatt_target_uuid(target)
        .ok_or_else(|| format!("unknown BLE GATT target '{target}'"))?;
    for svc in &mut peer.services {
        if let Some(ch) = svc
            .characteristics
            .iter_mut()
            .find(|c| c.uuid.eq_ignore_ascii_case(&want))
        {
            return Ok(ch);
        }
    }
    Err(format!(
        "GATT characteristic '{target}' (uuid={want}) not found on {}",
        peer.bdaddr
    ))
}

pub fn sim_gatt_inspect(
    root: &Path,
    bdaddr: &str,
    _addr_type: Option<BleAddrType>,
    security: Option<BleSecurityLevel>,
) -> Result<BleGattInspectReport, String> {
    let st = load_adapter(root)?;
    if !st.present || !st.powered {
        return Err("simulated BLE controller hci0 is powered off".to_string());
    }
    let devs = seed_or_load_devices(root)?;
    let peer = find_sim_peer(&devs, bdaddr)?;
    if !peer.connectable {
        return Err(format!("simulated peer {} is non-connectable", peer.bdaddr));
    }

    let services = peer
        .services
        .iter()
        .map(|s| BleGattServiceSummary {
            start_handle: s.start_handle,
            end_handle: s.end_handle,
            alias: alias_for_uuid(&s.uuid).map(str::to_string),
            uuid: s.uuid.clone(),
            characteristics: s
                .characteristics
                .iter()
                .map(|c| {
                    let bytes =
                        decode_valid_hex(&c.value_hex, MAX_BLE_GATT_HEX_CHARS).unwrap_or_default();
                    let (_, dec) = decode_characteristic_value(&c.uuid, &bytes);
                    BleGattCharSummary {
                        handle: c.handle,
                        value_handle: c.value_handle,
                        uuid: c.uuid.clone(),
                        alias: alias_for_uuid(&c.uuid).map(str::to_string),
                        properties: c.properties.clone(),
                        cccd_handle: c.cccd_handle,
                        sample_value_hex: Some(c.value_hex.clone()),
                        decoded_summary: dec,
                    }
                })
                .collect(),
        })
        .collect();

    Ok(BleGattInspectReport {
        bdaddr: peer.bdaddr.clone(),
        mtu: 247,
        security: security.unwrap_or(BleSecurityLevel::Low),
        services,
    })
}

pub fn sim_gatt_read(
    root: &Path,
    bdaddr: &str,
    target: &str,
    _addr_type: Option<BleAddrType>,
    _security: Option<BleSecurityLevel>,
) -> Result<BleGattReadData, String> {
    let devs = seed_or_load_devices(root)?;
    let peer = find_sim_peer(&devs, bdaddr)?;
    let ch = find_sim_char(peer, target)?;
    let bytes = decode_valid_hex(&ch.value_hex, MAX_BLE_GATT_HEX_CHARS)?;
    let (utf8_lossy, decoded_summary) = decode_characteristic_value(&ch.uuid, &bytes);
    Ok(BleGattReadData {
        bdaddr: peer.bdaddr.clone(),
        target: target.to_string(),
        handle: ch.value_handle,
        uuid: ch.uuid.clone(),
        bytes,
        value_hex: ch.value_hex.clone(),
        utf8_lossy,
        decoded_summary,
    })
}

pub fn sim_gatt_write(
    root: &Path,
    bdaddr: &str,
    target: &str,
    value_hex: &str,
    with_response: Option<bool>,
    _addr_type: Option<BleAddrType>,
    _security: Option<BleSecurityLevel>,
) -> Result<String, String> {
    let bytes = decode_valid_hex(value_hex, MAX_BLE_GATT_HEX_CHARS)?;
    let mut devs = seed_or_load_devices(root)?;
    let peer = find_sim_peer_mut(&mut devs, bdaddr)?;
    let peer_addr = peer.bdaddr.clone();
    let ch = find_sim_char_mut(peer, target)?;
    if !ch.properties.iter().any(|p| p == "write" || p == "write_cmd") {
        return Err(format!(
            "characteristic {} (0x{:04x}) on {} is not writable",
            ch.uuid, ch.value_handle, peer_addr
        ));
    }
    let val_h = ch.value_handle;
    let uuid = ch.uuid.clone();
    ch.value_hex = encode_hex(&bytes);
    save_devices(root, &devs)?;

    let mode = if with_response.unwrap_or(true) {
        "WRITE_REQ"
    } else {
        "WRITE_CMD"
    };
    Ok(format!(
        "wrote {} B to simulated {} {} (handle=0x{:04x}, mode={mode})",
        bytes.len(),
        peer_addr,
        uuid,
        val_h
    ))
}

pub fn sim_configure_gatt_server(root: &Path, cfg: GattServerConfigDoc) -> Result<String, String> {
    let _tbl = GattServerTable::from_config(&cfg)?;
    save_gatt_server(root, &cfg)?;
    if cfg.enabled {
        Ok(format!(
            "started simulated local BLE GATT server (profile={:?}, security={:?})",
            cfg.profile.as_deref().unwrap_or("custom"),
            cfg.security.unwrap_or(BleSecurityLevel::Low)
        ))
    } else {
        Ok("stopped simulated local BLE GATT server".to_string())
    }
}

// ---------------------------------------------------------------------------
// Simulated Snapshots, Restore, and Health Probes
// ---------------------------------------------------------------------------

pub fn sim_snapshot_adapter(root: &Path) -> Result<StateSnapshot, String> {
    let st = load_adapter(root)?;
    let doc = AdapterSnapshotDoc {
        powered: st.powered,
        name: st.name,
        connectable: st.connectable,
        bondable: st.bondable,
        sc_mode: st.sc_mode,
        io_cap: st.io_cap,
        privacy: st.privacy,
        passkey: st.passkey,
    };
    let json = serde_json::to_string(&doc)
        .map_err(|e| format!("failed serializing BleAdapterConfig snapshot: {e}"))?;
    Ok(StateSnapshot::BleAdapterConfig {
        previous_json: json,
    })
}

pub fn sim_snapshot_advertising(root: &Path, instance: u8) -> Result<StateSnapshot, String> {
    let st = load_adapter(root)?;
    let prev = match st.active_adv.get(&instance) {
        Some(spec) => Some(
            serde_json::to_string(spec)
                .map_err(|e| format!("failed serializing BleAdvertising snapshot: {e}"))?,
        ),
        None => None,
    };
    Ok(StateSnapshot::BleAdvertising {
        instance,
        previous_json: prev,
    })
}

pub fn sim_snapshot_bond(root: &Path, bdaddr: &str) -> Result<StateSnapshot, String> {
    let norm = normalize_bdaddr(bdaddr);
    let previous_bonds_json = read_raw_vault_bytes(root)?;
    let had_bond = find_bond(root, &norm)?.is_some();
    Ok(StateSnapshot::BleBond {
        bdaddr: norm,
        previous_bonds_json,
        had_bond,
    })
}

pub fn sim_snapshot_gatt_char(
    root: &Path,
    bdaddr: &str,
    target: &str,
    addr_type: BleAddrType,
    security: BleSecurityLevel,
) -> Result<StateSnapshot, String> {
    let previous_value_hex = sim_gatt_read(root, bdaddr, target, Some(addr_type), Some(security))
        .ok()
        .map(|d| d.value_hex);
    Ok(StateSnapshot::BleGattCharacteristic {
        bdaddr: normalize_bdaddr(bdaddr),
        addr_type,
        security,
        target: target.to_string(),
        previous_value_hex,
    })
}

pub fn sim_snapshot_gatt_table(root: &Path) -> Result<StateSnapshot, String> {
    let cfg = load_gatt_server(root)?;
    let json = serde_json::to_string(&cfg)
        .map_err(|e| format!("failed serializing BleLocalGattTable snapshot: {e}"))?;
    Ok(StateSnapshot::BleLocalGattTable {
        previous_json: json,
    })
}

pub fn sim_restore_snapshot(root: &Path, snapshot: &StateSnapshot) -> Result<String, String> {
    match snapshot {
        StateSnapshot::BleAdapterConfig { previous_json } => {
            let doc: AdapterSnapshotDoc = serde_json::from_str(previous_json)
                .map_err(|e| format!("invalid BleAdapterConfig snapshot: {e}"))?;
            let mut st = load_adapter(root)?;
            st.powered = doc.powered;
            st.name = doc.name;
            st.connectable = doc.connectable;
            st.bondable = doc.bondable;
            st.sc_mode = doc.sc_mode;
            st.io_cap = doc.io_cap;
            st.privacy = doc.privacy;
            st.passkey = doc.passkey;
            save_adapter(root, &st)?;
            Ok("restored simulated BLE adapter configuration".to_string())
        }
        StateSnapshot::BleAdvertising {
            instance,
            previous_json,
        } => {
            let mut st = load_adapter(root)?;
            match previous_json {
                Some(json) => {
                    let prev: SimAdvState = serde_json::from_str(json)
                        .map_err(|e| format!("invalid BleAdvertising snapshot: {e}"))?;
                    st.active_adv.insert(*instance, prev);
                    save_adapter(root, &st)?;
                    Ok(format!(
                        "restored simulated BLE advertising instance {instance}"
                    ))
                }
                None => {
                    st.active_adv.remove(instance);
                    save_adapter(root, &st)?;
                    Ok(format!(
                        "removed simulated BLE advertising instance {instance}"
                    ))
                }
            }
        }
        StateSnapshot::BleBond {
            bdaddr,
            previous_bonds_json,
            ..
        } => {
            restore_raw_vault_bytes(root, previous_bonds_json.as_deref())?;
            Ok(format!("restored BLE bond vault snapshot for {bdaddr}"))
        }
        StateSnapshot::BleGattCharacteristic {
            bdaddr,
            addr_type,
            security,
            target,
            previous_value_hex,
        } => {
            if let Some(hex) = previous_value_hex {
                sim_gatt_write(
                    root,
                    bdaddr,
                    target,
                    hex,
                    Some(true),
                    Some(*addr_type),
                    Some(*security),
                )?;
                Ok(format!(
                    "restored simulated GATT characteristic {target} on {bdaddr}"
                ))
            } else {
                Ok(format!(
                    "no prior GATT value recorded for {target} on {bdaddr}"
                ))
            }
        }
        StateSnapshot::BleLocalGattTable { previous_json } => {
            let cfg: GattServerConfigDoc = serde_json::from_str(previous_json)
                .map_err(|e| format!("invalid BleLocalGattTable snapshot: {e}"))?;
            sim_configure_gatt_server(root, cfg)?;
            Ok("restored simulated local BLE GATT table".to_string())
        }
        _ => Err("sim_restore_snapshot called with non-BLE snapshot".to_string()),
    }
}

pub fn sim_health_probe(root: &Path, snapshot: &StateSnapshot) -> Result<(), String> {
    match snapshot {
        StateSnapshot::BleAdapterConfig { .. } => {
            let st = load_adapter(root)?;
            if !st.present {
                return Err("simulated BLE adapter missing".to_string());
            }
            Ok(())
        }
        StateSnapshot::BleAdvertising { instance, .. } => {
            let st = load_adapter(root)?;
            if !st.present || !st.powered {
                return Err("simulated BLE adapter offline during advertising".to_string());
            }
            if let Some(adv) = st.active_adv.get(instance) {
                if !adv.raw_unchecked {
                    let raw = decode_valid_hex(&adv.adv_hex, MAX_BLE_GATT_HEX_CHARS)?;
                    validate_ble_ad_ltv(&raw)?;
                }
            }
            Ok(())
        }
        StateSnapshot::BleBond { bdaddr, .. } => {
            let bonds = load_bonds(root)?;
            if !bonds.iter().any(|b| b.bdaddr.eq_ignore_ascii_case(bdaddr)) {
                return Err(format!("BLE bond for {bdaddr} missing from vault"));
            }
            Ok(())
        }
        StateSnapshot::BleGattCharacteristic {
            bdaddr,
            addr_type,
            security,
            target,
            ..
        } => {
            sim_gatt_read(root, bdaddr, target, Some(*addr_type), Some(*security)).map(|_| ())
        }
        StateSnapshot::BleLocalGattTable { .. } => {
            let cfg = load_gatt_server(root)?;
            GattServerTable::from_config(&cfg).map(|_| ())
        }
        _ => Ok(()),
    }
}

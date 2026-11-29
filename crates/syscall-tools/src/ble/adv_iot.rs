//! Zero-unsafe BLE Advertising Data (AD LTV) builder and multi-format IoT sensor decoder.
//!
//! Builds Bluetooth Core Spec Vol 3 Part C Sec 11 LTV payloads (`<= 31` B legacy or `<= 251` B
//! extended) and decodes:
//! - BTHome v2 (`0xFCD2`)
//! - ATC1441 & PVVX MiThermometer (`0x181A`)
//! - RuuviTag RAWv2 (`0x0499`, format `0x05`)
//! - Apple iBeacon (`0x004C`, `02 15`)
//! - Google Eddystone-URL & Eddystone-TLM (`0xFEAA`)

use abi_contract::{
    decode_valid_hex, validate_ble_ad_ltv, BleAdvPreset, BleSensorTelemetry, MAX_BLE_ADV_HEX_CHARS,
};

const DEFAULT_IBEACON_UUID: &str = "e2c56db5-dffb-48d2-b060-d0f5a71096e0";
const DEFAULT_EDDYSTONE_URL: &str = "https://svc0.local";

/// Decoded Advertising Data + Scan-Response fields from raw LTV octets.
#[derive(Debug, Clone, PartialEq)]
pub struct ParsedBleAd {
    pub name: Option<String>,
    pub service_uuids: Vec<String>,
    pub manufacturer_id: Option<u16>,
    pub sensor: Option<BleSensorTelemetry>,
}

/// Built Advertising Data and optional Scan-Response payloads ready for MGMT or simulator.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BuiltAdvPayload {
    pub adv_data: Vec<u8>,
    pub scan_rsp_data: Vec<u8>,
    pub flags_in_adv: bool,
}

/// Inputs for [`build_adv_payload`].
#[derive(Debug, Clone)]
pub struct AdvBuildRequest<'a> {
    pub preset: BleAdvPreset,
    pub raw_adv_hex: Option<&'a str>,
    pub raw_scan_rsp_hex: Option<&'a str>,
    pub beacon_target: Option<&'a str>,
    pub tx_power_dbm: Option<i32>,
    pub adapter_name: &'a str,
    pub raw_unchecked: bool,
}

/// Build AD + optional Scan Response LTV payloads for any [`BleAdvPreset`].
pub fn build_adv_payload(req: &AdvBuildRequest<'_>) -> Result<BuiltAdvPayload, String> {
    let custom_scan_rsp = match req.raw_scan_rsp_hex {
        Some(hex) => {
            let bytes = decode_valid_hex(hex, MAX_BLE_ADV_HEX_CHARS)
                .map_err(|e| format!("raw_scan_rsp_hex: {e}"))?;
            if !bytes.is_empty() && !req.raw_unchecked {
                validate_ble_ad_ltv(&bytes)?;
            }
            Some(bytes)
        }
        None => None,
    };

    let (adv_data, default_scan_rsp) = match req.preset {
        BleAdvPreset::Custom => {
            let hex = req
                .raw_adv_hex
                .ok_or_else(|| "custom advertising preset requires raw_adv_hex".to_string())?;
            let bytes = decode_valid_hex(hex, MAX_BLE_ADV_HEX_CHARS)
                .map_err(|e| format!("raw_adv_hex: {e}"))?;
            if bytes.is_empty() {
                return Err("raw_adv_hex must not be empty".to_string());
            }
            if !req.raw_unchecked {
                validate_ble_ad_ltv(&bytes)?;
            }
            (bytes, Vec::new())
        }
        BleAdvPreset::BthomeTelemetry => {
            let adv = build_bthome_telemetry_adv();
            let rsp = build_complete_name_ad(req.adapter_name, 31);
            (adv, rsp)
        }
        BleAdvPreset::Ibeacon => {
            let tx = req.tx_power_dbm.unwrap_or(-59).clamp(-128, 127) as i8;
            let adv = build_ibeacon_adv(req.beacon_target, tx)?;
            let rsp = build_complete_name_ad(req.adapter_name, 31);
            (adv, rsp)
        }
        BleAdvPreset::EddystoneUrl => {
            let tx = req.tx_power_dbm.unwrap_or(-20).clamp(-128, 127) as i8;
            let adv = build_eddystone_url_adv(req.beacon_target, tx)?;
            let rsp = build_complete_name_ad(req.adapter_name, 31);
            (adv, rsp)
        }
        BleAdvPreset::GattPeripheral => {
            build_gatt_peripheral_adv(req.beacon_target, req.adapter_name)?
        }
    };

    let scan_rsp_data = custom_scan_rsp.unwrap_or(default_scan_rsp);
    if !req.raw_unchecked {
        validate_ble_ad_ltv(&adv_data)?;
        if !scan_rsp_data.is_empty() {
            validate_ble_ad_ltv(&scan_rsp_data)?;
        }
    }

    let flags_in_adv = ltv_contains_type(&adv_data, 0x01);
    Ok(BuiltAdvPayload {
        adv_data,
        scan_rsp_data,
        flags_in_adv,
    })
}

fn ltv_contains_type(raw: &[u8], target_type: u8) -> bool {
    let mut idx = 0usize;
    while idx < raw.len() {
        let len = usize::from(raw[idx]);
        if len == 0 || idx + 1 + len > raw.len() {
            break;
        }
        if raw[idx + 1] == target_type {
            return true;
        }
        idx += 1 + len;
    }
    false
}

fn build_complete_name_ad(name: &str, max_bytes: usize) -> Vec<u8> {
    let trimmed = name.trim();
    if trimmed.is_empty() || max_bytes < 3 {
        return Vec::new();
    }
    let avail = max_bytes - 2;
    let mut bytes = trimmed.as_bytes();
    if bytes.len() > avail {
        // Slice safely on UTF-8 char boundary.
        let mut end = avail;
        while end > 0 && !trimmed.is_char_boundary(end) {
            end -= 1;
        }
        bytes = &trimmed.as_bytes()[..end];
    }
    if bytes.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(2 + bytes.len());
    out.push((1 + bytes.len()) as u8);
    out.push(0x09);
    out.extend_from_slice(bytes);
    out
}

fn build_bthome_telemetry_adv() -> Vec<u8> {
    let temp_centi: i16 = crate::system_stats::get_hardware_telemetry()
        .ok()
        .and_then(|hw| hw.thermal_millicelsius.first().map(|(_, mc)| *mc))
        .map(|mc| (mc / 10).clamp(i64::from(i16::MIN), i64::from(i16::MAX)) as i16)
        .unwrap_or(3500);

    let avail_ram_pct: u8 = crate::system_stats::get_memory_stats()
        .ok()
        .map(|m| ((m.available_kib.saturating_mul(100)) / m.total_kib.max(1)).min(100) as u8)
        .unwrap_or(80);

    let temp_le = temp_centi.to_le_bytes();
    // Flags (3B) + BTHome v2 Service Data (10B):
    // UUID 0xFCD2 (LE: D2 FC), dev_info 0x40, obj 0x01 (u8 %), obj 0x02 (i16 LE 0.01 C).
    vec![
        0x02, 0x01, 0x06, 0x09, 0x16, 0xD2, 0xFC, 0x40, 0x01, avail_ram_pct, 0x02, temp_le[0],
        temp_le[1],
    ]
}

fn parse_uuid128_be(raw: &str) -> Result<[u8; 16], String> {
    let clean: String = raw.chars().filter(|&c| c != '-').collect();
    if clean.len() != 32 || !clean.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(format!("invalid 128-bit UUID '{raw}'"));
    }
    let bytes = decode_valid_hex(&clean, 32)?;
    let mut out = [0u8; 16];
    out.copy_from_slice(&bytes);
    Ok(out)
}

fn build_ibeacon_adv(beacon_target: Option<&str>, tx_power: i8) -> Result<Vec<u8>, String> {
    let (uuid_str, major, minor) = match beacon_target {
        None => (DEFAULT_IBEACON_UUID, 1u16, 1u16),
        Some(spec) => {
            let parts: Vec<&str> = spec.split(':').collect();
            match parts.as_slice() {
                [u] => (*u, 1u16, 1u16),
                [u, maj] => {
                    let m = maj
                        .parse::<u16>()
                        .map_err(|_| format!("invalid iBeacon major '{maj}'"))?;
                    (*u, m, 1u16)
                }
                [u, maj, min] => {
                    let m1 = maj
                        .parse::<u16>()
                        .map_err(|_| format!("invalid iBeacon major '{maj}'"))?;
                    let m2 = min
                        .parse::<u16>()
                        .map_err(|_| format!("invalid iBeacon minor '{min}'"))?;
                    (*u, m1, m2)
                }
                _ => {
                    return Err(format!(
                        "invalid iBeacon beacon_target '{spec}' (expected <uuid>:<major>:<minor>)"
                    ))
                }
            }
        }
    };

    let uuid = parse_uuid128_be(uuid_str)?;
    let maj_be = major.to_be_bytes();
    let min_be = minor.to_be_bytes();

    let mut out = Vec::with_capacity(30);
    out.extend_from_slice(&[0x02, 0x01, 0x06]);
    out.extend_from_slice(&[0x1A, 0xFF, 0x4C, 0x00, 0x02, 0x15]);
    out.extend_from_slice(&uuid);
    out.extend_from_slice(&maj_be);
    out.extend_from_slice(&min_be);
    out.push(tx_power as u8);
    Ok(out)
}

const EDDYSTONE_URL_EXPANSIONS: &[(u8, &str)] = &[
    (0x00, ".com/"),
    (0x01, ".org/"),
    (0x02, ".edu/"),
    (0x03, ".net/"),
    (0x04, ".info/"),
    (0x05, ".biz/"),
    (0x06, ".gov/"),
    (0x07, ".com"),
    (0x08, ".org"),
    (0x09, ".edu"),
    (0x0A, ".net"),
    (0x0B, ".info"),
    (0x0C, ".biz"),
    (0x0D, ".gov"),
];

fn build_eddystone_url_adv(beacon_target: Option<&str>, tx_power: i8) -> Result<Vec<u8>, String> {
    let url = beacon_target.unwrap_or(DEFAULT_EDDYSTONE_URL);
    let (scheme, rest) = if let Some(r) = url.strip_prefix("http://www.") {
        (0x00u8, r)
    } else if let Some(r) = url.strip_prefix("https://www.") {
        (0x01u8, r)
    } else if let Some(r) = url.strip_prefix("http://") {
        (0x02u8, r)
    } else if let Some(r) = url.strip_prefix("https://") {
        (0x03u8, r)
    } else {
        return Err(format!(
            "Eddystone-URL beacon_target '{url}' must start with http:// or https://"
        ));
    };

    let mut encoded_body = Vec::new();
    let mut rem = rest;
    while !rem.is_empty() {
        if let Some(&(code, pat)) = EDDYSTONE_URL_EXPANSIONS
            .iter()
            .find(|(_, p)| rem.starts_with(p))
        {
            encoded_body.push(code);
            rem = &rem[pat.len()..];
        } else {
            let b = rem.as_bytes()[0];
            if !(0x21..=0x7E).contains(&b) {
                return Err(format!(
                    "Eddystone-URL contains invalid byte 0x{b:02x} in '{url}'"
                ));
            }
            encoded_body.push(b);
            rem = &rem[1..];
        }
    }

    if encoded_body.len() > 235 {
        return Err("Eddystone-URL exceeds 251-byte Extended Advertising ceiling".to_string());
    }

    // Flags (3B) + 16-bit Service UUIDs 0xFEAA (4B) + Service Data LTV (1B len + 6B header + body)
    let svc_data_len = 6 + encoded_body.len();
    let mut out = Vec::with_capacity(8 + svc_data_len);
    out.extend_from_slice(&[0x02, 0x01, 0x06]);
    out.extend_from_slice(&[0x03, 0x03, 0xAA, 0xFE]);
    out.push(svc_data_len as u8);
    out.push(0x16);
    out.extend_from_slice(&[0xAA, 0xFE, 0x10, tx_power as u8, scheme]);
    out.extend_from_slice(&encoded_body);
    Ok(out)
}

fn build_gatt_peripheral_adv(
    beacon_target: Option<&str>,
    adapter_name: &str,
) -> Result<(Vec<u8>, Vec<u8>), String> {
    let mut uuids16: Vec<u16> = Vec::new();
    let mut uuids128_le: Vec<[u8; 16]> = Vec::new();

    match beacon_target.map(str::trim).filter(|s| !s.is_empty()) {
        None | Some("env_telemetry") => {
            uuids16.push(0x181A);
            uuids16.push(0x180F);
        }
        Some("nordic_uart") => {
            let mut be = parse_uuid128_be("6e400001-b5a3-f393-e0a9-e50e24dcca9e")?;
            be.reverse();
            uuids128_le.push(be);
        }
        Some(spec) => {
            for part in spec.split(',').map(str::trim).filter(|s| !s.is_empty()) {
                let clean = part
                    .strip_prefix("0x")
                    .or_else(|| part.strip_prefix("0X"))
                    .unwrap_or(part);
                if clean.len() == 4 {
                    let u = u16::from_str_radix(clean, 16)
                        .map_err(|_| format!("invalid 16-bit GATT UUID '{part}'"))?;
                    uuids16.push(u);
                } else {
                    let mut be = parse_uuid128_be(part)?;
                    be.reverse();
                    uuids128_le.push(be);
                }
            }
        }
    }

    let mut adv = vec![0x02, 0x01, 0x06];
    if !uuids16.is_empty() {
        let len = 1 + uuids16.len() * 2;
        if len <= 250 {
            adv.push(len as u8);
            adv.push(0x03);
            for u in uuids16 {
                adv.extend_from_slice(&u.to_le_bytes());
            }
        }
    }
    if !uuids128_le.is_empty() {
        let len = 1 + uuids128_le.len() * 16;
        if len <= 250 {
            adv.push(len as u8);
            adv.push(0x07);
            for u in uuids128_le {
                adv.extend_from_slice(&u);
            }
        }
    }

    let mut scan_rsp = Vec::new();
    let name_ad = build_complete_name_ad(adapter_name, 31);
    if !name_ad.is_empty() {
        if adv.len() + name_ad.len() <= 31 {
            adv.extend_from_slice(&name_ad);
        } else {
            scan_rsp = name_ad;
        }
    }

    Ok((adv, scan_rsp))
}

fn format_uuid_128_be(bytes: &[u8]) -> String {
    format!(
        "{:02x}{:02x}{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}",
        bytes[0], bytes[1], bytes[2], bytes[3],
        bytes[4], bytes[5], bytes[6], bytes[7],
        bytes[8], bytes[9], bytes[10], bytes[11],
        bytes[12], bytes[13], bytes[14], bytes[15]
    )
}

fn format_uuid_128_le(bytes: &[u8]) -> String {
    let mut rev = [0u8; 16];
    for (i, b) in bytes.iter().take(16).enumerate() {
        rev[15 - i] = *b;
    }
    format_uuid_128_be(&rev)
}

fn push_unique_uuid(list: &mut Vec<String>, uuid: String) {
    if !list.iter().any(|u| u == &uuid) {
        list.push(uuid);
    }
}

/// Strip all Unicode control characters (including ANSI ESC `\x1b`, BEL `\x07`, CR, LF)
/// from untrusted RF strings so terminal escapes or fake log lines cannot be injected.
pub fn sanitize_rf_text(raw: &str) -> Option<String> {
    let clean: String = raw.chars().filter(|c| !c.is_control()).collect();
    (!clean.is_empty()).then_some(clean)
}

/// Decode raw BLE Advertising + Scan-Response LTV bytes into name, UUIDs, manufacturer ID,
/// and optional IoT sensor telemetry (`BTHome v2`, `ATC1441`, `PVVX`, `RuuviTag RAWv2`,
/// `iBeacon`, `Eddystone-URL`, `Eddystone-TLM`).
pub fn decode_ble_ad(raw: &[u8]) -> ParsedBleAd {
    let mut name: Option<String> = None;
    let mut name_is_complete = false;
    let mut service_uuids = Vec::new();
    let mut manufacturer_id = None;
    let mut sensor: Option<BleSensorTelemetry> = None;

    let mut idx = 0usize;
    while idx < raw.len() {
        let len = usize::from(raw[idx]);
        if len == 0 {
            break;
        }
        if idx + 1 + len > raw.len() {
            break;
        }
        let ad_type = raw[idx + 1];
        let data = &raw[idx + 2..idx + 1 + len];

        match ad_type {
            0x08 | 0x09 => {
                if let Some(parsed) = sanitize_rf_text(&String::from_utf8_lossy(data)) {
                    if ad_type == 0x09 || !name_is_complete {
                        name = Some(parsed);
                        if ad_type == 0x09 {
                            name_is_complete = true;
                        }
                    }
                }
            }
            0x02 | 0x03 => {
                for chunk in data.chunks_exact(2) {
                    let u = u16::from_le_bytes([chunk[0], chunk[1]]);
                    push_unique_uuid(&mut service_uuids, format!("{u:04x}"));
                }
            }
            0x04 | 0x05 => {
                for chunk in data.chunks_exact(4) {
                    let u = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                    push_unique_uuid(&mut service_uuids, format!("{u:08x}"));
                }
            }
            0x06 | 0x07 => {
                for chunk in data.chunks_exact(16) {
                    push_unique_uuid(&mut service_uuids, format_uuid_128_le(chunk));
                }
            }
            0x16 if data.len() >= 2 => {
                let svc_uuid = u16::from_le_bytes([data[0], data[1]]);
                push_unique_uuid(&mut service_uuids, format!("{svc_uuid:04x}"));
                let payload = &data[2..];
                if sensor.is_none() {
                    sensor = match svc_uuid {
                        0xFCD2 => decode_bthome_v2(payload),
                        0x181A => decode_mithermometer(payload),
                        0xFEAA => decode_eddystone(payload),
                        _ => None,
                    };
                }
            }
            0xFF if data.len() >= 2 => {
                let mfg = u16::from_le_bytes([data[0], data[1]]);
                manufacturer_id = Some(mfg);
                let payload = &data[2..];
                if sensor.is_none() {
                    sensor = match mfg {
                        0x0499 => decode_ruuvitag_v5(payload),
                        0x004C => decode_ibeacon(payload),
                        _ => None,
                    };
                }
            }
            _ => {}
        }

        idx += 1 + len;
    }

    ParsedBleAd {
        name,
        service_uuids,
        manufacturer_id,
        sensor,
    }
}

fn empty_sensor(format: &str) -> BleSensorTelemetry {
    BleSensorTelemetry {
        format: format.to_string(),
        temperature_c: None,
        humidity_pct: None,
        pressure_hpa: None,
        battery_pct: None,
        voltage_mv: None,
        illuminance_lux: None,
        motion: None,
        contact_open: None,
        button_event: None,
        extra: None,
    }
}

fn bthome_v2_obj_len(obj_id: u8) -> Option<usize> {
    match obj_id {
        0x00 | 0x01 | 0x09 | 0x0F..=0x2F | 0x3A | 0x46..=0x48 | 0x57 | 0x58 => Some(1),
        0x02 | 0x03 | 0x06..=0x08 | 0x0C..=0x0E | 0x3C | 0x3D | 0x3F..=0x41 | 0x43..=0x45 => {
            Some(2)
        }
        0x04 | 0x05 | 0x0A | 0x0B | 0x42 => Some(3),
        0x3E | 0x4E..=0x50 => Some(4),
        _ => None,
    }
}

fn decode_bthome_v2(payload: &[u8]) -> Option<BleSensorTelemetry> {
    if payload.len() < 2 {
        return None;
    }
    let dev_info = payload[0];
    // Version 2 (`bits 7..5 == 0b010 -> 0x40`), unencrypted (`bit 0 == 0`).
    if (dev_info & 0xE0) != 0x40 || (dev_info & 0x01) != 0 {
        return None;
    }

    let mut out = empty_sensor("BTHome v2");
    let mut parsed_any = false;
    let mut idx = 1usize;

    while idx < payload.len() {
        let obj_id = payload[idx];
        idx += 1;
        let Some(len) = bthome_v2_obj_len(obj_id) else {
            break;
        };
        if idx + len > payload.len() {
            break;
        }
        let val = &payload[idx..idx + len];
        idx += len;

        match obj_id {
            0x01 => {
                out.battery_pct = Some(val[0]);
                parsed_any = true;
            }
            0x02 => {
                let raw = i16::from_le_bytes([val[0], val[1]]);
                out.temperature_c = Some(f32::from(raw) * 0.01);
                parsed_any = true;
            }
            0x03 => {
                let raw = u16::from_le_bytes([val[0], val[1]]);
                out.humidity_pct = Some(f32::from(raw) * 0.01);
                parsed_any = true;
            }
            0x04 => {
                let raw = u32::from_le_bytes([val[0], val[1], val[2], 0]);
                out.pressure_hpa = Some(raw as f32 * 0.01);
                parsed_any = true;
            }
            0x05 => {
                let raw = u32::from_le_bytes([val[0], val[1], val[2], 0]);
                out.illuminance_lux = Some(raw as f32 * 0.01);
                parsed_any = true;
            }
            0x0C => {
                out.voltage_mv = Some(u16::from_le_bytes([val[0], val[1]]));
                parsed_any = true;
            }
            0x1A => {
                out.contact_open = Some(val[0] != 0);
                parsed_any = true;
            }
            0x21 => {
                out.motion = Some(val[0] != 0);
                parsed_any = true;
            }
            0x3A => {
                out.button_event = Some(val[0]);
                parsed_any = true;
            }
            _ => {}
        }
    }

    parsed_any.then_some(out)
}

fn decode_mithermometer(payload: &[u8]) -> Option<BleSensorTelemetry> {
    if payload.len() == 13 {
        // ATC1441: 6B MAC + i16 BE temp (0.1C) + u8 hum (%) + u8 bat% + u16 BE mV + u8 cnt
        let temp_raw = i16::from_be_bytes([payload[6], payload[7]]);
        let hum = payload[8];
        let bat_pct = payload[9];
        let mv = u16::from_be_bytes([payload[10], payload[11]]);
        let mut out = empty_sensor("ATC1441");
        out.temperature_c = Some(f32::from(temp_raw) * 0.1);
        out.humidity_pct = Some(f32::from(hum));
        out.battery_pct = Some(bat_pct);
        out.voltage_mv = Some(mv);
        return Some(out);
    }
    if payload.len() == 15 {
        // PVVX: 6B MAC + i16 LE temp (0.01C) + u16 LE hum (0.01%) + u16 LE mV + u8 bat% + cnt + flags
        let temp_raw = i16::from_le_bytes([payload[6], payload[7]]);
        let hum_raw = u16::from_le_bytes([payload[8], payload[9]]);
        let mv = u16::from_le_bytes([payload[10], payload[11]]);
        let bat_pct = payload[12];
        let mut out = empty_sensor("PVVX");
        out.temperature_c = Some(f32::from(temp_raw) * 0.01);
        out.humidity_pct = Some(f32::from(hum_raw) * 0.01);
        out.voltage_mv = Some(mv);
        out.battery_pct = Some(bat_pct);
        return Some(out);
    }
    None
}

fn decode_ruuvitag_v5(payload: &[u8]) -> Option<BleSensorTelemetry> {
    if payload.len() < 15 || payload[0] != 0x05 {
        return None;
    }
    let mut out = empty_sensor("RuuviTag RAWv2");
    let temp_raw = i16::from_be_bytes([payload[1], payload[2]]);
    if temp_raw != i16::MIN {
        out.temperature_c = Some(f32::from(temp_raw) * 0.005);
    }
    let hum_raw = u16::from_be_bytes([payload[3], payload[4]]);
    if hum_raw != u16::MAX {
        out.humidity_pct = Some(f32::from(hum_raw) * 0.0025);
    }
    let press_raw = u16::from_be_bytes([payload[5], payload[6]]);
    if press_raw != u16::MAX {
        out.pressure_hpa = Some((f32::from(press_raw) + 50_000.0) / 100.0);
    }
    let power_info = u16::from_be_bytes([payload[13], payload[14]]);
    let batt_bits = power_info >> 5;
    if batt_bits != 0x07FF {
        out.voltage_mv = Some(batt_bits + 1600);
    }
    Some(out)
}

fn decode_ibeacon(payload: &[u8]) -> Option<BleSensorTelemetry> {
    if payload.len() < 23 || payload[0] != 0x02 || payload[1] != 0x15 {
        return None;
    }
    let uuid = format_uuid_128_be(&payload[2..18]);
    let major = u16::from_be_bytes([payload[18], payload[19]]);
    let minor = u16::from_be_bytes([payload[20], payload[21]]);
    let tx = payload[22] as i8;
    let mut out = empty_sensor("iBeacon");
    out.extra = Some(format!(
        "uuid={uuid} major={major} minor={minor} tx={tx}dBm"
    ));
    Some(out)
}

fn decode_eddystone(payload: &[u8]) -> Option<BleSensorTelemetry> {
    if payload.is_empty() {
        return None;
    }
    match payload[0] {
        0x10 if payload.len() >= 3 => {
            let tx = payload[1] as i8;
            let scheme = match payload[2] {
                0x00 => "http://www.",
                0x01 => "https://www.",
                0x02 => "http://",
                0x03 => "https://",
                _ => "",
            };
            let mut url = String::from(scheme);
            for &b in &payload[3..] {
                if let Some(&(_, exp)) = EDDYSTONE_URL_EXPANSIONS.iter().find(|&&(c, _)| c == b) {
                    url.push_str(exp);
                } else if (0x20..=0x7E).contains(&b) {
                    url.push(char::from(b));
                }
            }
            let mut out = empty_sensor("Eddystone-URL");
            let clean_url = sanitize_rf_text(&url).unwrap_or_default();
            out.extra = sanitize_rf_text(&format!("url={clean_url} tx={tx}dBm"));
            Some(out)
        }
        0x20 if payload.len() >= 14 && payload[1] == 0x00 => {
            let vbatt = u16::from_be_bytes([payload[2], payload[3]]);
            let temp_8_8 = i16::from_be_bytes([payload[4], payload[5]]);
            let adv_cnt = u32::from_be_bytes([payload[6], payload[7], payload[8], payload[9]]);
            let sec_cnt = u32::from_be_bytes([payload[10], payload[11], payload[12], payload[13]]);
            let mut out = empty_sensor("Eddystone-TLM");
            out.voltage_mv = Some(vbatt);
            out.temperature_c = Some(f32::from(temp_8_8) / 256.0);
            out.extra = Some(format!(
                "adv_cnt={adv_cnt} uptime={:.1}s",
                sec_cnt as f32 * 0.1
            ));
            Some(out)
        }
        _ => None,
    }
}

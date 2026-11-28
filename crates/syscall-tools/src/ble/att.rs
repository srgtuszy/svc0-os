//! Pure-Rust Bluetooth Low Energy GATT / ATT protocol (`BTPROTO_L2CAP = 0`,
//! `SOCK_SEQPACKET`, `ATT_CID = 4`) client and local GATT Peripheral server.

use std::collections::BTreeMap;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use abi_contract::{
    decode_valid_hex, BleAddrType, BleGattCharSummary, BleGattInspectReport, BleGattPermission,
    BleGattReadData, BleGattServiceSummary, BleSecurityLevel, KernelEvent, MAX_BLE_GATT_HEX_CHARS,
};
use serde::{Deserialize, Serialize};

use crate::ble::adv_iot::sanitize_rf_text;
use crate::ble::mgmt::{addr_type_to_mgmt, bdaddr_from_le_bytes, bdaddr_to_le_bytes, encode_hex, set_gatt_server_active_flag};
use crate::emit_ble_event;

const AF_BLUETOOTH: libc::c_int = 31;
const BTPROTO_L2CAP: libc::c_int = 0;
const ATT_CID: u16 = 4;
const SOL_BLUETOOTH: libc::c_int = 274;
const BT_SECURITY: libc::c_int = 4;
const DEFAULT_ATT_MTU: u16 = 23;
const PREFERRED_ATT_MTU: u16 = 247;

// ATT Opcodes
pub const ATT_OP_ERROR_RSP: u8 = 0x01;
pub const ATT_OP_EXCHANGE_MTU_REQ: u8 = 0x02;
pub const ATT_OP_EXCHANGE_MTU_RSP: u8 = 0x03;
pub const ATT_OP_FIND_INFO_REQ: u8 = 0x04;
pub const ATT_OP_FIND_INFO_RSP: u8 = 0x05;
pub const ATT_OP_READ_BY_TYPE_REQ: u8 = 0x08;
pub const ATT_OP_READ_BY_TYPE_RSP: u8 = 0x09;
pub const ATT_OP_READ_REQ: u8 = 0x0A;
pub const ATT_OP_READ_RSP: u8 = 0x0B;
pub const ATT_OP_READ_BY_GROUP_TYPE_REQ: u8 = 0x10;
pub const ATT_OP_READ_BY_GROUP_TYPE_RSP: u8 = 0x11;
pub const ATT_OP_WRITE_REQ: u8 = 0x12;
pub const ATT_OP_WRITE_RSP: u8 = 0x13;
pub const ATT_OP_HANDLE_VALUE_NTF: u8 = 0x1B;
pub const ATT_OP_WRITE_CMD: u8 = 0x52;

// ATT Error Codes
pub const ATT_ERR_INVALID_HANDLE: u8 = 0x01;
pub const ATT_ERR_READ_NOT_PERMITTED: u8 = 0x02;
pub const ATT_ERR_WRITE_NOT_PERMITTED: u8 = 0x03;
pub const ATT_ERR_REQUEST_NOT_SUPPORTED: u8 = 0x06;
pub const ATT_ERR_ATTRIBUTE_NOT_FOUND: u8 = 0x0A;

#[repr(C)]
struct SockAddrL2 {
    l2_family: u16,
    l2_psm: u16,
    l2_bdaddr: [u8; 6],
    l2_cid: u16,
    l2_bdaddr_type: u8,
}

#[repr(C)]
struct BtSecurityRaw {
    level: u8,
    key_size: u8,
}

const _: () = assert!(core::mem::size_of::<SockAddrL2>() == 14);
const _: () = assert!(core::mem::size_of::<BtSecurityRaw>() == 2);

// ---------------------------------------------------------------------------
// Standard GATT Alias & UUID Helpers
// ---------------------------------------------------------------------------

pub const NUS_SVC_UUID: &str = "6e400001-b5a3-f393-e0a9-e50e24dcca9e";
pub const NUS_RX_UUID: &str = "6e400002-b5a3-f393-e0a9-e50e24dcca9e";
pub const NUS_TX_UUID: &str = "6e400003-b5a3-f393-e0a9-e50e24dcca9e";

/// Resolve a standard IoT alias, short hex (`2a6e`, `0x2a6e`), or canonical 128-bit UUID.
pub fn resolve_gatt_target_uuid(target: &str) -> Option<String> {
    let lower = target.trim().to_ascii_lowercase();
    match lower.as_str() {
        "battery_level" => Some("2a19".to_string()),
        "temperature" => Some("2a6e".to_string()),
        "humidity" => Some("2a6f".to_string()),
        "pressure" => Some("2a6d".to_string()),
        "device_name" => Some("2a00".to_string()),
        "firmware_revision" => Some("2a26".to_string()),
        "env_sensing" => Some("181a".to_string()),
        "battery" => Some("180f".to_string()),
        "device_info" => Some("180a".to_string()),
        "nordic_uart" => Some(NUS_SVC_UUID.to_string()),
        "nus_rx" => Some(NUS_RX_UUID.to_string()),
        "nus_tx" => Some(NUS_TX_UUID.to_string()),
        _ => {
            let stripped = lower.strip_prefix("0x").unwrap_or(&lower);
            if stripped.len() == 4 && stripped.bytes().all(|b| b.is_ascii_hexdigit()) {
                Some(stripped.to_string())
            } else if abi_contract::is_valid_ble_uuid(&lower) {
                Some(lower)
            } else {
                None
            }
        }
    }
}

pub fn alias_for_uuid(uuid: &str) -> Option<&'static str> {
    match uuid.to_ascii_lowercase().as_str() {
        "2a19" => Some("battery_level"),
        "2a6e" => Some("temperature"),
        "2a6f" => Some("humidity"),
        "2a6d" => Some("pressure"),
        "2a00" => Some("device_name"),
        "2a26" => Some("firmware_revision"),
        "181a" => Some("env_sensing"),
        "180f" => Some("battery"),
        "180a" => Some("device_info"),
        NUS_SVC_UUID => Some("nordic_uart"),
        NUS_RX_UUID => Some("nus_rx"),
        NUS_TX_UUID => Some("nus_tx"),
        _ => None,
    }
}

pub fn parse_handle_target(target: &str) -> Option<u16> {
    let trimmed = target.trim();
    if let Some(rest) = trimmed.strip_prefix("handle:") {
        if let Some(hx) = rest.strip_prefix("0x").or_else(|| rest.strip_prefix("0X")) {
            return u16::from_str_radix(hx, 16).ok();
        }
        return rest.parse::<u16>().ok();
    }
    None
}

pub fn parse_att_uuid(bytes: &[u8]) -> Result<String, String> {
    if bytes.len() == 2 {
        let u = u16::from_le_bytes([bytes[0], bytes[1]]);
        return Ok(format!("{u:04x}"));
    }
    if bytes.len() == 16 {
        let mut be = [0u8; 16];
        for (i, &b) in bytes.iter().enumerate() {
            be[15 - i] = b;
        }
        return Ok(format!(
            "{:02x}{:02x}{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}",
            be[0], be[1], be[2], be[3], be[4], be[5], be[6], be[7],
            be[8], be[9], be[10], be[11], be[12], be[13], be[14], be[15]
        ));
    }
    Err(format!("invalid ATT UUID byte length {}", bytes.len()))
}

pub fn encode_att_uuid(uuid: &str) -> Result<Vec<u8>, String> {
    let resolved = resolve_gatt_target_uuid(uuid).unwrap_or_else(|| uuid.to_ascii_lowercase());
    let clean = resolved.strip_prefix("0x").unwrap_or(&resolved);
    if clean.len() == 4 {
        let val = u16::from_str_radix(clean, 16)
            .map_err(|_| format!("invalid 16-bit UUID '{uuid}'"))?;
        return Ok(val.to_le_bytes().to_vec());
    }
    let hex_only: String = clean.chars().filter(|&c| c != '-').collect();
    if hex_only.len() == 32 {
        let mut bytes = decode_valid_hex(&hex_only, 32)?;
        bytes.reverse();
        return Ok(bytes);
    }
    Err(format!("invalid ATT UUID '{uuid}'"))
}

pub fn decode_characteristic_value(uuid: &str, bytes: &[u8]) -> (Option<String>, Option<String>) {
    let norm = resolve_gatt_target_uuid(uuid).unwrap_or_else(|| uuid.to_ascii_lowercase());
    let utf8_lossy = if !bytes.is_empty() {
        core::str::from_utf8(bytes).ok().and_then(sanitize_rf_text)
    } else {
        None
    };

    let decoded = match norm.as_str() {
        "2a19" if !bytes.is_empty() => Some(format!("{}%", bytes[0])),
        "2a6e" if bytes.len() >= 2 => {
            let v = i16::from_le_bytes([bytes[0], bytes[1]]);
            Some(format!("{:.2} C", f32::from(v) * 0.01))
        }
        "2a6f" if bytes.len() >= 2 => {
            let v = u16::from_le_bytes([bytes[0], bytes[1]]);
            Some(format!("{:.2}%", f32::from(v) * 0.01))
        }
        "2a6d" if bytes.len() >= 4 => {
            let v = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
            Some(format!("{:.2} hPa", v as f64 * 0.001))
        }
        _ => utf8_lossy.clone(),
    }
    .and_then(|s| sanitize_rf_text(&s));
    (utf8_lossy, decoded)
}

pub fn decode_char_properties(props: u8) -> Vec<String> {
    let mut out = Vec::new();
    if props & 0x02 != 0 {
        out.push("read".to_string());
    }
    if props & 0x04 != 0 {
        out.push("write_cmd".to_string());
    }
    if props & 0x08 != 0 {
        out.push("write".to_string());
    }
    if props & 0x10 != 0 {
        out.push("notify".to_string());
    }
    if props & 0x20 != 0 {
        out.push("indicate".to_string());
    }
    out
}

// ---------------------------------------------------------------------------
// Pure-Rust ATT PDU Codec
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AttPdu {
    ErrorResponse {
        req_opcode: u8,
        handle: u16,
        error_code: u8,
    },
    ExchangeMtuReq {
        client_rx_mtu: u16,
    },
    ExchangeMtuRsp {
        server_rx_mtu: u16,
    },
    FindInformationReq {
        start_handle: u16,
        end_handle: u16,
    },
    FindInformationRsp {
        format: u8,
        entries: Vec<(u16, Vec<u8>)>,
    },
    ReadByTypeReq {
        start_handle: u16,
        end_handle: u16,
        uuid: Vec<u8>,
    },
    ReadByTypeRsp {
        attr_len: u8,
        data: Vec<u8>,
    },
    ReadReq {
        handle: u16,
    },
    ReadRsp {
        value: Vec<u8>,
    },
    ReadByGroupTypeReq {
        start_handle: u16,
        end_handle: u16,
        uuid: Vec<u8>,
    },
    ReadByGroupTypeRsp {
        attr_len: u8,
        data: Vec<u8>,
    },
    WriteReq {
        handle: u16,
        value: Vec<u8>,
    },
    WriteRsp,
    HandleValueNotification {
        handle: u16,
        value: Vec<u8>,
    },
    WriteCmd {
        handle: u16,
        value: Vec<u8>,
    },
}

impl AttPdu {
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::new();
        match self {
            Self::ErrorResponse {
                req_opcode,
                handle,
                error_code,
            } => {
                out.push(ATT_OP_ERROR_RSP);
                out.push(*req_opcode);
                out.extend_from_slice(&handle.to_le_bytes());
                out.push(*error_code);
            }
            Self::ExchangeMtuReq { client_rx_mtu } => {
                out.push(ATT_OP_EXCHANGE_MTU_REQ);
                out.extend_from_slice(&client_rx_mtu.to_le_bytes());
            }
            Self::ExchangeMtuRsp { server_rx_mtu } => {
                out.push(ATT_OP_EXCHANGE_MTU_RSP);
                out.extend_from_slice(&server_rx_mtu.to_le_bytes());
            }
            Self::FindInformationReq {
                start_handle,
                end_handle,
            } => {
                out.push(ATT_OP_FIND_INFO_REQ);
                out.extend_from_slice(&start_handle.to_le_bytes());
                out.extend_from_slice(&end_handle.to_le_bytes());
            }
            Self::FindInformationRsp { format, entries } => {
                out.push(ATT_OP_FIND_INFO_RSP);
                out.push(*format);
                for (h, uuid) in entries {
                    out.extend_from_slice(&h.to_le_bytes());
                    out.extend_from_slice(uuid);
                }
            }
            Self::ReadByTypeReq {
                start_handle,
                end_handle,
                uuid,
            } => {
                out.push(ATT_OP_READ_BY_TYPE_REQ);
                out.extend_from_slice(&start_handle.to_le_bytes());
                out.extend_from_slice(&end_handle.to_le_bytes());
                out.extend_from_slice(uuid);
            }
            Self::ReadByTypeRsp { attr_len, data } => {
                out.push(ATT_OP_READ_BY_TYPE_RSP);
                out.push(*attr_len);
                out.extend_from_slice(data);
            }
            Self::ReadReq { handle } => {
                out.push(ATT_OP_READ_REQ);
                out.extend_from_slice(&handle.to_le_bytes());
            }
            Self::ReadRsp { value } => {
                out.push(ATT_OP_READ_RSP);
                out.extend_from_slice(value);
            }
            Self::ReadByGroupTypeReq {
                start_handle,
                end_handle,
                uuid,
            } => {
                out.push(ATT_OP_READ_BY_GROUP_TYPE_REQ);
                out.extend_from_slice(&start_handle.to_le_bytes());
                out.extend_from_slice(&end_handle.to_le_bytes());
                out.extend_from_slice(uuid);
            }
            Self::ReadByGroupTypeRsp { attr_len, data } => {
                out.push(ATT_OP_READ_BY_GROUP_TYPE_RSP);
                out.push(*attr_len);
                out.extend_from_slice(data);
            }
            Self::WriteReq { handle, value } => {
                out.push(ATT_OP_WRITE_REQ);
                out.extend_from_slice(&handle.to_le_bytes());
                out.extend_from_slice(value);
            }
            Self::WriteRsp => out.push(ATT_OP_WRITE_RSP),
            Self::HandleValueNotification { handle, value } => {
                out.push(ATT_OP_HANDLE_VALUE_NTF);
                out.extend_from_slice(&handle.to_le_bytes());
                out.extend_from_slice(value);
            }
            Self::WriteCmd { handle, value } => {
                out.push(ATT_OP_WRITE_CMD);
                out.extend_from_slice(&handle.to_le_bytes());
                out.extend_from_slice(value);
            }
        }
        out
    }

    pub fn decode(raw: &[u8]) -> Result<Self, String> {
        let Some(&op) = raw.first() else {
            return Err("empty ATT PDU".to_string());
        };
        let p = &raw[1..];
        match op {
            ATT_OP_ERROR_RSP if p.len() >= 4 => Ok(Self::ErrorResponse {
                req_opcode: p[0],
                handle: u16::from_le_bytes([p[1], p[2]]),
                error_code: p[3],
            }),
            ATT_OP_EXCHANGE_MTU_REQ if p.len() >= 2 => Ok(Self::ExchangeMtuReq {
                client_rx_mtu: u16::from_le_bytes([p[0], p[1]]),
            }),
            ATT_OP_EXCHANGE_MTU_RSP if p.len() >= 2 => Ok(Self::ExchangeMtuRsp {
                server_rx_mtu: u16::from_le_bytes([p[0], p[1]]),
            }),
            ATT_OP_FIND_INFO_REQ if p.len() >= 4 => Ok(Self::FindInformationReq {
                start_handle: u16::from_le_bytes([p[0], p[1]]),
                end_handle: u16::from_le_bytes([p[2], p[3]]),
            }),
            ATT_OP_FIND_INFO_RSP if !p.is_empty() => {
                let format = p[0];
                let uuid_len = match format {
                    1 => 2usize,
                    2 => 16usize,
                    _ => return Err(format!("invalid ATT FindInfo format {format}")),
                };
                let step = 2 + uuid_len;
                let mut entries = Vec::new();
                for chunk in p[1..].chunks_exact(step) {
                    let h = u16::from_le_bytes([chunk[0], chunk[1]]);
                    entries.push((h, chunk[2..].to_vec()));
                }
                Ok(Self::FindInformationRsp { format, entries })
            }
            ATT_OP_READ_BY_TYPE_REQ if p.len() >= 6 => Ok(Self::ReadByTypeReq {
                start_handle: u16::from_le_bytes([p[0], p[1]]),
                end_handle: u16::from_le_bytes([p[2], p[3]]),
                uuid: p[4..].to_vec(),
            }),
            ATT_OP_READ_BY_TYPE_RSP if !p.is_empty() => Ok(Self::ReadByTypeRsp {
                attr_len: p[0],
                data: p[1..].to_vec(),
            }),
            ATT_OP_READ_REQ if p.len() >= 2 => Ok(Self::ReadReq {
                handle: u16::from_le_bytes([p[0], p[1]]),
            }),
            ATT_OP_READ_RSP => Ok(Self::ReadRsp { value: p.to_vec() }),
            ATT_OP_READ_BY_GROUP_TYPE_REQ if p.len() >= 6 => Ok(Self::ReadByGroupTypeReq {
                start_handle: u16::from_le_bytes([p[0], p[1]]),
                end_handle: u16::from_le_bytes([p[2], p[3]]),
                uuid: p[4..].to_vec(),
            }),
            ATT_OP_READ_BY_GROUP_TYPE_RSP if !p.is_empty() => Ok(Self::ReadByGroupTypeRsp {
                attr_len: p[0],
                data: p[1..].to_vec(),
            }),
            ATT_OP_WRITE_REQ if p.len() >= 2 => Ok(Self::WriteReq {
                handle: u16::from_le_bytes([p[0], p[1]]),
                value: p[2..].to_vec(),
            }),
            ATT_OP_WRITE_RSP => Ok(Self::WriteRsp),
            ATT_OP_HANDLE_VALUE_NTF if p.len() >= 2 => Ok(Self::HandleValueNotification {
                handle: u16::from_le_bytes([p[0], p[1]]),
                value: p[2..].to_vec(),
            }),
            ATT_OP_WRITE_CMD if p.len() >= 2 => Ok(Self::WriteCmd {
                handle: u16::from_le_bytes([p[0], p[1]]),
                value: p[2..].to_vec(),
            }),
            _ => Err(format!("unsupported or truncated ATT opcode 0x{op:02x}")),
        }
    }
}

// ---------------------------------------------------------------------------
// L2CAP ATT Socket Client
// ---------------------------------------------------------------------------

fn security_to_bt_level(sec: BleSecurityLevel) -> u8 {
    match sec {
        BleSecurityLevel::Low => 1,
        BleSecurityLevel::Medium => 2,
        BleSecurityLevel::High => 3,
        BleSecurityLevel::Fips => 4,
    }
}

fn apply_bt_security(fd: i32, sec: BleSecurityLevel) -> Result<(), String> {
    let raw = BtSecurityRaw {
        level: security_to_bt_level(sec),
        key_size: 16,
    };
    // SAFETY: `fd` is a valid L2CAP Bluetooth socket and `raw` is a 2-byte `BtSecurityRaw`.
    let rc = unsafe {
        libc::setsockopt(
            fd,
            SOL_BLUETOOTH,
            BT_SECURITY,
            (&raw const raw).cast(),
            core::mem::size_of::<BtSecurityRaw>() as libc::socklen_t,
        )
    };
    if rc < 0 {
        return Err(format!(
            "setsockopt(SOL_BLUETOOTH, BT_SECURITY={sec:?}) failed: {}",
            std::io::Error::last_os_error()
        ));
    }
    Ok(())
}

pub const MAX_DISCOVERED_SERVICES: usize = 32;
pub const MAX_DISCOVERED_CHARS_PER_SERVICE: usize = 64;

/// Advance primary service discovery monotonically, rejecting overlapping/regressing handle ranges.
pub fn step_primary_services_rsp(
    cur_start: u16,
    attr_len: u8,
    data: &[u8],
    services: &mut Vec<(u16, u16, String)>,
) -> Result<Option<u16>, String> {
    let step = usize::from(attr_len);
    if step < 6 || data.len() < step {
        return Ok(None);
    }
    let mut max_end = 0u16;
    let mut progressed = false;
    for chunk in data.chunks_exact(step) {
        let s_h = u16::from_le_bytes([chunk[0], chunk[1]]);
        let e_h = u16::from_le_bytes([chunk[2], chunk[3]]);
        if s_h < cur_start || e_h < s_h || s_h <= max_end {
            return Ok(None);
        }
        if services.len() >= MAX_DISCOVERED_SERVICES {
            return Ok(None);
        }
        let uuid = parse_att_uuid(&chunk[4..step])?;
        services.push((s_h, e_h, uuid));
        max_end = e_h;
        progressed = true;
    }
    if !progressed || services.len() >= MAX_DISCOVERED_SERVICES {
        return Ok(None);
    }
    Ok(max_end.checked_add(1).filter(|&n| n > cur_start))
}

/// Advance characteristic discovery monotonically within `[start_handle, end_handle]`.
pub fn step_characteristics_rsp(
    cur_start: u16,
    end_handle: u16,
    attr_len: u8,
    data: &[u8],
    chars: &mut Vec<(u16, u8, u16, String)>,
) -> Result<Option<u16>, String> {
    let step = usize::from(attr_len);
    if step < 7 || data.len() < step {
        return Ok(None);
    }
    let mut max_decl = 0u16;
    let mut progressed = false;
    for chunk in data.chunks_exact(step) {
        let decl_h = u16::from_le_bytes([chunk[0], chunk[1]]);
        let props = chunk[2];
        let val_h = u16::from_le_bytes([chunk[3], chunk[4]]);
        if decl_h < cur_start || decl_h > end_handle || decl_h <= max_decl {
            return Ok(None);
        }
        if chars.len() >= MAX_DISCOVERED_CHARS_PER_SERVICE {
            return Ok(None);
        }
        let uuid = parse_att_uuid(&chunk[5..step])?;
        chars.push((decl_h, props, val_h, uuid));
        max_decl = decl_h;
        progressed = true;
    }
    if !progressed || chars.len() >= MAX_DISCOVERED_CHARS_PER_SERVICE {
        return Ok(None);
    }
    Ok(max_decl
        .checked_add(1)
        .filter(|&n| n > cur_start && n <= end_handle))
}

struct AttClient {
    fd: OwnedFd,
    mtu: u16,
}

impl AttClient {
    fn connect(
        bdaddr: &str,
        addr_type: BleAddrType,
        security: BleSecurityLevel,
    ) -> Result<Self, String> {
        let bda_le = bdaddr_to_le_bytes(bdaddr)?;
        // SAFETY: Creating a non-blocking `AF_BLUETOOTH` `SOCK_SEQPACKET` `BTPROTO_L2CAP` socket.
        let fd_raw = unsafe {
            libc::socket(
                AF_BLUETOOTH,
                libc::SOCK_SEQPACKET | libc::SOCK_NONBLOCK | libc::SOCK_CLOEXEC,
                BTPROTO_L2CAP,
            )
        };
        if fd_raw < 0 {
            return Err(format!(
                "socket(AF_BLUETOOTH, BTPROTO_L2CAP) failed: {}",
                std::io::Error::last_os_error()
            ));
        }
        // SAFETY: `fd_raw` is a newly created L2CAP socket descriptor.
        let fd = unsafe { OwnedFd::from_raw_fd(fd_raw) };

        if security != BleSecurityLevel::Low {
            apply_bt_security(fd.as_raw_fd(), security)?;
        }

        let addr = SockAddrL2 {
            l2_family: AF_BLUETOOTH as u16,
            l2_psm: 0,
            l2_bdaddr: bda_le,
            l2_cid: ATT_CID.to_le(),
            l2_bdaddr_type: addr_type_to_mgmt(addr_type),
        };
        // SAFETY: `fd` is a valid L2CAP socket and `addr` matches kernel `sockaddr_l2`.
        let rc = unsafe {
            libc::connect(
                fd.as_raw_fd(),
                (&raw const addr).cast::<libc::sockaddr>(),
                core::mem::size_of::<SockAddrL2>() as libc::socklen_t,
            )
        };
        if rc < 0 {
            let err = std::io::Error::last_os_error();
            if err.raw_os_error() != Some(libc::EINPROGRESS) {
                return Err(format!("L2CAP ATT connect({bdaddr}) failed: {err}"));
            }
            poll_fd(fd.as_raw_fd(), libc::POLLOUT, 5000)?;
            let mut so_err: libc::c_int = 0;
            let mut len = core::mem::size_of::<libc::c_int>() as libc::socklen_t;
            // SAFETY: `fd` is valid and `so_err` is an initialized stack `c_int`.
            let gsrc = unsafe {
                libc::getsockopt(
                    fd.as_raw_fd(),
                    libc::SOL_SOCKET,
                    libc::SO_ERROR,
                    (&raw mut so_err).cast(),
                    &mut len,
                )
            };
            if gsrc < 0 || so_err != 0 {
                return Err(format!(
                    "L2CAP ATT connect({bdaddr}) failed: {}",
                    std::io::Error::from_raw_os_error(so_err)
                ));
            }
        }

        let mut client = Self {
            fd,
            mtu: DEFAULT_ATT_MTU,
        };
        let _ = client.exchange_mtu(PREFERRED_ATT_MTU);
        Ok(client)
    }

    fn send_pdu(&self, pdu: &AttPdu) -> Result<(), String> {
        let bytes = pdu.encode();
        poll_fd(self.fd.as_raw_fd(), libc::POLLOUT, 2000)?;
        // SAFETY: `self.fd` is an open connected L2CAP socket and `bytes` is valid.
        let n = unsafe { libc::write(self.fd.as_raw_fd(), bytes.as_ptr().cast(), bytes.len()) };
        if n < 0 {
            return Err(format!(
                "ATT write failed: {}",
                std::io::Error::last_os_error()
            ));
        }
        Ok(())
    }

    fn recv_pdu(&self, timeout_ms: i32) -> Result<AttPdu, String> {
        let deadline = Instant::now() + Duration::from_millis(timeout_ms.max(50) as u64);
        loop {
            let rem = deadline.saturating_duration_since(Instant::now());
            if rem.is_zero() {
                return Err("ATT response timed out".to_string());
            }
            poll_fd(self.fd.as_raw_fd(), libc::POLLIN, rem.as_millis() as i32)?;
            let mut buf = [0u8; 517];
            // SAFETY: `self.fd` is valid and `buf` is a 517-byte stack buffer.
            let n = unsafe { libc::read(self.fd.as_raw_fd(), buf.as_mut_ptr().cast(), buf.len()) };
            if n < 0 {
                let err = std::io::Error::last_os_error();
                if matches!(
                    err.kind(),
                    std::io::ErrorKind::Interrupted | std::io::ErrorKind::WouldBlock
                ) {
                    continue;
                }
                return Err(format!("ATT read failed: {err}"));
            }
            if n == 0 {
                return Err("ATT peer closed L2CAP channel".to_string());
            }
            let pdu = AttPdu::decode(&buf[..n as usize])?;
            if let AttPdu::HandleValueNotification { handle, value } = pdu {
                emit_ble_event(KernelEvent::BleGattNotification {
                    bdaddr: "peer".to_string(),
                    uuid: format!("handle:0x{handle:04x}"),
                    handle,
                    value_hex: encode_hex(&value),
                });
                continue;
            }
            return Ok(pdu);
        }
    }

    fn request(&self, req: &AttPdu) -> Result<AttPdu, String> {
        self.send_pdu(req)?;
        self.recv_pdu(3000)
    }

    fn exchange_mtu(&mut self, desired: u16) -> Result<u16, String> {
        match self.request(&AttPdu::ExchangeMtuReq {
            client_rx_mtu: desired,
        })? {
            AttPdu::ExchangeMtuRsp { server_rx_mtu } => {
                self.mtu = server_rx_mtu.clamp(DEFAULT_ATT_MTU, desired);
                Ok(self.mtu)
            }
            _ => Ok(self.mtu),
        }
    }

    fn discover_primary_services(&self) -> Result<Vec<(u16, u16, String)>, String> {
        let mut services = Vec::new();
        let mut cur_start = 0x0001u16;
        let uuid_2800 = 0x2800u16.to_le_bytes().to_vec();
        while services.len() < MAX_DISCOVERED_SERVICES {
            match self.request(&AttPdu::ReadByGroupTypeReq {
                start_handle: cur_start,
                end_handle: 0xFFFF,
                uuid: uuid_2800.clone(),
            })? {
                AttPdu::ReadByGroupTypeRsp { attr_len, data } => {
                    match step_primary_services_rsp(cur_start, attr_len, &data, &mut services)? {
                        Some(next) => cur_start = next,
                        None => break,
                    }
                }
                AttPdu::ErrorResponse {
                    error_code: ATT_ERR_ATTRIBUTE_NOT_FOUND,
                    ..
                } => break,
                AttPdu::ErrorResponse { error_code, .. } => {
                    return Err(format!("ATT primary service discovery error 0x{error_code:02x}"));
                }
                _ => break,
            }
        }
        Ok(services)
    }

    fn discover_characteristics(
        &self,
        start_handle: u16,
        end_handle: u16,
    ) -> Result<Vec<(u16, u8, u16, String)>, String> {
        let mut chars = Vec::new();
        let mut cur_start = start_handle;
        let uuid_2803 = 0x2803u16.to_le_bytes().to_vec();
        while cur_start <= end_handle && chars.len() < MAX_DISCOVERED_CHARS_PER_SERVICE {
            match self.request(&AttPdu::ReadByTypeReq {
                start_handle: cur_start,
                end_handle,
                uuid: uuid_2803.clone(),
            })? {
                AttPdu::ReadByTypeRsp { attr_len, data } => {
                    match step_characteristics_rsp(
                        cur_start,
                        end_handle,
                        attr_len,
                        &data,
                        &mut chars,
                    )? {
                        Some(next) => cur_start = next,
                        None => break,
                    }
                }
                AttPdu::ErrorResponse {
                    error_code: ATT_ERR_ATTRIBUTE_NOT_FOUND,
                    ..
                } => break,
                _ => break,
            }
        }
        Ok(chars)
    }

    fn discover_cccd(&self, start_handle: u16, end_handle: u16) -> Option<u16> {
        let mut cur_start = start_handle;
        let mut hops = 0usize;
        while cur_start <= end_handle && hops < 16 {
            hops += 1;
            let Ok(AttPdu::FindInformationRsp { format, entries }) =
                self.request(&AttPdu::FindInformationReq {
                    start_handle: cur_start,
                    end_handle,
                })
            else {
                break;
            };
            if entries.is_empty() {
                break;
            }
            let mut max_h = 0u16;
            let mut progressed = false;
            for (h, u) in entries {
                if h < cur_start || h > end_handle || h <= max_h {
                    return None;
                }
                if format == 1 && u == [0x02, 0x29] {
                    return Some(h);
                }
                max_h = h;
                progressed = true;
            }
            if !progressed {
                break;
            }
            let Some(next) = max_h.checked_add(1).filter(|&n| n > cur_start && n <= end_handle)
            else {
                break;
            };
            cur_start = next;
        }
        None
    }

    fn read_handle(&self, handle: u16) -> Result<Vec<u8>, String> {
        match self.request(&AttPdu::ReadReq { handle })? {
            AttPdu::ReadRsp { value } => Ok(value),
            AttPdu::ErrorResponse { error_code, .. } => Err(format!(
                "ATT read(0x{handle:04x}) rejected with error 0x{error_code:02x}"
            )),
            _ => Err("unexpected ATT response to ReadReq".to_string()),
        }
    }

    fn write_handle(&self, handle: u16, value: &[u8], with_response: bool) -> Result<(), String> {
        if with_response {
            match self.request(&AttPdu::WriteReq {
                handle,
                value: value.to_vec(),
            })? {
                AttPdu::WriteRsp => Ok(()),
                AttPdu::ErrorResponse { error_code, .. } => Err(format!(
                    "ATT write(0x{handle:04x}) rejected with error 0x{error_code:02x}"
                )),
                _ => Err("unexpected ATT response to WriteReq".to_string()),
            }
        } else {
            self.send_pdu(&AttPdu::WriteCmd {
                handle,
                value: value.to_vec(),
            })
        }
    }
}

fn poll_fd(fd: i32, events: libc::c_short, timeout_ms: i32) -> Result<(), String> {
    let mut pfd = libc::pollfd {
        fd,
        events,
        revents: 0,
    };
    loop {
        // SAFETY: `pfd` is a valid stack `pollfd` of length 1.
        let rc = unsafe { libc::poll(&mut pfd, 1, timeout_ms) };
        if rc < 0 {
            let err = std::io::Error::last_os_error();
            if err.kind() == std::io::ErrorKind::Interrupted {
                continue;
            }
            return Err(format!("L2CAP poll failed: {err}"));
        }
        if rc == 0 {
            return Err(format!("L2CAP operation timed out after {timeout_ms} ms"));
        }
        return Ok(());
    }
}

pub fn kernel_gatt_inspect(
    bdaddr: &str,
    addr_type: Option<BleAddrType>,
    security: Option<BleSecurityLevel>,
) -> Result<BleGattInspectReport, String> {
    let atype = addr_type.unwrap_or(BleAddrType::Random);
    let sec = security.unwrap_or(BleSecurityLevel::Low);
    let client = AttClient::connect(bdaddr, atype, sec)?;
    let raw_svcs = client.discover_primary_services()?;

    let mut services = Vec::with_capacity(raw_svcs.len());
    for (s_h, e_h, s_uuid) in raw_svcs {
        let raw_chars = client.discover_characteristics(s_h, e_h)?;
        let mut char_summaries = Vec::with_capacity(raw_chars.len());
        for (idx, (decl_h, props, val_h, c_uuid)) in raw_chars.iter().enumerate() {
            let next_start = raw_chars
                .get(idx + 1)
                .map(|c| c.0.saturating_sub(1))
                .unwrap_or(e_h);
            let cccd_handle = if *props & 0x30 != 0 && *val_h < next_start {
                client.discover_cccd(val_h.saturating_add(1), next_start)
            } else {
                None
            };
            let (sample_value_hex, decoded_summary) = if (*props & 0x02) != 0 {
                if let Ok(val) = client.read_handle(*val_h) {
                    let (_, dec) = decode_characteristic_value(c_uuid, &val);
                    (Some(encode_hex(&val)), dec)
                } else {
                    (None, None)
                }
            } else {
                (None, None)
            };
            char_summaries.push(BleGattCharSummary {
                handle: *decl_h,
                value_handle: *val_h,
                uuid: c_uuid.clone(),
                alias: alias_for_uuid(c_uuid).map(str::to_string),
                properties: decode_char_properties(*props),
                cccd_handle,
                sample_value_hex,
                decoded_summary,
            });
        }
        services.push(BleGattServiceSummary {
            start_handle: s_h,
            end_handle: e_h,
            alias: alias_for_uuid(&s_uuid).map(str::to_string),
            uuid: s_uuid,
            characteristics: char_summaries,
        });
    }

    Ok(BleGattInspectReport {
        bdaddr: bdaddr.to_ascii_uppercase(),
        mtu: client.mtu,
        security: sec,
        services,
    })
}

fn resolve_remote_char(
    client: &AttClient,
    target: &str,
) -> Result<(u16, String), String> {
    if let Some(h) = parse_handle_target(target) {
        return Ok((h, format!("handle:0x{h:04x}")));
    }
    let want_uuid = resolve_gatt_target_uuid(target)
        .ok_or_else(|| format!("unknown BLE GATT target '{target}'"))?;
    let svcs = client.discover_primary_services()?;
    for (s_h, e_h, _) in svcs {
        for (_, _, val_h, c_uuid) in client.discover_characteristics(s_h, e_h)? {
            if c_uuid.eq_ignore_ascii_case(&want_uuid) {
                return Ok((val_h, c_uuid));
            }
        }
    }
    Err(format!(
        "GATT characteristic '{target}' (uuid={want_uuid}) not found on peer"
    ))
}

pub fn kernel_gatt_read(
    bdaddr: &str,
    target: &str,
    addr_type: Option<BleAddrType>,
    security: Option<BleSecurityLevel>,
) -> Result<BleGattReadData, String> {
    let atype = addr_type.unwrap_or(BleAddrType::Random);
    let sec = security.unwrap_or(BleSecurityLevel::Low);
    let client = AttClient::connect(bdaddr, atype, sec)?;
    let (val_h, uuid) = resolve_remote_char(&client, target)?;
    let bytes = client.read_handle(val_h)?;
    let value_hex = encode_hex(&bytes);
    let (utf8_lossy, decoded_summary) = decode_characteristic_value(&uuid, &bytes);
    Ok(BleGattReadData {
        bdaddr: bdaddr.to_ascii_uppercase(),
        target: target.to_string(),
        handle: val_h,
        uuid,
        bytes,
        value_hex,
        utf8_lossy,
        decoded_summary,
    })
}

pub fn kernel_gatt_write(
    bdaddr: &str,
    target: &str,
    value_hex: &str,
    with_response: Option<bool>,
    addr_type: Option<BleAddrType>,
    security: Option<BleSecurityLevel>,
) -> Result<String, String> {
    let bytes = decode_valid_hex(value_hex, MAX_BLE_GATT_HEX_CHARS)?;
    let atype = addr_type.unwrap_or(BleAddrType::Random);
    let sec = security.unwrap_or(BleSecurityLevel::Low);
    let client = AttClient::connect(bdaddr, atype, sec)?;
    let (val_h, uuid) = resolve_remote_char(&client, target)?;
    let req = with_response.unwrap_or(true);
    client.write_handle(val_h, &bytes, req)?;
    Ok(format!(
        "wrote {} B to {} {} (handle=0x{:04x}, mode={})",
        bytes.len(),
        bdaddr.to_ascii_uppercase(),
        uuid,
        val_h,
        if req { "WRITE_REQ" } else { "WRITE_CMD" }
    ))
}

// ---------------------------------------------------------------------------
// Local GATT Peripheral Server (In-Memory Attribute Table + L2CAP Listener)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct GattServerConfigDoc {
    pub enabled: bool,
    pub profile: Option<String>,
    pub service_uuid: Option<String>,
    pub char_uuid: Option<String>,
    pub value_hex: Option<String>,
    pub permissions: Option<BleGattPermission>,
    pub security: Option<BleSecurityLevel>,
}

impl Default for GattServerConfigDoc {
    fn default() -> Self {
        Self {
            enabled: false,
            profile: None,
            service_uuid: None,
            char_uuid: None,
            value_hex: None,
            permissions: None,
            security: None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct AttAttribute {
    pub handle: u16,
    pub uuid: Vec<u8>,
    pub uuid_str: String,
    pub value: Vec<u8>,
    pub readable: bool,
    pub writable: bool,
    pub is_primary_service: bool,
    pub group_end_handle: u16,
    pub char_value_handle: Option<u16>,
    pub cccd_for_value_handle: Option<u16>,
}

#[derive(Debug, Clone, Default)]
pub struct GattServerTable {
    pub config: GattServerConfigDoc,
    pub attrs: Vec<AttAttribute>,
}

fn permission_props(perm: BleGattPermission) -> u8 {
    match perm {
        BleGattPermission::Read => 0x02,
        BleGattPermission::ReadWrite => 0x0A,
        BleGattPermission::ReadNotify => 0x12,
        BleGattPermission::ReadWriteNotify => 0x1A,
    }
}

impl GattServerTable {
    pub fn from_config(cfg: &GattServerConfigDoc) -> Result<Self, String> {
        if !cfg.enabled {
            return Ok(Self {
                config: cfg.clone(),
                attrs: Vec::new(),
            });
        }
        let mut attrs = Vec::new();
        let mut next_h = 1u16;

        let mut push_service = |svc_uuid: &str, chars: Vec<(String, Vec<u8>, BleGattPermission)>| -> Result<(), String> {
            let svc_handle = next_h;
            next_h += 1;
            let svc_uuid_bytes = encode_att_uuid(svc_uuid)?;
            let svc_idx = attrs.len();
            attrs.push(AttAttribute {
                handle: svc_handle,
                uuid: 0x2800u16.to_le_bytes().to_vec(),
                uuid_str: "2800".to_string(),
                value: svc_uuid_bytes.clone(),
                readable: true,
                writable: false,
                is_primary_service: true,
                group_end_handle: svc_handle,
                char_value_handle: None,
                cccd_for_value_handle: None,
            });

            for (c_uuid, val, perm) in chars {
                let decl_h = next_h;
                let val_h = next_h + 1;
                next_h += 2;
                let c_uuid_bytes = encode_att_uuid(&c_uuid)?;
                let props = permission_props(perm);
                let mut decl_val = Vec::with_capacity(3 + c_uuid_bytes.len());
                decl_val.push(props);
                decl_val.extend_from_slice(&val_h.to_le_bytes());
                decl_val.extend_from_slice(&c_uuid_bytes);
                attrs.push(AttAttribute {
                    handle: decl_h,
                    uuid: 0x2803u16.to_le_bytes().to_vec(),
                    uuid_str: "2803".to_string(),
                    value: decl_val,
                    readable: true,
                    writable: false,
                    is_primary_service: false,
                    group_end_handle: decl_h,
                    char_value_handle: Some(val_h),
                    cccd_for_value_handle: None,
                });

                let writable = matches!(
                    perm,
                    BleGattPermission::ReadWrite | BleGattPermission::ReadWriteNotify
                );
                attrs.push(AttAttribute {
                    handle: val_h,
                    uuid: c_uuid_bytes,
                    uuid_str: resolve_gatt_target_uuid(&c_uuid).unwrap_or(c_uuid),
                    value: val,
                    readable: true,
                    writable,
                    is_primary_service: false,
                    group_end_handle: val_h,
                    char_value_handle: None,
                    cccd_for_value_handle: None,
                });

                if matches!(
                    perm,
                    BleGattPermission::ReadNotify | BleGattPermission::ReadWriteNotify
                ) {
                    let cccd_h = next_h;
                    next_h += 1;
                    attrs.push(AttAttribute {
                        handle: cccd_h,
                        uuid: 0x2902u16.to_le_bytes().to_vec(),
                        uuid_str: "2902".to_string(),
                        value: vec![0x00, 0x00],
                        readable: true,
                        writable: true,
                        is_primary_service: false,
                        group_end_handle: cccd_h,
                        char_value_handle: None,
                        cccd_for_value_handle: Some(val_h),
                    });
                }
            }

            let end_h = next_h.saturating_sub(1);
            attrs[svc_idx].group_end_handle = end_h;
            Ok(())
        };

        match cfg.profile.as_deref() {
            Some("env_telemetry") => {
                let temp_centi: i16 = crate::system_stats::get_hardware_telemetry()
                    .ok()
                    .and_then(|hw| hw.thermal_millicelsius.first().map(|(_, mc)| *mc))
                    .map(|mc| (mc / 10).clamp(i64::from(i16::MIN), i64::from(i16::MAX)) as i16)
                    .unwrap_or(2450);
                push_service(
                    "181a",
                    vec![
                        (
                            "2a6e".to_string(),
                            temp_centi.to_le_bytes().to_vec(),
                            BleGattPermission::ReadNotify,
                        ),
                        (
                            "2a6f".to_string(),
                            4850u16.to_le_bytes().to_vec(),
                            BleGattPermission::ReadNotify,
                        ),
                        (
                            "2a6d".to_string(),
                            1_013_250u32.to_le_bytes().to_vec(),
                            BleGattPermission::Read,
                        ),
                    ],
                )?;
                let bat_pct: u8 = crate::system_stats::get_memory_stats()
                    .ok()
                    .map(|m| ((m.available_kib * 100) / m.total_kib.max(1)).min(100) as u8)
                    .unwrap_or(85);
                push_service(
                    "180f",
                    vec![(
                        "2a19".to_string(),
                        vec![bat_pct],
                        BleGattPermission::ReadNotify,
                    )],
                )?;
            }
            Some("nordic_uart") => {
                push_service(
                    NUS_SVC_UUID,
                    vec![
                        (
                            NUS_RX_UUID.to_string(),
                            Vec::new(),
                            BleGattPermission::ReadWrite,
                        ),
                        (
                            NUS_TX_UUID.to_string(),
                            b"svc0-uart-ready".to_vec(),
                            BleGattPermission::ReadNotify,
                        ),
                    ],
                )?;
            }
            Some(other) if cfg.service_uuid.is_none() => {
                return Err(format!("unknown GATT server profile '{other}'"));
            }
            _ => {
                let svc = cfg
                    .service_uuid
                    .as_deref()
                    .ok_or_else(|| "custom GATT server requires service_uuid".to_string())?;
                let chr = cfg
                    .char_uuid
                    .as_deref()
                    .ok_or_else(|| "custom GATT server requires char_uuid".to_string())?;
                let val = match &cfg.value_hex {
                    Some(hx) => decode_valid_hex(hx, MAX_BLE_GATT_HEX_CHARS)?,
                    None => vec![0x00],
                };
                let perm = cfg.permissions.unwrap_or(BleGattPermission::ReadWriteNotify);
                push_service(svc, vec![(chr.to_string(), val, perm)])?;
            }
        }

        Ok(Self {
            config: cfg.clone(),
            attrs,
        })
    }

    /// Process a single incoming ATT PDU against the in-memory table, returning an optional
    /// response PDU and an optional `(char_uuid, written_bytes)` event for `BleGattWrite`.
    pub fn process_pdu(
        &mut self,
        peer_mtu: &mut u16,
        cccd_enabled: &mut BTreeMap<u16, bool>,
        req: AttPdu,
    ) -> (Option<AttPdu>, Option<(String, Vec<u8>)>) {
        match req {
            AttPdu::ExchangeMtuReq { client_rx_mtu } => {
                let negotiated = client_rx_mtu.clamp(DEFAULT_ATT_MTU, PREFERRED_ATT_MTU);
                *peer_mtu = negotiated;
                (
                    Some(AttPdu::ExchangeMtuRsp {
                        server_rx_mtu: PREFERRED_ATT_MTU,
                    }),
                    None,
                )
            }
            AttPdu::ReadByGroupTypeReq {
                start_handle,
                end_handle,
                uuid,
            } => {
                if uuid != [0x00, 0x28] {
                    return (
                        Some(AttPdu::ErrorResponse {
                            req_opcode: ATT_OP_READ_BY_GROUP_TYPE_REQ,
                            handle: start_handle,
                            error_code: ATT_ERR_ATTRIBUTE_NOT_FOUND,
                        }),
                        None,
                    );
                }
                let mut entries: Vec<&AttAttribute> = self
                    .attrs
                    .iter()
                    .filter(|a| {
                        a.is_primary_service && a.handle >= start_handle && a.handle <= end_handle
                    })
                    .collect();
                if entries.is_empty() {
                    return (
                        Some(AttPdu::ErrorResponse {
                            req_opcode: ATT_OP_READ_BY_GROUP_TYPE_REQ,
                            handle: start_handle,
                            error_code: ATT_ERR_ATTRIBUTE_NOT_FOUND,
                        }),
                        None,
                    );
                }
                let first_len = entries[0].value.len();
                entries.retain(|a| a.value.len() == first_len);
                let attr_len = (4 + first_len) as u8;
                let max_bytes = usize::from(*peer_mtu).saturating_sub(2);
                let mut data = Vec::new();
                for a in entries {
                    if data.len() + usize::from(attr_len) > max_bytes && !data.is_empty() {
                        break;
                    }
                    data.extend_from_slice(&a.handle.to_le_bytes());
                    data.extend_from_slice(&a.group_end_handle.to_le_bytes());
                    data.extend_from_slice(&a.value);
                }
                (Some(AttPdu::ReadByGroupTypeRsp { attr_len, data }), None)
            }
            AttPdu::ReadByTypeReq {
                start_handle,
                end_handle,
                uuid,
            } => {
                let mut entries: Vec<&AttAttribute> = self
                    .attrs
                    .iter()
                    .filter(|a| a.handle >= start_handle && a.handle <= end_handle && a.uuid == uuid)
                    .collect();
                if entries.is_empty() {
                    return (
                        Some(AttPdu::ErrorResponse {
                            req_opcode: ATT_OP_READ_BY_TYPE_REQ,
                            handle: start_handle,
                            error_code: ATT_ERR_ATTRIBUTE_NOT_FOUND,
                        }),
                        None,
                    );
                }
                let first_len = entries[0].value.len();
                entries.retain(|a| a.value.len() == first_len);
                let attr_len = (2 + first_len).min(255) as u8;
                let max_bytes = usize::from(*peer_mtu).saturating_sub(2);
                let mut data = Vec::new();
                for a in entries {
                    if data.len() + usize::from(attr_len) > max_bytes && !data.is_empty() {
                        break;
                    }
                    data.extend_from_slice(&a.handle.to_le_bytes());
                    data.extend_from_slice(&a.value[..first_len.min(253)]);
                }
                (Some(AttPdu::ReadByTypeRsp { attr_len, data }), None)
            }
            AttPdu::FindInformationReq {
                start_handle,
                end_handle,
            } => {
                let found: Vec<&AttAttribute> = self
                    .attrs
                    .iter()
                    .filter(|a| a.handle >= start_handle && a.handle <= end_handle)
                    .collect();
                if found.is_empty() {
                    return (
                        Some(AttPdu::ErrorResponse {
                            req_opcode: ATT_OP_FIND_INFO_REQ,
                            handle: start_handle,
                            error_code: ATT_ERR_ATTRIBUTE_NOT_FOUND,
                        }),
                        None,
                    );
                }
                let format = if found[0].uuid.len() == 2 { 1u8 } else { 2u8 };
                let ulen = if format == 1 { 2usize } else { 16usize };
                let mut entries = Vec::new();
                let max_bytes = usize::from(*peer_mtu).saturating_sub(2);
                let mut used = 0usize;
                for a in found {
                    if a.uuid.len() != ulen {
                        break;
                    }
                    if used + 2 + ulen > max_bytes && !entries.is_empty() {
                        break;
                    }
                    entries.push((a.handle, a.uuid.clone()));
                    used += 2 + ulen;
                }
                (Some(AttPdu::FindInformationRsp { format, entries }), None)
            }
            AttPdu::ReadReq { handle } => {
                let Some(attr) = self.attrs.iter().find(|a| a.handle == handle) else {
                    return (
                        Some(AttPdu::ErrorResponse {
                            req_opcode: ATT_OP_READ_REQ,
                            handle,
                            error_code: ATT_ERR_INVALID_HANDLE,
                        }),
                        None,
                    );
                };
                if !attr.readable {
                    return (
                        Some(AttPdu::ErrorResponse {
                            req_opcode: ATT_OP_READ_REQ,
                            handle,
                            error_code: ATT_ERR_READ_NOT_PERMITTED,
                        }),
                        None,
                    );
                }
                let cap = usize::from(*peer_mtu).saturating_sub(1);
                let val = attr.value[..attr.value.len().min(cap)].to_vec();
                (Some(AttPdu::ReadRsp { value: val }), None)
            }
            AttPdu::WriteReq { handle, value } => {
                self.apply_write(handle, value, true, cccd_enabled)
            }
            AttPdu::WriteCmd { handle, value } => {
                self.apply_write(handle, value, false, cccd_enabled)
            }
            _ => (
                Some(AttPdu::ErrorResponse {
                    req_opcode: 0,
                    handle: 0,
                    error_code: ATT_ERR_REQUEST_NOT_SUPPORTED,
                }),
                None,
            ),
        }
    }

    fn apply_write(
        &mut self,
        handle: u16,
        value: Vec<u8>,
        with_rsp: bool,
        cccd_enabled: &mut BTreeMap<u16, bool>,
    ) -> (Option<AttPdu>, Option<(String, Vec<u8>)>) {
        let Some(attr) = self.attrs.iter_mut().find(|a| a.handle == handle) else {
            return (
                with_rsp.then_some(AttPdu::ErrorResponse {
                    req_opcode: ATT_OP_WRITE_REQ,
                    handle,
                    error_code: ATT_ERR_INVALID_HANDLE,
                }),
                None,
            );
        };
        if !attr.writable {
            return (
                with_rsp.then_some(AttPdu::ErrorResponse {
                    req_opcode: ATT_OP_WRITE_REQ,
                    handle,
                    error_code: ATT_ERR_WRITE_NOT_PERMITTED,
                }),
                None,
            );
        }
        attr.value = value.clone();
        if let Some(target_val_h) = attr.cccd_for_value_handle {
            let notify_on = value.first().is_some_and(|&b| (b & 0x01) != 0);
            cccd_enabled.insert(target_val_h, notify_on);
        }
        let evt = if attr.cccd_for_value_handle.is_none() {
            Some((attr.uuid_str.clone(), value))
        } else {
            None
        };
        (with_rsp.then_some(AttPdu::WriteRsp), evt)
    }

    pub fn to_inspect_report(&self, bdaddr: &str) -> BleGattInspectReport {
        let mut services = Vec::new();
        for svc in self.attrs.iter().filter(|a| a.is_primary_service) {
            let s_uuid = parse_att_uuid(&svc.value).unwrap_or_else(|_| svc.uuid_str.clone());
            let mut chars = Vec::new();
            for decl in self
                .attrs
                .iter()
                .filter(|a| a.handle > svc.handle && a.handle <= svc.group_end_handle && a.uuid_str == "2803")
            {
                let Some(val_h) = decl.char_value_handle else {
                    continue;
                };
                let Some(val_attr) = self.attrs.iter().find(|a| a.handle == val_h) else {
                    continue;
                };
                let props = decl.value.first().copied().unwrap_or(0x02);
                let cccd_handle = self
                    .attrs
                    .iter()
                    .find(|a| a.cccd_for_value_handle == Some(val_h))
                    .map(|a| a.handle);
                let (_, dec) = decode_characteristic_value(&val_attr.uuid_str, &val_attr.value);
                chars.push(BleGattCharSummary {
                    handle: decl.handle,
                    value_handle: val_h,
                    uuid: val_attr.uuid_str.clone(),
                    alias: alias_for_uuid(&val_attr.uuid_str).map(str::to_string),
                    properties: decode_char_properties(props),
                    cccd_handle,
                    sample_value_hex: Some(encode_hex(&val_attr.value)),
                    decoded_summary: dec,
                });
            }
            services.push(BleGattServiceSummary {
                start_handle: svc.handle,
                end_handle: svc.group_end_handle,
                alias: alias_for_uuid(&s_uuid).map(str::to_string),
                uuid: s_uuid,
                characteristics: chars,
            });
        }
        BleGattInspectReport {
            bdaddr: bdaddr.to_ascii_uppercase(),
            mtu: PREFERRED_ATT_MTU,
            security: self.config.security.unwrap_or(BleSecurityLevel::Low),
            services,
        }
    }
}

struct GattServerRuntime {
    table: Arc<Mutex<GattServerTable>>,
    stop: Option<Arc<AtomicBool>>,
    handle: Option<JoinHandle<()>>,
    notify_queue: Arc<Mutex<Vec<(u16, Vec<u8>)>>>,
}

fn server_runtime() -> &'static Mutex<GattServerRuntime> {
    static RT: OnceLock<Mutex<GattServerRuntime>> = OnceLock::new();
    RT.get_or_init(|| {
        Mutex::new(GattServerRuntime {
            table: Arc::new(Mutex::new(GattServerTable::default())),
            stop: None,
            handle: None,
            notify_queue: Arc::new(Mutex::new(Vec::new())),
        })
    })
}

pub fn snapshot_kernel_gatt_server() -> Result<String, String> {
    let rt = server_runtime()
        .lock()
        .map_err(|_| "GATT server mutex poisoned".to_string())?;
    let tbl = rt
        .table
        .lock()
        .map_err(|_| "GATT table mutex poisoned".to_string())?;
    serde_json::to_string(&tbl.config).map_err(|e| format!("serialize GATT config: {e}"))
}

pub fn kernel_configure_gatt_server(cfg: GattServerConfigDoc) -> Result<String, String> {
    let new_table = GattServerTable::from_config(&cfg)?;
    let mut rt = server_runtime()
        .lock()
        .map_err(|_| "GATT server mutex poisoned".to_string())?;

    if let Some(prev_stop) = rt.stop.take() {
        prev_stop.store(true, Ordering::Relaxed);
    }
    if let Some(h) = rt.handle.take() {
        let _ = h.join();
    }

    if let Ok(mut tbl) = rt.table.lock() {
        *tbl = new_table;
    }

    if !cfg.enabled {
        set_gatt_server_active_flag(false);
        return Ok("stopped local BLE GATT Peripheral server".to_string());
    }

    let sec = cfg.security.unwrap_or(BleSecurityLevel::Low);
    let listener_fd = open_att_server_socket(sec)?;
    let stop = Arc::new(AtomicBool::new(false));
    let stop_bg = Arc::clone(&stop);
    let table_bg = Arc::clone(&rt.table);
    let ntf_bg = Arc::clone(&rt.notify_queue);

    let join = std::thread::Builder::new()
        .name("svc0-ble-gatt".to_string())
        .spawn(move || run_gatt_server_loop(listener_fd, stop_bg, table_bg, ntf_bg))
        .map_err(|e| format!("failed spawning BLE GATT server thread: {e}"))?;

    rt.stop = Some(stop);
    rt.handle = Some(join);
    set_gatt_server_active_flag(true);

    Ok(format!(
        "started local BLE GATT Peripheral server (profile={:?}, security={sec:?})",
        cfg.profile.as_deref().unwrap_or("custom")
    ))
}

fn open_att_server_socket(sec: BleSecurityLevel) -> Result<OwnedFd, String> {
    // SAFETY: Creating a non-blocking `AF_BLUETOOTH` `SOCK_SEQPACKET` `BTPROTO_L2CAP` server socket.
    let fd_raw = unsafe {
        libc::socket(
            AF_BLUETOOTH,
            libc::SOCK_SEQPACKET | libc::SOCK_NONBLOCK | libc::SOCK_CLOEXEC,
            BTPROTO_L2CAP,
        )
    };
    if fd_raw < 0 {
        return Err(format!(
            "socket(AF_BLUETOOTH, BTPROTO_L2CAP) failed: {}",
            std::io::Error::last_os_error()
        ));
    }
    // SAFETY: `fd_raw` is a newly created valid socket descriptor.
    let fd = unsafe { OwnedFd::from_raw_fd(fd_raw) };

    if sec != BleSecurityLevel::Low {
        apply_bt_security(fd.as_raw_fd(), sec)?;
    }

    let addr = SockAddrL2 {
        l2_family: AF_BLUETOOTH as u16,
        l2_psm: 0,
        l2_bdaddr: [0u8; 6],
        l2_cid: ATT_CID.to_le(),
        l2_bdaddr_type: 1, // BDADDR_LE_PUBLIC
    };
    // SAFETY: `fd` is a valid L2CAP socket and `addr` is `SockAddrL2`.
    let brc = unsafe {
        libc::bind(
            fd.as_raw_fd(),
            (&raw const addr).cast::<libc::sockaddr>(),
            core::mem::size_of::<SockAddrL2>() as libc::socklen_t,
        )
    };
    if brc < 0 {
        return Err(format!(
            "bind(L2CAP ATT_CID=4) failed: {}",
            std::io::Error::last_os_error()
        ));
    }
    // SAFETY: `fd` is bound and ready to listen for incoming L2CAP ATT connections.
    let lrc = unsafe { libc::listen(fd.as_raw_fd(), 4) };
    if lrc < 0 {
        return Err(format!(
            "listen(L2CAP ATT_CID=4) failed: {}",
            std::io::Error::last_os_error()
        ));
    }
    Ok(fd)
}

fn run_gatt_server_loop(
    listener: OwnedFd,
    stop: Arc<AtomicBool>,
    table: Arc<Mutex<GattServerTable>>,
    notify_queue: Arc<Mutex<Vec<(u16, Vec<u8>)>>>,
) {
    struct PeerConn {
        fd: OwnedFd,
        bdaddr: String,
        mtu: u16,
        cccd: BTreeMap<u16, bool>,
    }

    let mut peers: Vec<PeerConn> = Vec::new();
    while !stop.load(Ordering::Relaxed) {
        let mut pfds = Vec::with_capacity(1 + peers.len());
        pfds.push(libc::pollfd {
            fd: listener.as_raw_fd(),
            events: libc::POLLIN,
            revents: 0,
        });
        for p in &peers {
            pfds.push(libc::pollfd {
                fd: p.fd.as_raw_fd(),
                events: libc::POLLIN,
                revents: 0,
            });
        }

        // SAFETY: `pfds` is a valid slice of `pollfd` descriptors owned by this thread.
        let rc = unsafe { libc::poll(pfds.as_mut_ptr(), pfds.len() as libc::nfds_t, 200) };
        if rc < 0 {
            continue;
        }

        if (pfds[0].revents & libc::POLLIN) != 0 {
            let mut peer_addr = SockAddrL2 {
                l2_family: 0,
                l2_psm: 0,
                l2_bdaddr: [0u8; 6],
                l2_cid: 0,
                l2_bdaddr_type: 0,
            };
            let mut alen = core::mem::size_of::<SockAddrL2>() as libc::socklen_t;
            // SAFETY: `listener` is an open listening L2CAP socket and `peer_addr` is writable.
            let cfd = unsafe {
                libc::accept4(
                    listener.as_raw_fd(),
                    (&raw mut peer_addr).cast::<libc::sockaddr>(),
                    &mut alen,
                    libc::SOCK_NONBLOCK | libc::SOCK_CLOEXEC,
                )
            };
            if cfd >= 0 {
                // SAFETY: `cfd` is a newly accepted socket FD from `accept`.
                let owned = unsafe { OwnedFd::from_raw_fd(cfd) };
                peers.push(PeerConn {
                    fd: owned,
                    bdaddr: bdaddr_from_le_bytes(&peer_addr.l2_bdaddr),
                    mtu: DEFAULT_ATT_MTU,
                    cccd: BTreeMap::new(),
                });
            }
        }

        let mut drop_indices = Vec::new();
        for (idx, p) in peers.iter_mut().enumerate() {
            let rev = pfds[idx + 1].revents;
            if (rev & (libc::POLLERR | libc::POLLHUP)) != 0 {
                drop_indices.push(idx);
                continue;
            }
            if (rev & libc::POLLIN) != 0 {
                let mut buf = [0u8; 517];
                // SAFETY: `p.fd` is a connected L2CAP socket and `buf` is stack-allocated.
                let n = unsafe { libc::read(p.fd.as_raw_fd(), buf.as_mut_ptr().cast(), buf.len()) };
                if n <= 0 {
                    drop_indices.push(idx);
                    continue;
                }
                if let Ok(req) = AttPdu::decode(&buf[..n as usize]) {
                    let (rsp_opt, evt_opt) = if let Ok(mut tbl) = table.lock() {
                        tbl.process_pdu(&mut p.mtu, &mut p.cccd, req)
                    } else {
                        (None, None)
                    };
                    if let Some(rsp) = rsp_opt {
                        let enc = rsp.encode();
                        // SAFETY: `p.fd` is connected and `enc` is an initialized ATT response.
                        let _ = unsafe { libc::write(p.fd.as_raw_fd(), enc.as_ptr().cast(), enc.len()) };
                    }
                    if let Some((uuid, val)) = evt_opt {
                        emit_ble_event(KernelEvent::BleGattWrite {
                            peer_bdaddr: p.bdaddr.clone(),
                            uuid,
                            value_hex: encode_hex(&val),
                        });
                    }
                }
            }
        }

        for idx in drop_indices.into_iter().rev() {
            peers.remove(idx);
        }

        let pending_ntfs: Vec<(u16, Vec<u8>)> = notify_queue
            .lock()
            .map(|mut q| core::mem::take(&mut *q))
            .unwrap_or_default();
        for (handle, value) in pending_ntfs {
            let ntf = AttPdu::HandleValueNotification { handle, value }.encode();
            for p in &peers {
                if p.cccd.get(&handle).copied().unwrap_or(false) {
                    // SAFETY: `p.fd` is connected and `ntf` is an encoded ATT notification.
                    let _ = unsafe { libc::write(p.fd.as_raw_fd(), ntf.as_ptr().cast(), ntf.len()) };
                }
            }
        }
    }
}

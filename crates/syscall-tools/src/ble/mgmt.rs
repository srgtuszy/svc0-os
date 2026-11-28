//! Pure-Rust Linux Kernel Bluetooth Management (`MGMT`) socket protocol (`AF_BLUETOOTH = 31`,
//! `SOCK_RAW`, `BTPROTO_HCI = 1`, `HCI_CHANNEL_CONTROL = 3`).
//!
//! Zero external Bluetooth libraries or C wrappers: communicates directly with the kernel
//! `hci_core` / `mgmt.c` interface using non-blocking `poll(2)` timeouts so `PID 1` never hangs.

use std::collections::{BTreeMap, BTreeSet};
use std::io::Read;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
use std::path::Path;
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use abi_contract::{
    BleAdapterStatus, BleAddrType, BleDeviceSummary, BleIoCapability, BleScMode, BleSecurityLevel,
    KernelEvent, MAX_BLE_SCAN_ROWS,
};
use serde::{Deserialize, Serialize};

use crate::ble::adv_iot::{decode_ble_ad, AdvBuildRequest, build_adv_payload};
use crate::ble::vault::{
    load_bonds, normalize_bdaddr, project_bond_summaries, remove_bond, upsert_bond, BleBondRecord,
};
use crate::emit_ble_event;

const AF_BLUETOOTH: libc::c_int = 31;
const BTPROTO_HCI: libc::c_int = 1;
const HCI_DEV_NONE: u16 = 0xffff;
const HCI_CHANNEL_CONTROL: u16 = 3;

const MGMT_HDR_LEN: usize = 6;
const DEFAULT_CMD_TIMEOUT_MS: i32 = 2500;
const PAIR_TIMEOUT_MS: i32 = 15_000;

// MGMT Opcodes
pub const MGMT_OP_READ_INDEX_LIST: u16 = 0x0003;
pub const MGMT_OP_READ_INFO: u16 = 0x0004;
pub const MGMT_OP_SET_POWERED: u16 = 0x0005;
pub const MGMT_OP_SET_CONNECTABLE: u16 = 0x0007;
pub const MGMT_OP_SET_BONDABLE: u16 = 0x0009;
pub const MGMT_OP_SET_LE: u16 = 0x000D;
pub const MGMT_OP_SET_LOCAL_NAME: u16 = 0x000F;
pub const MGMT_OP_LOAD_LONG_TERM_KEYS: u16 = 0x0013;
pub const MGMT_OP_SET_IO_CAPABILITY: u16 = 0x0018;
pub const MGMT_OP_PAIR_DEVICE: u16 = 0x0019;
pub const MGMT_OP_UNPAIR_DEVICE: u16 = 0x001B;
pub const MGMT_OP_USER_CONFIRM_REPLY: u16 = 0x001C;
pub const MGMT_OP_USER_CONFIRM_NEG_REPLY: u16 = 0x001D;
pub const MGMT_OP_USER_PASSKEY_REPLY: u16 = 0x001E;
pub const MGMT_OP_USER_PASSKEY_NEG_REPLY: u16 = 0x001F;
pub const MGMT_OP_START_DISCOVERY: u16 = 0x0023;
pub const MGMT_OP_STOP_DISCOVERY: u16 = 0x0024;
pub const MGMT_OP_SET_SC: u16 = 0x002D;
pub const MGMT_OP_SET_PRIVACY: u16 = 0x002F;
pub const MGMT_OP_LOAD_IRKS: u16 = 0x0030;
pub const MGMT_OP_ADD_ADVERTISING: u16 = 0x003E;
pub const MGMT_OP_REMOVE_ADVERTISING: u16 = 0x003F;
pub const MGMT_OP_ADD_EXT_ADV_PARAMS: u16 = 0x0054;
pub const MGMT_OP_ADD_EXT_ADV_DATA: u16 = 0x0055;

// MGMT Events
pub const MGMT_EV_CMD_COMPLETE: u16 = 0x0001;
pub const MGMT_EV_CMD_STATUS: u16 = 0x0002;
pub const MGMT_EV_NEW_SETTINGS: u16 = 0x0006;
pub const MGMT_EV_NEW_LONG_TERM_KEY: u16 = 0x000A;
pub const MGMT_EV_DEVICE_CONNECTED: u16 = 0x000B;
pub const MGMT_EV_DEVICE_DISCONNECTED: u16 = 0x000C;
pub const MGMT_EV_USER_CONFIRM_REQUEST: u16 = 0x000F;
pub const MGMT_EV_USER_PASSKEY_REQUEST: u16 = 0x0010;
pub const MGMT_EV_AUTH_FAILED: u16 = 0x0011;
pub const MGMT_EV_DEVICE_FOUND: u16 = 0x0012;
pub const MGMT_EV_DISCOVERING: u16 = 0x0013;
pub const MGMT_EV_NEW_IRK: u16 = 0x0018;

// MGMT Settings bits
const MGMT_SETTING_POWERED: u32 = 1 << 0;
const MGMT_SETTING_CONNECTABLE: u32 = 1 << 1;
const MGMT_SETTING_BONDABLE: u32 = 1 << 4;
const MGMT_SETTING_LE: u32 = 1 << 9;
const MGMT_SETTING_SECURE_CONN: u32 = 1 << 11;
const MGMT_SETTING_PRIVACY: u32 = 1 << 13;

// Discovery / Adv flags
const MGMT_DISCOVERY_LE_MASK: u8 = 0x06; // LE Public (0x02) | LE Random (0x04)
const MGMT_ADV_FLAG_CONNECTABLE: u32 = 1 << 0;
const MGMT_ADV_FLAG_DISCOV: u32 = 1 << 1;
const MGMT_ADV_FLAG_MANAGED_FLAGS: u32 = 1 << 3;
const MGMT_ADV_FLAG_TX_POWER: u32 = 1 << 5;

#[repr(C)]
struct SockAddrHci {
    hci_family: u16,
    hci_dev: u16,
    hci_channel: u16,
}

const _: () = assert!(core::mem::size_of::<SockAddrHci>() == 6);

/// Runtime state tracked for `hci0` adapter configuration, advertising instances, and armed passkeys.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AdvInstanceSpec {
    pub instance: u8,
    pub adv_data: Vec<u8>,
    pub scan_rsp_data: Vec<u8>,
    pub interval_ms: u32,
    pub tx_power_dbm: i8,
    pub connectable: bool,
    pub flags_in_adv: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AdapterSnapshotDoc {
    pub powered: bool,
    pub name: String,
    pub connectable: bool,
    pub bondable: bool,
    pub sc_mode: BleScMode,
    pub io_cap: BleIoCapability,
    pub privacy: bool,
    pub passkey: Option<u32>,
}

struct MgmtRuntimeState {
    sc_mode: BleScMode,
    io_cap: BleIoCapability,
    armed_passkey: Option<u32>,
    privacy_enabled: bool,
    local_irk: [u8; 16],
    active_adv: BTreeMap<u8, AdvInstanceSpec>,
    active_pairing_peers: BTreeSet<String>,
    connected_peers: BTreeSet<String>,
    last_adv_emit: BTreeMap<String, Instant>,
    gatt_server_active: bool,
}

impl Default for MgmtRuntimeState {
    fn default() -> Self {
        Self {
            sc_mode: BleScMode::On,
            io_cap: BleIoCapability::NoInputNoOutput,
            armed_passkey: None,
            privacy_enabled: false,
            local_irk: [0u8; 16],
            active_adv: BTreeMap::new(),
            active_pairing_peers: BTreeSet::new(),
            connected_peers: BTreeSet::new(),
            last_adv_emit: BTreeMap::new(),
            gatt_server_active: false,
        }
    }
}

/// Only confirm `MGMT_EV_USER_CONFIRM_REQUEST` when an explicit `BlePairDevice` session is
/// active for that peer OR the kernel sets a Just-Works `confirm_hint` while `sc_mode != Only`.
pub fn should_accept_user_confirm(
    confirm_hint: u8,
    sc_mode: BleScMode,
    explicit_pair_active: bool,
) -> bool {
    explicit_pair_active || (confirm_hint != 0 && sc_mode != BleScMode::Only)
}

fn runtime_state() -> &'static Mutex<MgmtRuntimeState> {
    static STATE: OnceLock<Mutex<MgmtRuntimeState>> = OnceLock::new();
    STATE.get_or_init(|| Mutex::new(MgmtRuntimeState::default()))
}

pub fn set_gatt_server_active_flag(active: bool) {
    if let Ok(mut st) = runtime_state().lock() {
        st.gatt_server_active = active;
    }
}

pub fn is_gatt_server_active_flag() -> bool {
    runtime_state()
        .lock()
        .map(|st| st.gatt_server_active)
        .unwrap_or(false)
}

/// Convert `"AA:BB:CC:DD:EE:FF"` to kernel little-endian `bdaddr_t` `[0xFF, 0xEE, 0xDD, 0xCC, 0xBB, 0xAA]`.
pub fn bdaddr_to_le_bytes(bdaddr: &str) -> Result<[u8; 6], String> {
    let parts: Vec<&str> = bdaddr.trim().split(':').collect();
    if parts.len() != 6 {
        return Err(format!("invalid BLE MAC address '{bdaddr}'"));
    }
    let mut out = [0u8; 6];
    for (idx, part) in parts.iter().enumerate() {
        if part.len() != 2 || !part.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(format!("invalid BLE MAC octet '{part}' in '{bdaddr}'"));
        }
        let val = u8::from_str_radix(part, 16)
            .map_err(|_| format!("invalid hex octet '{part}' in '{bdaddr}'"))?;
        out[5 - idx] = val;
    }
    Ok(out)
}

/// Convert kernel little-endian `bdaddr_t` `[0xFF, 0xEE, 0xDD, 0xCC, 0xBB, 0xAA]` to `"AA:BB:CC:DD:EE:FF"`.
pub fn bdaddr_from_le_bytes(bytes: &[u8; 6]) -> String {
    format!(
        "{:02X}:{:02X}:{:02X}:{:02X}:{:02X}:{:02X}",
        bytes[5], bytes[4], bytes[3], bytes[2], bytes[1], bytes[0]
    )
}

pub fn addr_type_to_mgmt(t: BleAddrType) -> u8 {
    match t {
        BleAddrType::Public => 1,
        BleAddrType::Random => 2,
    }
}

pub fn addr_type_from_mgmt(v: u8) -> BleAddrType {
    match v {
        1 => BleAddrType::Public,
        _ => BleAddrType::Random,
    }
}

fn io_cap_to_mgmt(cap: BleIoCapability) -> u8 {
    match cap {
        BleIoCapability::DisplayOnly => 0,
        BleIoCapability::DisplayYesNo => 1,
        BleIoCapability::KeyboardOnly => 2,
        BleIoCapability::NoInputNoOutput => 3,
        BleIoCapability::KeyboardDisplay => 4,
    }
}

fn security_to_mgmt_key_type(sec: BleSecurityLevel) -> u8 {
    match sec {
        BleSecurityLevel::Low | BleSecurityLevel::Medium => 0x00,
        BleSecurityLevel::High => 0x01,
        BleSecurityLevel::Fips => 0x03,
    }
}

fn mgmt_key_type_to_security(key_type: u8) -> (BleSecurityLevel, bool) {
    match key_type {
        0x03 => (BleSecurityLevel::Fips, true),
        0x01 => (BleSecurityLevel::High, true),
        0x02 => (BleSecurityLevel::Medium, false),
        _ => (BleSecurityLevel::Low, false),
    }
}

fn mgmt_status_str(status: u8) -> &'static str {
    match status {
        0x00 => "Success",
        0x01 => "Unknown Command",
        0x02 => "Not Connected",
        0x03 => "Failed",
        0x04 => "Connect Failed",
        0x05 => "Authentication Failed",
        0x06 => "Not Paired",
        0x07 => "No Resources",
        0x08 => "Timeout",
        0x09 => "Already Connected",
        0x0A => "Busy",
        0x0B => "Rejected",
        0x0C => "Not Supported",
        0x0D => "Invalid Parameters",
        0x0E => "Disconnected",
        0x0F => "Not Powered",
        0x10 => "Cancelled",
        0x11 => "Invalid Index",
        0x12 => "RFKilled",
        0x13 => "Already Paired",
        0x14 => "Permission Denied",
        _ => "Unknown MGMT Status",
    }
}

/// Encode a 6-byte little-endian MGMT frame `[opcode: u16, index: u16, param_len: u16, params...]`.
pub fn encode_mgmt_frame(opcode: u16, index: u16, params: &[u8]) -> Result<Vec<u8>, String> {
    let plen = u16::try_from(params.len())
        .map_err(|_| format!("MGMT parameter payload too large ({} B)", params.len()))?;
    let mut frame = Vec::with_capacity(MGMT_HDR_LEN + params.len());
    frame.extend_from_slice(&opcode.to_le_bytes());
    frame.extend_from_slice(&index.to_le_bytes());
    frame.extend_from_slice(&plen.to_le_bytes());
    frame.extend_from_slice(params);
    Ok(frame)
}

/// Decoded MGMT event packet.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MgmtEventFrame {
    pub event: u16,
    pub index: u16,
    pub params: Vec<u8>,
}

pub fn decode_mgmt_frame(raw: &[u8]) -> Result<MgmtEventFrame, String> {
    if raw.len() < MGMT_HDR_LEN {
        return Err(format!("truncated MGMT frame ({} B < 6 B)", raw.len()));
    }
    let event = u16::from_le_bytes([raw[0], raw[1]]);
    let index = u16::from_le_bytes([raw[2], raw[3]]);
    let plen = usize::from(u16::from_le_bytes([raw[4], raw[5]]));
    if raw.len() < MGMT_HDR_LEN + plen {
        return Err(format!(
            "truncated MGMT params: declared {plen} B, got {} B",
            raw.len() - MGMT_HDR_LEN
        ));
    }
    Ok(MgmtEventFrame {
        event,
        index,
        params: raw[MGMT_HDR_LEN..MGMT_HDR_LEN + plen].to_vec(),
    })
}

/// Non-blocking `AF_BLUETOOTH` / `BTPROTO_HCI` / `HCI_CHANNEL_CONTROL` socket wrapper.
pub struct MgmtSocket {
    fd: OwnedFd,
}

impl MgmtSocket {
    pub fn open() -> Result<Self, String> {
        // SAFETY: Opening a standard non-blocking `AF_BLUETOOTH` raw HCI control socket with
        // `SOCK_CLOEXEC`; descriptor ownership is immediately wrapped in `OwnedFd`.
        let fd_raw = unsafe {
            libc::socket(
                AF_BLUETOOTH,
                libc::SOCK_RAW | libc::SOCK_NONBLOCK | libc::SOCK_CLOEXEC,
                BTPROTO_HCI,
            )
        };
        if fd_raw < 0 {
            return Err(format!(
                "socket(AF_BLUETOOTH, BTPROTO_HCI) failed: {}",
                std::io::Error::last_os_error()
            ));
        }
        // SAFETY: `fd_raw` is a newly created valid socket FD not owned elsewhere.
        let fd = unsafe { OwnedFd::from_raw_fd(fd_raw) };

        let addr = SockAddrHci {
            hci_family: AF_BLUETOOTH as u16,
            hci_dev: HCI_DEV_NONE,
            hci_channel: HCI_CHANNEL_CONTROL,
        };
        // SAFETY: `fd` is a valid `BTPROTO_HCI` socket and `addr` is a `#[repr(C)]` `SockAddrHci`
        // matching the kernel 6-byte `sockaddr_hci` layout.
        let rc = unsafe {
            libc::bind(
                fd.as_raw_fd(),
                (&raw const addr).cast::<libc::sockaddr>(),
                core::mem::size_of::<SockAddrHci>() as libc::socklen_t,
            )
        };
        if rc < 0 {
            return Err(format!(
                "bind(HCI_CHANNEL_CONTROL) failed: {}",
                std::io::Error::last_os_error()
            ));
        }
        Ok(Self { fd })
    }

    pub fn write_frame(&self, frame: &[u8]) -> Result<(), String> {
        let mut off = 0usize;
        while off < frame.len() {
            // SAFETY: `self.fd` is a valid open socket and `frame[off..]` is valid for reads.
            let n = unsafe {
                libc::write(
                    self.fd.as_raw_fd(),
                    frame[off..].as_ptr().cast(),
                    frame.len() - off,
                )
            };
            if n < 0 {
                let err = std::io::Error::last_os_error();
                if err.kind() == std::io::ErrorKind::Interrupted {
                    continue;
                }
                if err.kind() == std::io::ErrorKind::WouldBlock {
                    self.poll_event(libc::POLLOUT, 500)?;
                    continue;
                }
                return Err(format!("MGMT write failed: {err}"));
            }
            off += n as usize;
        }
        Ok(())
    }

    pub fn poll_event(&self, events: libc::c_short, timeout_ms: i32) -> Result<bool, String> {
        let mut pfd = libc::pollfd {
            fd: self.fd.as_raw_fd(),
            events,
            revents: 0,
        };
        loop {
            // SAFETY: `pfd` points to a valid stack `pollfd` of length 1.
            let rc = unsafe { libc::poll(&mut pfd, 1, timeout_ms) };
            if rc < 0 {
                let err = std::io::Error::last_os_error();
                if err.kind() == std::io::ErrorKind::Interrupted {
                    continue;
                }
                return Err(format!("MGMT poll failed: {err}"));
            }
            return Ok(rc > 0);
        }
    }

    pub fn read_frame(&self, timeout_ms: i32) -> Result<Option<MgmtEventFrame>, String> {
        if !self.poll_event(libc::POLLIN, timeout_ms)? {
            return Ok(None);
        }
        let mut buf = [0u8; 2048];
        loop {
            // SAFETY: `self.fd` is valid and `buf` is a 2048-byte writable stack array.
            let n = unsafe { libc::read(self.fd.as_raw_fd(), buf.as_mut_ptr().cast(), buf.len()) };
            if n < 0 {
                let err = std::io::Error::last_os_error();
                if err.kind() == std::io::ErrorKind::Interrupted {
                    continue;
                }
                if err.kind() == std::io::ErrorKind::WouldBlock {
                    return Ok(None);
                }
                return Err(format!("MGMT read failed: {err}"));
            }
            let frame = decode_mgmt_frame(&buf[..n as usize])?;
            return Ok(Some(frame));
        }
    }

    pub fn send_cmd(
        &self,
        opcode: u16,
        index: u16,
        params: &[u8],
        timeout_ms: i32,
    ) -> Result<Vec<u8>, String> {
        let frame = encode_mgmt_frame(opcode, index, params)?;
        self.write_frame(&frame)?;

        let deadline = Instant::now() + Duration::from_millis(timeout_ms.max(100) as u64);
        loop {
            let rem = deadline.saturating_duration_since(Instant::now());
            if rem.is_zero() {
                return Err(format!(
                    "MGMT opcode 0x{opcode:04x} (index={index}) timed out after {timeout_ms} ms"
                ));
            }
            let wait_ms = rem.as_millis().min(i32::MAX as u128) as i32;
            let Some(ev) = self.read_frame(wait_ms)? else {
                continue;
            };
            match ev.event {
                MGMT_EV_CMD_COMPLETE if ev.index == index && ev.params.len() >= 3 => {
                    let rsp_op = u16::from_le_bytes([ev.params[0], ev.params[1]]);
                    let status = ev.params[2];
                    if rsp_op == opcode {
                        if status != 0 {
                            return Err(format!(
                                "MGMT 0x{opcode:04x} failed: {} (0x{status:02x})",
                                mgmt_status_str(status)
                            ));
                        }
                        return Ok(ev.params[3..].to_vec());
                    }
                }
                MGMT_EV_CMD_STATUS if ev.index == index && ev.params.len() >= 3 => {
                    let rsp_op = u16::from_le_bytes([ev.params[0], ev.params[1]]);
                    let status = ev.params[2];
                    if rsp_op == opcode {
                        if status != 0 {
                            return Err(format!(
                                "MGMT 0x{opcode:04x} status error: {} (0x{status:02x})",
                                mgmt_status_str(status)
                            ));
                        }
                        return Ok(Vec::new());
                    }
                }
                _ => {
                    handle_unsolicited_event(self, &ev, Path::new("/"));
                }
            }
        }
    }
}

#[derive(Debug, Clone)]
pub struct MgmtControllerInfo {
    pub index: u16,
    pub bdaddr: String,
    pub version: u8,
    pub manufacturer: u16,
    pub supported_settings: u32,
    pub current_settings: u32,
    pub name: String,
    pub short_name: String,
}

pub fn read_index_list(sock: &MgmtSocket) -> Result<Vec<u16>, String> {
    let data = sock.send_cmd(MGMT_OP_READ_INDEX_LIST, HCI_DEV_NONE, &[], DEFAULT_CMD_TIMEOUT_MS)?;
    if data.len() < 2 {
        return Err("MGMT READ_INDEX_LIST truncated".to_string());
    }
    let count = usize::from(u16::from_le_bytes([data[0], data[1]]));
    let mut indices = Vec::with_capacity(count);
    for i in 0..count {
        let off = 2 + i * 2;
        if off + 2 <= data.len() {
            indices.push(u16::from_le_bytes([data[off], data[off + 1]]));
        }
    }
    Ok(indices)
}

pub fn resolve_primary_index(sock: &MgmtSocket) -> Result<Option<u16>, String> {
    let indices = read_index_list(sock)?;
    Ok(indices.into_iter().next())
}

pub fn read_controller_info(sock: &MgmtSocket, index: u16) -> Result<MgmtControllerInfo, String> {
    let data = sock.send_cmd(MGMT_OP_READ_INFO, index, &[], DEFAULT_CMD_TIMEOUT_MS)?;
    if data.len() < 280 {
        return Err(format!(
            "MGMT READ_INFO truncated ({} B < 280 B)",
            data.len()
        ));
    }
    let mut bda = [0u8; 6];
    bda.copy_from_slice(&data[0..6]);
    let bdaddr = bdaddr_from_le_bytes(&bda);
    let version = data[6];
    let manufacturer = u16::from_le_bytes([data[7], data[8]]);
    let supported_settings = u32::from_le_bytes([data[9], data[10], data[11], data[12]]);
    let current_settings = u32::from_le_bytes([data[13], data[14], data[15], data[16]]);
    let name = c_str_from_slice(&data[20..269]);
    let short_name = c_str_from_slice(&data[269..280]);

    Ok(MgmtControllerInfo {
        index,
        bdaddr,
        version,
        manufacturer,
        supported_settings,
        current_settings,
        name,
        short_name,
    })
}

fn c_str_from_slice(slice: &[u8]) -> String {
    let end = slice.iter().position(|&b| b == 0).unwrap_or(slice.len());
    String::from_utf8_lossy(&slice[..end]).to_string()
}

pub fn set_bool_setting(sock: &MgmtSocket, index: u16, opcode: u16, val: bool) -> Result<u32, String> {
    let rsp = sock.send_cmd(opcode, index, &[u8::from(val)], DEFAULT_CMD_TIMEOUT_MS)?;
    if rsp.len() >= 4 {
        Ok(u32::from_le_bytes([rsp[0], rsp[1], rsp[2], rsp[3]]))
    } else {
        Ok(0)
    }
}

pub fn set_local_name(sock: &MgmtSocket, index: u16, name: &str) -> Result<(), String> {
    let mut buf = [0u8; 260];
    let name_bytes = name.as_bytes();
    let nlen = name_bytes.len().min(248);
    buf[..nlen].copy_from_slice(&name_bytes[..nlen]);
    let slen = name_bytes.len().min(10);
    buf[249..249 + slen].copy_from_slice(&name_bytes[..slen]);
    let _ = sock.send_cmd(MGMT_OP_SET_LOCAL_NAME, index, &buf, DEFAULT_CMD_TIMEOUT_MS)?;
    Ok(())
}

pub fn set_io_capability(
    sock: &MgmtSocket,
    index: u16,
    cap: BleIoCapability,
) -> Result<(), String> {
    let _ = sock.send_cmd(
        MGMT_OP_SET_IO_CAPABILITY,
        index,
        &[io_cap_to_mgmt(cap)],
        DEFAULT_CMD_TIMEOUT_MS,
    )?;
    if let Ok(mut st) = runtime_state().lock() {
        st.io_cap = cap;
    }
    Ok(())
}

pub fn set_secure_connections(sock: &MgmtSocket, index: u16, mode: BleScMode) -> Result<(), String> {
    let val = match mode {
        BleScMode::Off => 0u8,
        BleScMode::On => 1u8,
        BleScMode::Only => 2u8,
    };
    let _ = sock.send_cmd(MGMT_OP_SET_SC, index, &[val], DEFAULT_CMD_TIMEOUT_MS)?;
    if let Ok(mut st) = runtime_state().lock() {
        st.sc_mode = mode;
    }
    Ok(())
}

fn generate_local_irk() -> [u8; 16] {
    if let Ok(mut st) = runtime_state().lock() {
        if st.local_irk.iter().any(|&b| b != 0) {
            return st.local_irk;
        }
        let mut irk = [0u8; 16];
        if let Ok(mut f) = std::fs::File::open("/dev/urandom") {
            let _ = f.read_exact(&mut irk);
        }
        if irk.iter().all(|&b| b == 0) {
            irk = *b"svc0-os-ble-irk1";
        }
        st.local_irk = irk;
        return irk;
    }
    *b"svc0-os-ble-irk1"
}

pub fn set_privacy(sock: &MgmtSocket, index: u16, enabled: bool) -> Result<(), String> {
    let mut params = [0u8; 17];
    if enabled {
        params[0] = 0x01;
        let irk = generate_local_irk();
        params[1..17].copy_from_slice(&irk);
    }
    let _ = sock.send_cmd(MGMT_OP_SET_PRIVACY, index, &params, DEFAULT_CMD_TIMEOUT_MS)?;
    if let Ok(mut st) = runtime_state().lock() {
        st.privacy_enabled = enabled;
    }
    Ok(())
}

pub fn load_bonds_to_kernel(sock: &MgmtSocket, index: u16, root: &Path) -> Result<usize, String> {
    let bonds = load_bonds(root)?;
    let mut ltk_entries = Vec::new();
    let mut irk_entries = Vec::new();

    for b in &bonds {
        let Ok(bda) = bdaddr_to_le_bytes(&b.bdaddr) else {
            continue;
        };
        let atype = addr_type_to_mgmt(b.addr_type);
        if let Ok(ltk_bytes) = abi_contract::decode_valid_hex(&b.ltk_hex, 32) {
            if ltk_bytes.len() == 16 {
                ltk_entries.push((bda, atype, b, ltk_bytes));
            }
        }
        if let Some(irk_hex) = &b.irk_hex {
            if let Ok(irk_bytes) = abi_contract::decode_valid_hex(irk_hex, 32) {
                if irk_bytes.len() == 16 {
                    irk_entries.push((bda, atype, irk_bytes));
                }
            }
        }
    }

    let mut ltk_buf = Vec::with_capacity(2 + ltk_entries.len() * 36);
    ltk_buf.extend_from_slice(&(ltk_entries.len() as u16).to_le_bytes());
    for (bda, atype, rec, ltk) in &ltk_entries {
        ltk_buf.extend_from_slice(bda);
        ltk_buf.push(*atype);
        ltk_buf.push(security_to_mgmt_key_type(rec.security));
        ltk_buf.push(1); // master=1
        ltk_buf.push(rec.enc_size.max(7).min(16));
        ltk_buf.extend_from_slice(&rec.ediv.to_le_bytes());
        ltk_buf.extend_from_slice(&rec.rand.to_le_bytes());
        ltk_buf.extend_from_slice(ltk);
    }
    let _ = sock.send_cmd(
        MGMT_OP_LOAD_LONG_TERM_KEYS,
        index,
        &ltk_buf,
        DEFAULT_CMD_TIMEOUT_MS,
    )?;

    let mut irk_buf = Vec::with_capacity(2 + irk_entries.len() * 23);
    irk_buf.extend_from_slice(&(irk_entries.len() as u16).to_le_bytes());
    for (bda, atype, irk) in &irk_entries {
        irk_buf.extend_from_slice(bda);
        irk_buf.push(*atype);
        irk_buf.extend_from_slice(irk);
    }
    let _ = sock.send_cmd(MGMT_OP_LOAD_IRKS, index, &irk_buf, DEFAULT_CMD_TIMEOUT_MS)?;
    Ok(ltk_entries.len())
}

// ---------------------------------------------------------------------------
// High-Level Kernel-Backed BLE Operations
// ---------------------------------------------------------------------------

pub fn kernel_ble_status(root: &Path) -> Result<BleAdapterStatus, String> {
    let sock = MgmtSocket::open()?;
    let Some(index) = resolve_primary_index(&sock)? else {
        let bonds = project_bond_summaries(&load_bonds(root)?);
        return Ok(BleAdapterStatus {
            controller_index: 0,
            present: false,
            bdaddr: "00:00:00:00:00:00".to_string(),
            name: "none".to_string(),
            powered: false,
            le_enabled: false,
            connectable: false,
            bondable: false,
            sc_mode: BleScMode::On,
            io_cap: BleIoCapability::NoInputNoOutput,
            privacy: false,
            passkey_armed: false,
            active_adv_instances: Vec::new(),
            connected_peers: Vec::new(),
            bonds,
            gatt_server_active: is_gatt_server_active_flag(),
            backend: "linux-mgmt".to_string(),
        });
    };

    let info = read_controller_info(&sock, index)?;
    let bonds = project_bond_summaries(&load_bonds(root)?);
    let st = runtime_state()
        .lock()
        .map_err(|_| "BLE runtime mutex poisoned".to_string())?;

    let powered = (info.current_settings & MGMT_SETTING_POWERED) != 0;
    let le_enabled = (info.current_settings & MGMT_SETTING_LE) != 0;
    let connectable = (info.current_settings & MGMT_SETTING_CONNECTABLE) != 0;
    let bondable = (info.current_settings & MGMT_SETTING_BONDABLE) != 0;
    let privacy = (info.current_settings & MGMT_SETTING_PRIVACY) != 0 || st.privacy_enabled;
    let sc_mode = if (info.current_settings & MGMT_SETTING_SECURE_CONN) == 0 {
        BleScMode::Off
    } else {
        st.sc_mode
    };

    Ok(BleAdapterStatus {
        controller_index: info.index,
        present: true,
        bdaddr: info.bdaddr,
        name: info.name,
        powered,
        le_enabled,
        connectable,
        bondable,
        sc_mode,
        io_cap: st.io_cap,
        privacy,
        passkey_armed: st.armed_passkey.is_some(),
        active_adv_instances: st.active_adv.keys().copied().collect(),
        connected_peers: st.connected_peers.iter().cloned().collect(),
        bonds,
        gatt_server_active: st.gatt_server_active,
        backend: "linux-mgmt".to_string(),
    })
}

pub fn kernel_snapshot_adapter(root: &Path) -> Result<AdapterSnapshotDoc, String> {
    let status = kernel_ble_status(root)?;
    let passkey = runtime_state().lock().ok().and_then(|s| s.armed_passkey);
    Ok(AdapterSnapshotDoc {
        powered: status.powered,
        name: status.name,
        connectable: status.connectable,
        bondable: status.bondable,
        sc_mode: status.sc_mode,
        io_cap: status.io_cap,
        privacy: status.privacy,
        passkey,
    })
}

#[allow(clippy::too_many_arguments)]
pub fn kernel_configure_adapter(
    powered: Option<bool>,
    name: Option<&str>,
    connectable: Option<bool>,
    bondable: Option<bool>,
    sc_mode: Option<BleScMode>,
    io_cap: Option<BleIoCapability>,
    privacy: Option<bool>,
    passkey: Option<u32>,
) -> Result<String, String> {
    let sock = MgmtSocket::open()?;
    let index = resolve_primary_index(&sock)?
        .ok_or_else(|| "no BLE controller present (hci0 missing)".to_string())?;
    let info = read_controller_info(&sock, index)?;

    // Ensure LE is enabled before applying LE settings.
    if (info.current_settings & MGMT_SETTING_LE) == 0 && (info.supported_settings & MGMT_SETTING_LE) != 0
    {
        let _ = set_bool_setting(&sock, index, MGMT_OP_SET_LE, true);
    }

    let mut applied = Vec::new();
    if let Some(n) = name {
        set_local_name(&sock, index, n)?;
        applied.push(format!("name={n:?}"));
    }
    if let Some(c) = connectable {
        set_bool_setting(&sock, index, MGMT_OP_SET_CONNECTABLE, c)?;
        applied.push(format!("connectable={c}"));
    }
    if let Some(b) = bondable {
        set_bool_setting(&sock, index, MGMT_OP_SET_BONDABLE, b)?;
        applied.push(format!("bondable={b}"));
    }
    if let Some(sc) = sc_mode {
        // Ignore Not Supported if virtual controller doesn't advertise SSP/SC host feature.
        if let Err(e) = set_secure_connections(&sock, index, sc) {
            if !e.contains("Not Supported") {
                return Err(e);
            }
        }
        applied.push(format!("sc={sc:?}"));
    }
    if let Some(cap) = io_cap {
        set_io_capability(&sock, index, cap)?;
        applied.push(format!("io_cap={cap:?}"));
    }
    if let Some(priv_on) = privacy {
        set_privacy(&sock, index, priv_on)?;
        applied.push(format!("privacy={priv_on}"));
    }
    if let Some(pk) = passkey {
        if let Ok(mut st) = runtime_state().lock() {
            st.armed_passkey = Some(pk);
        }
        applied.push("passkey=armed".to_string());
    }
    if let Some(pwr) = powered {
        set_bool_setting(&sock, index, MGMT_OP_SET_POWERED, pwr)?;
        applied.push(format!("powered={pwr}"));
    } else if (info.current_settings & MGMT_SETTING_POWERED) == 0 {
        set_bool_setting(&sock, index, MGMT_OP_SET_POWERED, true)?;
        applied.push("powered=true".to_string());
    }

    Ok(format!(
        "configured BLE hci{index}: {}",
        if applied.is_empty() {
            "verified active".to_string()
        } else {
            applied.join(", ")
        }
    ))
}

fn ensure_powered_le(sock: &MgmtSocket, index: u16) -> Result<(), String> {
    let info = read_controller_info(sock, index)?;
    if (info.current_settings & MGMT_SETTING_LE) == 0 {
        let _ = set_bool_setting(sock, index, MGMT_OP_SET_LE, true);
    }
    if (info.current_settings & MGMT_SETTING_POWERED) == 0 {
        set_bool_setting(sock, index, MGMT_OP_SET_POWERED, true)?;
    }
    Ok(())
}

pub fn kernel_ble_scan(
    duration_ms: Option<u32>,
    filter: Option<&str>,
    decode_iot: Option<bool>,
) -> Result<Vec<BleDeviceSummary>, String> {
    let sock = MgmtSocket::open()?;
    let index = resolve_primary_index(&sock)?
        .ok_or_else(|| "no BLE controller present (hci0 missing)".to_string())?;
    ensure_powered_le(&sock, index)?;

    let dur = duration_ms.unwrap_or(2000).clamp(100, 30_000);
    let want_iot = decode_iot.unwrap_or(true);
    let filter_lc = filter.map(|f| f.to_ascii_lowercase());

    // Stop any residual discovery cleanly before starting.
    let _ = sock.send_cmd(MGMT_OP_STOP_DISCOVERY, index, &[MGMT_DISCOVERY_LE_MASK], 500);
    let _ = sock.send_cmd(
        MGMT_OP_START_DISCOVERY,
        index,
        &[MGMT_DISCOVERY_LE_MASK],
        DEFAULT_CMD_TIMEOUT_MS,
    )?;

    #[derive(Clone)]
    struct SeenDev {
        addr_type: BleAddrType,
        rssi_dbm: i8,
        connectable: bool,
        adv_bytes: Vec<u8>,
    }

    let mut seen: BTreeMap<String, SeenDev> = BTreeMap::new();
    let deadline = Instant::now() + Duration::from_millis(u64::from(dur));

    while Instant::now() < deadline {
        let rem = deadline.saturating_duration_since(Instant::now());
        let wait_ms = rem.as_millis().clamp(20, 200) as i32;
        let Some(ev) = sock.read_frame(wait_ms)? else {
            continue;
        };
        if ev.index == index && ev.event == MGMT_EV_DEVICE_FOUND && ev.params.len() >= 14 {
            let mut bda = [0u8; 6];
            bda.copy_from_slice(&ev.params[0..6]);
            let bdaddr = bdaddr_from_le_bytes(&bda);
            let addr_type = addr_type_from_mgmt(ev.params[6]);
            let rssi_dbm = ev.params[7] as i8;
            let flags = u32::from_le_bytes([
                ev.params[8],
                ev.params[9],
                ev.params[10],
                ev.params[11],
            ]);
            let eir_len = usize::from(u16::from_le_bytes([ev.params[12], ev.params[13]]));
            let eir = ev.params.get(14..14 + eir_len).unwrap_or(&[]);
            let connectable = (flags & 0x04) == 0;

            seen.entry(bdaddr)
                .and_modify(|e| {
                    if rssi_dbm > e.rssi_dbm {
                        e.rssi_dbm = rssi_dbm;
                    }
                    if !eir.is_empty() {
                        e.adv_bytes = eir.to_vec();
                    }
                    e.connectable = connectable;
                })
                .or_insert(SeenDev {
                    addr_type,
                    rssi_dbm,
                    connectable,
                    adv_bytes: eir.to_vec(),
                });
        } else {
            handle_unsolicited_event(&sock, &ev, Path::new("/"));
        }
    }

    let _ = sock.send_cmd(MGMT_OP_STOP_DISCOVERY, index, &[MGMT_DISCOVERY_LE_MASK], 1000);

    let mut results = Vec::with_capacity(seen.len());
    for (bdaddr, dev) in seen {
        let parsed = decode_ble_ad(&dev.adv_bytes);
        if let Some(ref f) = filter_lc {
            let name_match = parsed
                .name
                .as_ref()
                .is_some_and(|n| n.to_ascii_lowercase().contains(f));
            let mac_match = bdaddr.to_ascii_lowercase().contains(f);
            let fmt_match = parsed
                .sensor
                .as_ref()
                .is_some_and(|s| s.format.to_ascii_lowercase().contains(f));
            if !name_match && !mac_match && !fmt_match {
                continue;
            }
        }
        results.push(BleDeviceSummary {
            bdaddr,
            addr_type: dev.addr_type,
            rssi_dbm: dev.rssi_dbm,
            name: parsed.name,
            connectable: dev.connectable,
            service_uuids: parsed.service_uuids,
            manufacturer_id: parsed.manufacturer_id,
            adv_hex: encode_hex(&dev.adv_bytes),
            sensor: if want_iot { parsed.sensor } else { None },
        });
    }

    results.sort_by(|a, b| b.rssi_dbm.cmp(&a.rssi_dbm).then(a.bdaddr.cmp(&b.bdaddr)));
    results.truncate(MAX_BLE_SCAN_ROWS);
    Ok(results)
}

#[allow(clippy::too_many_arguments)]
pub fn kernel_configure_advertising(
    enabled: bool,
    instance: Option<u8>,
    preset: Option<abi_contract::BleAdvPreset>,
    raw_adv_hex: Option<&str>,
    raw_scan_rsp_hex: Option<&str>,
    beacon_target: Option<&str>,
    interval_ms: Option<u32>,
    tx_power_dbm: Option<i32>,
    connectable: Option<bool>,
    raw_unchecked: Option<bool>,
) -> Result<String, String> {
    let sock = MgmtSocket::open()?;
    let index = resolve_primary_index(&sock)?
        .ok_or_else(|| "no BLE controller present (hci0 missing)".to_string())?;
    ensure_powered_le(&sock, index)?;

    let inst = instance.unwrap_or(1);
    if !enabled {
        let _ = sock.send_cmd(
            MGMT_OP_REMOVE_ADVERTISING,
            index,
            &[inst],
            DEFAULT_CMD_TIMEOUT_MS,
        )?;
        if let Ok(mut st) = runtime_state().lock() {
            st.active_adv.remove(&inst);
        }
        return Ok(format!("stopped BLE advertising instance {inst} on hci{index}"));
    }

    let info = read_controller_info(&sock, index)?;
    let chosen_preset = preset.unwrap_or(if raw_adv_hex.is_some() {
        abi_contract::BleAdvPreset::Custom
    } else {
        abi_contract::BleAdvPreset::BthomeTelemetry
    });
    let built = build_adv_payload(&AdvBuildRequest {
        preset: chosen_preset,
        raw_adv_hex,
        raw_scan_rsp_hex,
        beacon_target,
        tx_power_dbm,
        adapter_name: &info.name,
        raw_unchecked: raw_unchecked.unwrap_or(false),
    })?;

    let is_connectable = connectable.unwrap_or(matches!(
        chosen_preset,
        abi_contract::BleAdvPreset::GattPeripheral | abi_contract::BleAdvPreset::Custom
    ));
    let iv_ms = interval_ms.unwrap_or(250);
    let tx = tx_power_dbm.unwrap_or(0).clamp(-40, 20) as i8;

    let spec = AdvInstanceSpec {
        instance: inst,
        adv_data: built.adv_data,
        scan_rsp_data: built.scan_rsp_data,
        interval_ms: iv_ms,
        tx_power_dbm: tx,
        connectable: is_connectable,
        flags_in_adv: built.flags_in_adv,
    };
    apply_adv_instance_spec(&sock, index, &spec)?;

    if let Ok(mut st) = runtime_state().lock() {
        st.active_adv.insert(inst, spec.clone());
    }
    Ok(format!(
        "enabled BLE advertising instance {inst} on hci{index} ({} B adv, {} B scan_rsp, interval={} ms)",
        spec.adv_data.len(),
        spec.scan_rsp_data.len(),
        spec.interval_ms
    ))
}

pub fn apply_adv_instance_spec(
    sock: &MgmtSocket,
    index: u16,
    spec: &AdvInstanceSpec,
) -> Result<(), String> {
    let mut flags = 0u32;
    if spec.connectable {
        flags |= MGMT_ADV_FLAG_CONNECTABLE;
    }
    if !spec.flags_in_adv {
        flags |= MGMT_ADV_FLAG_DISCOV | MGMT_ADV_FLAG_MANAGED_FLAGS;
    }
    if spec.tx_power_dbm != 0 {
        flags |= MGMT_ADV_FLAG_TX_POWER;
    }

    // Try Extended Advertising (`0x0054` + `0x0055`) first; automatically fall back to legacy `0x003E`.
    let interval_units = (spec.interval_ms.saturating_mul(16) / 10).max(0x20);
    let mut ext_params = Vec::with_capacity(18);
    ext_params.push(spec.instance);
    ext_params.extend_from_slice(&flags.to_le_bytes());
    ext_params.extend_from_slice(&0u16.to_le_bytes()); // duration
    ext_params.extend_from_slice(&0u16.to_le_bytes()); // timeout
    ext_params.extend_from_slice(&interval_units.to_le_bytes());
    ext_params.extend_from_slice(&interval_units.to_le_bytes());
    ext_params.push(spec.tx_power_dbm as u8);

    match sock.send_cmd(
        MGMT_OP_ADD_EXT_ADV_PARAMS,
        index,
        &ext_params,
        DEFAULT_CMD_TIMEOUT_MS,
    ) {
        Ok(_) => {
            let mut data_params =
                Vec::with_capacity(3 + spec.adv_data.len() + spec.scan_rsp_data.len());
            data_params.push(spec.instance);
            data_params.push(spec.adv_data.len() as u8);
            data_params.push(spec.scan_rsp_data.len() as u8);
            data_params.extend_from_slice(&spec.adv_data);
            data_params.extend_from_slice(&spec.scan_rsp_data);
            match sock.send_cmd(
                MGMT_OP_ADD_EXT_ADV_DATA,
                index,
                &data_params,
                DEFAULT_CMD_TIMEOUT_MS,
            ) {
                Ok(_) => return Ok(()),
                Err(e)
                    if e.contains("Unknown Command")
                        || e.contains("Not Supported")
                        || e.contains("Invalid Parameters") => {}
                Err(e) => return Err(e),
            }
        }
        Err(e)
            if e.contains("Unknown Command")
                || e.contains("Not Supported")
                || e.contains("Invalid Parameters") => {}
        Err(e) => return Err(e),
    }

    // Legacy `MGMT_OP_ADD_ADVERTISING (0x003E)` fallback (strip TX power flag if unsupported).
    let legacy_flags = flags & !MGMT_ADV_FLAG_TX_POWER;
    let mut leg = Vec::with_capacity(11 + spec.adv_data.len() + spec.scan_rsp_data.len());
    leg.push(spec.instance);
    leg.extend_from_slice(&legacy_flags.to_le_bytes());
    leg.extend_from_slice(&0u16.to_le_bytes());
    leg.extend_from_slice(&0u16.to_le_bytes());
    leg.push(spec.adv_data.len() as u8);
    leg.push(spec.scan_rsp_data.len() as u8);
    leg.extend_from_slice(&spec.adv_data);
    leg.extend_from_slice(&spec.scan_rsp_data);
    let _ = sock.send_cmd(MGMT_OP_ADD_ADVERTISING, index, &leg, DEFAULT_CMD_TIMEOUT_MS)?;
    Ok(())
}

pub fn kernel_get_active_adv(instance: u8) -> Option<AdvInstanceSpec> {
    runtime_state()
        .lock()
        .ok()
        .and_then(|st| st.active_adv.get(&instance).cloned())
}

pub fn kernel_restore_adv(instance: u8, previous: Option<&AdvInstanceSpec>) -> Result<String, String> {
    let sock = MgmtSocket::open()?;
    let index = resolve_primary_index(&sock)?
        .ok_or_else(|| "no BLE controller present (hci0 missing)".to_string())?;
    if let Some(spec) = previous {
        apply_adv_instance_spec(&sock, index, spec)?;
        if let Ok(mut st) = runtime_state().lock() {
            st.active_adv.insert(instance, spec.clone());
        }
        Ok(format!("restored BLE advertising instance {instance} on hci{index}"))
    } else {
        let _ = sock.send_cmd(
            MGMT_OP_REMOVE_ADVERTISING,
            index,
            &[instance],
            DEFAULT_CMD_TIMEOUT_MS,
        );
        if let Ok(mut st) = runtime_state().lock() {
            st.active_adv.remove(&instance);
        }
        Ok(format!("removed BLE advertising instance {instance} on hci{index}"))
    }
}

pub fn kernel_pair_device(
    root: &Path,
    bdaddr: &str,
    addr_type: Option<BleAddrType>,
    security: Option<BleSecurityLevel>,
    passkey: Option<u32>,
) -> Result<String, String> {
    let sock = MgmtSocket::open()?;
    let index = resolve_primary_index(&sock)?
        .ok_or_else(|| "no BLE controller present (hci0 missing)".to_string())?;
    ensure_powered_le(&sock, index)?;

    let bda_le = bdaddr_to_le_bytes(bdaddr)?;
    let atype = addr_type.unwrap_or(BleAddrType::Random);
    let sec = security.unwrap_or(BleSecurityLevel::Medium);
    let cap = if passkey.is_some() {
        BleIoCapability::KeyboardOnly
    } else if matches!(sec, BleSecurityLevel::High | BleSecurityLevel::Fips) {
        BleIoCapability::DisplayYesNo
    } else {
        runtime_state()
            .lock()
            .map(|s| s.io_cap)
            .unwrap_or(BleIoCapability::NoInputNoOutput)
    };

    if let Some(pk) = passkey {
        if let Ok(mut st) = runtime_state().lock() {
            st.armed_passkey = Some(pk);
        }
    }

    struct ActivePairGuard(String);
    impl Drop for ActivePairGuard {
        fn drop(&mut self) {
            if let Ok(mut st) = runtime_state().lock() {
                st.active_pairing_peers.remove(&self.0);
            }
        }
    }

    let target_norm = normalize_bdaddr(bdaddr);
    if let Ok(mut st) = runtime_state().lock() {
        st.active_pairing_peers.insert(target_norm.clone());
    }
    let _pair_guard = ActivePairGuard(target_norm.clone());

    let mut params = [0u8; 8];
    params[0..6].copy_from_slice(&bda_le);
    params[6] = addr_type_to_mgmt(atype);
    params[7] = io_cap_to_mgmt(cap);

    let frame = encode_mgmt_frame(MGMT_OP_PAIR_DEVICE, index, &params)?;
    sock.write_frame(&frame)?;

    let deadline = Instant::now() + Duration::from_millis(PAIR_TIMEOUT_MS as u64);
    while Instant::now() < deadline {
        let rem = deadline.saturating_duration_since(Instant::now());
        let wait_ms = rem.as_millis().min(500) as i32;
        let Some(ev) = sock.read_frame(wait_ms)? else {
            continue;
        };
        match ev.event {
            MGMT_EV_CMD_COMPLETE if ev.index == index && ev.params.len() >= 3 => {
                let op = u16::from_le_bytes([ev.params[0], ev.params[1]]);
                let status = ev.params[2];
                if op == MGMT_OP_PAIR_DEVICE {
                    if status != 0 {
                        return Err(format!(
                            "BLE pairing with {target_norm} failed: {} (0x{status:02x})",
                            mgmt_status_str(status)
                        ));
                    }
                    return Ok(format!("paired with {target_norm} ({atype:?}, {sec:?})"));
                }
            }
            MGMT_EV_CMD_STATUS if ev.index == index && ev.params.len() >= 3 => {
                let op = u16::from_le_bytes([ev.params[0], ev.params[1]]);
                let status = ev.params[2];
                if op == MGMT_OP_PAIR_DEVICE && status != 0 {
                    return Err(format!(
                        "BLE pairing with {target_norm} failed: {} (0x{status:02x})",
                        mgmt_status_str(status)
                    ));
                }
            }
            _ => {
                handle_unsolicited_event(&sock, &ev, root);
            }
        }
    }

    Err(format!("BLE pairing with {target_norm} timed out"))
}

pub fn kernel_unpair_device(root: &Path, bdaddr: &str, best_effort: bool) -> Result<String, String> {
    let norm = normalize_bdaddr(bdaddr);
    let existing = crate::ble::vault::find_bond(root, &norm)?;
    let atype = existing.map(|b| b.addr_type).unwrap_or(BleAddrType::Random);

    let sock = MgmtSocket::open()?;
    if let Some(index) = resolve_primary_index(&sock)? {
        let bda_le = bdaddr_to_le_bytes(&norm)?;
        let mut params = [0u8; 8];
        params[0..6].copy_from_slice(&bda_le);
        params[6] = addr_type_to_mgmt(atype);
        params[7] = 1; // disconnect=1
        match sock.send_cmd(MGMT_OP_UNPAIR_DEVICE, index, &params, DEFAULT_CMD_TIMEOUT_MS) {
            Ok(_) => {}
            Err(e) if best_effort || e.contains("Not Paired") => {}
            Err(e) => return Err(e),
        }
    }

    let removed = remove_bond(root, &norm)?;
    Ok(format!(
        "unpaired {norm} (vault_removed={removed})"
    ))
}

fn handle_unsolicited_event(sock: &MgmtSocket, ev: &MgmtEventFrame, root: &Path) {
    match ev.event {
        MGMT_EV_USER_PASSKEY_REQUEST if ev.params.len() >= 7 => {
            let mut bda = [0u8; 6];
            bda.copy_from_slice(&ev.params[0..6]);
            let atype = ev.params[6];
            let peer = bdaddr_from_le_bytes(&bda);
            let armed = runtime_state().lock().ok().and_then(|s| s.armed_passkey);
            if let Some(pk) = armed {
                let mut p = [0u8; 11];
                p[0..6].copy_from_slice(&bda);
                p[6] = atype;
                p[7..11].copy_from_slice(&pk.to_le_bytes());
                if let Ok(frame) = encode_mgmt_frame(MGMT_OP_USER_PASSKEY_REPLY, ev.index, &p) {
                    let _ = sock.write_frame(&frame);
                }
                emit_ble_event(KernelEvent::BlePairingEvent {
                    bdaddr: peer,
                    authenticated: true,
                    status: "passkey_replied".to_string(),
                });
            } else {
                let mut p = [0u8; 7];
                p[0..6].copy_from_slice(&bda);
                p[6] = atype;
                if let Ok(frame) = encode_mgmt_frame(MGMT_OP_USER_PASSKEY_NEG_REPLY, ev.index, &p)
                {
                    let _ = sock.write_frame(&frame);
                }
                emit_ble_event(KernelEvent::BlePairingEvent {
                    bdaddr: peer,
                    authenticated: false,
                    status: "passkey_rejected_unarmed".to_string(),
                });
            }
        }
        MGMT_EV_USER_CONFIRM_REQUEST if ev.params.len() >= 12 => {
            let mut bda = [0u8; 6];
            bda.copy_from_slice(&ev.params[0..6]);
            let atype = ev.params[6];
            let confirm_hint = ev.params[7];
            let peer = bdaddr_from_le_bytes(&bda);
            let (sc_mode, explicit_pair_active) = runtime_state()
                .lock()
                .map(|s| (s.sc_mode, s.active_pairing_peers.contains(&peer)))
                .unwrap_or((BleScMode::Only, false));
            let accept = should_accept_user_confirm(confirm_hint, sc_mode, explicit_pair_active);

            let mut p = [0u8; 7];
            p[0..6].copy_from_slice(&bda);
            p[6] = atype;
            if accept {
                if let Ok(frame) = encode_mgmt_frame(MGMT_OP_USER_CONFIRM_REPLY, ev.index, &p) {
                    let _ = sock.write_frame(&frame);
                }
                emit_ble_event(KernelEvent::BlePairingEvent {
                    bdaddr: peer,
                    authenticated: explicit_pair_active && confirm_hint == 0,
                    status: if explicit_pair_active {
                        "numeric_comparison_confirmed".to_string()
                    } else {
                        "just_works_confirmed".to_string()
                    },
                });
            } else {
                if let Ok(frame) = encode_mgmt_frame(MGMT_OP_USER_CONFIRM_NEG_REPLY, ev.index, &p)
                {
                    let _ = sock.write_frame(&frame);
                }
                emit_ble_event(KernelEvent::BlePairingEvent {
                    bdaddr: peer,
                    authenticated: false,
                    status: "user_confirm_rejected_unsolicited".to_string(),
                });
            }
        }
        MGMT_EV_NEW_LONG_TERM_KEY if ev.params.len() >= 37 => {
            let mut bda = [0u8; 6];
            bda.copy_from_slice(&ev.params[1..7]);
            let peer = bdaddr_from_le_bytes(&bda);
            let addr_type = addr_type_from_mgmt(ev.params[7]);
            let (security, authenticated) = mgmt_key_type_to_security(ev.params[8]);
            let enc_size = ev.params[10];
            let ediv = u16::from_le_bytes([ev.params[11], ev.params[12]]);
            let rand = u64::from_le_bytes([
                ev.params[13],
                ev.params[14],
                ev.params[15],
                ev.params[16],
                ev.params[17],
                ev.params[18],
                ev.params[19],
                ev.params[20],
            ]);
            let ltk_hex = encode_hex(&ev.params[21..37]);
            let _ = upsert_bond(
                root,
                BleBondRecord {
                    bdaddr: peer.clone(),
                    addr_type,
                    security,
                    authenticated,
                    ltk_hex,
                    ediv,
                    rand,
                    enc_size,
                    irk_hex: None,
                },
            );
            emit_ble_event(KernelEvent::BlePairingEvent {
                bdaddr: peer,
                authenticated,
                status: format!("ltk_stored({security:?})"),
            });
        }
        MGMT_EV_NEW_IRK if ev.params.len() >= 30 => {
            let mut bda = [0u8; 6];
            bda.copy_from_slice(&ev.params[7..13]);
            let peer = bdaddr_from_le_bytes(&bda);
            let addr_type = addr_type_from_mgmt(ev.params[13]);
            let irk_hex = encode_hex(&ev.params[14..30]);
            let _ = upsert_bond(
                root,
                BleBondRecord {
                    bdaddr: peer.clone(),
                    addr_type,
                    security: BleSecurityLevel::Medium,
                    authenticated: false,
                    ltk_hex: String::new(),
                    ediv: 0,
                    rand: 0,
                    enc_size: 16,
                    irk_hex: Some(irk_hex),
                },
            );
            emit_ble_event(KernelEvent::BlePairingEvent {
                bdaddr: peer,
                authenticated: false,
                status: "irk_stored".to_string(),
            });
        }
        MGMT_EV_AUTH_FAILED if ev.params.len() >= 8 => {
            let mut bda = [0u8; 6];
            bda.copy_from_slice(&ev.params[0..6]);
            let peer = bdaddr_from_le_bytes(&bda);
            let status = ev.params[7];
            emit_ble_event(KernelEvent::BlePairingEvent {
                bdaddr: peer,
                authenticated: false,
                status: format!("auth_failed:{}", mgmt_status_str(status)),
            });
        }
        MGMT_EV_DEVICE_CONNECTED if ev.params.len() >= 7 => {
            let mut bda = [0u8; 6];
            bda.copy_from_slice(&ev.params[0..6]);
            let peer = bdaddr_from_le_bytes(&bda);
            if let Ok(mut st) = runtime_state().lock() {
                st.connected_peers.insert(peer);
            }
        }
        MGMT_EV_DEVICE_DISCONNECTED if ev.params.len() >= 7 => {
            let mut bda = [0u8; 6];
            bda.copy_from_slice(&ev.params[0..6]);
            let peer = bdaddr_from_le_bytes(&bda);
            if let Ok(mut st) = runtime_state().lock() {
                st.connected_peers.remove(&peer);
            }
        }
        MGMT_EV_DEVICE_FOUND if ev.params.len() >= 14 => {
            let mut bda = [0u8; 6];
            bda.copy_from_slice(&ev.params[0..6]);
            let peer = bdaddr_from_le_bytes(&bda);
            let now = Instant::now();
            let should_emit = runtime_state()
                .lock()
                .map(|mut st| {
                    let allow = st
                        .last_adv_emit
                        .get(&peer)
                        .is_none_or(|prev| now.duration_since(*prev) >= Duration::from_secs(2));
                    if allow {
                        st.last_adv_emit.insert(peer.clone(), now);
                    }
                    allow
                })
                .unwrap_or(false);
            if should_emit {
                let rssi_dbm = ev.params[7] as i8;
                let eir_len = usize::from(u16::from_le_bytes([ev.params[12], ev.params[13]]));
                let eir = ev.params.get(14..14 + eir_len).unwrap_or(&[]);
                let parsed = decode_ble_ad(eir);
                emit_ble_event(KernelEvent::BleAdvertisement {
                    bdaddr: peer,
                    rssi_dbm,
                    name: parsed.name,
                    adv_hex: encode_hex(eir),
                    sensor: parsed.sensor,
                });
            }
        }
        _ => {}
    }
}

/// Start the background MGMT SMP/event agent once when operating against `/`.
pub fn ensure_ble_background_agent() -> Result<(), String> {
    static STARTED: OnceLock<Result<(), String>> = OnceLock::new();
    STARTED
        .get_or_init(|| {
            let sock = MgmtSocket::open()?;
            if let Ok(Some(index)) = resolve_primary_index(&sock) {
                let _ = load_bonds_to_kernel(&sock, index, Path::new("/"));
            }
            std::thread::Builder::new()
                .name("svc0-ble-mgmt".to_string())
                .spawn(move || loop {
                    match sock.read_frame(500) {
                        Ok(Some(ev)) => handle_unsolicited_event(&sock, &ev, Path::new("/")),
                        Ok(None) => {}
                        Err(_) => std::thread::sleep(Duration::from_millis(250)),
                    }
                })
                .map_err(|e| format!("failed spawning BLE MGMT agent thread: {e}"))?;
            Ok(())
        })
        .clone()
}

pub fn encode_hex(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        use core::fmt::Write;
        let _ = write!(&mut s, "{b:02x}");
    }
    s
}

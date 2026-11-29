//! Virtual HCI (`/dev/vhci`) responder for live kernel `AF_BLUETOOTH` + `MGMT` smoke tests.
//!
//! Creates a virtual primary BLE controller via the Linux `hci_vhci` `HCI_VENDOR_PKT (0xFF)`
//! handshake (`[0xFF, 0x00]`), answers standard HCI initialization & LE commands with H4
//! `Command Complete (0x0E)` packets, and injects synthetic `LE Advertising Report (0x3E/0x02)`
//! events for end-to-end QEMU `CONFIG_BT_HCIVHCI=y` verification.

use std::fs::OpenOptions;
use std::os::fd::{AsRawFd, OwnedFd};
use std::os::unix::fs::OpenOptionsExt;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use abi_contract::BleAddrType;

use crate::ble::mgmt::{addr_type_to_mgmt, bdaddr_from_le_bytes, bdaddr_to_le_bytes};

const HCI_COMMAND_PKT: u8 = 0x01;
const HCI_EVENT_PKT: u8 = 0x04;
const HCI_VENDOR_PKT: u8 = 0xFF;

const HCI_EV_CMD_COMPLETE: u8 = 0x0E;
const HCI_EV_LE_META: u8 = 0x3E;
const HCI_EV_LE_ADVERTISING_REPORT: u8 = 0x02;

// Standard HCI Opcodes
const HCI_OP_SET_EVENT_MASK: u16 = 0x0C01;
const HCI_OP_RESET: u16 = 0x0C03;
const HCI_OP_WRITE_LOCAL_NAME: u16 = 0x0C13;
const HCI_OP_READ_LOCAL_NAME: u16 = 0x0C14;
const HCI_OP_WRITE_SCAN_ENABLE: u16 = 0x0C1A;
const HCI_OP_WRITE_CLASS_OF_DEV: u16 = 0x0C24;
const HCI_OP_HOST_BUFFER_SIZE: u16 = 0x0C33;
const HCI_OP_READ_LE_HOST_SUPPORTED: u16 = 0x0C6C;
const HCI_OP_WRITE_LE_HOST_SUPPORTED: u16 = 0x0C6D;
const HCI_OP_SET_EVENT_MASK_PAGE_2: u16 = 0x0C63;
const HCI_OP_WRITE_SSP_MODE: u16 = 0x0C56;
const HCI_OP_WRITE_SC_SUPPORT: u16 = 0x0C79;

const HCI_OP_READ_LOCAL_VERSION: u16 = 0x1001;
const HCI_OP_READ_LOCAL_COMMANDS: u16 = 0x1002;
const HCI_OP_READ_LOCAL_FEATURES: u16 = 0x1003;
const HCI_OP_READ_LOCAL_EXT_FEATURES: u16 = 0x1004;
const HCI_OP_READ_BUFFER_SIZE: u16 = 0x1005;
const HCI_OP_READ_BD_ADDR: u16 = 0x1009;

const HCI_OP_LE_SET_EVENT_MASK: u16 = 0x2001;
const HCI_OP_LE_READ_BUFFER_SIZE: u16 = 0x2002;
const HCI_OP_LE_READ_LOCAL_FEATURES: u16 = 0x2003;
const HCI_OP_LE_SET_RANDOM_ADDR: u16 = 0x2005;
const HCI_OP_LE_SET_ADV_PARAM: u16 = 0x2006;
const HCI_OP_LE_READ_ADV_TX_POWER: u16 = 0x2007;
const HCI_OP_LE_SET_ADV_DATA: u16 = 0x2008;
const HCI_OP_LE_SET_SCAN_RSP_DATA: u16 = 0x2009;
const HCI_OP_LE_SET_ADV_ENABLE: u16 = 0x200A;
const HCI_OP_LE_SET_SCAN_PARAM: u16 = 0x200B;
const HCI_OP_LE_SET_SCAN_ENABLE: u16 = 0x200C;
const HCI_OP_LE_READ_ACCEPT_LIST_SIZE: u16 = 0x200F;
const HCI_OP_LE_CLEAR_ACCEPT_LIST: u16 = 0x2010;
const HCI_OP_LE_READ_SUPPORTED_STATES: u16 = 0x201C;
const HCI_OP_LE_READ_MAX_DATA_LEN: u16 = 0x2023;
const HCI_OP_LE_READ_RESOLV_LIST_SIZE: u16 = 0x202A;
const HCI_OP_LE_CLEAR_RESOLV_LIST: u16 = 0x202B;
const HCI_OP_LE_SET_ADDR_RESOLV_ENABLE: u16 = 0x202D;

/// Pure-Rust virtual HCI device state machine (unit-testable without `/dev/vhci`).
#[derive(Debug)]
pub struct VhciDeviceModel {
    pub bdaddr_le: [u8; 6],
    pub local_name: [u8; 248],
    pub adv_enabled: bool,
    pub adv_data: Vec<u8>,
    pub scan_rsp_data: Vec<u8>,
    pub scan_enabled: bool,
    pub commands_seen: Vec<u16>,
    pub pending_events: Vec<Vec<u8>>,
}

impl VhciDeviceModel {
    pub fn new(bdaddr_le: [u8; 6]) -> Self {
        let mut local_name = [0u8; 248];
        let tag = b"svc0-vhci";
        local_name[..tag.len()].copy_from_slice(tag);
        Self {
            bdaddr_le,
            local_name,
            adv_enabled: false,
            adv_data: Vec::new(),
            scan_rsp_data: Vec::new(),
            scan_enabled: false,
            commands_seen: Vec::new(),
            pending_events: Vec::new(),
        }
    }

    pub fn queue_le_adv_report(
        &mut self,
        bdaddr_le: [u8; 6],
        addr_type: BleAddrType,
        rssi: i8,
        adv_data: &[u8],
    ) -> Vec<u8> {
        let pkt = build_le_adv_report_pkt(bdaddr_le, addr_type, rssi, adv_data);
        self.pending_events.push(pkt.clone());
        pkt
    }

    /// Process a single H4 command packet `[0x01, op_lo, op_hi, plen, params...]` and return
    /// H4 event packets to send back to the kernel.
    pub fn handle_h4_packet(&mut self, pkt: &[u8]) -> Vec<Vec<u8>> {
        if pkt.len() < 4 || pkt[0] != HCI_COMMAND_PKT {
            return Vec::new();
        }
        let opcode = u16::from_le_bytes([pkt[1], pkt[2]]);
        let plen = usize::from(pkt[3]);
        let params = pkt.get(4..4 + plen).unwrap_or(&[]);
        self.commands_seen.push(opcode);

        let mut out = Vec::new();
        let rsp_params: Vec<u8> = match opcode {
            HCI_OP_RESET => {
                self.adv_enabled = false;
                self.scan_enabled = false;
                vec![0x00]
            }
            HCI_OP_READ_LOCAL_VERSION => vec![
                0x00, // status
                0x0B, // HCI version: BT 5.2
                0x00, 0x00, // HCI rev
                0x0B, // LMP version: BT 5.2
                0xFF, 0xFF, // manufacturer
                0x00, 0x00, // LMP subver
            ],
            HCI_OP_READ_LOCAL_COMMANDS => {
                let mut cmds = vec![0x00u8; 65];
                cmds[0] = 0x00; // status
                // Byte 5 (cmds[6]): Reset (bit 6), Set Event Mask (bit 6? byte 5 bit 6 is Reset, byte 5 bit 6/7)
                cmds[1 + 5] = 0xC0;
                cmds[1 + 6] = 0x04;
                cmds[1 + 7] = 0x0C; // Read/Write Local Name
                cmds[1 + 14] = 0xF8; // Read Version/Cmds/Features/ExtFeatures/BufSize
                cmds[1 + 15] = 0x02; // Read BD_ADDR
                cmds[1 + 17] = 0x20; // Write SSP Mode
                cmds[1 + 22] = 0x04; // Set Event Mask Page 2
                cmds[1 + 24] = 0x60; // Read/Write LE Host Supported
                cmds[1 + 25] = 0xF7; // LE Set Event Mask, Read Buf, Read Feats, Set Rand Addr, Set Adv Param/Tx/Data
                cmds[1 + 26] = 0xFF; // LE Set Scan Rsp/Adv En/Scan Param/Scan En/Create Conn/Accept List
                cmds[1 + 27] = 0x83; // LE Accept List Add/Rem, Supported States
                cmds[1 + 33] = 0x10; // LE Read Max Data Len
                cmds[1 + 34] = 0xF8; // LE Resolving List
                cmds[1 + 35] = 0x06; // LE Addr Resolv Enable / RPA Timeout
                cmds
            }
            HCI_OP_READ_LOCAL_FEATURES => {
                // Status + 8-byte LMP feature page 0: BR/EDR + LE Supported (byte 4 bit 6), SSP (byte 6 bit 3), Ext Features (byte 7 bit 7)
                vec![0x00, 0xFF, 0xFF, 0x8F, 0xFE, 0xDB, 0xFF, 0x5B, 0x87]
            }
            HCI_OP_READ_LOCAL_EXT_FEATURES => {
                let page = params.first().copied().unwrap_or(0);
                if page == 0 {
                    vec![0x00, 0x00, 0x01, 0xFF, 0xFF, 0x8F, 0xFE, 0xDB, 0xFF, 0x5B, 0x87]
                } else {
                    // Page 1: SSP Host (bit 0), LE Supported Host (bit 1), Simultaneous LE+BR/EDR (bit 2), SC Host (bit 3)
                    vec![0x00, 0x01, 0x01, 0x0F, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00]
                }
            }
            HCI_OP_READ_BUFFER_SIZE => vec![
                0x00, // status
                0xFD, 0x03, // ACL MTU = 1021
                0x00, // SCO MTU = 0
                0x04, 0x00, // ACL max pkts = 4
                0x00, 0x00, // SCO max pkts = 0
            ],
            HCI_OP_READ_BD_ADDR => {
                let mut v = Vec::with_capacity(7);
                v.push(0x00);
                v.extend_from_slice(&self.bdaddr_le);
                v
            }
            HCI_OP_READ_LOCAL_NAME => {
                let mut v = Vec::with_capacity(249);
                v.push(0x00);
                v.extend_from_slice(&self.local_name);
                v
            }
            HCI_OP_WRITE_LOCAL_NAME => {
                let n = params.len().min(248);
                self.local_name.fill(0);
                self.local_name[..n].copy_from_slice(&params[..n]);
                vec![0x00]
            }
            HCI_OP_READ_LE_HOST_SUPPORTED => vec![0x00, 0x01, 0x00],
            HCI_OP_LE_READ_BUFFER_SIZE => vec![0x00, 0xFB, 0x00, 0x08],
            HCI_OP_LE_READ_LOCAL_FEATURES => {
                vec![0x00, 0xFF, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00]
            }
            HCI_OP_LE_READ_ADV_TX_POWER => vec![0x00, 0x00],
            HCI_OP_LE_READ_ACCEPT_LIST_SIZE | HCI_OP_LE_READ_RESOLV_LIST_SIZE => vec![0x00, 0x08],
            HCI_OP_LE_READ_SUPPORTED_STATES => {
                vec![0x00, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x03, 0x00, 0x00]
            }
            HCI_OP_LE_READ_MAX_DATA_LEN => vec![
                0x00, 0xFB, 0x00, 0x48, 0x08, 0xFB, 0x00, 0x48, 0x08,
            ],
            HCI_OP_LE_SET_ADV_DATA => {
                if !params.is_empty() {
                    let len = usize::from(params[0]).min(params.len() - 1);
                    self.adv_data = params[1..1 + len].to_vec();
                }
                vec![0x00]
            }
            HCI_OP_LE_SET_SCAN_RSP_DATA => {
                if !params.is_empty() {
                    let len = usize::from(params[0]).min(params.len() - 1);
                    self.scan_rsp_data = params[1..1 + len].to_vec();
                }
                vec![0x00]
            }
            HCI_OP_LE_SET_ADV_ENABLE => {
                self.adv_enabled = params.first().copied().unwrap_or(0) != 0;
                vec![0x00]
            }
            HCI_OP_LE_SET_SCAN_ENABLE => {
                let enable = params.first().copied().unwrap_or(0) != 0;
                self.scan_enabled = enable;
                out.push(build_cmd_complete_pkt(opcode, &[0x00]));
                if enable {
                    for rep in &self.pending_events {
                        out.push(rep.clone());
                    }
                }
                return out;
            }
            HCI_OP_SET_EVENT_MASK
            | HCI_OP_WRITE_SCAN_ENABLE
            | HCI_OP_WRITE_CLASS_OF_DEV
            | HCI_OP_HOST_BUFFER_SIZE
            | HCI_OP_WRITE_LE_HOST_SUPPORTED
            | HCI_OP_SET_EVENT_MASK_PAGE_2
            | HCI_OP_WRITE_SSP_MODE
            | HCI_OP_WRITE_SC_SUPPORT
            | HCI_OP_LE_SET_EVENT_MASK
            | HCI_OP_LE_SET_RANDOM_ADDR
            | HCI_OP_LE_SET_ADV_PARAM
            | HCI_OP_LE_SET_SCAN_PARAM
            | HCI_OP_LE_CLEAR_ACCEPT_LIST
            | HCI_OP_LE_CLEAR_RESOLV_LIST
            | HCI_OP_LE_SET_ADDR_RESOLV_ENABLE => vec![0x00],
            _ => vec![0x00],
        };

        out.push(build_cmd_complete_pkt(opcode, &rsp_params));
        out
    }
}

pub fn build_cmd_complete_pkt(opcode: u16, return_params: &[u8]) -> Vec<u8> {
    let plen = 3 + return_params.len();
    let mut pkt = Vec::with_capacity(3 + plen);
    pkt.push(HCI_EVENT_PKT);
    pkt.push(HCI_EV_CMD_COMPLETE);
    pkt.push(plen as u8);
    pkt.push(1); // num_hci_command_packets
    pkt.extend_from_slice(&opcode.to_le_bytes());
    pkt.extend_from_slice(return_params);
    pkt
}

pub fn build_le_adv_report_pkt(
    bdaddr_le: [u8; 6],
    addr_type: BleAddrType,
    rssi: i8,
    adv_data: &[u8],
) -> Vec<u8> {
    let clamped_len = adv_data.len().min(31);
    let plen = 1 + 1 + 1 + 1 + 6 + 1 + clamped_len + 1;
    let mut pkt = Vec::with_capacity(3 + plen);
    pkt.push(HCI_EVENT_PKT);
    pkt.push(HCI_EV_LE_META);
    pkt.push(plen as u8);
    pkt.push(HCI_EV_LE_ADVERTISING_REPORT);
    pkt.push(1); // num_reports = 1
    pkt.push(0x00); // ADV_IND
    pkt.push(match addr_type {
        BleAddrType::Public => 0x00,
        BleAddrType::Random => 0x01,
    });
    pkt.extend_from_slice(&bdaddr_le);
    pkt.push(clamped_len as u8);
    pkt.extend_from_slice(&adv_data[..clamped_len]);
    pkt.push(rssi as u8);
    pkt
}

/// Live `/dev/vhci` kernel test controller (`CONFIG_BT_HCIVHCI=y`).
pub struct VhciTestController {
    fd: Arc<OwnedFd>,
    hci_index: u16,
    model: Arc<Mutex<VhciDeviceModel>>,
    stop: Arc<AtomicBool>,
    join: Option<JoinHandle<()>>,
}

impl VhciTestController {
    /// Open `/dev/vhci`, register a virtual primary Bluetooth controller, and start the H4 responder thread.
    pub fn spawn() -> Result<Self, String> {
        Self::spawn_with_bdaddr("00:AA:01:02:03:04")
    }

    pub fn spawn_with_bdaddr(bdaddr: &str) -> Result<Self, String> {
        let bda_le = bdaddr_to_le_bytes(bdaddr)?;
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .custom_flags(libc::O_NONBLOCK | libc::O_CLOEXEC)
            .open("/dev/vhci")
            .map_err(|e| format!("failed to open /dev/vhci: {e}"))?;
        let fd = Arc::new(OwnedFd::from(file));

        // Create primary controller (`HCI_VENDOR_PKT = 0xFF`, `HCI_PRIMARY = 0x00`).
        let create_req = [HCI_VENDOR_PKT, 0x00u8];
        write_all_fd(fd.as_raw_fd(), &create_req)?;

        let hci_index = read_vhci_create_ack(fd.as_raw_fd())?;
        let model = Arc::new(Mutex::new(VhciDeviceModel::new(bda_le)));
        let stop = Arc::new(AtomicBool::new(false));

        let fd_bg = Arc::clone(&fd);
        let model_bg = Arc::clone(&model);
        let stop_bg = Arc::clone(&stop);

        let join = std::thread::Builder::new()
            .name("svc0-vhci".to_string())
            .spawn(move || run_vhci_loop(&fd_bg, &model_bg, &stop_bg))
            .map_err(|e| format!("failed spawning /dev/vhci responder thread: {e}"))?;

        Ok(Self {
            fd,
            hci_index,
            model,
            stop,
            join: Some(join),
        })
    }

    pub fn hci_index(&self) -> u16 {
        self.hci_index
    }

    pub fn bdaddr(&self) -> String {
        self.model
            .lock()
            .map(|m| bdaddr_from_le_bytes(&m.bdaddr_le))
            .unwrap_or_default()
    }

    pub fn last_adv_data(&self) -> Vec<u8> {
        self.model
            .lock()
            .map(|m| m.adv_data.clone())
            .unwrap_or_default()
    }

    pub fn last_scan_rsp_data(&self) -> Vec<u8> {
        self.model
            .lock()
            .map(|m| m.scan_rsp_data.clone())
            .unwrap_or_default()
    }

    pub fn advertising_enabled(&self) -> bool {
        self.model.lock().map(|m| m.adv_enabled).unwrap_or(false)
    }

    pub fn scan_enabled(&self) -> bool {
        self.model.lock().map(|m| m.scan_enabled).unwrap_or(false)
    }

    pub fn commands_seen(&self) -> Vec<u16> {
        self.model
            .lock()
            .map(|m| m.commands_seen.clone())
            .unwrap_or_default()
    }

    /// Inject a synthetic LE Advertising Report event (also queued for next `LE Set Scan Enable`).
    pub fn inject_le_adv_report(
        &self,
        bdaddr: &str,
        addr_type: BleAddrType,
        rssi: i8,
        adv_data: &[u8],
    ) -> Result<(), String> {
        let bda_le = bdaddr_to_le_bytes(bdaddr)?;
        let (pkt, scan_on) = {
            let mut m = self
                .model
                .lock()
                .map_err(|_| "vhci model mutex poisoned".to_string())?;
            let p = m.queue_le_adv_report(bda_le, addr_type, rssi, adv_data);
            (p, m.scan_enabled)
        };
        if scan_on {
            write_all_fd(self.fd.as_raw_fd(), &pkt)?;
        }
        let _ = addr_type_to_mgmt(addr_type);
        Ok(())
    }
}

impl Drop for VhciTestController {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(j) = self.join.take() {
            let _ = j.join();
        }
    }
}

fn write_all_fd(fd: i32, data: &[u8]) -> Result<(), String> {
    let mut off = 0usize;
    while off < data.len() {
        // SAFETY: `fd` is an open `/dev/vhci` descriptor and `data[off..]` is valid.
        let n = unsafe { libc::write(fd, data[off..].as_ptr().cast(), data.len() - off) };
        if n < 0 {
            let err = std::io::Error::last_os_error();
            if matches!(
                err.kind(),
                std::io::ErrorKind::Interrupted | std::io::ErrorKind::WouldBlock
            ) {
                std::thread::sleep(Duration::from_millis(5));
                continue;
            }
            return Err(format!("write(/dev/vhci) failed: {err}"));
        }
        off += n as usize;
    }
    Ok(())
}

fn read_vhci_create_ack(fd: i32) -> Result<u16, String> {
    let deadline = Instant::now() + Duration::from_secs(2);
    let mut buf = [0u8; 64];
    while Instant::now() < deadline {
        let mut pfd = libc::pollfd {
            fd,
            events: libc::POLLIN,
            revents: 0,
        };
        // SAFETY: `pfd` is a valid stack `pollfd` of length 1.
        let rc = unsafe { libc::poll(&mut pfd, 1, 100) };
        if rc <= 0 {
            continue;
        }
        // SAFETY: `fd` is an open `/dev/vhci` descriptor and `buf` is stack-allocated.
        let n = unsafe { libc::read(fd, buf.as_mut_ptr().cast(), buf.len()) };
        if n >= 4 && buf[0] == HCI_VENDOR_PKT {
            return Ok(u16::from_le_bytes([buf[2], buf[3]]));
        }
    }
    Err("timed out waiting for /dev/vhci device creation packet".to_string())
}

fn run_vhci_loop(fd: &OwnedFd, model: &Mutex<VhciDeviceModel>, stop: &AtomicBool) {
    let mut buf = [0u8; 1024];
    while !stop.load(Ordering::Relaxed) {
        let mut pfd = libc::pollfd {
            fd: fd.as_raw_fd(),
            events: libc::POLLIN,
            revents: 0,
        };
        // SAFETY: `pfd` is a valid stack `pollfd` of length 1.
        let rc = unsafe { libc::poll(&mut pfd, 1, 50) };
        if rc <= 0 {
            continue;
        }
        // SAFETY: `fd` is an open `/dev/vhci` descriptor and `buf` is stack-allocated.
        let n = unsafe { libc::read(fd.as_raw_fd(), buf.as_mut_ptr().cast(), buf.len()) };
        if n <= 0 {
            continue;
        }
        let responses = if let Ok(mut m) = model.lock() {
            m.handle_h4_packet(&buf[..n as usize])
        } else {
            Vec::new()
        };
        for rsp in responses {
            let _ = write_all_fd(fd.as_raw_fd(), &rsp);
        }
    }
}

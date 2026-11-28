//! Pure-Rust RFC 2131 / RFC 2132 UDP DHCPv4 packet codec and bounded handshake client.
//!
//! Zero subprocesses, zero C/C++ dependencies. Only raw socket configuration
//! (`SO_REUSEADDR`, `SO_BROADCAST`, `SO_BINDTODEVICE`, `bind`) uses documented `libc` calls;
//! all packet framing, TLV option parsing, and state transitions are 100% safe Rust.

use std::ffi::CString;
use std::fs;
use std::io::ErrorKind;
use std::net::{Ipv4Addr, SocketAddr, SocketAddrV4, UdpSocket};
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

pub const DHCP_SERVER_PORT: u16 = 67;
pub const DHCP_CLIENT_PORT: u16 = 68;

const BOOTP_OP_REQUEST: u8 = 1;
const BOOTP_OP_REPLY: u8 = 2;
const HTYPE_ETHERNET: u8 = 1;
const HLEN_ETHERNET: u8 = 6;

const DHCP_FIXED_HEADER_LEN: usize = 236;
const DHCP_MIN_PACKET_LEN: usize = 300;
pub const DHCP_MAGIC_COOKIE: [u8; 4] = [99, 130, 83, 99];
pub const DHCP_FLAG_BROADCAST: u16 = 0x8000;

const OPT_PAD: u8 = 0;
const OPT_SUBNET_MASK: u8 = 1;
const OPT_ROUTER: u8 = 3;
const OPT_DNS_SERVERS: u8 = 6;
const OPT_REQUESTED_IP: u8 = 50;
const OPT_LEASE_TIME: u8 = 51;
const OPT_MSG_TYPE: u8 = 53;
const OPT_SERVER_ID: u8 = 54;
const OPT_PARAM_REQ_LIST: u8 = 55;
const OPT_CLIENT_ID: u8 = 61;
const OPT_END: u8 = 255;

/// Standard parameter request list: Subnet Mask (1), Router (3), DNS (6), Lease Time (51).
pub const DEFAULT_PARAM_REQUEST_LIST: [u8; 4] = [
    OPT_SUBNET_MASK,
    OPT_ROUTER,
    OPT_DNS_SERVERS,
    OPT_LEASE_TIME,
];

static XID_COUNTER: AtomicU32 = AtomicU32::new(1);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DhcpMessageType {
    Discover = 1,
    Offer = 2,
    Request = 3,
    Decline = 4,
    Ack = 5,
    Nak = 6,
    Release = 7,
    Inform = 8,
}

impl DhcpMessageType {
    pub fn from_u8(val: u8) -> Option<Self> {
        match val {
            1 => Some(Self::Discover),
            2 => Some(Self::Offer),
            3 => Some(Self::Request),
            4 => Some(Self::Decline),
            5 => Some(Self::Ack),
            6 => Some(Self::Nak),
            7 => Some(Self::Release),
            8 => Some(Self::Inform),
            _ => None,
        }
    }
}

/// Decoded RFC 2131 DHCPv4 packet header and options.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DhcpPacket {
    pub op: u8,
    pub xid: u32,
    pub flags: u16,
    pub ciaddr: Ipv4Addr,
    pub yiaddr: Ipv4Addr,
    pub siaddr: Ipv4Addr,
    pub chaddr: [u8; 6],
    pub msg_type: DhcpMessageType,
    pub subnet_mask: Option<Ipv4Addr>,
    pub prefix_len: Option<u8>,
    pub router: Option<Ipv4Addr>,
    pub dns_servers: Vec<Ipv4Addr>,
    pub requested_ip: Option<Ipv4Addr>,
    pub server_id: Option<Ipv4Addr>,
    pub lease_time_secs: Option<u32>,
    pub param_request_list: Vec<u8>,
}

/// Validated IPv4 lease acquired from a `DHCPOFFER` + `DHCPACK` transaction.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DhcpLease {
    pub ip: Ipv4Addr,
    pub prefix_len: u8,
    pub gateway: Option<Ipv4Addr>,
    pub dns_servers: Vec<Ipv4Addr>,
    pub server_id: Option<Ipv4Addr>,
    pub lease_time_secs: u32,
}

/// Parse a colon-delimited Ethernet MAC address (`"52:54:00:12:34:56"`).
pub fn parse_mac_address(raw: &str) -> Result<[u8; 6], String> {
    let trimmed = raw.trim();
    let mut mac = [0u8; 6];
    let mut count = 0usize;
    for part in trimmed.split(':') {
        if count >= 6 || part.len() != 2 {
            return Err(format!("invalid MAC address '{trimmed}'"));
        }
        mac[count] = u8::from_str_radix(part, 16)
            .map_err(|e| format!("invalid hex byte '{part}' in MAC '{trimmed}': {e}"))?;
        count += 1;
    }
    if count != 6 {
        return Err(format!("invalid MAC address '{trimmed}': expected 6 octets"));
    }
    Ok(mac)
}

/// Read the hardware MAC address of `iface` from `/sys/class/net/<iface>/address`.
pub fn read_iface_mac(iface: &str) -> Result<[u8; 6], String> {
    if iface.is_empty() || iface.contains('/') || iface.contains("..") || iface.contains('\0') {
        return Err(format!("invalid interface name '{iface}'"));
    }
    let path = format!("/sys/class/net/{iface}/address");
    let raw = fs::read_to_string(&path).map_err(|e| format!("failed to read {path}: {e}"))?;
    parse_mac_address(&raw)
}

/// Convert a contiguous IPv4 subnet mask (`255.255.255.0`) into its CIDR prefix length (`24`).
pub fn netmask_to_prefix(mask: Ipv4Addr) -> Result<u8, String> {
    let bits = u32::from_be_bytes(mask.octets());
    let valid = bits == 0 || (!bits).wrapping_add(1).is_power_of_two();
    if !valid {
        return Err(format!("non-contiguous IPv4 subnet mask {mask}"));
    }
    Ok(bits.leading_ones() as u8)
}

fn next_transaction_id(mac: [u8; 6]) -> u32 {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0x9e37_79b9_7f4a_7c15);
    let seq = XID_COUNTER.fetch_add(1, Ordering::Relaxed) as u64;
    let mac_mix = u64::from_be_bytes([0, 0, mac[0], mac[1], mac[2], mac[3], mac[4], mac[5]]);
    let mut z = nanos ^ mac_mix.rotate_left(17) ^ (seq.wrapping_mul(0xbf58_476d_1ce4_e5b9));
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    let out = (z ^ (z >> 31)) as u32;
    if out == 0 {
        0x5356_4330
    } else {
        out
    }
}

fn write_bootrequest_header(buf: &mut Vec<u8>, xid: u32, client_mac: [u8; 6]) {
    buf.clear();
    buf.resize(DHCP_FIXED_HEADER_LEN, 0);
    buf[0] = BOOTP_OP_REQUEST;
    buf[1] = HTYPE_ETHERNET;
    buf[2] = HLEN_ETHERNET;
    buf[3] = 0; // hops
    buf[4..8].copy_from_slice(&xid.to_be_bytes());
    buf[8..10].copy_from_slice(&0u16.to_be_bytes()); // secs
    buf[10..12].copy_from_slice(&DHCP_FLAG_BROADCAST.to_be_bytes());
    buf[28..34].copy_from_slice(&client_mac);
    buf.extend_from_slice(&DHCP_MAGIC_COOKIE);
}

/// Encode an RFC 2131 `DHCPDISCOVER` packet with broadcast flag `0x8000` and standard option list.
pub fn encode_discover(xid: u32, client_mac: [u8; 6]) -> Vec<u8> {
    let mut pkt = Vec::with_capacity(DHCP_MIN_PACKET_LEN);
    write_bootrequest_header(&mut pkt, xid, client_mac);

    // Option 53: DHCP Message Type = DHCPDISCOVER (1)
    pkt.extend_from_slice(&[OPT_MSG_TYPE, 1, DhcpMessageType::Discover as u8]);

    // Option 61: Client Identifier (htype=1 + 6-byte Ethernet MAC)
    pkt.push(OPT_CLIENT_ID);
    pkt.push(7);
    pkt.push(HTYPE_ETHERNET);
    pkt.extend_from_slice(&client_mac);

    // Option 55: Parameter Request List (Subnet Mask 1, Router 3, DNS 6, Lease Time 51)
    pkt.push(OPT_PARAM_REQ_LIST);
    pkt.push(DEFAULT_PARAM_REQUEST_LIST.len() as u8);
    pkt.extend_from_slice(&DEFAULT_PARAM_REQUEST_LIST);

    pkt.push(OPT_END);
    if pkt.len() < DHCP_MIN_PACKET_LEN {
        pkt.resize(DHCP_MIN_PACKET_LEN, OPT_PAD);
    }
    pkt
}

/// Encode an RFC 2131 `DHCPREQUEST` packet carrying Option 50 (Requested IP) and Option 54 (Server ID).
pub fn encode_request(
    xid: u32,
    client_mac: [u8; 6],
    requested_ip: Ipv4Addr,
    server_id: Option<Ipv4Addr>,
) -> Vec<u8> {
    let mut pkt = Vec::with_capacity(DHCP_MIN_PACKET_LEN);
    write_bootrequest_header(&mut pkt, xid, client_mac);

    // Option 53: DHCP Message Type = DHCPREQUEST (3)
    pkt.extend_from_slice(&[OPT_MSG_TYPE, 1, DhcpMessageType::Request as u8]);

    // Option 61: Client Identifier
    pkt.push(OPT_CLIENT_ID);
    pkt.push(7);
    pkt.push(HTYPE_ETHERNET);
    pkt.extend_from_slice(&client_mac);

    // Option 50: Requested IP Address
    pkt.push(OPT_REQUESTED_IP);
    pkt.push(4);
    pkt.extend_from_slice(&requested_ip.octets());

    // Option 54: Server Identifier
    if let Some(sid) = server_id {
        pkt.push(OPT_SERVER_ID);
        pkt.push(4);
        pkt.extend_from_slice(&sid.octets());
    }

    // Option 55: Parameter Request List
    pkt.push(OPT_PARAM_REQ_LIST);
    pkt.push(DEFAULT_PARAM_REQUEST_LIST.len() as u8);
    pkt.extend_from_slice(&DEFAULT_PARAM_REQUEST_LIST);

    pkt.push(OPT_END);
    if pkt.len() < DHCP_MIN_PACKET_LEN {
        pkt.resize(DHCP_MIN_PACKET_LEN, OPT_PAD);
    }
    pkt
}

/// Decode an RFC 2131 DHCPv4 packet (`DISCOVER`, `OFFER`, `REQUEST`, `ACK`, `NAK`).
pub fn decode_packet(buf: &[u8]) -> Result<DhcpPacket, String> {
    if buf.len() < DHCP_FIXED_HEADER_LEN + 4 {
        return Err(format!(
            "DHCPv4 packet too short ({} < 240 bytes)",
            buf.len()
        ));
    }
    let op = buf[0];
    let htype = buf[1];
    let hlen = buf[2];
    if htype != HTYPE_ETHERNET || hlen != HLEN_ETHERNET {
        return Err(format!(
            "unsupported DHCP hardware address type={htype} len={hlen}"
        ));
    }
    if buf[236..240] != DHCP_MAGIC_COOKIE {
        return Err("invalid DHCPv4 magic cookie".to_string());
    }

    let xid = u32::from_be_bytes([buf[4], buf[5], buf[6], buf[7]]);
    let flags = u16::from_be_bytes([buf[10], buf[11]]);
    let ciaddr = Ipv4Addr::new(buf[12], buf[13], buf[14], buf[15]);
    let yiaddr = Ipv4Addr::new(buf[16], buf[17], buf[18], buf[19]);
    let siaddr = Ipv4Addr::new(buf[20], buf[21], buf[22], buf[23]);
    let mut chaddr = [0u8; 6];
    chaddr.copy_from_slice(&buf[28..34]);

    let mut msg_type: Option<DhcpMessageType> = None;
    let mut subnet_mask: Option<Ipv4Addr> = None;
    let mut router: Option<Ipv4Addr> = None;
    let mut dns_servers: Vec<Ipv4Addr> = Vec::new();
    let mut requested_ip: Option<Ipv4Addr> = None;
    let mut server_id: Option<Ipv4Addr> = None;
    let mut lease_time_secs: Option<u32> = None;
    let mut param_request_list: Vec<u8> = Vec::new();

    let mut idx = 240usize;
    while idx < buf.len() {
        let tag = buf[idx];
        idx += 1;
        if tag == OPT_PAD {
            continue;
        }
        if tag == OPT_END {
            break;
        }
        if idx >= buf.len() {
            return Err(format!("truncated DHCPv4 option {tag}: missing length byte"));
        }
        let len = buf[idx] as usize;
        idx += 1;
        if idx + len > buf.len() {
            return Err(format!(
                "truncated DHCPv4 option {tag}: length {len} exceeds packet"
            ));
        }
        let val = &buf[idx..idx + len];
        idx += len;

        match tag {
            OPT_SUBNET_MASK if len == 4 => {
                subnet_mask = Some(Ipv4Addr::new(val[0], val[1], val[2], val[3]));
            }
            OPT_ROUTER if len >= 4 && len % 4 == 0 => {
                router = Some(Ipv4Addr::new(val[0], val[1], val[2], val[3]));
            }
            OPT_DNS_SERVERS if len >= 4 && len % 4 == 0 => {
                for chunk in val.chunks_exact(4) {
                    dns_servers.push(Ipv4Addr::new(chunk[0], chunk[1], chunk[2], chunk[3]));
                }
            }
            OPT_REQUESTED_IP if len == 4 => {
                requested_ip = Some(Ipv4Addr::new(val[0], val[1], val[2], val[3]));
            }
            OPT_LEASE_TIME if len == 4 => {
                lease_time_secs = Some(u32::from_be_bytes([val[0], val[1], val[2], val[3]]));
            }
            OPT_MSG_TYPE if len == 1 => {
                msg_type = DhcpMessageType::from_u8(val[0]);
            }
            OPT_SERVER_ID if len == 4 => {
                server_id = Some(Ipv4Addr::new(val[0], val[1], val[2], val[3]));
            }
            OPT_PARAM_REQ_LIST => {
                param_request_list = val.to_vec();
            }
            _ => {}
        }
    }

    let Some(msg_type) = msg_type else {
        return Err("DHCPv4 packet missing Option 53 (Message Type)".to_string());
    };

    let prefix_len = match subnet_mask {
        Some(mask) => Some(netmask_to_prefix(mask)?),
        None => None,
    };

    Ok(DhcpPacket {
        op,
        xid,
        flags,
        ciaddr,
        yiaddr,
        siaddr,
        chaddr,
        msg_type,
        subnet_mask,
        prefix_len,
        router,
        dns_servers,
        requested_ip,
        server_id,
        lease_time_secs,
        param_request_list,
    })
}

fn recv_matching_reply(
    sock: &UdpSocket,
    deadline: Instant,
    expected_xid: u32,
    client_mac: [u8; 6],
) -> Result<Option<DhcpPacket>, String> {
    let mut buf = [0u8; 1500];
    loop {
        let now = Instant::now();
        if now >= deadline {
            return Ok(None);
        }
        let remaining = deadline.saturating_duration_since(now);
        // Never pass 0 us to SO_RCVTIMEO (which means infinite wait on Linux).
        let read_wait = remaining.max(Duration::from_millis(1));
        sock.set_read_timeout(Some(read_wait))
            .map_err(|e| format!("DHCPv4 set_read_timeout failed: {e}"))?;

        match sock.recv_from(&mut buf) {
            Ok((n, _peer)) => {
                let Ok(pkt) = decode_packet(&buf[..n]) else {
                    continue;
                };
                if pkt.op != BOOTP_OP_REPLY || pkt.xid != expected_xid || pkt.chaddr != client_mac {
                    continue;
                }
                return Ok(Some(pkt));
            }
            Err(e)
                if matches!(
                    e.kind(),
                    ErrorKind::WouldBlock | ErrorKind::TimedOut | ErrorKind::Interrupted
                ) =>
            {
                if Instant::now() >= deadline {
                    return Ok(None);
                }
            }
            Err(e) => return Err(format!("DHCPv4 socket recv failed: {e}")),
        }
    }
}

/// Run a bounded `DISCOVER -> OFFER -> REQUEST -> ACK` exchange over `sock` targeting `server_addr`.
pub fn dhcp_exchange_on_socket(
    sock: &UdpSocket,
    server_addr: SocketAddr,
    client_mac: [u8; 6],
    timeout: Duration,
) -> Result<DhcpLease, String> {
    let start = Instant::now();
    let hard_deadline = start + timeout;
    let xid = next_transaction_id(client_mac);
    let discover = encode_discover(xid, client_mac);

    sock.send_to(&discover, server_addr)
        .map_err(|e| format!("DHCPDISCOVER send_to({server_addr}) failed: {e}"))?;

    // Allow a single mid-budget retransmit when timeout >= 40 ms so transient virtqueue warmup drops recover.
    let first_leg = if timeout >= Duration::from_millis(40) {
        start + (timeout / 2)
    } else {
        hard_deadline
    };

    let mut offer_pkt: Option<DhcpPacket> = None;
    for (attempt, leg_deadline) in [(0u8, first_leg), (1u8, hard_deadline)] {
        if attempt == 1 {
            if Instant::now() >= hard_deadline {
                break;
            }
            let _ = sock.send_to(&discover, server_addr);
        }
        while Instant::now() < leg_deadline {
            match recv_matching_reply(sock, leg_deadline, xid, client_mac)? {
                Some(pkt) if pkt.msg_type == DhcpMessageType::Offer && !pkt.yiaddr.is_unspecified() => {
                    offer_pkt = Some(pkt);
                    break;
                }
                Some(_) => continue,
                None => break,
            }
        }
        if offer_pkt.is_some() {
            break;
        }
    }

    let Some(offer) = offer_pkt else {
        return Err(format!(
            "DHCPv4 DISCOVER timed out after {} ms waiting for DHCPOFFER",
            timeout.as_millis()
        ));
    };

    let server_id = offer.server_id.or_else(|| {
        if !offer.siaddr.is_unspecified() {
            Some(offer.siaddr)
        } else {
            None
        }
    });
    let request = encode_request(xid, client_mac, offer.yiaddr, server_id);
    sock.send_to(&request, server_addr)
        .map_err(|e| format!("DHCPREQUEST send_to({server_addr}) failed: {e}"))?;

    while Instant::now() < hard_deadline {
        match recv_matching_reply(sock, hard_deadline, xid, client_mac)? {
            Some(pkt) if pkt.msg_type == DhcpMessageType::Nak => {
                return Err("DHCPv4 server rejected request with DHCPNAK".to_string());
            }
            Some(pkt) if pkt.msg_type == DhcpMessageType::Ack => {
                let ip = if !pkt.yiaddr.is_unspecified() {
                    pkt.yiaddr
                } else {
                    offer.yiaddr
                };
                if ip.is_unspecified() {
                    return Err("DHCPACK returned 0.0.0.0 yiaddr".to_string());
                }
                let prefix_len = pkt.prefix_len.or(offer.prefix_len).unwrap_or(24);
                let gateway = pkt.router.or(offer.router);
                let dns_servers = if !pkt.dns_servers.is_empty() {
                    pkt.dns_servers
                } else {
                    offer.dns_servers
                };
                let lease_server_id = pkt.server_id.or(server_id);
                let lease_time_secs = pkt
                    .lease_time_secs
                    .or(offer.lease_time_secs)
                    .unwrap_or(3600);

                return Ok(DhcpLease {
                    ip,
                    prefix_len,
                    gateway,
                    dns_servers,
                    server_id: lease_server_id,
                    lease_time_secs,
                });
            }
            Some(_) => continue,
            None => break,
        }
    }

    Err(format!(
        "DHCPv4 REQUEST timed out after {} ms waiting for DHCPACK",
        timeout.as_millis()
    ))
}

fn open_dhcp_client_socket(iface: &str) -> Result<UdpSocket, String> {
    if iface.is_empty() || iface.len() >= libc::IFNAMSIZ || iface.contains('\0') {
        return Err(format!("invalid DHCP interface name '{iface}'"));
    }
    let iface_cstr =
        CString::new(iface).map_err(|_| format!("interface '{iface}' contains NUL"))?;

    // SAFETY: Opening a fresh `AF_INET` `SOCK_DGRAM | SOCK_CLOEXEC` UDP socket returns a new fd or -1.
    let raw_fd = unsafe {
        libc::socket(
            libc::AF_INET,
            libc::SOCK_DGRAM | libc::SOCK_CLOEXEC,
            libc::IPPROTO_UDP,
        )
    };
    if raw_fd < 0 {
        return Err(format!(
            "socket(AF_INET, SOCK_DGRAM) failed: {}",
            std::io::Error::last_os_error()
        ));
    }
    // SAFETY: `raw_fd >= 0` is uniquely owned by this scope.
    let owned = unsafe { OwnedFd::from_raw_fd(raw_fd) };
    let fd = owned.as_raw_fd();

    let one: libc::c_int = 1;
    // SAFETY: `fd` is a valid socket and `one` is an initialized `c_int` for `SO_REUSEADDR`.
    let rc_reuse = unsafe {
        libc::setsockopt(
            fd,
            libc::SOL_SOCKET,
            libc::SO_REUSEADDR,
            (&one as *const libc::c_int).cast(),
            std::mem::size_of::<libc::c_int>() as libc::socklen_t,
        )
    };
    if rc_reuse < 0 {
        return Err(format!(
            "setsockopt(SO_REUSEADDR) failed: {}",
            std::io::Error::last_os_error()
        ));
    }

    // SAFETY: `fd` is a valid socket and `one` is an initialized `c_int` for `SO_BROADCAST`.
    let rc_bcast = unsafe {
        libc::setsockopt(
            fd,
            libc::SOL_SOCKET,
            libc::SO_BROADCAST,
            (&one as *const libc::c_int).cast(),
            std::mem::size_of::<libc::c_int>() as libc::socklen_t,
        )
    };
    if rc_bcast < 0 {
        return Err(format!(
            "setsockopt(SO_BROADCAST) failed: {}",
            std::io::Error::last_os_error()
        ));
    }

    let dev_bytes = iface_cstr.as_bytes_with_nul();
    // SAFETY: `fd` is a valid socket and `dev_bytes` is a NUL-terminated interface name `< IFNAMSIZ`.
    let rc_bind_dev = unsafe {
        libc::setsockopt(
            fd,
            libc::SOL_SOCKET,
            libc::SO_BINDTODEVICE,
            dev_bytes.as_ptr().cast(),
            dev_bytes.len() as libc::socklen_t,
        )
    };
    if rc_bind_dev < 0 {
        return Err(format!(
            "setsockopt(SO_BINDTODEVICE, {iface}) failed: {}",
            std::io::Error::last_os_error()
        ));
    }

    // SAFETY: `libc::sockaddr_in` is a plain POD C struct where zero-initialization is valid.
    let mut addr: libc::sockaddr_in = unsafe { std::mem::zeroed() };
    addr.sin_family = libc::AF_INET as libc::sa_family_t;
    addr.sin_port = DHCP_CLIENT_PORT.to_be();
    addr.sin_addr.s_addr = 0; // 0.0.0.0

    // SAFETY: `fd` is a valid UDP socket and `addr` is an initialized `sockaddr_in` for `0.0.0.0:68`.
    let rc_bind = unsafe {
        libc::bind(
            fd,
            (&addr as *const libc::sockaddr_in).cast(),
            std::mem::size_of::<libc::sockaddr_in>() as libc::socklen_t,
        )
    };
    if rc_bind < 0 {
        return Err(format!(
            "bind(0.0.0.0:68, dev={iface}) failed: {}",
            std::io::Error::last_os_error()
        ));
    }

    Ok(UdpSocket::from(owned))
}

/// Perform a full RFC 2131 UDP DHCPv4 lease acquisition on `iface` (`0.0.0.0:68 -> 255.255.255.255:67`),
/// strictly bounded by `timeout`.
pub fn request_dhcp_lease(iface: &str, timeout: Duration) -> Result<DhcpLease, String> {
    let client_mac = read_iface_mac(iface)?;
    let sock = open_dhcp_client_socket(iface)?;
    let bcast_target = SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::BROADCAST, DHCP_SERVER_PORT));
    dhcp_exchange_on_socket(&sock, bcast_target, client_mac, timeout)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build_mock_server_reply(
        msg_type: DhcpMessageType,
        xid: u32,
        client_mac: [u8; 6],
        yiaddr: Ipv4Addr,
        server_id: Ipv4Addr,
        subnet_mask: Ipv4Addr,
        router: Ipv4Addr,
        dns: &[Ipv4Addr],
        lease_secs: u32,
    ) -> Vec<u8> {
        let mut pkt = vec![0u8; DHCP_FIXED_HEADER_LEN];
        pkt[0] = BOOTP_OP_REPLY;
        pkt[1] = HTYPE_ETHERNET;
        pkt[2] = HLEN_ETHERNET;
        pkt[4..8].copy_from_slice(&xid.to_be_bytes());
        pkt[10..12].copy_from_slice(&DHCP_FLAG_BROADCAST.to_be_bytes());
        pkt[16..20].copy_from_slice(&yiaddr.octets());
        pkt[20..24].copy_from_slice(&server_id.octets());
        pkt[28..34].copy_from_slice(&client_mac);
        pkt.extend_from_slice(&DHCP_MAGIC_COOKIE);

        pkt.extend_from_slice(&[OPT_MSG_TYPE, 1, msg_type as u8]);
        pkt.extend_from_slice(&[OPT_SERVER_ID, 4]);
        pkt.extend_from_slice(&server_id.octets());
        pkt.extend_from_slice(&[OPT_SUBNET_MASK, 4]);
        pkt.extend_from_slice(&subnet_mask.octets());
        pkt.extend_from_slice(&[OPT_ROUTER, 4]);
        pkt.extend_from_slice(&router.octets());
        if !dns.is_empty() {
            pkt.push(OPT_DNS_SERVERS);
            pkt.push((dns.len() * 4) as u8);
            for ip in dns {
                pkt.extend_from_slice(&ip.octets());
            }
        }
        pkt.push(OPT_LEASE_TIME);
        pkt.push(4);
        pkt.extend_from_slice(&lease_secs.to_be_bytes());
        pkt.push(OPT_END);
        pkt
    }

    #[test]
    fn parses_mac_and_netmask_prefix_lengths() {
        assert_eq!(
            parse_mac_address("52:54:00:ab:cd:ef\n").unwrap(),
            [0x52, 0x54, 0x00, 0xab, 0xcd, 0xef]
        );
        assert!(parse_mac_address("52:54:00:ab:cd").is_err());
        assert!(parse_mac_address("zz:54:00:ab:cd:ef").is_err());

        assert_eq!(netmask_to_prefix(Ipv4Addr::new(255, 255, 255, 0)).unwrap(), 24);
        assert_eq!(netmask_to_prefix(Ipv4Addr::new(255, 255, 240, 0)).unwrap(), 20);
        assert_eq!(netmask_to_prefix(Ipv4Addr::new(255, 255, 255, 255)).unwrap(), 32);
        assert_eq!(netmask_to_prefix(Ipv4Addr::new(0, 0, 0, 0)).unwrap(), 0);
        assert!(netmask_to_prefix(Ipv4Addr::new(255, 0, 255, 0)).is_err());
    }

    #[test]
    fn encodes_discover_and_request_with_rfc2131_fields() {
        let mac = [0x52, 0x54, 0x00, 0x12, 0x34, 0x56];
        let xid = 0xdead_beef;
        let disc_bytes = encode_discover(xid, mac);
        assert!(disc_bytes.len() >= DHCP_MIN_PACKET_LEN);

        let disc = decode_packet(&disc_bytes).expect("decode discover");
        assert_eq!(disc.op, BOOTP_OP_REQUEST);
        assert_eq!(disc.xid, xid);
        assert_eq!(disc.flags, DHCP_FLAG_BROADCAST);
        assert_eq!(disc.chaddr, mac);
        assert_eq!(disc.msg_type, DhcpMessageType::Discover);
        assert_eq!(disc.param_request_list, vec![1, 3, 6, 51]);

        let req_ip = Ipv4Addr::new(10, 0, 2, 15);
        let srv_id = Ipv4Addr::new(10, 0, 2, 2);
        let req_bytes = encode_request(xid, mac, req_ip, Some(srv_id));
        let req = decode_packet(&req_bytes).expect("decode request");
        assert_eq!(req.msg_type, DhcpMessageType::Request);
        assert_eq!(req.requested_ip, Some(req_ip));
        assert_eq!(req.server_id, Some(srv_id));
        assert_eq!(req.flags, DHCP_FLAG_BROADCAST);
    }

    #[test]
    fn full_discover_offer_request_ack_roundtrip_over_loopback_udp() {
        let server_sock = UdpSocket::bind("127.0.0.1:0").expect("bind mock DHCP server");
        let server_addr = server_sock.local_addr().expect("server local_addr");
        server_sock
            .set_read_timeout(Some(Duration::from_secs(2)))
            .expect("server timeout");

        let client_mac = [0xd8, 0x3a, 0xdd, 0x11, 0x22, 0x33];
        let server_handle = std::thread::spawn(move || {
            let mut buf = [0u8; 1500];

            // 1. Expect DHCPDISCOVER
            let (n, client_addr) = server_sock.recv_from(&mut buf).expect("recv DISCOVER");
            let disc = decode_packet(&buf[..n]).expect("parse DISCOVER");
            assert_eq!(disc.msg_type, DhcpMessageType::Discover);
            assert_eq!(disc.flags, DHCP_FLAG_BROADCAST);
            assert_eq!(disc.chaddr, client_mac);
            assert_eq!(disc.param_request_list, vec![1, 3, 6, 51]);

            // Inject an unrelated xid packet first to verify client filters it out cleanly.
            let stray = build_mock_server_reply(
                DhcpMessageType::Offer,
                disc.xid.wrapping_add(99),
                client_mac,
                Ipv4Addr::new(192, 168, 99, 99),
                Ipv4Addr::new(192, 168, 99, 1),
                Ipv4Addr::new(255, 255, 255, 0),
                Ipv4Addr::new(192, 168, 99, 1),
                &[Ipv4Addr::new(9, 9, 9, 9)],
                60,
            );
            server_sock.send_to(&stray, client_addr).expect("send stray");

            // 2. Send DHCPOFFER
            let offer = build_mock_server_reply(
                DhcpMessageType::Offer,
                disc.xid,
                client_mac,
                Ipv4Addr::new(10, 0, 2, 15),
                Ipv4Addr::new(10, 0, 2, 2),
                Ipv4Addr::new(255, 255, 255, 0),
                Ipv4Addr::new(10, 0, 2, 2),
                &[Ipv4Addr::new(10, 0, 2, 3), Ipv4Addr::new(1, 0, 0, 1)],
                86400,
            );
            server_sock.send_to(&offer, client_addr).expect("send OFFER");

            // 3. Expect DHCPREQUEST with Option 50 & Option 54
            let (n2, client_addr2) = server_sock.recv_from(&mut buf).expect("recv REQUEST");
            let req = decode_packet(&buf[..n2]).expect("parse REQUEST");
            assert_eq!(req.msg_type, DhcpMessageType::Request);
            assert_eq!(req.xid, disc.xid);
            assert_eq!(req.requested_ip, Some(Ipv4Addr::new(10, 0, 2, 15)));
            assert_eq!(req.server_id, Some(Ipv4Addr::new(10, 0, 2, 2)));

            // 4. Send DHCPACK
            let ack = build_mock_server_reply(
                DhcpMessageType::Ack,
                req.xid,
                client_mac,
                Ipv4Addr::new(10, 0, 2, 15),
                Ipv4Addr::new(10, 0, 2, 2),
                Ipv4Addr::new(255, 255, 255, 0),
                Ipv4Addr::new(10, 0, 2, 2),
                &[Ipv4Addr::new(10, 0, 2, 3), Ipv4Addr::new(1, 0, 0, 1)],
                86400,
            );
            server_sock.send_to(&ack, client_addr2).expect("send ACK");
        });

        let client_sock = UdpSocket::bind("127.0.0.1:0").expect("bind client");
        let lease = dhcp_exchange_on_socket(
            &client_sock,
            server_addr,
            client_mac,
            Duration::from_millis(500),
        )
        .expect("DHCPv4 exchange succeeded");

        server_handle.join().expect("mock DHCP server clean exit");

        assert_eq!(lease.ip, Ipv4Addr::new(10, 0, 2, 15));
        assert_eq!(lease.prefix_len, 24);
        assert_eq!(lease.gateway, Some(Ipv4Addr::new(10, 0, 2, 2)));
        assert_eq!(
            lease.dns_servers,
            vec![Ipv4Addr::new(10, 0, 2, 3), Ipv4Addr::new(1, 0, 0, 1)]
        );
        assert_eq!(lease.server_id, Some(Ipv4Addr::new(10, 0, 2, 2)));
        assert_eq!(lease.lease_time_secs, 86400);
    }

    #[test]
    fn dhcp_exchange_honors_tight_timeout_when_server_silent() {
        let silent_server = UdpSocket::bind("127.0.0.1:0").expect("bind silent server");
        let server_addr = silent_server.local_addr().expect("addr");
        let client_sock = UdpSocket::bind("127.0.0.1:0").expect("bind client");

        let t0 = Instant::now();
        let err = dhcp_exchange_on_socket(
            &client_sock,
            server_addr,
            [0x02, 0x00, 0x00, 0x00, 0x00, 0x01],
            Duration::from_millis(75),
        )
        .unwrap_err();
        let elapsed = t0.elapsed();

        assert!(err.contains("timed out"), "unexpected error: {err}");
        assert!(
            elapsed < Duration::from_millis(200),
            "75ms DHCP timeout took too long: {elapsed:?}"
        );
    }
}

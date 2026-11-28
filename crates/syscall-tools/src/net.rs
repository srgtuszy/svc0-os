//! Network interface enumeration, `ioctl` link control, `rtnetlink` setup, DHCPv4 bootstrap,
//! `/etc` resolver/identity initialization, and rollback probes.

use std::collections::HashMap;
use std::ffi::CStr;
use std::fs;
use std::future::Future;
use std::net::{IpAddr, Ipv4Addr};
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
use std::os::unix::fs::PermissionsExt;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::Duration;

use abi_contract::NetInterfaceInfo;
use futures::TryStreamExt;
use rtnetlink::packet_route::address::AddressAttribute;
use rtnetlink::packet_route::link::{LinkAttribute, LinkFlags, LinkMessage};
use rtnetlink::{new_connection, AddressMessageBuilder, RouteMessageBuilder};

use crate::dhcp::{self, DhcpLease};

/// Strict boot-time DHCPv4 wait ceiling so `x86_64` KVM cold boot stays well under 400 ms.
const BOOT_DHCP_TIMEOUT: Duration = Duration::from_millis(75);
/// Per-attempt DHCPv4 timeout once physical carrier comes online in the background watcher.
const BG_DHCP_ATTEMPT_TIMEOUT: Duration = Duration::from_millis(1500);
/// Carrier poll cadence for Raspberry Pi 5 / physical Gigabit PHY link negotiation.
const BG_DHCP_POLL_INTERVAL: Duration = Duration::from_millis(250);
/// Maximum background carrier poll iterations (~60 s) so air-gapped VMs don't spin forever.
const BG_DHCP_MAX_POLLS: usize = 240;

const QEMU_FALLBACK_IP: Ipv4Addr = Ipv4Addr::new(10, 0, 2, 15);
const QEMU_FALLBACK_GW: Ipv4Addr = Ipv4Addr::new(10, 0, 2, 2);
const QEMU_FALLBACK_DNS: Ipv4Addr = Ipv4Addr::new(10, 0, 2, 3);
const PUBLIC_FALLBACK_DNS: Ipv4Addr = Ipv4Addr::new(1, 1, 1, 1);

static REAL_DHCP_ACQUIRED: AtomicBool = AtomicBool::new(false);
static DHCP_WATCHER_SPAWNED: AtomicBool = AtomicBool::new(false);

fn learned_gateways() -> &'static Mutex<HashMap<String, Ipv4Addr>> {
    static MAP: OnceLock<Mutex<HashMap<String, Ipv4Addr>>> = OnceLock::new();
    MAP.get_or_init(|| Mutex::new(HashMap::new()))
}

fn learned_dns_servers() -> &'static Mutex<Vec<Ipv4Addr>> {
    static DNS: OnceLock<Mutex<Vec<Ipv4Addr>>> = OnceLock::new();
    DNS.get_or_init(|| Mutex::new(Vec::new()))
}

fn record_learned_gateway(iface: &str, gw: Ipv4Addr) {
    if let Ok(mut guard) = learned_gateways().lock() {
        guard.insert(iface.to_string(), gw);
    }
}

fn get_learned_gateway(iface: &str) -> Option<Ipv4Addr> {
    learned_gateways()
        .lock()
        .ok()
        .and_then(|g| g.get(iface).copied())
}

fn record_learned_dns(servers: &[Ipv4Addr]) {
    if servers.is_empty() {
        return;
    }
    if let Ok(mut guard) = learned_dns_servers().lock() {
        *guard = servers.to_vec();
    }
}

/// Run an async `rtnetlink` future safely whether called inside or outside a Tokio runtime.
fn run_rtnetlink<F, T>(fut: F) -> Result<T, String>
where
    F: Future<Output = Result<T, String>> + Send + 'static,
    T: Send + 'static,
{
    if tokio::runtime::Handle::try_current().is_ok() {
        let handle = std::thread::Builder::new()
            .name("svc0-rtnetlink".to_string())
            .spawn(move || {
                let rt = tokio::runtime::Builder::new_current_thread()
                    .enable_io()
                    .enable_time()
                    .build()
                    .map_err(|e| format!("failed to build rtnetlink runtime: {e}"))?;
                rt.block_on(fut)
            })
            .map_err(|e| format!("failed to spawn rtnetlink helper thread: {e}"))?;
        handle
            .join()
            .map_err(|_| "rtnetlink helper thread panicked".to_string())?
    } else {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_io()
            .enable_time()
            .build()
            .map_err(|e| format!("failed to build rtnetlink runtime: {e}"))?;
        rt.block_on(fut)
    }
}

/// Collect IPv4 CIDR addresses (`a.b.c.d/prefix`) keyed by interface name via `libc::getifaddrs`.
fn collect_ipv4_addrs() -> HashMap<String, Vec<String>> {
    let mut map: HashMap<String, Vec<String>> = HashMap::new();
    let mut ifap: *mut libc::ifaddrs = std::ptr::null_mut();

    // SAFETY: `getifaddrs` initializes `ifap` on success (return value 0) and allocates a
    // linked list freed below via `freeifaddrs(ifap)`.
    if unsafe { libc::getifaddrs(&mut ifap) } != 0 || ifap.is_null() {
        return map;
    }

    let mut cur = ifap;
    while !cur.is_null() {
        // SAFETY: `cur` is a non-null node in the list returned by `getifaddrs`.
        let ifa = unsafe { &*cur };
        cur = ifa.ifa_next;

        if ifa.ifa_name.is_null() || ifa.ifa_addr.is_null() {
            continue;
        }
        // SAFETY: `ifa.ifa_addr` is non-null and starts with `sa_family` per POSIX `sockaddr`.
        let family = unsafe { (*ifa.ifa_addr).sa_family as i32 };
        if family != libc::AF_INET {
            continue;
        }

        // SAFETY: `ifa.ifa_name` is a NUL-terminated C string from `getifaddrs`.
        let name = unsafe { CStr::from_ptr(ifa.ifa_name) }
            .to_string_lossy()
            .into_owned();

        // SAFETY: `family == libc::AF_INET` guarantees `ifa_addr` points to `sockaddr_in`.
        let sin = unsafe { &*(ifa.ifa_addr as *const libc::sockaddr_in) };
        let ip = Ipv4Addr::from(u32::from_be(sin.sin_addr.s_addr));

        let prefix = if !ifa.ifa_netmask.is_null() {
            // SAFETY: `ifa_netmask` for an `AF_INET` entry is also `sockaddr_in`.
            let mask = unsafe { &*(ifa.ifa_netmask as *const libc::sockaddr_in) };
            u32::from_be(mask.sin_addr.s_addr).leading_ones() as u8
        } else {
            32
        };

        map.entry(name).or_default().push(format!("{ip}/{prefix}"));
    }

    // SAFETY: `ifap` was returned by a successful `getifaddrs` call.
    unsafe { libc::freeifaddrs(ifap) };
    map
}

/// Fallback parser for `/proc/net/dev` returning `(rx_bytes, tx_bytes)` per interface.
fn parse_proc_net_dev(content: &str) -> HashMap<String, (u64, u64)> {
    let mut stats = HashMap::new();
    for line in content.lines().skip(2) {
        let Some((iface, rest)) = line.split_once(':') else {
            continue;
        };
        let mut cols = rest.split_whitespace();
        let rx_bytes: u64 = cols.next().and_then(|s| s.parse().ok()).unwrap_or(0);
        // Skip rx packets, errs, drop, fifo, frame, compressed, multicast (7 cols).
        let tx_bytes: u64 = cols.nth(7).and_then(|s| s.parse().ok()).unwrap_or(0);
        stats.insert(iface.trim().to_string(), (rx_bytes, tx_bytes));
    }
    stats
}

fn read_sysfs_u64(path: &Path) -> Option<u64> {
    let raw = fs::read_to_string(path).ok()?;
    let trimmed = raw.trim();
    if let Some(hex) = trimmed.strip_prefix("0x") {
        u64::from_str_radix(hex, 16).ok()
    } else {
        trimmed.parse::<u64>().ok()
    }
}

/// Choose the primary non-loopback Ethernet interface (`eth0`, `end0`, or first `en*`).
pub fn select_primary_ethernet_name<S: AsRef<str>>(names: &[S]) -> Option<String> {
    for preferred in ["eth0", "end0"] {
        if names.iter().any(|n| n.as_ref() == preferred) {
            return Some(preferred.to_string());
        }
    }
    let mut en_candidates: Vec<&str> = names
        .iter()
        .map(|n| n.as_ref())
        .filter(|n| *n != "lo" && n.starts_with("en"))
        .collect();
    en_candidates.sort_unstable();
    en_candidates.first().map(|s| (*s).to_string())
}

/// Auto-detect primary non-loopback Ethernet interface from `/sys/class/net`.
pub fn detect_primary_ethernet() -> Option<String> {
    let entries = fs::read_dir("/sys/class/net").ok()?;
    let names: Vec<String> = entries
        .flatten()
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .collect();
    select_primary_ethernet_name(&names)
}

pub fn list_net_interfaces() -> Result<Vec<NetInterfaceInfo>, String> {
    let ipv4_map = collect_ipv4_addrs();
    let proc_dev = fs::read_to_string("/proc/net/dev")
        .ok()
        .map(|s| parse_proc_net_dev(&s))
        .unwrap_or_default();

    let entries = fs::read_dir("/sys/class/net")
        .map_err(|e| format!("failed to read /sys/class/net: {e}"))?;

    let mut links = Vec::new();
    for entry in entries.flatten() {
        let dir = entry.path();
        if !dir.is_dir() {
            continue;
        }
        let name = entry.file_name().to_string_lossy().into_owned();
        let index = read_sysfs_u64(&dir.join("ifindex")).unwrap_or(0) as u32;
        let flags = read_sysfs_u64(&dir.join("flags")).unwrap_or(0) as u32;
        let mtu = read_sysfs_u64(&dir.join("mtu")).unwrap_or(0) as u32;

        let is_up = (flags & (libc::IFF_UP as u32)) != 0;
        let loopback = (flags & (libc::IFF_LOOPBACK as u32)) != 0;
        let carrier_up = fs::read_to_string(dir.join("carrier"))
            .ok()
            .is_some_and(|s| s.trim() == "1");
        let oper_up = fs::read_to_string(dir.join("operstate"))
            .ok()
            .is_some_and(|s| s.trim() == "up");
        let running = (flags & (libc::IFF_RUNNING as u32)) != 0;
        let lower_up = is_up && (carrier_up || oper_up || running);

        let rx_bytes = read_sysfs_u64(&dir.join("statistics/rx_bytes"))
            .unwrap_or_else(|| proc_dev.get(&name).map(|v| v.0).unwrap_or(0));
        let tx_bytes = read_sysfs_u64(&dir.join("statistics/tx_bytes"))
            .unwrap_or_else(|| proc_dev.get(&name).map(|v| v.1).unwrap_or(0));

        let ipv4_addrs = ipv4_map.get(&name).cloned().unwrap_or_default();

        links.push(NetInterfaceInfo {
            index,
            name,
            is_up,
            lower_up,
            loopback,
            mtu,
            ipv4_addrs,
            rx_bytes,
            tx_bytes,
        });
    }

    links.sort_by_key(|l| (l.index, l.name.clone()));
    Ok(links)
}

pub fn get_net_interface(iface: &str) -> Result<NetInterfaceInfo, String> {
    list_net_interfaces()?
        .into_iter()
        .find(|l| l.name == iface)
        .ok_or_else(|| format!("network interface '{iface}' not found"))
}

fn open_inet_ioctl_socket() -> Result<OwnedFd, String> {
    // SAFETY: Creating an `AF_INET` `SOCK_DGRAM` `SOCK_CLOEXEC` socket returns a valid fd or -1.
    let fd = unsafe { libc::socket(libc::AF_INET, libc::SOCK_DGRAM | libc::SOCK_CLOEXEC, 0) };
    if fd < 0 {
        return Err(format!(
            "socket(AF_INET, SOCK_DGRAM) failed: {}",
            std::io::Error::last_os_error()
        ));
    }
    // SAFETY: `fd >= 0` is a newly created, unowned socket file descriptor.
    Ok(unsafe { OwnedFd::from_raw_fd(fd) })
}

fn make_ifreq(iface: &str) -> Result<libc::ifreq, String> {
    if iface.is_empty() || iface.len() >= libc::IFNAMSIZ || iface.contains('\0') {
        return Err(format!("invalid interface name '{iface}'"));
    }
    // SAFETY: `libc::ifreq` is a plain C struct/union where zero-initialization is valid.
    let mut ifr: libc::ifreq = unsafe { std::mem::zeroed() };
    for (dst, &byte) in ifr.ifr_name.iter_mut().zip(iface.as_bytes()) {
        *dst = byte as libc::c_char;
    }
    Ok(ifr)
}

fn apply_link_state(iface: &str, up: bool, mtu: Option<u32>) -> Result<(), String> {
    let sock = open_inet_ioctl_socket()?;
    let fd = sock.as_raw_fd();

    if let Some(new_mtu) = mtu {
        if new_mtu < 68 || new_mtu > i32::MAX as u32 {
            return Err(format!(
                "MTU {new_mtu} out of valid kernel bounds (68..={})",
                i32::MAX
            ));
        }
        let mut ifr = make_ifreq(iface)?;
        ifr.ifr_ifru.ifru_mtu = new_mtu as libc::c_int;
        // SAFETY: `fd` is a valid AF_INET socket and `ifr` is an initialized `libc::ifreq`
        // with NUL-terminated `ifr_name` and valid `ifru_mtu`.
        let rc = unsafe { libc::ioctl(fd, libc::SIOCSIFMTU as libc::Ioctl, &mut ifr) };
        if rc < 0 {
            return Err(format!(
                "ioctl(SIOCSIFMTU, {iface}, {new_mtu}) failed: {}",
                std::io::Error::last_os_error()
            ));
        }
    }

    let mut ifr = make_ifreq(iface)?;
    // SAFETY: `fd` is valid and `ifr` has a valid NUL-terminated interface name.
    let rc = unsafe { libc::ioctl(fd, libc::SIOCGIFFLAGS as libc::Ioctl, &mut ifr) };
    if rc < 0 {
        return Err(format!(
            "ioctl(SIOCGIFFLAGS, {iface}) failed: {}",
            std::io::Error::last_os_error()
        ));
    }

    // SAFETY: `SIOCGIFFLAGS` populates `ifr_ifru.ifru_flags`.
    let mut flags = unsafe { ifr.ifr_ifru.ifru_flags };
    if up {
        flags |= libc::IFF_UP as libc::c_short;
    } else {
        flags &= !(libc::IFF_UP as libc::c_short);
    }
    ifr.ifr_ifru.ifru_flags = flags;

    // SAFETY: `fd` is valid and `ifr` carries updated `ifru_flags`.
    let rc = unsafe { libc::ioctl(fd, libc::SIOCSIFFLAGS as libc::Ioctl, &mut ifr) };
    if rc < 0 {
        return Err(format!(
            "ioctl(SIOCSIFFLAGS, {iface}, up={up}) failed: {}",
            std::io::Error::last_os_error()
        ));
    }

    Ok(())
}

/// Set interface UP/DOWN and optional MTU synchronously via `ioctl(SIOCSIFFLAGS / SIOCSIFMTU)`.
pub fn set_link_state(iface: &str, up: bool, mtu: Option<u32>) -> Result<String, String> {
    if let Some(new_mtu) = mtu {
        if !(68..=65535).contains(&new_mtu) {
            return Err(format!("MTU {new_mtu} out of valid bounds (68..=65535)"));
        }
    }
    apply_link_state(iface, up, mtu)?;

    let mtu_msg = mtu.map(|m| format!(" mtu={m}")).unwrap_or_default();
    Ok(format!(
        "link {iface} set {}{mtu_msg}",
        if up { "UP" } else { "DOWN" }
    ))
}

fn parse_ipv4_cidr(cidr: &str) -> Result<(Ipv4Addr, u8), String> {
    let (ip_str, prefix_str) = cidr
        .split_once('/')
        .ok_or_else(|| format!("invalid IPv4 CIDR '{cidr}'"))?;
    let ip: Ipv4Addr = ip_str
        .parse()
        .map_err(|e| format!("invalid IPv4 address '{ip_str}': {e}"))?;
    let prefix: u8 = prefix_str
        .parse()
        .map_err(|e| format!("invalid prefix '{prefix_str}': {e}"))?;
    if prefix > 32 {
        return Err(format!("IPv4 prefix {prefix} > 32"));
    }
    Ok((ip, prefix))
}

pub fn restore_net_interface(
    iface: &str,
    was_up: bool,
    mtu: u32,
    ipv4_addrs: &[String],
) -> Result<String, String> {
    let current_mtu = get_net_interface(iface).ok().map(|i| i.mtu);
    let mtu_to_apply = if current_mtu == Some(mtu) {
        None
    } else {
        Some(mtu)
    };
    apply_link_state(iface, was_up, mtu_to_apply)?;

    let default_gw_to_restore = if was_up && !ipv4_addrs.is_empty() {
        if let Some(gw) = get_learned_gateway(iface) {
            Some(gw)
        } else if iface == "eth0" && ipv4_addrs.iter().any(|a| a.starts_with("10.0.2.15/")) {
            Some(QEMU_FALLBACK_GW)
        } else {
            None
        }
    } else {
        None
    };

    if !ipv4_addrs.is_empty() || default_gw_to_restore.is_some() {
        let iface_owned = iface.to_string();
        let addrs_owned = ipv4_addrs.to_vec();
        run_rtnetlink(async move {
            let (conn, handle, _) =
                new_connection().map_err(|e| format!("rtnetlink init failed: {e}"))?;
            tokio::spawn(conn);

            let mut links = handle
                .link()
                .get()
                .match_name(iface_owned.clone())
                .execute();
            let Some(link) = links
                .try_next()
                .await
                .map_err(|e| format!("rtnetlink link get({iface_owned}) failed: {e}"))?
            else {
                return Err(format!("interface '{iface_owned}' not found during restore"));
            };
            let idx = link.header.index;

            for cidr in addrs_owned {
                let (ip, prefix) = parse_ipv4_cidr(&cidr)?;
                let msg = AddressMessageBuilder::<Ipv4Addr>::new()
                    .index(idx)
                    .address(ip, prefix)
                    .build();
                let mut req = handle.address().add(idx, IpAddr::V4(ip), prefix).replace();
                *req.message_mut() = msg;
                req.execute().await.map_err(|e| {
                    format!("rtnetlink restore addr {cidr} on {iface_owned} failed: {e}")
                })?;
            }

            if let Some(gw) = default_gw_to_restore {
                let route_msg = RouteMessageBuilder::<Ipv4Addr>::new()
                    .destination_prefix(Ipv4Addr::UNSPECIFIED, 0)
                    .gateway(gw)
                    .output_interface(idx)
                    .build();
                match handle.route().add(route_msg).execute().await {
                    Ok(()) => {}
                    Err(e) if is_netlink_eexist(&e) => {}
                    Err(e) => {
                        return Err(format!(
                            "rtnetlink restore default route via {gw} failed: {e}"
                        ));
                    }
                }
            }
            Ok(())
        })?;
    }

    Ok(format!(
        "restored {iface} ({}, mtu={mtu}, addrs={ipv4_addrs:?})",
        if was_up { "UP" } else { "DOWN" }
    ))
}

pub fn probe_net_interface(iface: &str, was_up: bool) -> Result<(), String> {
    if !was_up {
        return Ok(());
    }
    match get_net_interface(iface) {
        Ok(info) if info.is_up => Ok(()),
        _ => Err(format!("interface {iface} lost UP state / carrier")),
    }
}

fn is_netlink_eexist(err: &rtnetlink::Error) -> bool {
    matches!(err, rtnetlink::Error::NetlinkError(nl) if nl.raw_code() == -libc::EEXIST)
}

async fn ensure_ipv4_address(
    handle: &rtnetlink::Handle,
    index: u32,
    ip: Ipv4Addr,
    prefix: u8,
) -> Result<(), String> {
    let msg = AddressMessageBuilder::<Ipv4Addr>::new()
        .index(index)
        .address(ip, prefix)
        .build();
    let mut req = handle.address().add(index, IpAddr::V4(ip), prefix).replace();
    *req.message_mut() = msg;
    match req.execute().await {
        Ok(()) => Ok(()),
        Err(e) if is_netlink_eexist(&e) => Ok(()),
        Err(e) => Err(format!("rtnetlink addr add {ip}/{prefix} failed: {e}")),
    }
}

async fn ensure_default_route(
    handle: &rtnetlink::Handle,
    index: u32,
    gw: Ipv4Addr,
) -> Result<(), String> {
    let route_msg = RouteMessageBuilder::<Ipv4Addr>::new()
        .destination_prefix(Ipv4Addr::UNSPECIFIED, 0)
        .gateway(gw)
        .output_interface(index)
        .build();
    match handle.route().add(route_msg).replace().execute().await {
        Ok(()) => Ok(()),
        Err(e) if is_netlink_eexist(&e) => Ok(()),
        Err(e) => Err(format!("rtnetlink default route via {gw} failed: {e}")),
    }
}

async fn ensure_link_up(handle: &rtnetlink::Handle, index: u32) -> Result<(), String> {
    let mut msg = LinkMessage::default();
    msg.header.index = index;
    msg.header.flags |= LinkFlags::Up;
    msg.header.change_mask |= LinkFlags::Up;
    handle
        .link()
        .change(msg)
        .execute()
        .await
        .map_err(|e| format!("rtnetlink link up (index={index}) failed: {e}"))
}

async fn link_has_ipv4(handle: &rtnetlink::Handle, index: u32) -> Result<bool, String> {
    let mut addrs = handle
        .address()
        .get()
        .set_link_index_filter(index)
        .execute();
    while let Some(msg) = addrs
        .try_next()
        .await
        .map_err(|e| format!("rtnetlink addr get failed: {e}"))?
    {
        for attr in &msg.attributes {
            if matches!(attr, AddressAttribute::Address(IpAddr::V4(_))) {
                return Ok(true);
            }
        }
    }
    Ok(false)
}

fn write_file_mode_0644(path: &Path, content: &str) -> std::io::Result<()> {
    fs::write(path, content.as_bytes())?;
    let _ = fs::set_permissions(path, fs::Permissions::from_mode(0o644));
    Ok(())
}

fn write_if_missing_or_empty(path: &Path, content: &str) -> std::io::Result<()> {
    let needs_init = match fs::metadata(path) {
        Ok(m) => m.len() == 0,
        Err(_) => true,
    };
    if needs_init {
        write_file_mode_0644(path, content)?;
    }
    Ok(())
}

/// Testable helper initializing `/etc/{resolv.conf,hosts,passwd,group}` relative to `root`.
pub fn ensure_etc_network_files_at(root: &Path, dns_servers: &[Ipv4Addr]) -> Result<(), String> {
    let etc_dir = root.join("etc");
    fs::create_dir_all(&etc_dir)
        .map_err(|e| format!("failed to create {}: {e}", etc_dir.display()))?;

    let mut nameservers: Vec<Ipv4Addr> = Vec::new();
    for &ip in dns_servers {
        if !ip.is_unspecified() && !nameservers.contains(&ip) {
            nameservers.push(ip);
        }
    }
    if !nameservers.contains(&PUBLIC_FALLBACK_DNS) {
        nameservers.push(PUBLIC_FALLBACK_DNS);
    }

    let mut resolv = String::new();
    for ip in &nameservers {
        resolv.push_str(&format!("nameserver {ip}\n"));
    }
    write_file_mode_0644(&etc_dir.join("resolv.conf"), &resolv)
        .map_err(|e| format!("failed writing resolv.conf: {e}"))?;

    let hosts = "127.0.0.1 localhost svc0\n::1 localhost ip6-localhost ip6-loopback\n";
    write_if_missing_or_empty(&etc_dir.join("hosts"), hosts)
        .map_err(|e| format!("failed writing hosts: {e}"))?;

    let passwd = concat!(
        "root:x:0:0:root:/root:/sbin/nologin\n",
        "nobody:x:65534:65534:nobody:/nonexistent:/sbin/nologin\n"
    );
    write_if_missing_or_empty(&etc_dir.join("passwd"), passwd)
        .map_err(|e| format!("failed writing passwd: {e}"))?;

    let group = "root:x:0:\nnobody:x:65534:\n";
    write_if_missing_or_empty(&etc_dir.join("group"), group)
        .map_err(|e| format!("failed writing group: {e}"))?;

    Ok(())
}

/// Best-effort initialization of `/etc/resolv.conf`, `/etc/hosts`, `/etc/passwd`, and `/etc/group`.
/// Never fails if `/` or `/etc` is mounted read-only.
pub fn ensure_etc_network_files(dns_servers: &[Ipv4Addr]) {
    let effective_dns: Vec<Ipv4Addr> = if !dns_servers.is_empty() {
        record_learned_dns(dns_servers);
        dns_servers.to_vec()
    } else {
        learned_dns_servers()
            .lock()
            .map(|g| g.clone())
            .unwrap_or_default()
    };
    let _ = ensure_etc_network_files_at(Path::new("/"), &effective_dns);
}

fn apply_background_dhcp_lease(iface: &str, lease: &DhcpLease) -> Result<(), String> {
    let iface_owned = iface.to_string();
    let lease_cloned = lease.clone();
    run_rtnetlink(async move {
        let (conn, handle, _) =
            new_connection().map_err(|e| format!("rtnetlink init failed: {e}"))?;
        tokio::spawn(conn);

        let mut links = handle
            .link()
            .get()
            .match_name(iface_owned.clone())
            .execute();
        let Some(link) = links
            .try_next()
            .await
            .map_err(|e| format!("rtnetlink link get({iface_owned}) failed: {e}"))?
        else {
            return Err(format!("interface '{iface_owned}' disappeared"));
        };
        let idx = link.header.index;

        ensure_ipv4_address(&handle, idx, lease_cloned.ip, lease_cloned.prefix_len).await?;

        // Remove provisional QEMU 10.0.2.15/24 if a distinct real lease arrived on eth0.
        if iface_owned == "eth0" && lease_cloned.ip != QEMU_FALLBACK_IP {
            let mut addrs = handle.address().get().set_link_index_filter(idx).execute();
            while let Ok(Some(msg)) = addrs.try_next().await {
                let is_provisional = msg.attributes.iter().any(|attr| {
                    matches!(attr, AddressAttribute::Address(IpAddr::V4(ip)) if *ip == QEMU_FALLBACK_IP)
                });
                if is_provisional {
                    let _ = handle.address().del(msg).execute().await;
                }
            }
        }

        if let Some(gw) = lease_cloned.gateway {
            record_learned_gateway(&iface_owned, gw);
            ensure_default_route(&handle, idx, gw).await?;
        }
        Ok(())
    })?;

    ensure_etc_network_files(&lease.dns_servers);
    Ok(())
}

/// Request and apply a live UDP DHCPv4 lease on `iface` (e.g. `wlan0` after WPA2/WPA3 association),
/// updating interface IPv4 CIDR, default route, and `/etc/resolv.conf`.
pub fn acquire_dhcp_on_interface(
    iface: &str,
    timeout: std::time::Duration,
) -> Result<String, String> {
    let lease = dhcp::request_dhcp_lease(iface, timeout)?;
    apply_background_dhcp_lease(iface, &lease)?;
    let gw_str = lease
        .gateway
        .map(|g| format!(" gw={g}"))
        .unwrap_or_default();
    Ok(format!(
        "{iface}={}/{}{gw_str} (dhcp)",
        lease.ip, lease.prefix_len
    ))
}

fn iface_carrier_is_up(iface: &str) -> bool {
    fs::read_to_string(format!("/sys/class/net/{iface}/carrier"))
        .ok()
        .is_some_and(|s| s.trim() == "1")
}

/// Spawn a lightweight background thread watching physical link `carrier` on `eth0`/`end0`/`en*`
/// when no real DHCPv4 lease was acquired during the 75 ms boot budget (e.g., Raspberry Pi 5 PHY negotiation).
pub fn spawn_background_dhcp_watcher() {
    if REAL_DHCP_ACQUIRED.load(Ordering::Acquire) {
        return;
    }
    let Some(iface) = detect_primary_ethernet() else {
        return;
    };
    if DHCP_WATCHER_SPAWNED
        .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
        .is_err()
    {
        return;
    }

    let spawn_res = std::thread::Builder::new()
        .name("svc0-dhcp-watch".to_string())
        .spawn(move || {
            for _ in 0..BG_DHCP_MAX_POLLS {
                if REAL_DHCP_ACQUIRED.load(Ordering::Acquire) {
                    break;
                }
                if iface_carrier_is_up(&iface) {
                    if let Ok(lease) = dhcp::request_dhcp_lease(&iface, BG_DHCP_ATTEMPT_TIMEOUT) {
                        if apply_background_dhcp_lease(&iface, &lease).is_ok() {
                            REAL_DHCP_ACQUIRED.store(true, Ordering::Release);
                            eprintln!(
                                "[net] background DHCPv4 lease acquired on {iface}: {}/{} gw={:?}",
                                lease.ip, lease.prefix_len, lease.gateway
                            );
                            break;
                        }
                    }
                }
                std::thread::sleep(BG_DHCP_POLL_INTERVAL);
            }
            DHCP_WATCHER_SPAWNED.store(false, Ordering::Release);
        });

    if spawn_res.is_err() {
        DHCP_WATCHER_SPAWNED.store(false, Ordering::Release);
    }
}

/// Bring up loopback (`127.0.0.1/8`), auto-detect the primary Ethernet interface (`eth0`, `end0`,
/// or `en*`), attempt a fast `< 75 ms` UDP DHCPv4 handshake, apply provisional QEMU fallback on
/// `eth0` if needed, initialize `/etc` network files, and arm the background carrier watcher.
pub fn bring_up_default_networking() -> Result<String, String> {
    let mut dns_for_etc: Vec<Ipv4Addr> = Vec::new();

    let (summary, should_watch_carrier) = run_rtnetlink(async {
        let (conn, handle, _) =
            new_connection().map_err(|e| format!("rtnetlink init failed: {e}"))?;
        tokio::spawn(conn);

        let mut links = handle.link().get().execute();
        let mut lo_idx: Option<u32> = None;
        let mut candidates: Vec<(String, u32)> = Vec::new();

        while let Some(link) = links
            .try_next()
            .await
            .map_err(|e| format!("rtnetlink link dump failed: {e}"))?
        {
            let name = link.attributes.iter().find_map(|attr| match attr {
                LinkAttribute::IfName(n) => Some(n.clone()),
                _ => None,
            });
            if let Some(n) = name {
                if n == "lo" {
                    lo_idx = Some(link.header.index);
                } else {
                    candidates.push((n, link.header.index));
                }
            }
        }

        let candidate_names: Vec<&str> = candidates.iter().map(|(n, _)| n.as_str()).collect();
        let primary_eth = select_primary_ethernet_name(&candidate_names).and_then(|chosen| {
            candidates
                .into_iter()
                .find(|(n, _)| *n == chosen)
        });

        let mut summary = Vec::new();
        let mut need_bg_watcher = false;
        let mut dns_servers: Vec<Ipv4Addr> = Vec::new();

        if let Some(lo) = lo_idx {
            ensure_link_up(&handle, lo).await?;
            ensure_ipv4_address(&handle, lo, Ipv4Addr::LOCALHOST, 8).await?;
            summary.push("lo=127.0.0.1/8 UP".to_string());
        } else {
            summary.push("lo=absent".to_string());
        }

        if let Some((iface_name, iface_idx)) = primary_eth {
            ensure_link_up(&handle, iface_idx).await?;
            if !link_has_ipv4(&handle, iface_idx).await? {
                match dhcp::request_dhcp_lease(&iface_name, BOOT_DHCP_TIMEOUT) {
                    Ok(lease) => {
                        ensure_ipv4_address(&handle, iface_idx, lease.ip, lease.prefix_len).await?;
                        if let Some(gw) = lease.gateway {
                            record_learned_gateway(&iface_name, gw);
                            ensure_default_route(&handle, iface_idx, gw).await?;
                        }
                        dns_servers = lease.dns_servers;
                        REAL_DHCP_ACQUIRED.store(true, Ordering::Release);
                        let gw_str = lease
                            .gateway
                            .map(|g| format!(" gw={g}"))
                            .unwrap_or_default();
                        summary.push(format!(
                            "{iface_name}={}/{}{gw_str} UP (dhcp)",
                            lease.ip, lease.prefix_len
                        ));
                    }
                    Err(_) => {
                        REAL_DHCP_ACQUIRED.store(false, Ordering::Release);
                        need_bg_watcher = true;
                        if iface_name == "eth0" {
                            ensure_ipv4_address(&handle, iface_idx, QEMU_FALLBACK_IP, 24).await?;
                            ensure_default_route(&handle, iface_idx, QEMU_FALLBACK_GW).await?;
                            dns_servers = vec![QEMU_FALLBACK_DNS];
                            summary.push(
                                "eth0=10.0.2.15/24 gw=10.0.2.2 UP (provisional)".to_string(),
                            );
                        } else {
                            summary.push(format!("{iface_name}=UP (awaiting carrier/DHCP)"));
                        }
                    }
                }
            } else {
                REAL_DHCP_ACQUIRED.store(true, Ordering::Release);
                summary.push(format!("{iface_name}=UP (existing IPv4 retained)"));
            }
        } else {
            summary.push("eth0=absent".to_string());
        }

        Ok((summary.join("; "), need_bg_watcher, dns_servers))
    })
    .map(|(s, watch, dns)| {
        dns_for_etc = dns;
        (s, watch)
    })?;

    ensure_etc_network_files(&dns_for_etc);
    if should_watch_carrier {
        spawn_background_dhcp_watcher();
    }

    Ok(summary)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicU64;

    static TEST_DIR_SEQ: AtomicU64 = AtomicU64::new(1);

    fn make_temp_root(tag: &str) -> std::path::PathBuf {
        let id = TEST_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "svc0-net-test-{tag}-{}-{id}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp root");
        dir
    }

    #[test]
    fn parses_proc_net_dev_counters() {
        let sample = "\
Inter-|   Receive                                                |  Transmit
 face |bytes    packets errs drop fifo frame compressed multicast|bytes    packets errs drop fifo colls carrier compressed
    lo:   12345     100    0    0    0     0          0         0    54321     100    0    0    0     0       0          0
  eth0: 9999999   12345    0    0    0     0          0         0  1111111    4321    0    0    0     0       0          0
";
        let parsed = parse_proc_net_dev(sample);
        assert_eq!(parsed.get("lo"), Some(&(12345, 54321)));
        assert_eq!(parsed.get("eth0"), Some(&(9999999, 1111111)));
    }

    #[test]
    fn parses_ipv4_cidr_strings() {
        assert_eq!(
            parse_ipv4_cidr("10.0.2.15/24").unwrap(),
            (Ipv4Addr::new(10, 0, 2, 15), 24)
        );
        assert!(parse_ipv4_cidr("10.0.2.15/33").is_err());
        assert!(parse_ipv4_cidr("10.0.2.15").is_err());
    }

    #[test]
    fn selects_primary_ethernet_in_priority_order() {
        assert_eq!(
            select_primary_ethernet_name(&["lo", "enp3s0", "end0", "eth0"]),
            Some("eth0".to_string())
        );
        assert_eq!(
            select_primary_ethernet_name(&["lo", "enp3s0", "end0"]),
            Some("end0".to_string())
        );
        assert_eq!(
            select_primary_ethernet_name(&["lo", "wlan0", "enp2s0", "eno1"]),
            Some("eno1".to_string())
        );
        assert_eq!(select_primary_ethernet_name(&["lo", "wlan0"]), None);
    }

    #[test]
    fn ensures_etc_network_files_with_nologin_and_dns_fallback() {
        let root = make_temp_root("etc-bootstrap");
        ensure_etc_network_files_at(&root, &[Ipv4Addr::new(10, 0, 2, 3)]).expect("bootstrap /etc");

        let resolv = fs::read_to_string(root.join("etc/resolv.conf")).expect("resolv.conf");
        assert_eq!(resolv, "nameserver 10.0.2.3\nnameserver 1.1.1.1\n");

        let hosts = fs::read_to_string(root.join("etc/hosts")).expect("hosts");
        assert!(hosts.contains("127.0.0.1 localhost svc0"));

        let passwd = fs::read_to_string(root.join("etc/passwd")).expect("passwd");
        assert!(passwd.contains("root:x:0:0:root:/root:/sbin/nologin"));
        assert!(passwd.contains("nobody:x:65534:65534:nobody:/nonexistent:/sbin/nologin"));
        assert!(!passwd.contains("/bin/sh"));

        let group = fs::read_to_string(root.join("etc/group")).expect("group");
        assert!(group.contains("root:x:0:"));
        assert!(group.contains("nobody:x:65534:"));

        // Read-only directory must fail cleanly in `_at` and never panic in public helper.
        let ro_root = make_temp_root("etc-readonly");
        fs::set_permissions(&ro_root, fs::Permissions::from_mode(0o555)).expect("chmod 0555");
        if !rustix::process::geteuid().is_root() {
            assert!(ensure_etc_network_files_at(&ro_root, &[]).is_err());
        }
        ensure_etc_network_files(&[Ipv4Addr::new(10, 0, 2, 3)]);
        let _ = fs::set_permissions(&ro_root, fs::Permissions::from_mode(0o755));
        let _ = fs::remove_dir_all(&ro_root);
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn lists_loopback_interface_on_host() {
        let ifaces = list_net_interfaces().expect("list interfaces");
        let lo = ifaces.iter().find(|i| i.name == "lo").expect("lo present");
        assert!(lo.loopback);
        assert!(lo.is_up);
        assert!(lo.ipv4_addrs.iter().any(|a| a.starts_with("127.0.0.1/")));
    }

    #[test]
    fn probe_detects_lost_up_state_or_missing_interface() {
        let err = probe_net_interface("nonexistent0", true).unwrap_err();
        assert!(err.contains("lost UP state"));
        assert!(probe_net_interface("nonexistent0", false).is_ok());
        assert!(probe_net_interface("lo", true).is_ok());
    }

    #[test]
    fn user_set_link_state_rejects_mtu_over_65535_while_apply_allows_kernel_mtu() {
        assert!(set_link_state("nonexistent0", true, Some(65536)).is_err());
        // apply_link_state accepts 65536 without hitting the 65535 request bound;
        // on nonexistent0 it must fail with an ioctl/ENODEV error, not an MTU bounds error.
        let err = apply_link_state("nonexistent0", true, Some(65536)).unwrap_err();
        assert!(err.contains("ioctl("), "unexpected error: {err}");
    }
}

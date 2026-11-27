//! Network interface enumeration, `ioctl` link control, `rtnetlink` setup, and rollback probes.

use std::collections::HashMap;
use std::ffi::CStr;
use std::fs;
use std::future::Future;
use std::net::{IpAddr, Ipv4Addr};
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
use std::path::Path;

use abi_contract::NetInterfaceInfo;
use futures::TryStreamExt;
use rtnetlink::packet_route::address::AddressAttribute;
use rtnetlink::packet_route::link::{LinkAttribute, LinkFlags, LinkMessage};
use rtnetlink::{new_connection, AddressMessageBuilder, RouteMessageBuilder};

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
            return Err(format!("MTU {new_mtu} out of valid kernel bounds (68..={})", i32::MAX));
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

    let restore_qemu_default_route =
        was_up && iface == "eth0" && ipv4_addrs.iter().any(|a| a.starts_with("10.0.2.15/"));

    if !ipv4_addrs.is_empty() || restore_qemu_default_route {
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
                req.execute()
                    .await
                    .map_err(|e| format!("rtnetlink restore addr {cidr} on {iface_owned} failed: {e}"))?;
            }

            if restore_qemu_default_route {
                let gw = Ipv4Addr::new(10, 0, 2, 2);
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
    let mut req = handle.address().add(index, IpAddr::V4(ip), prefix);
    *req.message_mut() = msg;
    match req.execute().await {
        Ok(()) => Ok(()),
        Err(e) if is_netlink_eexist(&e) => Ok(()),
        Err(e) => Err(format!("rtnetlink addr add {ip}/{prefix} failed: {e}")),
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

/// Bring up loopback (`127.0.0.1/8`) and configure QEMU user-net defaults on `eth0` (`10.0.2.15/24`,
/// gateway `10.0.2.2`) purely via `rtnetlink` when `eth0` exists without an IPv4 address.
pub fn bring_up_default_networking() -> Result<String, String> {
    run_rtnetlink(async {
        let (conn, handle, _) =
            new_connection().map_err(|e| format!("rtnetlink init failed: {e}"))?;
        tokio::spawn(conn);

        let mut links = handle.link().get().execute();
        let mut lo_idx: Option<u32> = None;
        let mut eth0_idx: Option<u32> = None;

        while let Some(link) = links
            .try_next()
            .await
            .map_err(|e| format!("rtnetlink link dump failed: {e}"))?
        {
            let name = link.attributes.iter().find_map(|attr| match attr {
                LinkAttribute::IfName(n) => Some(n.as_str()),
                _ => None,
            });
            match name {
                Some("lo") => lo_idx = Some(link.header.index),
                Some("eth0") => eth0_idx = Some(link.header.index),
                _ => {}
            }
        }

        let mut summary = Vec::new();

        if let Some(lo) = lo_idx {
            ensure_link_up(&handle, lo).await?;
            ensure_ipv4_address(&handle, lo, Ipv4Addr::LOCALHOST, 8).await?;
            summary.push("lo=127.0.0.1/8 UP".to_string());
        } else {
            summary.push("lo=absent".to_string());
        }

        if let Some(eth0) = eth0_idx {
            ensure_link_up(&handle, eth0).await?;
            if !link_has_ipv4(&handle, eth0).await? {
                let ip = Ipv4Addr::new(10, 0, 2, 15);
                let gw = Ipv4Addr::new(10, 0, 2, 2);
                ensure_ipv4_address(&handle, eth0, ip, 24).await?;

                let route_msg = RouteMessageBuilder::<Ipv4Addr>::new()
                    .destination_prefix(Ipv4Addr::UNSPECIFIED, 0)
                    .gateway(gw)
                    .output_interface(eth0)
                    .build();
                match handle.route().add(route_msg).execute().await {
                    Ok(()) => {}
                    Err(e) if is_netlink_eexist(&e) => {}
                    Err(e) => {
                        return Err(format!("rtnetlink default route via {gw} failed: {e}"));
                    }
                }
                summary.push("eth0=10.0.2.15/24 gw=10.0.2.2 UP".to_string());
            } else {
                summary.push("eth0=UP (existing IPv4 retained)".to_string());
            }
        } else {
            summary.push("eth0=absent".to_string());
        }

        Ok(summary.join("; "))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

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

//! Memory, disk, PSI, `/dev/kmsg`, hardware telemetry, cpufreq, sysctl, and reboot syscalls.

use std::collections::VecDeque;
use std::fs;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};

use abi_contract::{
    CpuGovernor, DiskStats, HardwareTelemetry, KmsgEntry, MemoryStats, PsiMetricWindow, PsiReport,
    RebootMode, MAX_KMSG_LINES,
};
use procfs::{Current, Meminfo};
use rustix::fs::{open, statvfs, Mode, OFlags, StatVfsMountFlags};
use rustix::io::{read as rustix_read, Errno};
use rustix::system::{reboot, RebootCommand};

const DEFAULT_KMSG_LINES: usize = 15;
const PSEUDO_FS_TYPES: &[&str] = &[
    "proc",
    "sysfs",
    "cgroup",
    "cgroup2",
    "devpts",
    "mqueue",
    "securityfs",
    "debugfs",
    "tracefs",
    "fusectl",
    "configfs",
    "pstore",
    "bpf",
    "binfmt_misc",
    "autofs",
    "nsfs",
    "hugetlbfs",
    "efivarfs",
    "ramfs",
];

// ---------------------------------------------------------------------------
// Memory & Disk Telemetry
// ---------------------------------------------------------------------------

pub fn get_memory_stats() -> Result<MemoryStats, String> {
    let mem = Meminfo::current().map_err(|e| format!("failed to parse /proc/meminfo: {e}"))?;
    // NOTE: `procfs::Meminfo` converts `/proc/meminfo` `kB` values into bytes (`* 1024`),
    // so divide by 1024 here to report true KiB matching `/proc/meminfo`.
    Ok(MemoryStats {
        total_kib: mem.mem_total / 1024,
        available_kib: mem.mem_available.unwrap_or(mem.mem_free) / 1024,
        free_kib: mem.mem_free / 1024,
        cached_kib: mem.cached / 1024,
        anon_pages_kib: mem.anon_pages.unwrap_or(0) / 1024,
        slab_kib: mem.slab / 1024,
    })
}

fn statvfs_to_disk_stats(
    mount_point: String,
    fs_type: String,
    ro_option: bool,
) -> Result<DiskStats, String> {
    let vfs = statvfs(mount_point.as_str())
        .map_err(|e| format!("statvfs({mount_point}) failed: {e}"))?;
    let block_size = if vfs.f_frsize > 0 {
        vfs.f_frsize
    } else {
        vfs.f_bsize
    };
    let total_bytes = vfs.f_blocks.saturating_mul(block_size);
    let free_bytes = vfs.f_bfree.saturating_mul(block_size);
    let available_bytes = vfs.f_bavail.saturating_mul(block_size);
    let used_bytes = total_bytes.saturating_sub(free_bytes);
    let read_only = ro_option || vfs.f_flag.contains(StatVfsMountFlags::RDONLY);

    Ok(DiskStats {
        mount_point,
        fs_type,
        total_bytes,
        available_bytes,
        used_bytes,
        read_only,
    })
}

pub fn get_disk_usage(path: Option<&str>) -> Result<Vec<DiskStats>, String> {
    let mounts = procfs::mounts().map_err(|e| format!("failed to read /proc/mounts: {e}"))?;

    if let Some(target) = path {
        let target_norm = if target.len() > 1 {
            target.trim_end_matches('/')
        } else {
            target
        };
        let best_mount = mounts
            .iter()
            .filter(|m| {
                m.fs_file == "/"
                    || target_norm == m.fs_file
                    || target_norm.starts_with(&format!("{}/", m.fs_file))
            })
            .max_by_key(|m| m.fs_file.len());

        let (fs_type, ro_opt) = best_mount
            .map(|m| (m.fs_vfstype.clone(), m.fs_mntops.contains_key("ro")))
            .unwrap_or_else(|| ("unknown".to_string(), false));

        return Ok(vec![statvfs_to_disk_stats(
            target.to_string(),
            fs_type,
            ro_opt,
        )?]);
    }

    let mut seen = std::collections::HashSet::new();
    let mut results = Vec::new();
    for m in mounts {
        if PSEUDO_FS_TYPES.contains(&m.fs_vfstype.as_str()) {
            continue;
        }
        if !seen.insert(m.fs_file.clone()) {
            continue;
        }
        let ro_opt = m.fs_mntops.contains_key("ro");
        if let Ok(stats) = statvfs_to_disk_stats(m.fs_file, m.fs_vfstype, ro_opt) {
            if stats.total_bytes > 0 || stats.mount_point == "/" {
                results.push(stats);
            }
        }
    }
    Ok(results)
}

// ---------------------------------------------------------------------------
// PSI Pressure
// ---------------------------------------------------------------------------

fn parse_psi_line_fields(line: &str) -> (f32, f32, u64) {
    let mut avg10 = 0.0_f32;
    let mut avg60 = 0.0_f32;
    let mut total_us = 0_u64;

    for token in line.split_whitespace().skip(1) {
        if let Some((k, v)) = token.split_once('=') {
            match k {
                "avg10" => avg10 = v.parse().unwrap_or(0.0),
                "avg60" => avg60 = v.parse().unwrap_or(0.0),
                "total" => total_us = v.parse().unwrap_or(0),
                _ => {}
            }
        }
    }
    (avg10, avg60, total_us)
}

/// Parse `/proc/pressure/{cpu,memory,io}` contents into a [`PsiMetricWindow`].
pub fn parse_psi_window(content: &str) -> Result<PsiMetricWindow, String> {
    let mut window = PsiMetricWindow {
        some_avg10: 0.0,
        some_avg60: 0.0,
        full_avg10: 0.0,
        full_avg60: 0.0,
        some_total_us: 0,
    };
    let mut saw_any = false;

    for line in content.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if trimmed.starts_with("some ") {
            let (a10, a60, total) = parse_psi_line_fields(trimmed);
            window.some_avg10 = a10;
            window.some_avg60 = a60;
            window.some_total_us = total;
            saw_any = true;
        } else if trimmed.starts_with("full ") {
            let (a10, a60, _) = parse_psi_line_fields(trimmed);
            window.full_avg10 = a10;
            window.full_avg60 = a60;
            saw_any = true;
        }
    }

    if !saw_any {
        return Err("no 'some' or 'full' PSI lines found".to_string());
    }
    Ok(window)
}

fn read_psi_file_or_zero(path: &str) -> Result<PsiMetricWindow, String> {
    match fs::read_to_string(path) {
        Ok(content) => parse_psi_window(&content).map_err(|e| format!("{path}: {e}")),
        Err(e) if e.kind() == ErrorKind::NotFound => Ok(PsiMetricWindow {
            some_avg10: 0.0,
            some_avg60: 0.0,
            full_avg10: 0.0,
            full_avg60: 0.0,
            some_total_us: 0,
        }),
        Err(e) => Err(format!("failed to read {path}: {e}")),
    }
}

pub fn get_psi_pressure() -> Result<PsiReport, String> {
    Ok(PsiReport {
        cpu: read_psi_file_or_zero("/proc/pressure/cpu")?,
        memory: read_psi_file_or_zero("/proc/pressure/memory")?,
        io: read_psi_file_or_zero("/proc/pressure/io")?,
    })
}

// ---------------------------------------------------------------------------
// Kernel Ring Buffer (/dev/kmsg)
// ---------------------------------------------------------------------------

/// Parse one `/dev/kmsg` record of the form `<prio>,<seq>,<ts_us>[,<flags>];<message>`.
pub fn parse_kmsg_record(record: &str) -> Result<KmsgEntry, String> {
    let (header, body) = record
        .split_once(';')
        .ok_or_else(|| "missing ';' separator in kmsg record".to_string())?;
    let mut parts = header.split(',');
    let prio: u64 = parts
        .next()
        .ok_or_else(|| "missing kmsg priority".to_string())?
        .trim()
        .parse()
        .map_err(|e| format!("invalid kmsg priority: {e}"))?;
    let seq: u64 = parts
        .next()
        .ok_or_else(|| "missing kmsg sequence".to_string())?
        .trim()
        .parse()
        .map_err(|e| format!("invalid kmsg sequence: {e}"))?;
    let timestamp_us: u64 = parts
        .next()
        .ok_or_else(|| "missing kmsg timestamp".to_string())?
        .trim()
        .parse()
        .map_err(|e| format!("invalid kmsg timestamp: {e}"))?;

    let message = body
        .lines()
        .next()
        .unwrap_or("")
        .trim_end_matches(&['\r', '\n'][..])
        .to_string();

    Ok(KmsgEntry {
        level: (prio & 7) as u8,
        seq,
        timestamp_us,
        message,
    })
}

pub fn read_kernel_logs(
    lines: Option<usize>,
    since_sec: Option<u32>,
) -> Result<Vec<KmsgEntry>, String> {
    let cap = lines.unwrap_or(DEFAULT_KMSG_LINES).min(MAX_KMSG_LINES);
    if cap == 0 {
        return Ok(Vec::new());
    }

    let now_us = fs::read_to_string("/proc/uptime")
        .ok()
        .and_then(|s| s.split_whitespace().next()?.parse::<f64>().ok())
        .map(|sec| (sec.max(0.0) * 1_000_000.0) as u64);

    let fd = open(
        "/dev/kmsg",
        OFlags::RDONLY | OFlags::NONBLOCK | OFlags::CLOEXEC,
        Mode::empty(),
    )
    .map_err(|e| format!("failed to open /dev/kmsg: {e}"))?;

    let mut all_recent: VecDeque<KmsgEntry> = VecDeque::with_capacity(256);
    let mut max_seen_us = 0_u64;
    let mut buf = [0u8; 8192];

    loop {
        match rustix_read(&fd, &mut buf) {
            Ok(0) => break,
            Ok(n) => {
                let raw = String::from_utf8_lossy(&buf[..n]);
                if let Ok(entry) = parse_kmsg_record(&raw) {
                    max_seen_us = max_seen_us.max(entry.timestamp_us);
                    if all_recent.len() == 512 {
                        all_recent.pop_front();
                    }
                    all_recent.push_back(entry);
                }
            }
            Err(Errno::AGAIN) => break,
            #[allow(unreachable_patterns)]
            Err(Errno::WOULDBLOCK) => break,
            Err(Errno::PIPE) | Err(Errno::INTR) => continue,
            Err(e) => return Err(format!("read(/dev/kmsg) failed: {e}")),
        }
    }

    let min_ts_us = since_sec.map(|sec| {
        let ref_us = now_us.unwrap_or(max_seen_us).max(max_seen_us);
        ref_us.saturating_sub(u64::from(sec).saturating_mul(1_000_000))
    });

    let mut filtered: Vec<KmsgEntry> = all_recent
        .into_iter()
        .filter(|e| min_ts_us.is_none_or(|min_u| e.timestamp_us >= min_u))
        .collect();
    if filtered.len() > cap {
        let skip = filtered.len() - cap;
        filtered.drain(0..skip);
    }
    Ok(filtered)
}

// ---------------------------------------------------------------------------
// Hardware Telemetry & Stage-2 SBC I2C INA3221 Rail Helper
// ---------------------------------------------------------------------------

/// Parse Linux cpulist strings like `"0-15"` or `"0-3,6,8-9"` into CPU counts.
pub fn parse_cpu_online_count(cpulist: &str) -> Option<u32> {
    let trimmed = cpulist.trim();
    if trimmed.is_empty() {
        return None;
    }
    let mut count = 0_u32;
    for part in trimmed.split(',') {
        let part = part.trim();
        if let Some((start, end)) = part.split_once('-') {
            let s: u32 = start.parse().ok()?;
            let e: u32 = end.parse().ok()?;
            if e < s {
                return None;
            }
            count = count.saturating_add(e - s + 1);
        } else {
            let _: u32 = part.parse().ok()?;
            count = count.saturating_add(1);
        }
    }
    Some(count)
}

#[cfg(feature = "stage2-hw")]
pub mod stage2_hw {
    //! Stage-2 custom ARM64 SBC hardware telemetry (`INA3221` I2C power rail monitor).

    use std::fs::OpenOptions;
    use std::os::fd::AsRawFd;

    const I2C_SLAVE: libc::Ioctl = 0x0703 as libc::Ioctl;
    const INA3221_ADDRS: &[u8] = &[0x40, 0x41];
    // Bus voltage registers for channels 1, 2, 3.
    const INA3221_BUS_V_REGS: [(u8, &str); 3] = [
        (0x02, "vdd_cpu_mv"),
        (0x04, "vdd_gpu_npu_mv"),
        (0x06, "vdd_ddr_io_mv"),
    ];

    /// Decode INA3221 bus-voltage register (bits [15:3], 8 mV/LSB).
    pub fn decode_ina3221_bus_mv(raw_be: [u8; 2]) -> i32 {
        let raw = i16::from_be_bytes(raw_be);
        i32::from(raw >> 3) * 8
    }

    /// Probe `/dev/i2c-{0..3}` for INA3221 rail monitors, returning `(label, millivolts)`.
    pub fn read_ina3221_rails() -> Vec<(String, i32)> {
        let mut rails = Vec::new();
        for bus in 0..=3 {
            let dev = format!("/dev/i2c-{bus}");
            let Ok(file) = OpenOptions::new().read(true).write(true).open(&dev) else {
                continue;
            };
            let fd = file.as_raw_fd();
            for &addr in INA3221_ADDRS {
                // SAFETY: `fd` is an open Linux i2c-dev file descriptor and `I2C_SLAVE` expects
                // a 7-bit I2C slave address cast to `c_ulong`.
                let rc = unsafe { libc::ioctl(fd, I2C_SLAVE, libc::c_ulong::from(addr)) };
                if rc < 0 {
                    continue;
                }
                for &(reg, label) in &INA3221_BUS_V_REGS {
                    let mut wr = [reg];
                    let mut rd = [0u8; 2];
                    // SAFETY: `fd` is valid and `wr`/`rd` point to initialized stack buffers.
                    let w = unsafe { libc::write(fd, wr.as_mut_ptr().cast(), 1) };
                    if w != 1 {
                        continue;
                    }
                    // SAFETY: `fd` is valid and `rd` is a 2-byte writable stack buffer.
                    let r = unsafe { libc::read(fd, rd.as_mut_ptr().cast(), 2) };
                    if r == 2 {
                        rails.push((
                            format!("i2c{bus}:0x{addr:02x}:{label}"),
                            decode_ina3221_bus_mv(rd),
                        ));
                    }
                }
            }
        }
        rails
    }
}

pub fn get_hardware_telemetry() -> Result<HardwareTelemetry, String> {
    let arch = std::env::consts::ARCH.to_string();

    let online_cpus = fs::read_to_string("/sys/devices/system/cpu/online")
        .ok()
        .and_then(|s| parse_cpu_online_count(&s))
        .unwrap_or_else(|| {
            std::thread::available_parallelism()
                .map(|n| n.get() as u32)
                .unwrap_or(1)
        });

    let scaling_governor =
        fs::read_to_string("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());

    let mut thermal_millicelsius = Vec::new();
    if let Ok(entries) = fs::read_dir("/sys/class/thermal") {
        let mut zones: Vec<_> = entries
            .filter_map(|e| e.ok())
            .filter(|e| {
                e.file_name()
                    .to_str()
                    .is_some_and(|n| n.starts_with("thermal_zone"))
            })
            .collect();
        zones.sort_by_key(|e| e.file_name());
        for zone in zones {
            let dir = zone.path();
            let Ok(temp_raw) = fs::read_to_string(dir.join("temp")) else {
                continue;
            };
            let Ok(temp_mc) = temp_raw.trim().parse::<i64>() else {
                continue;
            };
            let label = fs::read_to_string(dir.join("type"))
                .ok()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| zone.file_name().to_string_lossy().into_owned());
            thermal_millicelsius.push((label, temp_mc));
        }
    }

    #[cfg(feature = "stage2-hw")]
    let rail_millivolts = stage2_hw::read_ina3221_rails();
    #[cfg(not(feature = "stage2-hw"))]
    let rail_millivolts = Vec::new();

    Ok(HardwareTelemetry {
        arch,
        online_cpus,
        scaling_governor,
        thermal_millicelsius,
        rail_millivolts,
    })
}

// ---------------------------------------------------------------------------
// CPU Governor (Set / Snapshot / Restore)
// ---------------------------------------------------------------------------

fn cpufreq_governor_paths() -> Result<Vec<(u32, PathBuf)>, String> {
    let entries = fs::read_dir("/sys/devices/system/cpu")
        .map_err(|e| format!("failed to read /sys/devices/system/cpu: {e}"))?;
    let mut paths = Vec::new();
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(name_str) = name.to_str() else {
            continue;
        };
        let Some(id_str) = name_str.strip_prefix("cpu") else {
            continue;
        };
        let Ok(cpu_id) = id_str.parse::<u32>() else {
            continue;
        };
        let gov_path = entry.path().join("cpufreq/scaling_governor");
        if gov_path.exists() {
            paths.push((cpu_id, gov_path));
        }
    }
    paths.sort_by_key(|(id, _)| *id);
    if paths.is_empty() {
        return Err(
            "cpufreq sysfs not available on this platform (/sys/devices/system/cpu/cpu*/cpufreq/scaling_governor missing)"
                .to_string(),
        );
    }
    Ok(paths)
}

pub fn snapshot_cpu_governors() -> Result<Vec<(u32, String)>, String> {
    let paths = cpufreq_governor_paths()?;
    let mut prev = Vec::with_capacity(paths.len());
    for (cpu_id, path) in paths {
        let val = fs::read_to_string(&path)
            .map_err(|e| format!("failed to read {}: {e}", path.display()))?;
        prev.push((cpu_id, val.trim().to_string()));
    }
    Ok(prev)
}

pub fn set_cpu_governor(governor: CpuGovernor) -> Result<String, String> {
    let paths = cpufreq_governor_paths()?;
    let target = governor.as_sysfs_str();
    for (_, path) in &paths {
        fs::write(path, target)
            .map_err(|e| format!("failed to write '{}' to {}: {e}", target, path.display()))?;
    }
    Ok(format!(
        "set cpufreq scaling_governor={target} across {} CPU(s)",
        paths.len()
    ))
}

pub fn restore_cpu_governors(previous_governors: &[(u32, String)]) -> Result<String, String> {
    for (cpu_id, gov) in previous_governors {
        let path = PathBuf::from(format!(
            "/sys/devices/system/cpu/cpu{cpu_id}/cpufreq/scaling_governor"
        ));
        fs::write(&path, gov)
            .map_err(|e| format!("failed to restore {} to '{}': {e}", path.display(), gov))?;
    }
    Ok(format!(
        "restored cpufreq scaling_governor on {} CPU(s)",
        previous_governors.len()
    ))
}

pub fn probe_cpu_governor() -> Result<(), String> {
    let paths = cpufreq_governor_paths()?;
    for (_, path) in paths {
        let val = fs::read_to_string(&path)
            .map_err(|e| format!("cpufreq probe failed reading {}: {e}", path.display()))?;
        if val.trim().is_empty() {
            return Err(format!("cpufreq {} is empty", path.display()));
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Sysctl (Allowlisted Read / Write)
// ---------------------------------------------------------------------------

const DENIED_SYSCTLS: &[&str] = &[
    "vm.panic_on_oom",
    "vm.nr_hugepages",
    "vm.nr_overcommit_hugepages",
    "vm.nr_hugepages_mempolicy",
    "vm.oom_kill_allocating_task",
    "vm.overcommit_memory",
    "vm.overcommit_ratio",
    "vm.min_free_kbytes",
];

/// Validate sysctl key against the allowlist (`vm.`, `net.`, `kernel.printk`) and denylist,
/// mapping `.` -> `/` under `/proc/sys/`.
pub fn validate_sysctl_key(key: &str) -> Result<PathBuf, String> {
    if key.is_empty()
        || key.contains("..")
        || key.contains('/')
        || key.contains('\\')
        || !key
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '.' || c == '_' || c == '-')
    {
        return Err(format!("invalid sysctl key '{key}'"));
    }

    if DENIED_SYSCTLS.contains(&key) {
        return Err(format!(
            "denied hazardous sysctl key '{key}' (could panic or OOM host)"
        ));
    }

    let allowed =
        key.starts_with("vm.") || key.starts_with("net.") || key == "kernel.printk";
    if !allowed {
        return Err(format!(
            "disallowed sysctl key '{key}': only vm.*, net.*, and kernel.printk are permitted"
        ));
    }

    let rel = key.replace('.', "/");
    Ok(Path::new("/proc/sys").join(rel))
}

pub fn read_sysctl(key: &str) -> Result<String, String> {
    let path = validate_sysctl_key(key)?;
    let raw = fs::read_to_string(&path)
        .map_err(|e| format!("failed to read sysctl {key} ({}): {e}", path.display()))?;
    Ok(raw.trim().to_string())
}

pub fn write_sysctl(key: &str, value: &str) -> Result<String, String> {
    let path = validate_sysctl_key(key)?;
    let trimmed = value.trim();
    if trimmed.is_empty() {
        return Err(format!("empty value for sysctl '{key}'"));
    }
    fs::write(&path, format!("{trimmed}\n"))
        .map_err(|e| format!("failed to write sysctl {key} ({}): {e}", path.display()))?;
    Ok(format!("sysctl {key} = {trimmed}"))
}

// ---------------------------------------------------------------------------
// Reboot (PID 1 only)
// ---------------------------------------------------------------------------

pub fn system_reboot(mode: RebootMode) -> Result<String, String> {
    if std::process::id() != 1 {
        return Err(format!(
            "refusing reboot(2): current pid={} (only PID 1 may power off or restart)",
            std::process::id()
        ));
    }
    rustix::fs::sync();
    let cmd = match mode {
        RebootMode::PowerOff => RebootCommand::PowerOff,
        RebootMode::Restart => RebootCommand::Restart,
    };
    reboot(cmd).map_err(|e| format!("reboot({mode:?}) failed: {e}"))?;
    Ok(format!("reboot({mode:?}) initiated"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_psi_cpu_memory_io_samples() {
        let cpu_sample = "\
some avg10=1.25 avg60=0.50 avg300=0.10 total=123456
";
        let cpu = parse_psi_window(cpu_sample).expect("cpu psi");
        assert!((cpu.some_avg10 - 1.25).abs() < 1e-5);
        assert!((cpu.some_avg60 - 0.50).abs() < 1e-5);
        assert_eq!(cpu.full_avg10, 0.0);
        assert_eq!(cpu.some_total_us, 123456);

        let mem_sample = "\
some avg10=4.50 avg60=2.00 avg300=0.75 total=998877
full avg10=1.10 avg60=0.40 avg300=0.05 total=4455
";
        let mem = parse_psi_window(mem_sample).expect("mem psi");
        assert!((mem.some_avg10 - 4.50).abs() < 1e-5);
        assert!((mem.full_avg10 - 1.10).abs() < 1e-5);
        assert!((mem.full_avg60 - 0.40).abs() < 1e-5);
        assert_eq!(mem.some_total_us, 998877);

        assert!(parse_psi_window("").is_err());
    }

    #[test]
    fn parses_kmsg_records_with_flags_and_dict() {
        let rec = "6,12,345678,-;virtio_blk vda: 2816000 512-byte logical blocks\n SUBSYSTEM=block\n";
        let entry = parse_kmsg_record(rec).expect("kmsg parse");
        assert_eq!(entry.level, 6);
        assert_eq!(entry.seq, 12);
        assert_eq!(entry.timestamp_us, 345678);
        assert_eq!(entry.message, "virtio_blk vda: 2816000 512-byte logical blocks");

        // Priority 11 => level = 11 & 7 = 3 (KERN_ERR).
        let err_rec = "11,99,500000;oom-killer invoked\n";
        let err_entry = parse_kmsg_record(err_rec).expect("kmsg err parse");
        assert_eq!(err_entry.level, 3);
        assert_eq!(err_entry.seq, 99);
    }

    #[test]
    fn validates_sysctl_allowlist() {
        assert_eq!(
            validate_sysctl_key("vm.swappiness").unwrap(),
            PathBuf::from("/proc/sys/vm/swappiness")
        );
        assert_eq!(
            validate_sysctl_key("net.ipv4.ip_forward").unwrap(),
            PathBuf::from("/proc/sys/net/ipv4/ip_forward")
        );
        assert_eq!(
            validate_sysctl_key("kernel.printk").unwrap(),
            PathBuf::from("/proc/sys/kernel/printk")
        );

        assert!(validate_sysctl_key("kernel.core_pattern").is_err());
        assert!(validate_sysctl_key("kernel.modprobe").is_err());
        assert!(validate_sysctl_key("vm.panic_on_oom").is_err());
        assert!(validate_sysctl_key("vm.nr_hugepages").is_err());
        assert!(validate_sysctl_key("vm.nr_overcommit_hugepages").is_err());
        assert!(validate_sysctl_key("vm.overcommit_memory").is_err());
        assert!(validate_sysctl_key("vm.overcommit_ratio").is_err());
        assert!(validate_sysctl_key("vm.min_free_kbytes").is_err());
        assert!(validate_sysctl_key("vm..swappiness").is_err());
        assert!(validate_sysctl_key("vm/swappiness").is_err());
        assert!(validate_sysctl_key("").is_err());
    }

    #[test]
    fn parses_online_cpu_lists() {
        assert_eq!(parse_cpu_online_count("0-15\n"), Some(16));
        assert_eq!(parse_cpu_online_count("0"), Some(1));
        assert_eq!(parse_cpu_online_count("0-3,6,8-9\n"), Some(7));
        assert_eq!(parse_cpu_online_count("5-2"), None);
    }

    #[test]
    fn reboot_refused_when_not_pid_one() {
        if std::process::id() != 1 {
            let err = system_reboot(RebootMode::Restart).unwrap_err();
            assert!(err.contains("only PID 1"));
        }
    }

    #[test]
    fn reads_host_memory_and_disk_and_hw() {
        let mem = get_memory_stats().expect("meminfo");
        assert!(mem.total_kib > 0);
        let raw_meminfo = fs::read_to_string("/proc/meminfo").expect("read /proc/meminfo");
        let raw_total_kib: u64 = raw_meminfo
            .lines()
            .find_map(|line| {
                line.strip_prefix("MemTotal:")?
                    .split_whitespace()
                    .next()?
                    .parse()
                    .ok()
            })
            .expect("MemTotal line in /proc/meminfo");
        assert_eq!(mem.total_kib, raw_total_kib);

        let disks = get_disk_usage(Some("/")).expect("disk /");
        assert_eq!(disks.len(), 1);
        assert!(disks[0].total_bytes > 0);

        let hw = get_hardware_telemetry().expect("hw telemetry");
        assert!(hw.online_cpus >= 1);
        assert!(!hw.arch.is_empty());
    }

    #[cfg(feature = "stage2-hw")]
    #[test]
    fn decodes_ina3221_bus_voltage() {
        // 0x2710 >> 3 = 1250 * 8 mV = 10000 mV (10.0V)
        assert_eq!(stage2_hw::decode_ina3221_bus_mv([0x27, 0x10]), 10000);
        // 0x0FA0 >> 3 = 500 * 8 mV = 4000 mV (4.0V)
        assert_eq!(stage2_hw::decode_ina3221_bus_mv([0x0F, 0xA0]), 4000);
    }
}

//! Pure-Rust CPU, memory (`smaps_rollup`), and storage I/O microbenchmarks (`!bench`).
//!
//! Zero subprocesses, zero `/bin/sh`, zero C/C++ dependencies.

use std::collections::BTreeMap;
use std::fs::{self, File, OpenOptions};
use std::hint::black_box;
use std::io::{Read, Seek, SeekFrom, Write};
use std::os::fd::AsRawFd;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use abi_contract::{
    BlockDeviceIoStat, CoreCpuUsage, CpuBenchReport, DiskBenchReport, LatencyPercentilesUs,
    MemoryFootprintReport, ProcessMemoryDetail,
};

use crate::system_stats::{get_disk_usage, get_hardware_telemetry, get_memory_stats};

// ---------------------------------------------------------------------------
// Latency Percentile Math
// ---------------------------------------------------------------------------

/// Compute `min`, `p50`, `p95`, `p99`, and `max` from raw microsecond samples.
pub fn compute_percentiles_us(mut samples: Vec<u64>) -> LatencyPercentilesUs {
    if samples.is_empty() {
        return LatencyPercentilesUs {
            samples: 0,
            min_us: 0,
            p50_us: 0,
            p95_us: 0,
            p99_us: 0,
            max_us: 0,
        };
    }
    samples.sort_unstable();
    let n = samples.len();
    let pick = |pct: usize| -> u64 {
        let idx = ((n - 1) * pct) / 100;
        samples[idx]
    };
    LatencyPercentilesUs {
        samples: n,
        min_us: samples[0],
        p50_us: pick(50),
        p95_us: pick(95),
        p99_us: pick(99),
        max_us: samples[n - 1],
    }
}

// ---------------------------------------------------------------------------
// CPU Utilization (/proc/stat), Clocks, FP32 Dotprod & Tier-0 Syscall Latency
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RawCpuJiffies {
    pub user: u64,
    pub nice: u64,
    pub system: u64,
    pub idle: u64,
    pub iowait: u64,
    pub irq: u64,
    pub softirq: u64,
    pub steal: u64,
}

impl RawCpuJiffies {
    pub fn total(&self) -> u64 {
        self.user
            .saturating_add(self.nice)
            .saturating_add(self.system)
            .saturating_add(self.idle)
            .saturating_add(self.iowait)
            .saturating_add(self.irq)
            .saturating_add(self.softirq)
            .saturating_add(self.steal)
    }

    pub fn delta_percentages(&self, earlier: &Self) -> (f32, f32, f32, f32, f32) {
        let d_user = self
            .user
            .saturating_add(self.nice)
            .saturating_sub(earlier.user.saturating_add(earlier.nice));
        let d_sys = self.system.saturating_sub(earlier.system);
        let d_idle = self.idle.saturating_sub(earlier.idle);
        let d_iowait = self.iowait.saturating_sub(earlier.iowait);
        let d_irq = self
            .irq
            .saturating_add(self.softirq)
            .saturating_sub(earlier.irq.saturating_add(earlier.softirq));
        let d_steal = self.steal.saturating_sub(earlier.steal);
        let d_total = d_user + d_sys + d_idle + d_iowait + d_irq + d_steal;
        if d_total == 0 {
            return (0.0, 0.0, 0.0, 0.0, 0.0);
        }
        let scale = 100.0 / (d_total as f32);
        let d_busy = d_user + d_sys + d_irq + d_steal;
        (
            (d_busy as f32) * scale,
            (d_user as f32) * scale,
            (d_sys as f32) * scale,
            (d_iowait as f32) * scale,
            (d_irq as f32) * scale,
        )
    }
}

#[derive(Debug, Clone, Default)]
pub struct CpuStatSnapshot {
    pub aggregate: RawCpuJiffies,
    pub cores: BTreeMap<u32, RawCpuJiffies>,
}

/// Parse `/proc/stat` text into aggregate and per-core jiffy counters.
pub fn parse_proc_stat(content: &str) -> Result<CpuStatSnapshot, String> {
    let mut snap = CpuStatSnapshot::default();
    let mut saw_aggregate = false;

    for line in content.lines() {
        let mut parts = line.split_whitespace();
        let Some(tag) = parts.next() else {
            continue;
        };
        if !tag.starts_with("cpu") {
            continue;
        }
        let vals: Vec<u64> = parts.take(8).filter_map(|v| v.parse::<u64>().ok()).collect();
        if vals.len() < 4 {
            continue;
        }
        let j = RawCpuJiffies {
            user: vals[0],
            nice: vals[1],
            system: vals[2],
            idle: vals[3],
            iowait: vals.get(4).copied().unwrap_or(0),
            irq: vals.get(5).copied().unwrap_or(0),
            softirq: vals.get(6).copied().unwrap_or(0),
            steal: vals.get(7).copied().unwrap_or(0),
        };
        if tag == "cpu" {
            snap.aggregate = j;
            saw_aggregate = true;
        } else if let Some(id_str) = tag.strip_prefix("cpu") {
            if let Ok(cpu_id) = id_str.parse::<u32>() {
                snap.cores.insert(cpu_id, j);
            }
        }
    }

    if !saw_aggregate {
        return Err("missing aggregate 'cpu' line in /proc/stat".to_string());
    }
    Ok(snap)
}

pub fn read_proc_stat_snapshot() -> Result<CpuStatSnapshot, String> {
    let raw = fs::read_to_string("/proc/stat")
        .map_err(|e| format!("failed to read /proc/stat: {e}"))?;
    parse_proc_stat(&raw)
}

fn read_cpu_cur_freq_mhz(cpu_id: u32) -> Option<u32> {
    for leaf in ["scaling_cur_freq", "cpuinfo_cur_freq"] {
        let p = format!("/sys/devices/system/cpu/cpu{cpu_id}/cpufreq/{leaf}");
        if let Ok(raw) = fs::read_to_string(&p) {
            if let Ok(khz) = raw.trim().parse::<u64>() {
                if khz > 0 {
                    return Some((khz / 1000) as u32);
                }
            }
        }
    }
    None
}

/// Compute aggregate busy %, iowait %, and per-core usage between two `/proc/stat` snapshots.
pub fn compute_cpu_usage_delta(
    before: &CpuStatSnapshot,
    after: &CpuStatSnapshot,
) -> (f32, f32, Vec<CoreCpuUsage>) {
    let (busy_pct, _, _, iowait_pct, _) = after.aggregate.delta_percentages(&before.aggregate);
    let mut cores = Vec::with_capacity(after.cores.len());
    for (&cpu_id, cur) in &after.cores {
        let prev = before.cores.get(&cpu_id).copied().unwrap_or_default();
        let (c_busy, c_user, c_sys, c_iowait, c_irq) = cur.delta_percentages(&prev);
        cores.push(CoreCpuUsage {
            cpu_id,
            busy_pct: c_busy,
            user_pct: c_user,
            sys_pct: c_sys,
            iowait_pct: c_iowait,
            irq_pct: c_irq,
            cur_freq_mhz: read_cpu_cur_freq_mhz(cpu_id),
        });
    }
    (busy_pct, iowait_pct, cores)
}

/// Read thermal zones in degrees Celsius (`millicelsius / 1000.0`).
pub fn read_thermals_celsius() -> Vec<(String, f32)> {
    match get_hardware_telemetry() {
        Ok(hw) => hw
            .thermal_millicelsius
            .into_iter()
            .map(|(lbl, mc)| (lbl, (mc as f32) / 1000.0))
            .collect(),
        Err(_) => Vec::new(),
    }
}

/// Single-core FP32 dot-product reference microbenchmark (`MFLOP/s`).
pub fn measure_single_core_f32_dot_mflops() -> f32 {
    const DIM: usize = 256;
    const ITERS: usize = 16_384;
    let a: Vec<f32> = (0..DIM).map(|i| ((i as f32) * 0.0137).sin()).collect();
    let b: Vec<f32> = (0..DIM).map(|i| ((i as f32) * 0.0293).cos()).collect();

    let t0 = Instant::now();
    let mut acc_total = 0.0f32;
    for step in 0..ITERS {
        let a_ref = black_box(a.as_slice());
        let b_ref = black_box(b.as_slice());
        let mut s0 = 0.0f32;
        let mut s1 = 0.0f32;
        let mut s2 = 0.0f32;
        let mut s3 = 0.0f32;
        let mut idx = 0;
        while idx < DIM {
            s0 += a_ref[idx] * b_ref[idx];
            s1 += a_ref[idx + 1] * b_ref[idx + 1];
            s2 += a_ref[idx + 2] * b_ref[idx + 2];
            s3 += a_ref[idx + 3] * b_ref[idx + 3];
            idx += 4;
        }
        acc_total += (s0 + s1) + (s2 + s3) + (step as f32) * 1e-7;
    }
    black_box(acc_total);
    let secs = t0.elapsed().as_secs_f64();
    if secs <= 0.0 {
        return 0.0;
    }
    // 2 FLOPs (mul + add) per element across DIM * ITERS
    let total_flops = (DIM as f64) * (ITERS as f64) * 2.0;
    ((total_flops / 1_000_000.0) / secs) as f32
}

/// Measure in-process Tier-0 `/proc/meminfo` syscall latency across `samples` iterations.
pub fn measure_tier0_syscall_latency(samples: usize) -> LatencyPercentilesUs {
    let count = samples.clamp(16, 2000);
    let mut timings = Vec::with_capacity(count);
    for _ in 0..count {
        let t0 = Instant::now();
        let _ = black_box(get_memory_stats());
        timings.push(t0.elapsed().as_micros() as u64);
    }
    compute_percentiles_us(timings)
}

/// Execute the baseline CPU benchmark (`idle` window + FP32 dotprod + Tier-0 syscall latency).
pub fn run_cpu_benchmark(idle_window: Duration, syscall_samples: usize) -> Result<CpuBenchReport, String> {
    let hw = get_hardware_telemetry()?;
    let thermal_before = hw
        .thermal_millicelsius
        .iter()
        .map(|(k, v)| (k.clone(), (*v as f32) / 1000.0))
        .collect();

    let snap_a = read_proc_stat_snapshot()?;
    std::thread::sleep(idle_window);
    let snap_b = read_proc_stat_snapshot()?;
    let (idle_total_busy_pct, idle_iowait_pct, per_core_idle) =
        compute_cpu_usage_delta(&snap_a, &snap_b);

    let single_core_f32_dot_mflops = measure_single_core_f32_dot_mflops();
    let tier0_idle_latency = measure_tier0_syscall_latency(syscall_samples);
    let thermal_after = read_thermals_celsius();

    Ok(CpuBenchReport {
        arch: hw.arch,
        online_cpus: hw.online_cpus,
        scaling_governor: hw.scaling_governor,
        thermal_celsius_before: thermal_before,
        thermal_celsius_after: thermal_after,
        idle_total_busy_pct,
        idle_iowait_pct,
        per_core_idle,
        single_core_f32_dot_mflops,
        tier0_idle_latency,
        tier0_under_llm_load_latency: None,
        non_llm_cores_busy_under_load_pct: None,
    })
}

// ---------------------------------------------------------------------------
// Per-Process & System Memory Footprint (/proc/<pid>/{status,smaps_rollup})
// ---------------------------------------------------------------------------

fn parse_kib_field(content: &str, prefix: &str) -> Option<u64> {
    content
        .lines()
        .find_map(|line| line.strip_prefix(prefix)?.split_whitespace().next()?.parse::<u64>().ok())
}

/// Parse `/proc/<pid>/smaps_rollup` returning `(pss_kib, private_dirty_kib)`.
pub fn parse_smaps_rollup(content: &str) -> (u64, u64) {
    let pss = parse_kib_field(content, "Pss:").unwrap_or(0);
    let priv_dirty = parse_kib_field(content, "Private_Dirty:").unwrap_or(0);
    (pss, priv_dirty)
}

fn raw_sched_policy_name(tid_or_pid: i32) -> String {
    // SAFETY: Direct `SYS_sched_getscheduler` Linux syscall avoids musl's stubbed `ENOSYS`
    // libc wrapper and performs a read-only policy lookup on `tid_or_pid`.
    let pol = unsafe { libc::syscall(libc::SYS_sched_getscheduler, tid_or_pid) };
    if pol < 0 {
        return "unknown".to_string();
    }
    match pol as libc::c_int {
        libc::SCHED_OTHER => "SCHED_OTHER".to_string(),
        libc::SCHED_IDLE => "SCHED_IDLE".to_string(),
        libc::SCHED_BATCH => "SCHED_BATCH".to_string(),
        libc::SCHED_FIFO => "SCHED_FIFO".to_string(),
        libc::SCHED_RR => "SCHED_RR".to_string(),
        other => format!("policy({other})"),
    }
}

/// Inspect scheduling policy and `Cpus_allowed_list` of `pid` (preferring the compute thread
/// `gemma-infer` inside `/proc/<pid>/task/*` when inspecting `gemma-worker`).
fn resolve_effective_sched_and_cpus(pid: u32, fallback_cpus: String) -> (String, String) {
    let task_dir = format!("/proc/{pid}/task");
    if let Ok(entries) = fs::read_dir(&task_dir) {
        for entry in entries.flatten() {
            let Ok(tid) = entry.file_name().to_string_lossy().parse::<i32>() else {
                continue;
            };
            let Ok(comm) = fs::read_to_string(entry.path().join("comm")) else {
                continue;
            };
            if comm.trim() == "gemma-infer" {
                let cpus = fs::read_to_string(entry.path().join("status"))
                    .ok()
                    .and_then(|st| {
                        st.lines()
                            .find_map(|l| l.strip_prefix("Cpus_allowed_list:")?.split_whitespace().next())
                            .map(str::to_string)
                    })
                    .unwrap_or_else(|| fallback_cpus.clone());
                return (raw_sched_policy_name(tid), cpus);
            }
        }
    }
    let pol = i32::try_from(pid)
        .map(raw_sched_policy_name)
        .unwrap_or_else(|_| "unknown".to_string());
    (pol, fallback_cpus)
}

/// Inspect a single process's `RssAnon`, `RssFile`, `Pss`, `VmHWM`, `Seccomp`, and scheduler state.
pub fn inspect_process_memory(pid: u32) -> Option<ProcessMemoryDetail> {
    let base = format!("/proc/{pid}");
    let status = fs::read_to_string(format!("{base}/status")).ok()?;
    let stat_raw = fs::read_to_string(format!("{base}/stat")).ok()?;

    let open_paren = stat_raw.find('(')?;
    let close_paren = stat_raw.rfind(')')?;
    let name = stat_raw[open_paren + 1..close_paren].to_string();
    let after_comm: Vec<&str> = stat_raw[close_paren + 1..].split_whitespace().collect();
    let state = after_comm
        .first()
        .and_then(|s| s.chars().next())
        .unwrap_or('?');
    let ppid = after_comm
        .get(1)
        .and_then(|s| s.parse::<u32>().ok())
        .unwrap_or(0);

    let threads = status
        .lines()
        .find_map(|l| l.strip_prefix("Threads:")?.split_whitespace().next()?.parse::<u32>().ok())
        .unwrap_or(1);

    let rss_kib = parse_kib_field(&status, "VmRSS:").unwrap_or(0);
    let rss_anon_kib = parse_kib_field(&status, "RssAnon:").unwrap_or(0);
    let rss_file_kib = parse_kib_field(&status, "RssFile:").unwrap_or(0);
    let vm_hwm_kib = parse_kib_field(&status, "VmHWM:").unwrap_or(rss_kib);

    let seccomp_mode = status
        .lines()
        .find_map(|l| l.strip_prefix("Seccomp:")?.split_whitespace().next()?.parse::<u8>().ok())
        .unwrap_or(0);

    let fallback_cpus = status
        .lines()
        .find_map(|l| l.strip_prefix("Cpus_allowed_list:")?.split_whitespace().next())
        .unwrap_or("all")
        .to_string();
    let (sched_policy, cpus_allowed) = resolve_effective_sched_and_cpus(pid, fallback_cpus);

    let (pss_kib, private_dirty_kib) = match fs::read_to_string(format!("{base}/smaps_rollup")) {
        Ok(smaps) => {
            let (pss, pd) = parse_smaps_rollup(&smaps);
            (if pss > 0 { pss } else { rss_kib }, pd)
        }
        Err(_) => (rss_kib, rss_anon_kib),
    };

    let oom_score_adj = fs::read_to_string(format!("{base}/oom_score_adj"))
        .ok()
        .and_then(|s| s.trim().parse::<i32>().ok())
        .unwrap_or(0);

    Some(ProcessMemoryDetail {
        pid,
        ppid,
        name,
        state,
        threads,
        rss_kib,
        rss_anon_kib,
        rss_file_kib,
        pss_kib,
        private_dirty_kib,
        vm_hwm_kib,
        oom_score_adj,
        seccomp_mode,
        cpus_allowed,
        sched_policy,
    })
}

/// Find a live `gemma-worker` PID by scanning `/proc/*/comm` if not explicitly provided.
pub fn find_gemma_worker_pid() -> Option<u32> {
    let entries = fs::read_dir("/proc").ok()?;
    for entry in entries.flatten() {
        let Ok(pid) = entry.file_name().to_string_lossy().parse::<u32>() else {
            continue;
        };
        if let Ok(comm) = fs::read_to_string(entry.path().join("comm")) {
            if comm.trim() == "gemma-worker" {
                return Some(pid);
            }
        }
    }
    None
}

/// Collect system-wide `/proc/meminfo` + per-subsystem (`PID 1`, `gemma-worker`, supervised services)
/// memory footprints.
pub fn collect_memory_footprint(
    worker_pid: Option<u32>,
    service_pids: &[u32],
) -> Result<MemoryFootprintReport, String> {
    let system = get_memory_stats()?;
    let raw_meminfo = fs::read_to_string("/proc/meminfo").unwrap_or_default();
    let page_tables_kib = parse_kib_field(&raw_meminfo, "PageTables:").unwrap_or(0);
    let kernel_stack_kib = parse_kib_field(&raw_meminfo, "KernelStack:").unwrap_or(0);

    let pid1 = inspect_process_memory(1).or_else(|| inspect_process_memory(std::process::id()));
    let resolved_worker = worker_pid.or_else(find_gemma_worker_pid);
    let gemma_worker = resolved_worker.and_then(inspect_process_memory);
    let llm_page_cache_kib = gemma_worker.as_ref().map(|w| w.rss_file_kib);

    let mut services = Vec::with_capacity(service_pids.len());
    for &spid in service_pids {
        if let Some(detail) = inspect_process_memory(spid) {
            services.push(detail);
        }
    }

    Ok(MemoryFootprintReport {
        system,
        page_tables_kib,
        kernel_stack_kib,
        pid1,
        gemma_worker,
        services,
        unloaded_system_anon_kib: None,
        unloaded_worker_rss_anon_kib: None,
        llm_heap_delta_kib: None,
        llm_page_cache_kib,
        post_infer_worker_rss_anon_kib: None,
        post_infer_worker_rss_file_kib: None,
    })
}

// ---------------------------------------------------------------------------
// Storage Capacity, /proc/diskstats & Safe Bounded I/O Microbenchmark
// ---------------------------------------------------------------------------

struct TempBenchFile(PathBuf);

impl Drop for TempBenchFile {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

fn is_relevant_block_device(name: &str) -> bool {
    name.starts_with("vd")
        || name.starts_with("mmcblk")
        || name.starts_with("nvme")
        || name.starts_with("sd")
}

/// Parse `/proc/diskstats` into KiB read/written and I/O busy ticks for physical/virtio devices.
pub fn parse_proc_diskstats(content: &str) -> Vec<BlockDeviceIoStat> {
    let mut out = Vec::new();
    for line in content.lines() {
        let cols: Vec<&str> = line.split_whitespace().collect();
        // /proc/diskstats columns: 0=major 1=minor 2=name 3=rd_ios 4=rd_merges 5=rd_sectors(512B)
        // 6=rd_ticks 7=wr_ios 8=wr_merges 9=wr_sectors(512B) 10=wr_ticks 11=in_flight 12=io_ticks(ms)
        if cols.len() < 13 {
            continue;
        }
        let name = cols[2];
        if !is_relevant_block_device(name) {
            continue;
        }
        let rd_sectors = cols[5].parse::<u64>().unwrap_or(0);
        let wr_sectors = cols[9].parse::<u64>().unwrap_or(0);
        let io_ticks_ms = cols[12].parse::<u64>().unwrap_or(0);
        if rd_sectors == 0 && wr_sectors == 0 {
            continue;
        }
        out.push(BlockDeviceIoStat {
            name: name.to_string(),
            read_kib: rd_sectors / 2,
            write_kib: wr_sectors / 2,
            io_ticks_ms,
        });
    }
    out
}

pub fn read_block_device_stats() -> Vec<BlockDeviceIoStat> {
    fs::read_to_string("/proc/diskstats")
        .map(|s| parse_proc_diskstats(&s))
        .unwrap_or_default()
}

/// Sum read KiB across top-level block devices (`vda`/`vdb`, `mmcblk0`, `nvme0n1`, `sda`) without
/// double-counting partition sub-entries (`mmcblk0p2`, `nvme0n1p2`, `sda2`).
pub fn total_whole_disk_read_kib(stats: &[BlockDeviceIoStat]) -> u64 {
    stats
        .iter()
        .filter(|d| {
            let n = d.name.as_str();
            if n.starts_with("mmcblk") || n.starts_with("nvme") {
                !n.contains('p')
            } else if n.starts_with("vd") || n.starts_with("sd") {
                !n.chars().last().is_some_and(|c| c.is_ascii_digit())
            } else {
                false
            }
        })
        .map(|d| d.read_kib)
        .sum()
}

fn is_data_mounted_writable() -> bool {
    let Ok(mounts) = procfs::mounts() else {
        return false;
    };
    mounts
        .iter()
        .any(|m| m.fs_file == "/data" && !m.fs_mntops.contains_key("ro"))
}

fn drop_file_page_cache(file: &File) {
    // SAFETY: `file.as_raw_fd()` is a valid open file descriptor; `POSIX_FADV_DONTNEED` hints the
    // kernel to evict clean page-cache pages for this file only without mutating data.
    unsafe {
        let _ = libc::posix_fadvise(file.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED);
    }
}

fn measure_model_seq_read_mib_s(path: &Path, max_mib: usize) -> Option<f32> {
    if !path.exists() {
        return None;
    }
    let file = File::open(path).ok()?;
    let len = file.metadata().ok()?.len();
    if len < 256 * 1024 {
        return None;
    }
    // Note: Do NOT evict `/models/model.gguf` from page cache if `gemma-worker` has it mapped,
    // unless cold read is naturally occurring; read up to `max_mib` sequentially from the end
    // of the GGUF file (less likely to be hot header pages) to gauge storage/cache bandwidth.
    let target_bytes = ((max_mib.clamp(4, 64) as u64) * 1024 * 1024).min(len);
    let mut reader = file;
    let start_offset = len.saturating_sub(target_bytes);
    reader.seek(SeekFrom::Start(start_offset)).ok()?;

    let mut buf = vec![0u8; 256 * 1024];
    let mut remaining = target_bytes as usize;
    let t0 = Instant::now();
    let mut total_read = 0usize;
    while remaining > 0 {
        let chunk = remaining.min(buf.len());
        match reader.read(&mut buf[..chunk]) {
            Ok(0) => break,
            Ok(n) => {
                black_box(buf[0]);
                total_read += n;
                remaining -= n;
            }
            Err(_) => break,
        }
    }
    let secs = t0.elapsed().as_secs_f64();
    if total_read == 0 || secs <= 0.0 {
        return None;
    }
    Some(((total_read as f64) / (1024.0 * 1024.0) / secs) as f32)
}

/// Run bounded sequential write+`fsync`, cache-evicted sequential read, and 4 KiB `fsync` latency
/// on `target_dir` (defaults to `/data` when mounted rw).
pub fn run_disk_benchmark_in_dir(
    target_dir: Option<&Path>,
    disk_mib: usize,
    model_path: &Path,
) -> Result<DiskBenchReport, String> {
    let mounts = get_disk_usage(None)?;
    let size_mib = disk_mib.clamp(1, 64);
    let model_seq_read_mib_s = measure_model_seq_read_mib_s(model_path, size_mib.max(16));

    let bench_dir = match target_dir {
        Some(d) => Some(d.to_path_buf()),
        None if is_data_mounted_writable() => Some(PathBuf::from("/data")),
        None => None,
    };

    let Some(dir) = bench_dir else {
        return Ok(DiskBenchReport {
            mounts,
            block_devices: read_block_device_stats(),
            data_bench_path: None,
            data_bench_mib: size_mib,
            seq_write_mib_s: None,
            seq_read_mib_s: None,
            fsync_4k_latency: None,
            model_seq_read_mib_s,
            skipped_reason: Some(
                "/data writable ext4 partition is not mounted; skipped write microbenchmark"
                    .to_string(),
            ),
        });
    };

    // Check free space on target directory (`>= size_mib + 16 MiB` safety margin).
    if let Ok(stats) = get_disk_usage(dir.to_str()) {
        if let Some(st) = stats.first() {
            let needed = ((size_mib as u64) + 16) * 1024 * 1024;
            if st.read_only || st.available_bytes < needed {
                return Ok(DiskBenchReport {
                    mounts,
                    block_devices: read_block_device_stats(),
                    data_bench_path: Some(dir.display().to_string()),
                    data_bench_mib: size_mib,
                    seq_write_mib_s: None,
                    seq_read_mib_s: None,
                    fsync_4k_latency: None,
                    model_seq_read_mib_s,
                    skipped_reason: Some(format!(
                        "insufficient writable space on {} ({} MiB available)",
                        dir.display(),
                        st.available_bytes / (1024 * 1024)
                    )),
                });
            }
        }
    }

    let tmp_path = dir.join(format!(".svc0-bench-{}.tmp", std::process::id()));
    let _cleanup = TempBenchFile(tmp_path.clone());

    // Deterministic pseudo-random 256 KiB pattern buffer (incompressible so filesystems/controllers cannot elide blocks).
    let chunk_size = 256 * 1024;
    let mut pattern = vec![0u8; chunk_size];
    let mut seed: u64 = 0x9E37_79B9_7F4A_7C15;
    for slot in pattern.chunks_exact_mut(8) {
        seed ^= seed >> 12;
        seed ^= seed << 25;
        seed ^= seed >> 27;
        let val = seed.wrapping_mul(0x2545_F491_4F6C_DD1D);
        slot.copy_from_slice(&val.to_le_bytes());
    }

    let total_bytes = size_mib * 1024 * 1024;
    let chunks = total_bytes / chunk_size;

    // 1. Sequential write + fsync
    let seq_write_mib_s = {
        let mut f = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(&tmp_path)
            .map_err(|e| format!("failed to open {}: {e}", tmp_path.display()))?;
        let t0 = Instant::now();
        for c in 0..chunks {
            pattern[0] = c as u8;
            f.write_all(&pattern)
                .map_err(|e| format!("bench write failed: {e}"))?;
        }
        f.sync_all()
            .map_err(|e| format!("bench fsync failed: {e}"))?;
        let secs = t0.elapsed().as_secs_f64();
        drop_file_page_cache(&f);
        if secs > 0.0 {
            Some(((size_mib as f64) / secs) as f32)
        } else {
            None
        }
    };

    // 2. Cache-evicted sequential read
    let seq_read_mib_s = {
        let mut f = File::open(&tmp_path)
            .map_err(|e| format!("failed to reopen {} for read: {e}", tmp_path.display()))?;
        drop_file_page_cache(&f);
        let mut rbuf = vec![0u8; chunk_size];
        let mut read_total = 0usize;
        let t0 = Instant::now();
        loop {
            match f.read(&mut rbuf) {
                Ok(0) => break,
                Ok(n) => {
                    black_box(rbuf[0]);
                    read_total += n;
                }
                Err(e) => return Err(format!("bench read failed: {e}")),
            }
        }
        let secs = t0.elapsed().as_secs_f64();
        drop_file_page_cache(&f);
        if read_total > 0 && secs > 0.0 {
            Some(((read_total as f64) / (1024.0 * 1024.0) / secs) as f32)
        } else {
            None
        }
    };

    // 3. 32x 4 KiB random-offset overwrite + fdatasync latency (models pkgdb / service spec commits)
    let fsync_4k_latency = {
        let mut f = OpenOptions::new()
            .read(true)
            .write(true)
            .open(&tmp_path)
            .map_err(|e| format!("failed to open {} for 4K fsync test: {e}", tmp_path.display()))?;
        let blocks_4k = (total_bytes / 4096).max(1);
        let probes = 32usize;
        let mut lat_us = Vec::with_capacity(probes);
        let mut page = [0xA5u8; 4096];
        for i in 0..probes {
            let blk_idx = (i.wrapping_mul(7919)) % blocks_4k;
            let offset = (blk_idx * 4096) as u64;
            page[0] = i as u8;
            f.seek(SeekFrom::Start(offset))
                .map_err(|e| format!("bench seek failed: {e}"))?;
            let t0 = Instant::now();
            f.write_all(&page)
                .map_err(|e| format!("bench 4K write failed: {e}"))?;
            f.sync_data()
                .map_err(|e| format!("bench 4K sync_data failed: {e}"))?;
            lat_us.push(t0.elapsed().as_micros() as u64);
        }
        Some(compute_percentiles_us(lat_us))
    };

    Ok(DiskBenchReport {
        mounts,
        block_devices: read_block_device_stats(),
        data_bench_path: Some(tmp_path.display().to_string()),
        data_bench_mib: size_mib,
        seq_write_mib_s,
        seq_read_mib_s,
        fsync_4k_latency,
        model_seq_read_mib_s,
        skipped_reason: None,
    })
}

/// Default storage benchmark targeting `/data` (if writable) and `/models/model.gguf`.
pub fn run_disk_benchmark(disk_mib: usize) -> Result<DiskBenchReport, String> {
    run_disk_benchmark_in_dir(None, disk_mib, Path::new("/models/model.gguf"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_proc_stat_and_computes_delta_accurately() {
        let t0 = "\
cpu  1000 0 500 8000 500 0 0 0 0 0
cpu0 600 0 300 4000 100 0 0 0 0 0
cpu1 400 0 200 4000 400 0 0 0 0 0
ctxt 123456
";
        let t1 = "\
cpu  1150 0 550 8200 600 0 0 0 0 0
cpu0 750 0 350 4100 100 0 0 0 0 0
cpu1 400 0 200 4100 500 0 0 0 0 0
ctxt 124000
";
        let s0 = parse_proc_stat(t0).expect("s0");
        let s1 = parse_proc_stat(t1).expect("s1");
        let (busy, iowait, cores) = compute_cpu_usage_delta(&s0, &s1);
        // Aggregate delta: user=+150, sys=+50, idle=+200, iowait=+100 => total=500, busy=200 (40%), iowait=100 (20%)
        assert!((busy - 40.0).abs() < 0.01, "busy={busy}");
        assert!((iowait - 20.0).abs() < 0.01, "iowait={iowait}");
        assert_eq!(cores.len(), 2);
        // cpu0 delta: user=+150, sys=+50, idle=+100, iowait=0 => total=300, busy=200 (66.67%)
        assert!((cores[0].busy_pct - 66.6667).abs() < 0.05);
        // cpu1 delta: user=0, sys=0, idle=+100, iowait=+100 => total=200, busy=0%, iowait=50%
        assert!((cores[1].busy_pct - 0.0).abs() < 0.01);
        assert!((cores[1].iowait_pct - 50.0).abs() < 0.01);
    }

    #[test]
    fn parses_smaps_rollup_and_diskstats() {
        let smaps = "\
555555554000-7ffffffff000 ---p 00000000 00:00 0                          [rollup]
Rss:               12800 kB
Pss:                9420 kB
Shared_Clean:       4000 kB
Private_Dirty:      7200 kB
";
        assert_eq!(parse_smaps_rollup(smaps), (9420, 7200));

        let diskstats = "\
 254       0 vda 120 0 40960 55 0 0 0 0 0 42 55
 179       0 mmcblk0 500 10 100000 200 100 5 20000 90 0 180 290
 179       2 mmcblk0p2 400 0 80000 150 0 0 0 0 0 120 150
   7       0 loop0 10 0 200 1 0 0 0 0 0 1 1
";
        let parsed = parse_proc_diskstats(diskstats);
        assert_eq!(parsed.len(), 3);
        assert_eq!(parsed[0].name, "vda");
        assert_eq!(parsed[0].read_kib, 20480);
        assert_eq!(parsed[1].name, "mmcblk0");
        assert_eq!(parsed[1].write_kib, 10000);
        // Whole disk sum excludes mmcblk0p2 so reads aren't double-counted
        assert_eq!(total_whole_disk_read_kib(&parsed), 20480 + 50000);
    }

    #[test]
    fn inspects_live_self_process_and_runs_temp_disk_bench() {
        let me = std::process::id();
        let proc_mem = inspect_process_memory(me).expect("inspect current process");
        assert_eq!(proc_mem.pid, me);
        assert!(proc_mem.rss_kib > 0);

        let f32_mflops = measure_single_core_f32_dot_mflops();
        assert!(f32_mflops > 1.0, "expected positive MFLOP/s, got {f32_mflops}");

        let tmp_dir = std::env::temp_dir().join(format!("svc0-disk-bench-test-{me}"));
        let _ = fs::create_dir_all(&tmp_dir);
        let dsk = run_disk_benchmark_in_dir(Some(&tmp_dir), 1, Path::new("/nonexistent.gguf"))
            .expect("temp disk bench");
        assert!(dsk.seq_write_mib_s.unwrap_or(0.0) > 0.0);
        assert!(dsk.seq_read_mib_s.unwrap_or(0.0) > 0.0);
        assert_eq!(dsk.fsync_4k_latency.as_ref().unwrap().samples, 32);
        // Verify TempBenchFile cleaned up its temporary file
        let bench_file = PathBuf::from(dsk.data_bench_path.unwrap());
        assert!(!bench_file.exists(), "expected temp benchmark file to be unlinked");
        let _ = fs::remove_dir_all(&tmp_dir);
    }
}

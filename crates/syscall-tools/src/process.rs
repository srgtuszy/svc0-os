//! Process enumeration, inspection, and signaling via `/proc` and `rustix`.

use abi_contract::{
    IterableItem, PluginValue, ProcessSummary, SignalKind, MAX_ITERATOR_ITEMS, MAX_PROCESS_ROWS,
};
use procfs::process::{all_processes, Process};
use std::collections::BTreeMap;

fn read_uptime_secs_and_clk_tck() -> (u64, u64) {
    let uptime_secs = std::fs::read_to_string("/proc/uptime")
        .ok()
        .and_then(|s| s.split_whitespace().next()?.parse::<f64>().ok())
        .map(|v| v.max(0.0) as u64)
        .unwrap_or(0);
    let clk_tck = procfs::ticks_per_second().max(1);
    (uptime_secs, clk_tck)
}

fn build_process_summary(
    proc: &Process,
    page_size_bytes: u64,
    uptime_secs: u64,
    clk_tck: u64,
) -> Option<ProcessSummary> {
    let stat = proc.stat().ok()?;
    let rss_kib = match proc.statm() {
        Ok(statm) => statm.resident.saturating_mul(page_size_bytes) / 1024,
        Err(_) => proc
            .status()
            .ok()
            .and_then(|st| st.vmrss)
            .unwrap_or(0),
    };
    let start_secs = stat.starttime / clk_tck.max(1);
    let age_sec = uptime_secs.saturating_sub(start_secs);

    Some(ProcessSummary {
        pid: u32::try_from(stat.pid).ok()?,
        ppid: u32::try_from(stat.ppid.max(0)).unwrap_or(0),
        state: stat.state,
        rss_kib,
        threads: u32::try_from(stat.num_threads.max(1)).unwrap_or(1),
        name: stat.comm,
        age_sec,
    })
}

/// Sort processes descending by `rss_kib` (tie-break ascending `pid`) and cap rows.
pub(crate) fn sort_and_cap_processes(rows: &mut Vec<ProcessSummary>, limit: Option<usize>) {
    rows.sort_by(|a, b| b.rss_kib.cmp(&a.rss_kib).then_with(|| a.pid.cmp(&b.pid)));
    let cap = limit.unwrap_or(MAX_PROCESS_ROWS).min(MAX_PROCESS_ROWS);
    rows.truncate(cap);
}

/// Enumerate processes from `/proc`, sorted descending by RSS and capped at `MAX_PROCESS_ROWS`.
pub fn list_processes(limit: Option<usize>) -> Result<Vec<ProcessSummary>, String> {
    let page_size_bytes = procfs::page_size();
    let (uptime_secs, clk_tck) = read_uptime_secs_and_clk_tck();
    let iter = all_processes().map_err(|e| format!("failed to read /proc: {e}"))?;
    let mut rows = Vec::new();
    for entry in iter {
        let Ok(proc) = entry else {
            continue;
        };
        if let Some(summary) = build_process_summary(&proc, page_size_bytes, uptime_secs, clk_tck) {
            rows.push(summary);
        }
    }
    sort_and_cap_processes(&mut rows, limit);
    Ok(rows)
}

/// Collect up to `MAX_ITERATOR_ITEMS` TGIDs from `/proc` for `for_each(source="processes", ...)`,
/// marking `PID <= 1`, `/init`, the current process group, and `gemma-worker` as protected.
pub fn collect_process_iterable_items() -> Result<Vec<IterableItem>, String> {
    let page_size_bytes = procfs::page_size();
    let (uptime_secs, clk_tck) = read_uptime_secs_and_clk_tck();
    let self_pid = std::process::id();
    let iter = all_processes().map_err(|e| format!("failed to read /proc: {e}"))?;
    let mut rows = Vec::new();
    for entry in iter {
        let Ok(proc) = entry else {
            continue;
        };
        let Ok(status) = proc.status() else {
            continue;
        };
        if let Some(summary) = build_process_summary(&proc, page_size_bytes, uptime_secs, clk_tck) {
            if status.tgid != (summary.pid as i32) {
                continue;
            }
            rows.push((summary, status.tgid <= 1));
        }
    }
    rows.sort_by(|(a, _), (b, _)| b.rss_kib.cmp(&a.rss_kib).then_with(|| a.pid.cmp(&b.pid)));
    rows.truncate(MAX_ITERATOR_ITEMS);

    Ok(rows
        .into_iter()
        .map(|(p, tgid_le_one)| {
            let protected = p.pid <= 1
                || tgid_le_one
                || p.pid == self_pid
                || p.name == "init"
                || p.name == "gemma-worker";
            IterableItem {
                id: p.pid.to_string(),
                id_is_int: true,
                label: format!("{}(pid={},{}KiB,age={}s)", p.name, p.pid, p.rss_kib, p.age_sec),
                fields: BTreeMap::from([
                    ("age_sec".into(), PluginValue::Int(p.age_sec as i64)),
                    ("name".into(), PluginValue::Str(p.name)),
                    ("pid".into(), PluginValue::Int(p.pid as i64)),
                    ("ppid".into(), PluginValue::Int(p.ppid as i64)),
                    ("rss_kib".into(), PluginValue::Int(p.rss_kib as i64)),
                    ("state".into(), PluginValue::Str(p.state.to_string())),
                ]),
                protected_from_mutation: protected,
            }
        })
        .collect())
}

/// Inspect a single process TGID for confirmation prompts or health checks.
///
/// Rejects non-leader thread IDs (`pid != tgid`) so thread names never masquerade
/// as independent processes.
pub fn describe_pid(pid: u32) -> Option<ProcessSummary> {
    let raw_pid = i32::try_from(pid).ok()?;
    let proc = Process::new(raw_pid).ok()?;
    let status = proc.status().ok()?;
    if status.tgid != raw_pid {
        return None;
    }
    let page_size_bytes = procfs::page_size();
    let (uptime_secs, clk_tck) = read_uptime_secs_and_clk_tck();
    build_process_summary(&proc, page_size_bytes, uptime_secs, clk_tck)
}

/// Send `SIGTERM` or `SIGKILL` to `pid`.
///
/// Unconditionally rejects `pid <= 1`, any thread belonging to PID 1 (`tgid <= 1`),
/// any thread or TGID belonging to the current process (`tgid == getpid()`), and
/// non-leader thread IDs (`tgid != pid`).
pub fn kill_process(pid: u32, signal: SignalKind) -> Result<String, String> {
    if pid <= 1 {
        return Err(format!(
            "refusing to signal protected process pid={pid} (PID 0/1 is immutable)"
        ));
    }
    let raw_pid = i32::try_from(pid)
        .map_err(|_| format!("pid {pid} exceeds i32 range"))?;
    let self_tgid = std::process::id() as i32;
    if raw_pid == self_tgid {
        return Err(format!(
            "refusing to signal current process thread group pid={pid}"
        ));
    }

    let proc = Process::new(raw_pid)
        .map_err(|e| format!("refusing kill({pid}): unable to inspect /proc/{pid}: {e}"))?;
    let status = proc.status().map_err(|e| {
        format!("refusing kill({pid}): unable to read /proc/{pid}/status: {e}")
    })?;
    if status.tgid <= 1 {
        return Err(format!(
            "refusing to signal protected thread group tgid={} via tid={pid}",
            status.tgid
        ));
    }
    if status.tgid == self_tgid {
        return Err(format!(
            "refusing to signal own thread group tgid={self_tgid} via tid={pid}"
        ));
    }
    if status.tgid != raw_pid {
        return Err(format!(
            "refusing to signal thread TID {pid} (belongs to tgid {})",
            status.tgid
        ));
    }

    let target = rustix::process::Pid::from_raw(raw_pid)
        .ok_or_else(|| format!("invalid pid {pid}"))?;
    let sig = match signal {
        SignalKind::SIGTERM => rustix::process::Signal::Term,
        SignalKind::SIGKILL => rustix::process::Signal::Kill,
    };
    rustix::process::kill_process(target, sig)
        .map_err(|e| format!("kill({pid}, {signal:?}) failed: {e}"))?;
    Ok(format!("sent {signal:?} to pid {pid}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_proc(pid: u32, rss_kib: u64, name: &str) -> ProcessSummary {
        ProcessSummary {
            pid,
            ppid: 1,
            state: 'S',
            rss_kib,
            threads: 1,
            name: name.to_string(),
            age_sec: 0,
        }
    }

    #[test]
    fn sort_and_cap_orders_by_rss_desc_and_caps_at_max() {
        let mut rows: Vec<ProcessSummary> = (1..=30)
            .map(|i| mk_proc(i, (i as u64) * 100, &format!("p{i}")))
            .collect();
        sort_and_cap_processes(&mut rows, None);
        assert_eq!(rows.len(), MAX_PROCESS_ROWS);
        assert_eq!(rows[0].pid, 30);
        assert_eq!(rows[0].rss_kib, 3000);
        assert_eq!(rows[MAX_PROCESS_ROWS - 1].pid, 16);

        let mut capped = rows.clone();
        sort_and_cap_processes(&mut capped, Some(5));
        assert_eq!(capped.len(), 5);
        assert_eq!(capped[4].pid, 26);

        let mut over_cap = rows;
        sort_and_cap_processes(&mut over_cap, Some(999));
        assert_eq!(over_cap.len(), MAX_PROCESS_ROWS);
    }

    #[test]
    fn kill_process_rejects_pid_zero_and_one() {
        assert!(kill_process(0, SignalKind::SIGKILL).is_err());
        assert!(kill_process(1, SignalKind::SIGTERM).is_err());
    }

    #[test]
    fn describe_current_pid_succeeds() {
        let me = std::process::id();
        let summary = describe_pid(me).expect("current pid should exist in /proc");
        assert_eq!(summary.pid, me);
        assert!(summary.threads >= 1);
    }

    #[test]
    fn kill_and_describe_reject_own_thread_group_and_worker_tids() {
        let me = std::process::id();
        assert!(kill_process(me, SignalKind::SIGTERM).is_err());

        let (tx, rx) = std::sync::mpsc::channel();
        let (stop_tx, stop_rx) = std::sync::mpsc::channel();
        let handle = std::thread::Builder::new()
            .name("tid-guard-test".to_string())
            .spawn(move || {
                // SAFETY: `SYS_gettid` takes no arguments and returns the caller's Linux TID.
                let tid = unsafe { libc::syscall(libc::SYS_gettid) } as u32;
                let _ = tx.send(tid);
                let _ = stop_rx.recv();
            })
            .expect("spawn worker thread");

        let tid = rx.recv().expect("receive tid");
        assert_ne!(tid, me, "worker thread TID should differ from TGID");
        assert!(
            describe_pid(tid).is_none(),
            "describe_pid must reject non-leader TID {tid}"
        );
        let err = kill_process(tid, SignalKind::SIGTERM).unwrap_err();
        assert!(
            err.contains("own thread group") || err.contains("thread TID"),
            "unexpected error: {err}"
        );

        let _ = stop_tx.send(());
        handle.join().expect("join worker thread");
    }
}

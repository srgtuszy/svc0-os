//! Process enumeration, inspection, and signaling via `/proc` and `rustix`.

use abi_contract::{ProcessSummary, SignalKind, MAX_PROCESS_ROWS};
use procfs::process::{all_processes, Process};

fn build_process_summary(proc: &Process, page_size_bytes: u64) -> Option<ProcessSummary> {
    let stat = proc.stat().ok()?;
    let rss_kib = match proc.statm() {
        Ok(statm) => statm.resident.saturating_mul(page_size_bytes) / 1024,
        Err(_) => proc
            .status()
            .ok()
            .and_then(|st| st.vmrss)
            .unwrap_or(0),
    };

    Some(ProcessSummary {
        pid: u32::try_from(stat.pid).ok()?,
        ppid: u32::try_from(stat.ppid.max(0)).unwrap_or(0),
        state: stat.state,
        rss_kib,
        threads: u32::try_from(stat.num_threads.max(1)).unwrap_or(1),
        name: stat.comm,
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
    let iter = all_processes().map_err(|e| format!("failed to read /proc: {e}"))?;
    let mut rows = Vec::new();
    for entry in iter {
        let Ok(proc) = entry else {
            continue;
        };
        if let Some(summary) = build_process_summary(&proc, page_size_bytes) {
            rows.push(summary);
        }
    }
    sort_and_cap_processes(&mut rows, limit);
    Ok(rows)
}

/// Inspect a single PID for confirmation prompts or health checks.
pub fn describe_pid(pid: u32) -> Option<ProcessSummary> {
    let raw_pid = i32::try_from(pid).ok()?;
    let proc = Process::new(raw_pid).ok()?;
    let page_size_bytes = procfs::page_size();
    build_process_summary(&proc, page_size_bytes)
}

/// Send `SIGTERM` or `SIGKILL` to `pid` (`pid <= 1` is unconditionally rejected).
pub fn kill_process(pid: u32, signal: SignalKind) -> Result<String, String> {
    if pid <= 1 {
        return Err(format!(
            "refusing to signal protected process pid={pid} (PID 0/1 is immutable)"
        ));
    }
    let raw_pid = i32::try_from(pid)
        .map_err(|_| format!("pid {pid} exceeds i32 range"))?;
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
}

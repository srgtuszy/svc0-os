//! Telemetry units must match the ABI field names (`*_kib` are KiB, not bytes).

use abi_contract::{SysAdminTool, SyscallExecutor, ToolOutput};
use syscall_tools::KernelSyscallExecutor;

fn meminfo_kib(key: &str) -> u64 {
    std::fs::read_to_string("/proc/meminfo")
        .unwrap()
        .lines()
        .find(|l| l.starts_with(&format!("{key}:")))
        .and_then(|l| l.split_whitespace().nth(1)?.parse().ok())
        .unwrap()
}

#[test]
fn memory_stats_are_reported_in_kib() {
    let res = KernelSyscallExecutor::new().execute(&SysAdminTool::GetMemoryStats);
    let Some(ToolOutput::Memory(m)) = res.output else {
        panic!("GetMemoryStats failed: {:?}", res.error)
    };
    let kernel_total = meminfo_kib("MemTotal");
    // MemTotal is constant; allow no slack beyond rounding.
    assert_eq!(
        m.total_kib, kernel_total,
        "total_kib={} but /proc/meminfo MemTotal={} kB (ratio {:.0}x: bytes reported as KiB?)",
        m.total_kib,
        kernel_total,
        m.total_kib as f64 / kernel_total as f64
    );
    for (name, v) in [("available", m.available_kib), ("free", m.free_kib), ("cached", m.cached_kib), ("anon", m.anon_pages_kib), ("slab", m.slab_kib)] {
        assert!(v <= kernel_total, "{name}_kib={v} exceeds MemTotal {kernel_total} kB");
    }
}

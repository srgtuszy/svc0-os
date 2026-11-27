//! Raw UART REPL, Tier-0 `!` fast-path parser, and embedded pure-Rust `russh` server.
//! Owned by `worker-console` during Phase 1 sprints.

use abi_contract::SysAdminTool;

/// Minimal Phase-0 Tier-0 parser hook; expanded by `worker-console` in Phase 1.
pub fn parse_tier0_shortcut(line: &str) -> Option<SysAdminTool> {
    match line.trim() {
        "!ps" => Some(SysAdminTool::ListProcesses { limit: Some(15) }),
        "!mem" => Some(SysAdminTool::GetMemoryStats),
        "!df" => Some(SysAdminTool::GetDiskUsage { path: None }),
        "!net" => Some(SysAdminTool::ListNetInterfaces),
        "!psi" => Some(SysAdminTool::GetPsiPressure),
        _ => None,
    }
}

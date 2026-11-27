//! Syscall-native OS tooling (`crates/syscall-tools`).
//! Owned by `worker-syscalls` during Phase 1 sprints.

use abi_contract::{
    ProcessSummary, StateSnapshot, SysAdminTool, SyscallExecutor, ToolOutput, ToolResult,
};

#[derive(Debug, Default)]
pub struct KernelSyscallExecutor;

impl KernelSyscallExecutor {
    pub fn new() -> Self {
        Self
    }
}

impl SyscallExecutor for KernelSyscallExecutor {
    fn execute(&self, tool: &SysAdminTool) -> ToolResult {
        if let Err(e) = tool.validate() {
            return ToolResult::failure(tool, 0, e.to_string());
        }
        ToolResult::success(
            tool,
            1,
            ToolOutput::Mutated {
                summary: format!("phase0-stub executed {}", tool.name()),
            },
        )
    }

    fn snapshot_before(&self, _tool: &SysAdminTool) -> Result<Option<StateSnapshot>, String> {
        Ok(None)
    }

    fn restore_snapshot(&self, _snapshot: &StateSnapshot) -> Result<String, String> {
        Ok("phase0-stub snapshot restored".to_string())
    }

    fn health_probe(&self, _snapshot: &StateSnapshot) -> Result<(), String> {
        Ok(())
    }

    fn describe_pid(&self, _pid: u32) -> Option<ProcessSummary> {
        None
    }
}

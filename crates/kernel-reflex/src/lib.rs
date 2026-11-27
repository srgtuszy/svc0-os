//! Non-blocking `epoll` kernel event monitor (`/dev/kmsg`, PSI, uevent), 3-tier safety
//! gate, and `/dev/watchdog` dead-man's-switch rollback controller (`crates/kernel-reflex`).
//! Owned by `worker-reflex` during Phase 1 sprints.

use abi_contract::{
    GuardedExecutionOutcome, KernelEvent, ReflexController, SysAdminTool, SyscallExecutor,
    ToolSafetyClass,
};

#[derive(Debug, Default)]
pub struct EpollReflexController;

impl EpollReflexController {
    pub fn new() -> Self {
        Self
    }
}

impl ReflexController for EpollReflexController {
    fn execute_guarded(
        &self,
        tool: &SysAdminTool,
        executor: &dyn SyscallExecutor,
        confirmed_destructive: bool,
    ) -> GuardedExecutionOutcome {
        if let Err(e) = tool.validate() {
            return GuardedExecutionOutcome::Rejected(e.to_string());
        }
        if tool.safety_class() == ToolSafetyClass::Destructive && !confirmed_destructive {
            return GuardedExecutionOutcome::ConfirmationRequired {
                tool: tool.clone(),
                prompt: format!("Confirm destructive {}? [y/N]", tool.name()),
            };
        }
        GuardedExecutionOutcome::Executed(executor.execute(tool))
    }

    fn recent_events(&self, _limit: usize) -> Vec<KernelEvent> {
        Vec::new()
    }

    fn pet_watchdog(&self) -> Result<(), String> {
        Ok(())
    }
}

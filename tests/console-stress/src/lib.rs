//! Verifier-owned black-box stress harness for `console-io`: shared mocks.

use abi_contract::{
    ChaosKind, KernelEvent, LlmConstrainedEngine, LlmInferenceOutcome, ModelRuntimeInfo,
    NoShellProof, ProcessSummary, RebootMode, StateSnapshot, SysAdminTool, SyscallExecutor,
    SystemControl, ToolOutput, ToolResult,
};
use console_io::ConsoleContext;
use std::sync::{Arc, Mutex};

#[derive(Default)]
pub struct RecExec {
    pub executed: Mutex<Vec<SysAdminTool>>,
}

impl SyscallExecutor for RecExec {
    fn execute(&self, tool: &SysAdminTool) -> ToolResult {
        self.executed.lock().unwrap().push(tool.clone());
        ToolResult::success(tool, 1, ToolOutput::Mutated { summary: format!("executed {}", tool.name()) })
    }
    fn snapshot_before(&self, _t: &SysAdminTool) -> Result<Option<StateSnapshot>, String> {
        Ok(None)
    }
    fn restore_snapshot(&self, _s: &StateSnapshot) -> Result<String, String> {
        Ok("restored".into())
    }
    fn health_probe(&self, _s: &StateSnapshot) -> Result<(), String> {
        Ok(())
    }
    fn describe_pid(&self, pid: u32) -> Option<ProcessSummary> {
        Some(ProcessSummary { pid, ppid: 1, state: 'S', rss_kib: 1, threads: 1, name: "victim".into(), age_sec: 0 })
    }
}

pub struct FixedLlm(pub SysAdminTool);

impl LlmConstrainedEngine for FixedLlm {
    fn infer_tool(&self, _p: &str, _e: &[KernelEvent]) -> Result<LlmInferenceOutcome, String> {
        Ok(LlmInferenceOutcome {
            raw_json: "{}".into(),
            tool: self.0.clone(),
            generated_tokens: 1,
            elapsed_ms: 1,
            tokens_per_sec: 1.0,
        })
    }
    fn model_info(&self) -> ModelRuntimeInfo {
        ModelRuntimeInfo {
            loaded: false,
            arch: "mock".into(),
            model_path: String::new(),
            quantized_format: String::new(),
            pinned_idle_cpus: vec![],
            system_kv_tokens: 0,
        }
    }
}

#[derive(Default)]
pub struct RecSys {
    pub shutdowns: Mutex<Vec<RebootMode>>,
    pub chaos: Mutex<Vec<ChaosKind>>,
}

impl SystemControl for RecSys {
    fn trigger_chaos(&self, kind: ChaosKind) -> Result<String, String> {
        self.chaos.lock().unwrap().push(kind);
        Ok("ok".into())
    }
    fn prove_no_shell(&self) -> NoShellProof {
        NoShellProof {
            sh_exists_in_vfs: false,
            execve_errno: 1,
            execve_error_name: "EPERM".into(),
            summary: "EPERM".into(),
        }
    }
    fn request_shutdown(&self, mode: RebootMode) -> Result<(), String> {
        self.shutdowns.lock().unwrap().push(mode);
        Ok(())
    }
}

/// Real `kernel-reflex` safety gate (software watchdog) + recording mocks.
pub fn real_gate_context(llm_tool: SysAdminTool) -> (Arc<ConsoleContext>, Arc<RecExec>, Arc<RecSys>) {
    let exec = Arc::new(RecExec::default());
    let sys = Arc::new(RecSys::default());
    let reflex = Arc::new(
        kernel_reflex::EpollReflexController::with_software_watchdog(10)
            .with_settle_delay(std::time::Duration::ZERO),
    );
    let ctx = Arc::new(ConsoleContext::new(exec.clone(), Arc::new(FixedLlm(llm_tool)), reflex, sys.clone()));
    (ctx, exec, sys)
}

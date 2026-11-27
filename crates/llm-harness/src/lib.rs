//! Pure-Rust constrained Gemma inference (`crates/llm-harness`).
//! Owned by `worker-llm` during Phase 1 sprints (`quantized_gemma3`, custom `quantized_gemma4`
//! PLE `mmap` GGUF loader, JSON-Schema DFA token logit masker, and 2-core `SCHED_IDLE` pinning).

use abi_contract::{
    KernelEvent, LlmConstrainedEngine, LlmInferenceOutcome, ModelRuntimeInfo, SysAdminTool,
};

#[derive(Debug, Default)]
pub struct GemmaLlmHarness;

impl GemmaLlmHarness {
    pub fn new() -> Self {
        Self
    }
}

impl LlmConstrainedEngine for GemmaLlmHarness {
    fn infer_tool(
        &self,
        _user_prompt: &str,
        _recent_events: &[KernelEvent],
    ) -> Result<LlmInferenceOutcome, String> {
        let tool = SysAdminTool::GetMemoryStats;
        let raw_json = serde_json::to_string(&tool).map_err(|e| e.to_string())?;
        Ok(LlmInferenceOutcome {
            raw_json,
            tool,
            generated_tokens: 0,
            elapsed_ms: 0,
            tokens_per_sec: 0.0,
        })
    }

    fn model_info(&self) -> ModelRuntimeInfo {
        ModelRuntimeInfo {
            loaded: false,
            arch: "phase0-stub".to_string(),
            model_path: "/models/model.gguf".to_string(),
            quantized_format: "unloaded".to_string(),
            pinned_idle_cpus: Vec::new(),
            system_kv_tokens: 0,
        }
    }
}

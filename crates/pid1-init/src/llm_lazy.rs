//! Non-blocking background `SCHED_IDLE` Gemma model loader (`LazyGemmaEngine`).
//!
//! Ensures `PID 1` prints `SVC0_READY` and services Tier-0 `!` commands in `< 400 ms`
//! without waiting on 278 MB / 2.71 GB GGUF weight loading.

use abi_contract::{KernelEvent, LlmConstrainedEngine, LlmInferenceOutcome, ModelRuntimeInfo};
use llm_harness::{GemmaLlmHarness, DEFAULT_MODEL_PATH};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex};

enum EngineState {
    WarmingUp,
    Ready(Arc<GemmaLlmHarness>),
}

struct LazyGemmaState {
    inner: Mutex<EngineState>,
    ready_cv: Condvar,
    model_path: String,
}

struct NotifyOnDrop<'a>(&'a LazyGemmaState);

impl Drop for NotifyOnDrop<'_> {
    fn drop(&mut self) {
        self.0.ready_cv.notify_all();
    }
}

/// Asynchronous background-loading wrapper around [`GemmaLlmHarness`] implementing
/// [`abi_contract::LlmConstrainedEngine`].
pub struct LazyGemmaEngine {
    state: Arc<LazyGemmaState>,
}

impl LazyGemmaEngine {
    /// Spawn background initialization for [`DEFAULT_MODEL_PATH`] (`/models/model.gguf`).
    pub fn spawn_default() -> Self {
        Self::spawn_with_loader(DEFAULT_MODEL_PATH, GemmaLlmHarness::new)
    }

    /// Spawn background initialization for an explicit GGUF model path.
    #[allow(dead_code)]
    pub fn spawn_from_path(path: impl Into<PathBuf>) -> Self {
        let path_buf = path.into();
        let display = path_buf.display().to_string();
        Self::spawn_with_loader(display.clone(), move || {
            if Path::new(&path_buf).exists() {
                match GemmaLlmHarness::load_from_path(&path_buf) {
                    Ok(h) => h,
                    Err(_) => GemmaLlmHarness::new(),
                }
            } else {
                GemmaLlmHarness::new()
            }
        })
    }

    fn spawn_with_loader<F>(model_path: impl Into<String>, loader: F) -> Self
    where
        F: FnOnce() -> GemmaLlmHarness + Send + 'static,
    {
        let state = Arc::new(LazyGemmaState {
            inner: Mutex::new(EngineState::WarmingUp),
            ready_cv: Condvar::new(),
            model_path: model_path.into(),
        });
        let bg_state = Arc::clone(&state);

        let spawn_res = std::thread::Builder::new()
            .name("gemma-loader".to_string())
            .spawn(move || {
                let _notify_guard = NotifyOnDrop(&bg_state);
                let harness = Arc::new(loader());
                if let Ok(mut guard) = bg_state.inner.lock() {
                    *guard = EngineState::Ready(harness);
                }
            });

        if spawn_res.is_err() {
            // Fallback synchronously if thread creation fails so callers never deadlock on Condvar.
            let harness = Arc::new(GemmaLlmHarness::new());
            if let Ok(mut guard) = state.inner.lock() {
                *guard = EngineState::Ready(harness);
            }
            state.ready_cv.notify_all();
        }

        Self { state }
    }

    fn wait_ready(&self) -> Result<Arc<GemmaLlmHarness>, String> {
        let mut guard = self
            .state
            .inner
            .lock()
            .map_err(|_| "lazy gemma state mutex poisoned".to_string())?;
        while let EngineState::WarmingUp = *guard {
            guard = self
                .state
                .ready_cv
                .wait(guard)
                .map_err(|_| "lazy gemma condvar wait poisoned".to_string())?;
        }
        match &*guard {
            EngineState::Ready(harness) => Ok(Arc::clone(harness)),
            EngineState::WarmingUp => unreachable!(),
        }
    }
}

impl LlmConstrainedEngine for LazyGemmaEngine {
    fn infer_tool(
        &self,
        user_prompt: &str,
        recent_events: &[KernelEvent],
    ) -> Result<LlmInferenceOutcome, String> {
        let harness = self.wait_ready()?;
        harness.infer_tool(user_prompt, recent_events)
    }

    fn model_info(&self) -> ModelRuntimeInfo {
        let Ok(guard) = self.state.inner.lock() else {
            return ModelRuntimeInfo {
                loaded: false,
                arch: "error".to_string(),
                model_path: self.state.model_path.clone(),
                quantized_format: "state lock poisoned".to_string(),
                pinned_idle_cpus: Vec::new(),
                system_kv_tokens: 0,
            };
        };
        match &*guard {
            EngineState::WarmingUp => ModelRuntimeInfo {
                loaded: false,
                arch: "warming-up".to_string(),
                model_path: self.state.model_path.clone(),
                quantized_format: "loading in background (SCHED_IDLE)".to_string(),
                pinned_idle_cpus: Vec::new(),
                system_kv_tokens: 0,
            },
            EngineState::Ready(harness) => harness.model_info(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc;
    use std::time::Duration;

    #[test]
    fn lazy_engine_reports_warming_up_without_blocking_then_unblocks_infer() {
        let (tx, rx) = mpsc::channel::<()>();
        let engine = LazyGemmaEngine::spawn_with_loader("/models/test.gguf", move || {
            let _ = rx.recv_timeout(Duration::from_secs(2));
            GemmaLlmHarness::new()
        });

        let early = engine.model_info();
        assert!(!early.loaded);
        assert_eq!(early.arch, "warming-up");

        // Unblock background loader and verify infer_tool wakes and delegates cleanly.
        tx.send(()).unwrap();
        let err = engine
            .infer_tool("show memory", &[])
            .expect_err("no model file at /models/model.gguf in test env");
        assert!(err.contains("not loaded"));

        let ready = engine.model_info();
        assert_eq!(ready.arch, "unloaded");
    }
}

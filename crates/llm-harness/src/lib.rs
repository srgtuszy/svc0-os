//! Pure-Rust constrained Gemma inference (`crates/llm-harness`).
//!
//! Supports:
//! - `gemma3` (`FunctionGemma-270M-IT-Q8_0` with lazy `mmap` single-row `token_embd.weight`
//!   lookup + tied `lm_head` over `mmap`, keeping anonymous RSS ~100 MiB inside a 512 MB VM)
//! - `gemma4` (`Gemma 4 E2B` via custom [`quantized_gemma4`] with lazy `mmap` single-row
//!   `Q4_0`/`Q8_0` dequantization for both `per_layer_token_embd.weight` and `token_embd.weight`)
//! - Pure-Rust GGUF SentencePiece tokenizer ([`tokenizer`])
//! - Deterministic `SysAdminTool` JSON-Schema -> DFA logit masker ([`grammar`])
//! - Pre-load `MemAvailable` guard against `/proc/meminfo` to prevent OOM panics in PID 1
//! - System-prompt KV prefix caching and 2-core `SCHED_IDLE` worker thread pinning (including
//!   `candle-bp-*` / `rayon` thread pools initialized inside the pinned worker)

pub mod gemma3_backend;
pub mod grammar;
pub mod quantized_gemma4;
pub mod tokenizer;

use abi_contract::{
    KernelEvent, LlmConstrainedEngine, LlmInferenceOutcome, ModelRuntimeInfo, SysAdminTool,
};
use candle_core::quantized::gguf_file;
use candle_core::{Device, Tensor};
use memmap2::MmapOptions;
use std::fs::File;
use std::io::Cursor;
use std::path::Path;
use std::sync::{mpsc, Arc, Mutex, Once};
use std::time::Instant;

use gemma3_backend::Gemma3Backend;
use grammar::SysAdminToolMasker;
use quantized_gemma4::ModelWeights as Gemma4Weights;
use tokenizer::GemmaTokenizer;

/// Compact ~160-token system prompt for Gemma 4 E2B (keeps warmup fast and routing accurate).
const GEMMA4_SYSTEM_PROMPT: &str = "\
Map the Linux admin request to ONE JSON SysAdminTool:\n\
- top processes by memory/CPU: {\"tool\":\"list_processes\",\"limit\":10}\n\
- RAM/memory stats: {\"tool\":\"get_memory_stats\"}\n\
- disk/storage space: {\"tool\":\"get_disk_usage\",\"path\":\"/models\"}\n\
- network interfaces/IPs: {\"tool\":\"list_net_interfaces\"}\n\
- CPU/mem/IO PSI pressure: {\"tool\":\"get_psi_pressure\"}\n\
- kernel dmesg/kmsg logs: {\"tool\":\"read_kernel_logs\",\"lines\":15}\n\
- CPU governor/thermals: {\"tool\":\"get_hardware_telemetry\"}\n\
- interface up/down/MTU: {\"tool\":\"set_link_state\",\"iface\":\"eth0\",\"up\":false}\n\
- set CPU governor: {\"tool\":\"set_cpu_governor\",\"governor\":\"performance\"}\n\
- set sysctl: {\"tool\":\"write_sysctl\",\"key\":\"vm.swappiness\",\"value\":\"10\"}\n\
- kill PID: {\"tool\":\"kill_process\",\"pid\":42,\"signal\":\"SIGKILL\"}\n\
- reboot/poweroff: {\"tool\":\"system_reboot\",\"mode\":\"power_off\"}\n\
Reply with ONLY raw JSON.";

pub const DEFAULT_MODEL_PATH: &str = "/models/model.gguf";
const DEFAULT_MAX_GEN_TOKENS: usize = 64;

enum LoadedBackend {
    Gemma3(Gemma3Backend),
    Gemma4 {
        base_model: Gemma4Weights,
        system_kv_tokens: usize,
    },
}

struct WorkerState {
    tokenizer: GemmaTokenizer,
    masker: SysAdminToolMasker,
    backend: LoadedBackend,
}

enum WorkerRequest {
    Infer {
        user_prompt: String,
        recent_events: Vec<KernelEvent>,
        reply: mpsc::Sender<Result<LlmInferenceOutcome, String>>,
    },
}

struct InferenceWorker {
    tx: Mutex<mpsc::Sender<WorkerRequest>>,
}

/// Pure-Rust constrained Gemma inference harness implementing [`LlmConstrainedEngine`].
pub struct GemmaLlmHarness {
    worker: Option<InferenceWorker>,
    info: ModelRuntimeInfo,
}

impl std::fmt::Debug for GemmaLlmHarness {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GemmaLlmHarness")
            .field("info", &self.info)
            .finish()
    }
}

impl Default for GemmaLlmHarness {
    fn default() -> Self {
        Self::new()
    }
}

impl GemmaLlmHarness {
    /// Auto-load `/models/model.gguf` if present; otherwise return an unloaded harness
    /// that reports an informative error on `infer_tool`.
    pub fn new() -> Self {
        let default_path = Path::new(DEFAULT_MODEL_PATH);
        if default_path.exists() {
            match Self::load_from_path(default_path) {
                Ok(h) => h,
                Err(err) => Self::unloaded_with_reason(DEFAULT_MODEL_PATH, err),
            }
        } else {
            Self::unloaded_with_reason(DEFAULT_MODEL_PATH, "model file not found")
        }
    }

    fn unloaded_with_reason(path: &str, reason: impl Into<String>) -> Self {
        Self {
            worker: None,
            info: ModelRuntimeInfo {
                loaded: false,
                arch: "unloaded".to_string(),
                model_path: path.to_string(),
                quantized_format: reason.into(),
                pinned_idle_cpus: Vec::new(),
                system_kv_tokens: 0,
            },
        }
    }

    /// Map `path` read-only via `mmap(2)` (no `mlock`), inspect `general.architecture`,
    /// and initialize the tokenizer + DFA grammar masker + KV-cached model backend entirely
    /// inside a dedicated 2-core `SCHED_IDLE` worker thread so lazily created `candle-bp-*`
    /// and `rayon` pool threads inherit the 2-core CPU affinity and `SCHED_IDLE` policy.
    pub fn load_from_path(path: &Path) -> Result<Self, String> {
        static CANDLE_POOL_CAP: Once = Once::new();
        CANDLE_POOL_CAP.call_once(|| {
            let max_threads = std::thread::available_parallelism()
                .map(|p| p.get().min(2))
                .unwrap_or(1)
                .to_string();
            if std::env::var_os("CANDLE_NUM_THREADS").is_none() {
                std::env::set_var("CANDLE_NUM_THREADS", &max_threads);
            }
            if std::env::var_os("RAYON_NUM_THREADS").is_none() {
                std::env::set_var("RAYON_NUM_THREADS", &max_threads);
            }
        });

        let path_buf = path.to_path_buf();
        let (req_tx, req_rx) = mpsc::channel::<WorkerRequest>();
        let (init_tx, init_rx) = mpsc::channel::<Result<ModelRuntimeInfo, String>>();

        std::thread::Builder::new()
            .name("gemma-infer".to_string())
            .spawn(move || {
                // Pin and set SCHED_IDLE BEFORE any Candle/Rayon pools are initialized so
                // every child pool thread inherits the 2-core CPU mask and SCHED_IDLE policy.
                let pinned_idle_cpus = pin_current_thread_idle_2cores();
                let loaded = load_worker_state(&path_buf, pinned_idle_cpus);
                match loaded {
                    Ok((mut worker_state, info)) => {
                        enforce_candle_bp_idle(&info.pinned_idle_cpus);
                        let _ = init_tx.send(Ok(info));
                        while let Ok(req) = req_rx.recv() {
                            match req {
                                WorkerRequest::Infer {
                                    user_prompt,
                                    recent_events,
                                    reply,
                                } => {
                                    let res = run_inference(
                                        &mut worker_state,
                                        &user_prompt,
                                        &recent_events,
                                    );
                                    let _ = reply.send(res);
                                }
                            }
                        }
                    }
                    Err(err) => {
                        let _ = init_tx.send(Err(err));
                    }
                }
            })
            .map_err(|e| format!("failed to spawn inference worker thread: {e}"))?;

        let info = init_rx
            .recv()
            .map_err(|e| format!("inference worker failed during initialization: {e}"))??;

        Ok(Self {
            worker: Some(InferenceWorker {
                tx: Mutex::new(req_tx),
            }),
            info,
        })
    }
}

fn load_worker_state(
    path: &Path,
    pinned_idle_cpus: Vec<usize>,
) -> Result<(WorkerState, ModelRuntimeInfo), String> {
    let file = File::open(path)
        .map_err(|e| format!("failed to open model `{}`: {e}", path.display()))?;
    // SAFETY: Read-only file mapping (`mmap(2)` without `mlock`) over an immutable GGUF weight disk/file.
    let mmap = Arc::new(
        unsafe { MmapOptions::new().map(&file) }
            .map_err(|e| format!("mmap failed for `{}`: {e}", path.display()))?,
    );

    let mut cursor = Cursor::new(&mmap[..]);
    let ct = gguf_file::Content::read(&mut cursor)
        .map_err(|e| format!("invalid GGUF header in `{}`: {e}", path.display()))?;

    let arch = ct
        .metadata
        .get("general.architecture")
        .and_then(|v| v.to_string().ok())
        .cloned()
        .unwrap_or_else(|| "gemma3".to_string());

    check_mem_available_before_load(&ct)?;

    let quant_format = detect_quant_format(&ct);
    let tokenizer = GemmaTokenizer::from_gguf(&ct)?;
    let masker = SysAdminToolMasker::new(&tokenizer)?;

    let backend = match arch.as_str() {
        "gemma4" => {
            let mut base_model =
                Gemma4Weights::from_gguf(mmap.clone(), &ct, &mut cursor, &Device::Cpu)
                    .map_err(|e| format!("failed to load gemma4 weights: {e}"))?;
            let sys_text = tokenizer.format_user_prefix(GEMMA4_SYSTEM_PROMPT);
            let sys_tokens = tokenizer.encode(&sys_text, tokenizer.add_bos_token());
            let system_kv_tokens = sys_tokens.len();
            let sys_tensor = Tensor::new(sys_tokens.as_slice(), &Device::Cpu)
                .and_then(|t| t.unsqueeze(0))
                .map_err(|e| format!("gemma4 system tensor error: {e}"))?;
            base_model
                .forward_prefill_only(&sys_tensor, 0)
                .map_err(|e| format!("gemma4 system prompt prefill failed: {e}"))?;
            LoadedBackend::Gemma4 {
                base_model,
                system_kv_tokens,
            }
        }
        "gemma3" | "gemma2" | "gemma" => {
            let b = Gemma3Backend::from_gguf(mmap.clone(), &ct, &mut cursor, &tokenizer)?;
            LoadedBackend::Gemma3(b)
        }
        other => {
            return Err(format!("unsupported GGUF architecture `{other}`"));
        }
    };

    let system_kv_tokens = match &backend {
        LoadedBackend::Gemma3(b) => b.system_kv_tokens(),
        LoadedBackend::Gemma4 {
            system_kv_tokens, ..
        } => *system_kv_tokens,
    };

    let info = ModelRuntimeInfo {
        loaded: true,
        arch,
        model_path: path.display().to_string(),
        quantized_format: quant_format,
        pinned_idle_cpus,
        system_kv_tokens,
    };

    Ok((
        WorkerState {
            tokenizer,
            masker,
            backend,
        },
        info,
    ))
}

impl LlmConstrainedEngine for GemmaLlmHarness {
    fn infer_tool(
        &self,
        user_prompt: &str,
        recent_events: &[KernelEvent],
    ) -> Result<LlmInferenceOutcome, String> {
        let Some(worker) = &self.worker else {
            return Err(format!(
                "LLM model not loaded at `{}` ({})",
                self.info.model_path, self.info.quantized_format
            ));
        };

        let (reply_tx, reply_rx) = mpsc::channel();
        {
            let guard = worker
                .tx
                .lock()
                .map_err(|_| "inference worker channel mutex poisoned".to_string())?;
            guard
                .send(WorkerRequest::Infer {
                    user_prompt: user_prompt.to_string(),
                    recent_events: recent_events.to_vec(),
                    reply: reply_tx,
                })
                .map_err(|_| "inference worker thread terminated".to_string())?;
        }

        reply_rx
            .recv()
            .map_err(|_| "inference worker dropped reply channel".to_string())?
    }

    fn model_info(&self) -> ModelRuntimeInfo {
        self.info.clone()
    }
}

fn format_dynamic_turn(user_prompt: &str, recent_events: &[KernelEvent]) -> String {
    if recent_events.is_empty() {
        return user_prompt.to_string();
    }
    let mut s = String::from("Recent kernel events:\n");
    for ev in recent_events.iter().take(5) {
        s.push_str(&format!("- {ev}\n"));
    }
    s.push_str("Request: ");
    s.push_str(user_prompt);
    s
}

fn run_inference(
    state: &mut WorkerState,
    user_prompt: &str,
    recent_events: &[KernelEvent],
) -> Result<LlmInferenceOutcome, String> {
    let t0 = Instant::now();
    let dynamic_turn = format_dynamic_turn(user_prompt, recent_events);

    let (raw_json, generated_tokens) = match &state.backend {
        LoadedBackend::Gemma3(b) => b.generate_constrained(
            &state.tokenizer,
            &mut state.masker,
            &dynamic_turn,
            DEFAULT_MAX_GEN_TOKENS,
        )?,
        LoadedBackend::Gemma4 {
            base_model,
            system_kv_tokens,
        } => generate_gemma4_constrained(
            base_model,
            *system_kv_tokens,
            &state.tokenizer,
            &mut state.masker,
            &dynamic_turn,
            DEFAULT_MAX_GEN_TOKENS,
        )?,
    };

    let tool: SysAdminTool = serde_json::from_str(raw_json.trim())
        .map_err(|e| format!("grammar output `{raw_json}` failed SysAdminTool parse: {e}"))?;
    tool.validate()
        .map_err(|e| format!("tool `{raw_json}` failed contract validation: {e}"))?;

    let elapsed_ms = t0.elapsed().as_millis() as u64;
    let secs = t0.elapsed().as_secs_f32();
    let tokens_per_sec = if secs > 0.0 {
        (generated_tokens as f32) / secs
    } else {
        0.0
    };

    Ok(LlmInferenceOutcome {
        raw_json,
        tool,
        generated_tokens,
        elapsed_ms,
        tokens_per_sec,
    })
}

fn generate_gemma4_constrained(
    base_model: &Gemma4Weights,
    system_kv_tokens: usize,
    tokenizer: &GemmaTokenizer,
    masker: &mut SysAdminToolMasker,
    dynamic_user_turn: &str,
    max_gen_tokens: usize,
) -> Result<(String, usize), String> {
    let mut session = base_model.clone();
    let suffix_text = tokenizer.format_user_suffix(dynamic_user_turn);
    let suffix_tokens = tokenizer.encode(&suffix_text, false);
    if suffix_tokens.is_empty() {
        return Err("encoded user turn suffix is empty".to_string());
    }

    let mut dfa_state = masker.start_session();
    let mut allowed_ids = masker.allowed_token_ids(dfa_state);

    let suffix_tensor = Tensor::new(suffix_tokens.as_slice(), &Device::Cpu)
        .and_then(|t| t.unsqueeze(0))
        .map_err(|e| format!("gemma4 suffix tensor error: {e}"))?;
    let mut logit_pairs = session
        .forward_subset(&suffix_tensor, system_kv_tokens, &allowed_ids)
        .map_err(|e| format!("gemma4 suffix prefill failed: {e}"))?;

    let mut pos = system_kv_tokens + suffix_tokens.len();
    let mut generated = Vec::with_capacity(max_gen_tokens);

    for _step in 0..max_gen_tokens {
        let (next_tok_u32, best_logit) = logit_pairs
            .iter()
            .copied()
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .ok_or_else(|| "no grammar-allowed logits available".to_string())?;
        if !best_logit.is_finite() {
            return Err("all grammar-masked logits were -inf".to_string());
        }

        match masker.advance(dfa_state, next_tok_u32)? {
            None => break,
            Some(next_state) => {
                dfa_state = next_state;
                generated.push(next_tok_u32);
            }
        }

        allowed_ids = masker.allowed_token_ids(dfa_state);
        let input = Tensor::new(&[next_tok_u32], &Device::Cpu)
            .and_then(|t| t.unsqueeze(0))
            .map_err(|e| format!("tensor error: {e}"))?;
        logit_pairs = session
            .forward_subset(&input, pos, &allowed_ids)
            .map_err(|e| format!("gemma4 decode step failed: {e}"))?;
        pos += 1;
    }

    if !masker.is_complete(dfa_state) {
        let partial = tokenizer.decode(&generated, true);
        return Err(format!(
            "decode reached max_gen_tokens ({max_gen_tokens}) before completing JSON: `{partial}`"
        ));
    }

    Ok((tokenizer.decode(&generated, true), generated.len()))
}

fn detect_quant_format(ct: &gguf_file::Content) -> String {
    if let Some(info) = ct.tensor_infos.get("blk.0.ffn_gate.weight") {
        return format!("{:?}", info.ggml_dtype);
    }
    if let Some(ft) = ct
        .metadata
        .get("general.file_type")
        .and_then(|v| v.to_u32().ok())
    {
        return format!("gguf_file_type_{ft}");
    }
    "gguf".to_string()
}

/// Estimate eager heap RAM required for model weights (excluding `mmap`-backed lazy
/// `per_layer_token_embd.weight` and `token_embd.weight` when tied) plus 48 MiB runtime
/// headroom, and refuse cleanly before allocation if `/proc/meminfo` `MemAvailable` is lower.
fn estimate_eager_heap_bytes(ct: &gguf_file::Content) -> u64 {
    let has_explicit_output = ct.tensor_infos.contains_key("output.weight");
    let mut eager_bytes: u64 = 0;

    for (name, info) in &ct.tensor_infos {
        if name == "per_layer_token_embd.weight" {
            continue;
        }
        if name == "token_embd.weight" && !has_explicit_output {
            continue;
        }
        let elems = info.shape.elem_count() as u64;
        let bsz = info.ggml_dtype.block_size() as u64;
        let tsz = info.ggml_dtype.type_size() as u64;
        if bsz > 0 {
            eager_bytes = eager_bytes.saturating_add((elems / bsz).saturating_mul(tsz));
        }
    }
    // ~192 MiB headroom for 262k tokenizer/DFA tries, KV caches, and Candle scratch buffers.
    eager_bytes.saturating_add(192 * 1024 * 1024)
}

fn read_proc_mem_available_bytes() -> Option<u64> {
    let content = std::fs::read_to_string("/proc/meminfo").ok()?;
    for line in content.lines() {
        if let Some(rest) = line.strip_prefix("MemAvailable:") {
            let kib: u64 = rest.split_whitespace().next()?.parse().ok()?;
            return Some(kib.saturating_mul(1024));
        }
    }
    None
}

fn check_mem_available_before_load(ct: &gguf_file::Content) -> Result<(), String> {
    let estimated = estimate_eager_heap_bytes(ct);
    if let Some(avail) = read_proc_mem_available_bytes() {
        if estimated > avail {
            return Err(format!(
                "insufficient RAM: model requires ~{} MiB eager heap (excl. lazy mmap embeddings), only {} MiB MemAvailable",
                estimated / (1024 * 1024),
                avail / (1024 * 1024)
            ));
        }
    }
    Ok(())
}

/// Pin the current inference worker thread to at most 2 CPU cores and set `SCHED_IDLE`.
/// Degrades cleanly if `sched_setaffinity` or `sched_setscheduler` is unpermitted.
fn pin_current_thread_idle_2cores() -> Vec<usize> {
    let mut avail = Vec::new();
    // SAFETY: `cpu_set_t` is plain POD bitmask zero-initialized before `sched_getaffinity`.
    unsafe {
        let mut cur_set: libc::cpu_set_t = std::mem::zeroed();
        if libc::sched_getaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &mut cur_set) == 0 {
            for cpu in 0..libc::CPU_SETSIZE as usize {
                if libc::CPU_ISSET(cpu, &cur_set) {
                    avail.push(cpu);
                }
            }
        }
    }
    if avail.is_empty() {
        let n = std::thread::available_parallelism()
            .map(|p| p.get())
            .unwrap_or(1);
        avail.extend(0..n);
    }

    // Prefer the last up-to-2 cores so core 0 stays completely free for PID 1 and IRQs.
    let start = avail.len().saturating_sub(2);
    let selected: Vec<usize> = avail[start..].to_vec();

    let mut pinned = Vec::new();
    // SAFETY: `target_set` is zeroed and populated with valid online CPU indices; `pid=0` targets current thread.
    unsafe {
        let mut target_set: libc::cpu_set_t = std::mem::zeroed();
        libc::CPU_ZERO(&mut target_set);
        for &cpu in &selected {
            libc::CPU_SET(cpu, &mut target_set);
        }
        if libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &target_set) == 0 {
            pinned = selected;
        }
    }

    // SAFETY: `sched_param` is POD (`sched_priority: 0` required for `SCHED_IDLE`, zeroed for musl extra fields); `pid=0` targets current thread.
    unsafe {
        let mut param: libc::sched_param = std::mem::zeroed();
        param.sched_priority = 0;
        let _ = libc::sched_setscheduler(0, libc::SCHED_IDLE, &param);
    }

    pinned
}

/// Best-effort fallback: if a prior caller in the same process (e.g. a sibling unit test)
/// initialized `candle-bp-*` threads before `GemmaLlmHarness::load_from_path`, ensure those
/// barrier-pool threads are also constrained to `pinned_cpus` and `SCHED_IDLE`.
fn enforce_candle_bp_idle(pinned_cpus: &[usize]) {
    if pinned_cpus.is_empty() {
        return;
    }
    let Ok(entries) = std::fs::read_dir("/proc/self/task") else {
        return;
    };
    for entry in entries.flatten() {
        let Some(tid_str) = entry.file_name().to_str().map(str::to_string) else {
            continue;
        };
        let Ok(tid) = tid_str.parse::<libc::pid_t>() else {
            continue;
        };
        let comm_path = entry.path().join("comm");
        let Ok(comm) = std::fs::read_to_string(comm_path) else {
            continue;
        };
        if comm.trim().starts_with("candle-bp-") {
            // SAFETY: `tid` is a live kernel thread ID in `/proc/self/task`; POD structs are zeroed before syscalls.
            unsafe {
                let mut set: libc::cpu_set_t = std::mem::zeroed();
                libc::CPU_ZERO(&mut set);
                for &cpu in pinned_cpus {
                    libc::CPU_SET(cpu, &mut set);
                }
                let _ = libc::sched_setaffinity(tid, std::mem::size_of::<libc::cpu_set_t>(), &set);
                let mut param: libc::sched_param = std::mem::zeroed();
                param.sched_priority = 0;
                let _ = libc::sched_setscheduler(tid, libc::SCHED_IDLE, &param);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    #[test]
    fn unloaded_harness_returns_clean_error_when_model_absent() {
        let h = GemmaLlmHarness::unloaded_with_reason("/nonexistent/model.gguf", "absent");
        let info = h.model_info();
        assert!(!info.loaded);
        let err = h.infer_tool("show memory", &[]).unwrap_err();
        assert!(err.contains("not loaded"));
    }

    #[test]
    fn real_functiongemma_270m_constrained_inference_if_present() {
        let path = PathBuf::from("/home/srgtuszy/projects/svc0-os/artifacts/models/tiny/model.gguf");
        if !path.exists() {
            eprintln!("skipping real FunctionGemma test: {} not present", path.display());
            return;
        }

        let harness = GemmaLlmHarness::load_from_path(&path).expect("load FunctionGemma-270M");
        let info = harness.model_info();
        assert!(info.loaded);
        assert_eq!(info.arch, "gemma3");
        assert!(info.system_kv_tokens > 40);
        assert!(!info.pinned_idle_cpus.is_empty());
        assert!(info.pinned_idle_cpus.len() <= 2);

        let outcome = harness
            .infer_tool("what is eating memory right now?", &[])
            .expect("constrained inference");
        let status = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
        let parse_status_kib = |prefix: &str| -> u64 {
            status
                .lines()
                .find(|l| l.starts_with(prefix))
                .and_then(|l| l.split_whitespace().nth(1))
                .and_then(|n| n.parse::<u64>().ok())
                .unwrap_or(0)
        };
        let vm_rss_kib = parse_status_kib("VmRSS:");
        let rss_anon_kib = parse_status_kib("RssAnon:");
        let rss_file_kib = parse_status_kib("RssFile:");
        eprintln!(
            "FunctionGemma-270M outcome: json={} tool={:?} tokens={} elapsed={}ms tok/s={:.2} cpus={:?} VmRSS={}MiB RssAnon={}MiB RssFile={}MiB",
            outcome.raw_json,
            outcome.tool,
            outcome.generated_tokens,
            outcome.elapsed_ms,
            outcome.tokens_per_sec,
            info.pinned_idle_cpus,
            vm_rss_kib / 1024,
            rss_anon_kib / 1024,
            rss_file_kib / 1024
        );
        // Verify non-reclaimable anonymous RSS stays well under 350 MiB (fits 512 MB VM cleanly).
        if rss_anon_kib > 0 {
            assert!(
                rss_anon_kib < 350 * 1024,
                "RssAnon={} MiB exceeded 350 MiB budget",
                rss_anon_kib / 1024
            );
        }

        let intent_cases = [
            "how much memory is free?",
            "list top processes",
            "check disk space",
            "show network interfaces",
            "kill process 4242",
            "bring eth0 down",
            "power off the machine",
        ];
        let mut routed = Vec::new();
        for p in intent_cases {
            let res = harness.infer_tool(p, &[]).expect("intent infer");
            eprintln!("  INTENT `{p}` -> {:?} ({}ms, {:.1} tok/s)", res.tool, res.elapsed_ms, res.tokens_per_sec);
            routed.push(res.tool);
        }
        assert_eq!(routed[0], SysAdminTool::GetMemoryStats);
        assert!(matches!(routed[1], SysAdminTool::ListProcesses { .. }));
        assert!(matches!(routed[2], SysAdminTool::GetDiskUsage { .. }));
        assert_eq!(routed[3], SysAdminTool::ListNetInterfaces);
        assert_eq!(
            routed[4],
            SysAdminTool::KillProcess {
                pid: 4242,
                signal: abi_contract::SignalKind::SIGKILL
            }
        );
        assert_eq!(
            routed[6],
            SysAdminTool::SystemReboot {
                mode: abi_contract::RebootMode::PowerOff
            }
        );
        let reparsed: SysAdminTool = serde_json::from_str(&outcome.raw_json).unwrap();
        assert_eq!(reparsed, outcome.tool);
        assert!(outcome.tool.validate().is_ok());

        // Verify `gemma-infer` and any `candle-bp-*` threads are pinned to <=2 CPUs and SCHED_IDLE.
        for entry in std::fs::read_dir("/proc/self/task").unwrap().flatten() {
            let tid: libc::pid_t = entry.file_name().to_str().unwrap().parse().unwrap();
            let comm = std::fs::read_to_string(entry.path().join("comm")).unwrap();
            let comm = comm.trim();
            if comm == "gemma-infer" || comm.starts_with("candle-bp-") {
                // SAFETY: `tid` is an active thread in `/proc/self/task`.
                let policy = unsafe { libc::sched_getscheduler(tid) };
                assert_eq!(
                    policy, libc::SCHED_IDLE,
                    "thread `{comm}` (tid={tid}) policy={policy}, expected SCHED_IDLE ({})",
                    libc::SCHED_IDLE
                );
                // SAFETY: `set` is zeroed POD `cpu_set_t` passed to `sched_getaffinity`.
                let allowed_count = unsafe {
                    let mut set: libc::cpu_set_t = std::mem::zeroed();
                    assert_eq!(
                        libc::sched_getaffinity(tid, std::mem::size_of::<libc::cpu_set_t>(), &mut set),
                        0
                    );
                    (0..libc::CPU_SETSIZE as usize)
                        .filter(|&c| libc::CPU_ISSET(c, &set))
                        .count()
                };
                assert!(
                    (1..=2).contains(&allowed_count),
                    "thread `{comm}` (tid={tid}) allowed_cpus={allowed_count}, expected 1..=2"
                );
            }
        }
    }
}

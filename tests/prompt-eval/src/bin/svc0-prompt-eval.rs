//! CLI runner and persistent `--serve-stdio` JSONL worker for `svc0-prompt-eval`.
//!
//! Usage:
//!   # Run full or filtered ADK .evalset.json benchmark against a Gemma GGUF profile:
//!   svc0-prompt-eval --profile gemma4 --json-out scorecard.json --predictions-out preds.jsonl
//!
//!   # Run persistent JSONL worker over stdin/stdout for `google-adk` (`adk eval` / `pytest`):
//!   svc0-prompt-eval --serve-stdio --profile tiny

use std::fs::File;
use std::io::{self, BufRead, BufWriter, Write};
use std::path::PathBuf;
use std::sync::Arc;

use abi_contract::{
    AgentDecision, AgentStepOutcome, ConversationTurn, KernelEvent, LlmConstrainedEngine,
    LlmInferenceOutcome, ModelRuntimeInfo, SysAdminTool,
};
use llm_harness::{synthesize_natural_english_reply, GemmaLlmHarness};
use serde::{Deserialize, Serialize};
use svc0_prompt_eval::{
    load_evalsets, render_markdown_report, resolve_model_path, run_eval_suite, EvalSessionHarness,
};

/// Wraps a real `LlmConstrainedEngine` (`GemmaLlmHarness`), delegating 100% of constrained
/// tool/ReAct decisions (`infer_tool` + `infer_agent_step`) to the live GGUF model while
/// replacing post-trajectory 128-token unconstrained English prose streaming with deterministic
/// grounded synthesis (`--skip-english-gen`) for 5x-8x faster trajectory sweeps.
struct FastTrajectoryWrapper {
    inner: Arc<dyn LlmConstrainedEngine>,
}

impl LlmConstrainedEngine for FastTrajectoryWrapper {
    fn infer_tool(
        &self,
        user_prompt: &str,
        recent_events: &[KernelEvent],
    ) -> Result<LlmInferenceOutcome, String> {
        self.inner.infer_tool(user_prompt, recent_events)
    }

    fn infer_tool_with_plugins(
        &self,
        user_prompt: &str,
        recent_events: &[KernelEvent],
        candidate_plugins: &[abi_contract::PluginSpec],
    ) -> Result<LlmInferenceOutcome, String> {
        self.inner
            .infer_tool_with_plugins(user_prompt, recent_events, candidate_plugins)
    }

    fn model_info(&self) -> ModelRuntimeInfo {
        self.inner.model_info()
    }

    fn infer_agent_step(
        &self,
        history: &[ConversationTurn],
        recent_events: &[KernelEvent],
        step_index: usize,
    ) -> Result<AgentStepOutcome, String> {
        self.inner.infer_agent_step(history, recent_events, step_index)
    }

    fn infer_agent_step_with_plugins(
        &self,
        history: &[ConversationTurn],
        recent_events: &[KernelEvent],
        step_index: usize,
        candidate_plugins: &[abi_contract::PluginSpec],
    ) -> Result<AgentStepOutcome, String> {
        self.inner.infer_agent_step_with_plugins(
            history,
            recent_events,
            step_index,
            candidate_plugins,
        )
    }

    fn stream_english_reply(
        &self,
        history: &[ConversationTurn],
        recent_events: &[KernelEvent],
        on_token: &mut dyn FnMut(&str),
    ) -> Result<String, String> {
        let reply = synthesize_natural_english_reply(history, recent_events);
        on_token(&reply);
        Ok(reply)
    }
}

struct HeuristicMockEngine;

impl LlmConstrainedEngine for HeuristicMockEngine {
    fn infer_tool(
        &self,
        user_prompt: &str,
        _recent_events: &[KernelEvent],
    ) -> Result<LlmInferenceOutcome, String> {
        let p = user_prompt.to_ascii_lowercase();
        let tool = if p.contains("memory") || p.contains("ram") {
            SysAdminTool::GetMemoryStats
        } else if p.contains("disk") || p.contains("storage") || p.contains("space") {
            SysAdminTool::GetDiskUsage { path: None }
        } else if p.contains("wifi") && p.contains("scan") {
            SysAdminTool::ScanWifiNetworks
        } else if p.contains("wifi") {
            SysAdminTool::GetWifiStatus
        } else if p.contains("network") || p.contains("eth0") || p.contains("interfaces") {
            SysAdminTool::ListNetInterfaces
        } else if p.contains("service") && p.contains("list") {
            SysAdminTool::ListServices
        } else {
            SysAdminTool::ListProcesses { limit: None }
        };
        let raw_json = serde_json::to_string(&tool).unwrap();
        Ok(LlmInferenceOutcome {
            raw_json,
            tool,
            generated_tokens: 6,
            elapsed_ms: 1,
            tokens_per_sec: 6000.0,
        })
    }

    fn model_info(&self) -> ModelRuntimeInfo {
        ModelRuntimeInfo {
            loaded: true,
            arch: "mock".into(),
            model_path: "in-memory-mock".into(),
            quantized_format: "MOCK".into(),
            pinned_idle_cpus: vec![],
            system_kv_tokens: 0,
        }
    }

    fn infer_agent_step(
        &self,
        history: &[ConversationTurn],
        recent_events: &[KernelEvent],
        step_index: usize,
    ) -> Result<AgentStepOutcome, String> {
        if step_index > 0 {
            return Ok(AgentStepOutcome {
                raw_json: r#"{"action":"reply"}"#.into(),
                decision: AgentDecision::Reply,
                generated_tokens: 1,
                elapsed_ms: 0,
                tokens_per_sec: 1000.0,
            });
        }
        let last_user = history
            .iter()
            .rev()
            .find(|t| t.role == abi_contract::TurnRole::User)
            .map(|t| t.content.as_str())
            .unwrap_or("");
        if last_user.eq_ignore_ascii_case("hello there!") {
            return Ok(AgentStepOutcome {
                raw_json: r#"{"action":"reply"}"#.into(),
                decision: AgentDecision::Reply,
                generated_tokens: 1,
                elapsed_ms: 0,
                tokens_per_sec: 1000.0,
            });
        }
        let out = self.infer_tool(last_user, recent_events)?;
        Ok(AgentStepOutcome {
            raw_json: out.raw_json,
            decision: AgentDecision::Tool { tool: out.tool },
            generated_tokens: out.generated_tokens,
            elapsed_ms: out.elapsed_ms,
            tokens_per_sec: out.tokens_per_sec,
        })
    }
}

#[derive(Debug, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
enum StdioRequest {
    Ping,
    Reset {
        #[serde(default = "default_true")]
        auto_approve: bool,
        #[serde(default)]
        meta: Option<svc0_prompt_eval::Svc0CaseMeta>,
    },
    Turn {
        prompt: String,
    },
}

fn default_true() -> bool {
    true
}

#[derive(Debug, Serialize)]
struct StdioTurnResponse {
    ok: bool,
    raw_output: String,
    tool_calls: Vec<svc0_prompt_eval::matcher::NormalizedToolCall>,
    gemma_traces: Vec<String>,
    tool_summaries: Vec<String>,
    reply_text: String,
    pending_confirmation: bool,
    executed_mutations: usize,
    elapsed_ms: u64,
    os_state: serde_json::Value,
}

fn load_engine(profile: &str) -> Result<Arc<dyn LlmConstrainedEngine>, String> {
    if profile == "mock" {
        return Ok(Arc::new(HeuristicMockEngine));
    }
    let path = resolve_model_path(profile).ok_or_else(|| {
        format!(
            "GGUF model for profile '{profile}' not found (run `just models {profile}` or set SVC0_MODEL_PATH)"
        )
    })?;
    let harness = GemmaLlmHarness::load_from_path(&path)?;
    Ok(Arc::new(harness))
}

fn run_stdio_server(mut harness: EvalSessionHarness) -> Result<(), String> {
    let stdin = io::stdin();
    let mut stdout = io::stdout().lock();

    for line_res in stdin.lock().lines() {
        let line = line_res.map_err(|e| format!("stdin read error: {e}"))?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let req: StdioRequest = match serde_json::from_str(trimmed) {
            Ok(r) => r,
            Err(e) => {
                let err_json = serde_json::json!({"ok": false, "error": format!("invalid request: {e}")});
                writeln!(stdout, "{err_json}").map_err(|e| e.to_string())?;
                stdout.flush().map_err(|e| e.to_string())?;
                continue;
            }
        };
        match req {
            StdioRequest::Ping => {
                let info = &harness.model_info;
                let pong = serde_json::json!({
                    "ok": true,
                    "arch": info.arch,
                    "quantized_format": info.quantized_format,
                    "system_kv_tokens": info.system_kv_tokens,
                });
                writeln!(stdout, "{pong}").map_err(|e| e.to_string())?;
                stdout.flush().map_err(|e| e.to_string())?;
            }
            StdioRequest::Reset { auto_approve, meta } => {
                if let Some(m) = meta {
                    harness.reset_case(&m);
                } else {
                    harness.reset(auto_approve);
                }
                let resp = serde_json::json!({
                    "ok": true,
                    "os_state": harness.snapshot_ui_state(),
                });
                writeln!(stdout, "{resp}").map_err(|e| e.to_string())?;
                stdout.flush().map_err(|e| e.to_string())?;
            }
            StdioRequest::Turn { prompt } => {
                let (trace, executed_mutations) = harness.step_turn(&prompt);
                let resp = StdioTurnResponse {
                    ok: true,
                    raw_output: trace.raw_output,
                    tool_calls: trace.proposed_normalized,
                    gemma_traces: trace.gemma_traces,
                    tool_summaries: trace.tool_summaries,
                    reply_text: trace.reply_text,
                    pending_confirmation: trace.pending_confirmation,
                    executed_mutations,
                    elapsed_ms: trace.elapsed_ms,
                    os_state: harness.snapshot_ui_state(),
                };
                let s = serde_json::to_string(&resp).map_err(|e| e.to_string())?;
                writeln!(stdout, "{s}").map_err(|e| e.to_string())?;
                stdout.flush().map_err(|e| e.to_string())?;
            }
        }
    }
    Ok(())
}

fn main() {
    let mut profile = String::from("svc0");
    let mut slice_filter: Option<String> = None;
    let mut case_limit: Option<usize> = None;
    let mut json_out: Option<PathBuf> = None;
    let mut predictions_out: Option<PathBuf> = None;
    let mut markdown_out: Option<PathBuf> = None;
    let mut serve_stdio = false;
    let mut skip_english_gen = false;

    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--profile" => profile = args.next().expect("--profile requires value"),
            "--slice" => slice_filter = args.next(),
            "--limit" => {
                case_limit = Some(
                    args.next()
                        .expect("--limit requires integer")
                        .parse()
                        .expect("invalid --limit"),
                )
            }
            "--json-out" => json_out = Some(PathBuf::from(args.next().expect("--json-out path"))),
            "--predictions-out" => {
                predictions_out = Some(PathBuf::from(args.next().expect("--predictions-out path")))
            }
            "--markdown-out" => {
                markdown_out = Some(PathBuf::from(args.next().expect("--markdown-out path")))
            }
            "--serve-stdio" => serve_stdio = true,
            "--skip-english-gen" => skip_english_gen = true,
            "-h" | "--help" => {
                eprintln!(
                    "Usage: svc0-prompt-eval [--profile svc0|svc0-mixed|tiny|gemma3-1b|gemma4|mock] [--slice SUBSTR] [--limit N] [--skip-english-gen] [--json-out FILE] [--predictions-out FILE] [--markdown-out FILE] [--serve-stdio]"
                );
                return;
            }
            other => {
                eprintln!("Unknown argument: {other}");
                std::process::exit(2);
            }
        }
    }

    let raw_engine = match load_engine(&profile) {
        Ok(e) => e,
        Err(err) => {
            eprintln!("[prompt-eval] error: {err}");
            std::process::exit(1);
        }
    };
    let engine: Arc<dyn LlmConstrainedEngine> = if skip_english_gen {
        Arc::new(FastTrajectoryWrapper { inner: raw_engine })
    } else {
        raw_engine
    };
    let mut harness = EvalSessionHarness::new(engine);

    if serve_stdio {
        if let Err(err) = run_stdio_server(harness) {
            eprintln!("[prompt-eval] stdio server error: {err}");
            std::process::exit(1);
        }
        return;
    }

    let evalsets = load_evalsets(slice_filter.as_deref()).expect("load ADK evalsets");
    eprintln!(
        "[prompt-eval] loaded {} evalset(s) for profile={} (arch={}, fmt={}, sys_kv_tokens={})",
        evalsets.len(),
        profile,
        harness.model_info.arch,
        harness.model_info.quantized_format,
        harness.model_info.system_kv_tokens
    );

    let (scorecard, predictions) =
        run_eval_suite(&profile, &mut harness, &evalsets, case_limit);
    let md = render_markdown_report(&scorecard, &predictions);
    println!("{md}");

    if let Some(p) = json_out {
        if let Some(parent) = p.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let body = serde_json::to_string_pretty(&scorecard).expect("serialize scorecard");
        std::fs::write(&p, body + "\n").expect("write scorecard json");
    }

    if let Some(p) = predictions_out {
        if let Some(parent) = p.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let f = File::create(&p).expect("create predictions jsonl");
        let mut w = BufWriter::new(f);
        for rec in &predictions {
            let line = serde_json::to_string(rec).expect("serialize prediction");
            writeln!(w, "{line}").expect("write prediction line");
        }
        w.flush().expect("flush predictions");
    }

    if let Some(p) = markdown_out {
        if let Some(parent) = p.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        std::fs::write(&p, md).expect("write markdown report");
    }
}

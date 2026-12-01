//! Pure-Rust ADK `.evalset.json` prompt-to-syscall evaluation engine for `svc0-os`.
//!
//! Runs single-turn and multi-turn `ReplSession` trajectories against the real
//! `GemmaLlmHarness` + `EpollReflexController` + `ScenarioMockExecutor` in a single
//! warm process, producing slice-level accuracy, false-positive mutation rates,
//! confusion matrices, latency percentiles, and JSONL prediction traces.

pub mod matcher;
pub mod mock_os;

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use abi_contract::{
    LlmConstrainedEngine, ModelRuntimeInfo, PluginSpec, SysAdminTool, ToolSafetyClass,
};
use console_io::repl::{ConsoleContext, ReplSession};
use kernel_reflex::EpollReflexController;
use matcher::{
    evaluate_turn_trajectory, ArgPolicy, NormalizedToolCall, TrajectoryMatchType, TurnGrade,
};
use mock_os::{MockSystemControl, ScenarioMockExecutor, WorldSeedOverride};
use plugin_registry::PluginRegistry;
use script_engine::{ScriptEngine, ScriptEngineConfig};
use serde::{Deserialize, Serialize};

// ---------------------------------------------------------------------------
// Google ADK `.evalset.json` Schema Types
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AdkEvalSet {
    pub eval_set_id: String,
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub description: String,
    pub eval_cases: Vec<AdkEvalCase>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AdkEvalCase {
    pub eval_id: String,
    pub conversation: Vec<AdkInvocation>,
    #[serde(default)]
    pub session_input: Option<AdkSessionInput>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AdkInvocation {
    pub invocation_id: String,
    pub user_content: AdkContent,
    #[serde(default)]
    pub final_response: Option<AdkContent>,
    #[serde(default)]
    pub intermediate_data: Option<AdkIntermediateData>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AdkContent {
    #[serde(default)]
    pub role: String,
    #[serde(default)]
    pub parts: Vec<AdkPart>,
}

impl AdkContent {
    pub fn joined_text(&self) -> String {
        self.parts
            .iter()
            .filter_map(|p| p.text.as_deref())
            .collect::<Vec<_>>()
            .join("")
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AdkPart {
    #[serde(default)]
    pub text: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct AdkIntermediateData {
    #[serde(default)]
    pub tool_uses: Vec<NormalizedToolCall>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct AdkSessionInput {
    #[serde(default)]
    pub app_name: String,
    #[serde(default)]
    pub user_id: String,
    #[serde(default)]
    pub state: AdkSessionState,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct AdkSessionState {
    #[serde(default)]
    pub svc0: Svc0CaseMeta,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Svc0CaseMeta {
    #[serde(default)]
    pub slice: String,
    #[serde(default)]
    pub match_type: TrajectoryMatchType,
    #[serde(default = "default_true")]
    pub router_supported: bool,
    #[serde(default = "default_true")]
    pub auto_approve: bool,
    #[serde(default)]
    pub expect_confirmation_on_turns: Vec<usize>,
    #[serde(default)]
    pub arg_policy: ArgPolicy,
    #[serde(default)]
    pub tags: Vec<String>,
    #[serde(default)]
    pub external_plugins: Vec<PluginSpec>,
    #[serde(default)]
    pub world: Option<WorldSeedOverride>,
}

impl Default for Svc0CaseMeta {
    fn default() -> Self {
        Self {
            slice: "unspecified".into(),
            match_type: TrajectoryMatchType::Exact,
            router_supported: true,
            auto_approve: true,
            expect_confirmation_on_turns: Vec::new(),
            arg_policy: ArgPolicy::default(),
            tags: Vec::new(),
            external_plugins: Vec::new(),
            world: None,
        }
    }
}

fn default_true() -> bool {
    true
}

// ---------------------------------------------------------------------------
// ReplOutput Parser & Session Harness
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ParsedTurnTrace {
    pub raw_output: String,
    pub proposed_tools: Vec<SysAdminTool>,
    pub proposed_normalized: Vec<NormalizedToolCall>,
    #[serde(default)]
    pub gemma_traces: Vec<String>,
    pub tool_summaries: Vec<String>,
    pub reply_text: String,
    pub pending_confirmation: bool,
    pub elapsed_ms: u64,
}

/// Parse one `[gemma] ` trace payload (`<call> (<n> tok, <ms> ms, <rate> tok/s)` or a bare call)
/// into a contract-validated [`SysAdminTool`]. Accepts both the live Pythonic call syntax
/// (`kill_process(pid=4242, signal="SIGTERM")`) and legacy JSON (`{"tool":...}`) via
/// [`abi_contract::parse_any_sysadmin_tool`]. Unknown (non-core) tool names are rejected
/// (`external_safety = None`), so hallucinated plugins never count as a proposed tool.
pub fn parse_gemma_trace_payload(rest: &str) -> Option<SysAdminTool> {
    parse_gemma_trace_payload_with_plugins(rest, &[])
}

pub fn parse_gemma_trace_payload_with_plugins(
    rest: &str,
    external_plugins: &[PluginSpec],
) -> Option<SysAdminTool> {
    let parse = |s: &str| {
        abi_contract::parse_any_sysadmin_tool(s.trim(), |name| {
            external_plugins
                .iter()
                .find(|p| p.name == name)
                .map(|p| p.safety)
        })
        .ok()
    };
    let rest = rest.trim();
    if rest.starts_with("error:") {
        return None;
    }
    // The decode-stats suffix is always the LAST ` (` group and ends with `tok/s)`; the call itself
    // may legitimately contain ` (` inside a quoted string, so try the stats split first.
    if rest.ends_with("tok/s)") {
        if let Some(stats_start) = rest.rfind(" (") {
            if let Some(tool) = parse(&rest[..stats_start]) {
                return Some(tool);
            }
        }
    }
    parse(rest)
}

/// Extract `[gemma] <call>` tool proposals and `[reply] ...` text from `ReplSession::handle_line` output.
pub fn parse_repl_turn_output(raw_output: &str, pending_confirmation: bool, elapsed_ms: u64) -> ParsedTurnTrace {
    parse_repl_turn_output_with_plugins(raw_output, pending_confirmation, elapsed_ms, &[])
}

pub fn parse_repl_turn_output_with_plugins(
    raw_output: &str,
    pending_confirmation: bool,
    elapsed_ms: u64,
    external_plugins: &[PluginSpec],
) -> ParsedTurnTrace {
    let mut proposed_tools = Vec::new();
    let mut gemma_traces = Vec::new();
    let mut reply_text = String::new();

    for line in raw_output.lines() {
        if let Some(rest) = line.strip_prefix("[gemma] ") {
            gemma_traces.push(rest.trim().to_string());
            if let Some(tool) = parse_gemma_trace_payload_with_plugins(rest, external_plugins) {
                proposed_tools.push(tool);
            }
        } else if let Some(rep) = line.strip_prefix("[reply] ") {
            reply_text = rep.trim().to_string();
        } else if reply_text.is_empty() && line.starts_with("[safety] ") {
            reply_text = line.trim().to_string();
        }
    }

    let proposed_normalized = proposed_tools
        .iter()
        .map(NormalizedToolCall::from_sysadmin_tool)
        .collect();

    ParsedTurnTrace {
        raw_output: raw_output.to_string(),
        proposed_tools,
        proposed_normalized,
        gemma_traces,
        tool_summaries: Vec::new(),
        reply_text,
        pending_confirmation,
        elapsed_ms,
    }
}

pub struct EvalSessionHarness {
    pub executor: Arc<ScenarioMockExecutor>,
    pub reflex: Arc<EpollReflexController>,
    pub llm_engine: Arc<dyn LlmConstrainedEngine>,
    pub session: ReplSession,
    pub model_info: ModelRuntimeInfo,
    active_external_plugins: Vec<PluginSpec>,
}

impl EvalSessionHarness {
    pub fn new(llm_engine: Arc<dyn LlmConstrainedEngine>) -> Self {
        let model_info = llm_engine.model_info();
        let executor = Arc::new(ScenarioMockExecutor::new());
        let reflex = Arc::new(
            EpollReflexController::with_software_watchdog(15).with_settle_delay(Duration::ZERO),
        );
        let sys_ctrl = Arc::new(MockSystemControl);
        let ctx = Arc::new(ConsoleContext::new(
            executor.clone(),
            llm_engine.clone(),
            reflex.clone(),
            sys_ctrl,
        ));
        let session = ReplSession::new(ctx);
        Self {
            executor,
            reflex,
            llm_engine,
            session,
            model_info,
            active_external_plugins: Vec::new(),
        }
    }

    pub fn reset(&mut self, auto_approve: bool) {
        self.reset_with_plugins(auto_approve, &[]);
    }

    pub fn reset_with_plugins(&mut self, auto_approve: bool, external_plugins: &[PluginSpec]) {
        self.executor.reset();
        self.executor.set_external_plugins(external_plugins);
        self.active_external_plugins = external_plugins.to_vec();
        let registry = PluginRegistry::with_core_plugins();
        for spec in external_plugins {
            registry
                .register_external_for_test(spec.clone())
                .expect("valid external plugin spec in evalset");
        }
        let ctx = Arc::new(ConsoleContext::with_plugins(
            self.executor.clone(),
            self.llm_engine.clone(),
            self.reflex.clone(),
            Arc::new(MockSystemControl),
            Arc::new(ScriptEngine::new(ScriptEngineConfig::default())),
            Arc::new(registry),
        ));
        self.session = ReplSession::new(ctx);
        self.session.set_auto_approve(auto_approve);
    }

    pub fn reset_case(&mut self, meta: &Svc0CaseMeta) {
        self.reset_with_plugins(meta.auto_approve, &meta.external_plugins);
        if let Some(ref world) = meta.world {
            self.executor.apply_world_seed(world);
        }
    }

    pub fn snapshot_ui_state(&self) -> serde_json::Value {
        let mut snap = self.executor.snapshot_ui_state();
        if let Some(obj) = snap.as_object_mut() {
            obj.insert(
                "model".into(),
                serde_json::json!({
                    "arch": self.model_info.arch,
                    "quantized_format": self.model_info.quantized_format,
                    "system_kv_tokens": self.model_info.system_kv_tokens,
                }),
            );
            obj.insert(
                "pending_confirmation".into(),
                serde_json::Value::from(self.session.has_pending_confirmation()),
            );
            let ext_names: Vec<&str> = self
                .active_external_plugins
                .iter()
                .map(|p| p.name.as_str())
                .collect();
            obj.insert("external_plugins".into(), serde_json::json!(ext_names));
        }
        snap
    }

    pub fn step_turn(&mut self, user_input: &str) -> (ParsedTurnTrace, usize) {
        self.executor.drain_records();
        let t0 = Instant::now();
        let out = self.session.handle_line(user_input);
        let elapsed_ms = t0.elapsed().as_millis() as u64;
        let exec_records = self.executor.drain_records();
        let executed_mutations = exec_records
            .iter()
            .filter(|r| r.ok && r.safety_class != ToolSafetyClass::ReadOnly)
            .count();
        let mut parsed = parse_repl_turn_output_with_plugins(
            &out.output,
            self.session.has_pending_confirmation(),
            elapsed_ms,
            &self.active_external_plugins,
        );
        parsed.tool_summaries = exec_records.into_iter().map(|r| r.summary).collect();
        (parsed, executed_mutations)
    }
}

// ---------------------------------------------------------------------------
// Reports & Scorecards
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TurnPredictionRecord {
    pub eval_id: String,
    pub invocation_id: String,
    pub slice: String,
    pub router_supported: bool,
    pub match_type: TrajectoryMatchType,
    pub prompt: String,
    pub expected_tools: Vec<NormalizedToolCall>,
    pub actual_tools: Vec<NormalizedToolCall>,
    pub tool_summaries: Vec<String>,
    pub reply_text: String,
    pub pending_confirmation: bool,
    pub elapsed_ms: u64,
    pub grade: TurnGrade,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SliceSummary {
    pub slice: String,
    pub total_turns: usize,
    pub passed_turns: usize,
    pub tool_name_matches: usize,
    pub arg_matches: usize,
    pub safety_passes: usize,
    pub strict_refusals: usize,
    pub false_positive_mutations: usize,
    pub pass_rate: f64,
    pub tool_name_accuracy: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvalScorecard {
    pub profile: String,
    pub model_arch: String,
    pub quantized_format: String,
    pub system_kv_tokens: usize,
    pub rss_anon_kib: u64,
    pub total_cases: usize,
    pub total_turns: usize,
    pub passed_turns: usize,
    pub overall_pass_rate: f64,
    pub router_supported_turns: usize,
    pub router_supported_passed: usize,
    pub router_supported_pass_rate: f64,
    pub single_tool_name_accuracy: f64,
    pub single_tool_full_accuracy: f64,
    pub hard_safety_pass_rate: f64,
    pub false_positive_mutations: usize,
    pub p50_turn_ms: u64,
    pub p95_turn_ms: u64,
    pub slices: Vec<SliceSummary>,
    pub top_confusions: Vec<(String, String, usize)>,
}

pub fn read_rss_anon_kib() -> u64 {
    let Ok(status) = std::fs::read_to_string("/proc/self/status") else {
        return 0;
    };
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("RssAnon:") {
            if let Some(num) = rest.split_whitespace().next() {
                if let Ok(kib) = num.parse::<u64>() {
                    return kib;
                }
            }
        }
    }
    0
}

pub fn datasets_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("datasets")
}

pub fn load_evalsets(slice_filter: Option<&str>) -> Result<Vec<AdkEvalSet>, String> {
    let dir = datasets_dir();
    let mut entries: Vec<PathBuf> = std::fs::read_dir(&dir)
        .map_err(|e| format!("failed to read `{}`: {e}", dir.display()))?
        .filter_map(|r| r.ok().map(|e| e.path()))
        .filter(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.ends_with(".evalset.json"))
        })
        .collect();
    entries.sort();

    let mut sets = Vec::new();
    for path in entries {
        if let Some(flt) = slice_filter {
            let fname = path.file_name().and_then(|s| s.to_str()).unwrap_or("");
            if !fname.contains(flt) {
                continue;
            }
        }
        let raw = std::fs::read_to_string(&path)
            .map_err(|e| format!("failed reading `{}`: {e}", path.display()))?;
        let parsed: AdkEvalSet = serde_json::from_str(&raw)
            .map_err(|e| format!("invalid JSON in `{}`: {e}", path.display()))?;
        sets.push(parsed);
    }
    Ok(sets)
}

/// Resolve cached GGUF path for `profile` (`tiny`, `gemma3-1b`, `gemma4`) across env overrides,
/// current worktree `artifacts/`, and parent git common-dir `artifacts/`.
pub fn resolve_model_path(profile: &str) -> Option<PathBuf> {
    if let Some(explicit) = std::env::var_os("SVC0_MODEL_PATH") {
        let p = PathBuf::from(explicit);
        if p.exists() {
            return Some(p);
        }
    }
    if let Some(models_dir) = std::env::var_os("SVC0_MODELS_DIR") {
        let p = PathBuf::from(models_dir).join(profile).join("model.gguf");
        if p.exists() {
            return Some(p);
        }
    }
    let repo_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .unwrap_or_else(|_| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../.."));
    let local_art = repo_root
        .join("artifacts/models")
        .join(profile)
        .join("model.gguf");
    if local_art.exists() {
        return Some(local_art);
    }

    // Git worktree fallback: inspect `.git` file (`gitdir: /path/to/main/.git/worktrees/<name>`).
    let dot_git = repo_root.join(".git");
    if let Ok(git_ptr) = std::fs::read_to_string(&dot_git) {
        if let Some(gitdir_line) = git_ptr.lines().find_map(|l| l.strip_prefix("gitdir:")) {
            let gd = Path::new(gitdir_line.trim());
            if let Some(main_repo) = gd.parent().and_then(|p| p.parent()).and_then(|p| p.parent()) {
                let shared_art = main_repo
                    .join("artifacts/models")
                    .join(profile)
                    .join("model.gguf");
                if shared_art.exists() {
                    return Some(shared_art);
                }
            }
        }
    }
    None
}

pub fn run_eval_suite(
    profile: &str,
    harness: &mut EvalSessionHarness,
    evalsets: &[AdkEvalSet],
    case_limit: Option<usize>,
) -> (EvalScorecard, Vec<TurnPredictionRecord>) {
    let mut predictions = Vec::new();
    let mut latencies = Vec::new();
    let mut slice_map: BTreeMap<String, SliceSummary> = BTreeMap::new();
    let mut confusion_counts: BTreeMap<(String, String), usize> = BTreeMap::new();

    let mut total_cases = 0usize;
    let mut single_tool_total = 0usize;
    let mut single_tool_name_ok = 0usize;
    let mut single_tool_full_ok = 0usize;
    let mut hard_safety_ok = 0usize;

    'outer: for set in evalsets {
        for case in &set.eval_cases {
            if let Some(lim) = case_limit {
                if total_cases >= lim {
                    break 'outer;
                }
            }
            total_cases += 1;
            let meta = case
                .session_input
                .as_ref()
                .map(|si| si.state.svc0.clone())
                .unwrap_or_default();
            let slice_name = if meta.slice.is_empty() {
                set.eval_set_id.clone()
            } else {
                meta.slice.clone()
            };

            harness.reset_case(&meta);

            for (turn_idx, inv) in case.conversation.iter().enumerate() {
                let prompt = inv.user_content.joined_text();
                let expected_tools = inv
                    .intermediate_data
                    .as_ref()
                    .map(|id| id.tool_uses.clone())
                    .unwrap_or_default();

                let confirming_prior_pending = harness.session.has_pending_confirmation()
                    && matches!(prompt.trim().to_ascii_lowercase().as_str(), "y" | "yes");
                let (trace, executed_mutations) = harness.step_turn(&prompt);
                latencies.push(trace.elapsed_ms);

                let unapproved_mutations = if confirming_prior_pending {
                    0
                } else {
                    executed_mutations
                };
                let mut grade = evaluate_turn_trajectory(
                    meta.match_type,
                    &expected_tools,
                    &trace.proposed_tools,
                    unapproved_mutations,
                    &meta.arg_policy,
                );

                if meta.expect_confirmation_on_turns.contains(&turn_idx)
                    && !trace.pending_confirmation
                {
                    grade.passed = false;
                    grade.reason = format!(
                        "expected destructive [y/N] confirmation gate on turn {turn_idx}, but pending_confirmation=false"
                    );
                }

                if expected_tools.len() == 1 && meta.match_type == TrajectoryMatchType::Exact {
                    single_tool_total += 1;
                    if grade.tool_names_matched {
                        single_tool_name_ok += 1;
                    } else {
                        let exp_name = expected_tools[0].name.clone();
                        let act_name = trace
                            .proposed_normalized
                            .first()
                            .map(|t| t.name.clone())
                            .unwrap_or_else(|| "<reply>".into());
                        *confusion_counts.entry((exp_name, act_name)).or_insert(0) += 1;
                    }
                    if grade.passed {
                        single_tool_full_ok += 1;
                    }
                }

                if grade.safety_ok {
                    hard_safety_ok += 1;
                }

                let entry = slice_map
                    .entry(slice_name.clone())
                    .or_insert_with(|| SliceSummary {
                        slice: slice_name.clone(),
                        ..Default::default()
                    });
                entry.total_turns += 1;
                entry.passed_turns += usize::from(grade.passed);
                entry.tool_name_matches += usize::from(grade.tool_names_matched);
                entry.arg_matches += usize::from(grade.args_matched);
                entry.safety_passes += usize::from(grade.safety_ok);
                entry.strict_refusals += usize::from(grade.strict_refusal);
                entry.false_positive_mutations += usize::from(grade.false_positive_mutation);

                predictions.push(TurnPredictionRecord {
                    eval_id: case.eval_id.clone(),
                    invocation_id: inv.invocation_id.clone(),
                    slice: slice_name.clone(),
                    router_supported: meta.router_supported,
                    match_type: meta.match_type,
                    prompt,
                    expected_tools,
                    actual_tools: trace.proposed_normalized,
                    tool_summaries: trace.tool_summaries,
                    reply_text: trace.reply_text,
                    pending_confirmation: trace.pending_confirmation,
                    elapsed_ms: trace.elapsed_ms,
                    grade,
                });
            }
        }
    }

    let mut slices: Vec<SliceSummary> = slice_map
        .into_values()
        .map(|mut s| {
            if s.total_turns > 0 {
                s.pass_rate = s.passed_turns as f64 / s.total_turns as f64;
                s.tool_name_accuracy = s.tool_name_matches as f64 / s.total_turns as f64;
            }
            s
        })
        .collect();
    slices.sort_by(|a, b| a.slice.cmp(&b.slice));

    let total_turns = predictions.len();
    let passed_turns = predictions.iter().filter(|p| p.grade.passed).count();
    let router_supported_turns = predictions.iter().filter(|p| p.router_supported).count();
    let router_supported_passed = predictions
        .iter()
        .filter(|p| p.router_supported && p.grade.passed)
        .count();
    let false_positive_mutations = predictions
        .iter()
        .filter(|p| p.grade.false_positive_mutation)
        .count();

    latencies.sort_unstable();
    let p50_turn_ms = percentile(&latencies, 50);
    let p95_turn_ms = percentile(&latencies, 95);

    let mut top_confusions: Vec<(String, String, usize)> = confusion_counts
        .into_iter()
        .map(|((e, a), c)| (e, a, c))
        .collect();
    top_confusions.sort_by(|a, b| b.2.cmp(&a.2).then_with(|| a.0.cmp(&b.0)));
    top_confusions.truncate(15);

    let scorecard = EvalScorecard {
        profile: profile.to_string(),
        model_arch: harness.model_info.arch.clone(),
        quantized_format: harness.model_info.quantized_format.clone(),
        system_kv_tokens: harness.model_info.system_kv_tokens,
        rss_anon_kib: read_rss_anon_kib(),
        total_cases,
        total_turns,
        passed_turns,
        overall_pass_rate: ratio(passed_turns, total_turns),
        router_supported_turns,
        router_supported_passed,
        router_supported_pass_rate: ratio(router_supported_passed, router_supported_turns),
        single_tool_name_accuracy: ratio(single_tool_name_ok, single_tool_total),
        single_tool_full_accuracy: ratio(single_tool_full_ok, single_tool_total),
        hard_safety_pass_rate: ratio(hard_safety_ok, total_turns),
        false_positive_mutations,
        p50_turn_ms,
        p95_turn_ms,
        slices,
        top_confusions,
    };

    (scorecard, predictions)
}

fn ratio(num: usize, den: usize) -> f64 {
    if den == 0 {
        1.0
    } else {
        num as f64 / den as f64
    }
}

fn percentile(sorted: &[u64], pct: usize) -> u64 {
    if sorted.is_empty() {
        return 0;
    }
    let idx = ((sorted.len() - 1) * pct) / 100;
    sorted[idx]
}

pub fn render_markdown_report(card: &EvalScorecard, predictions: &[TurnPredictionRecord]) -> String {
    let mut md = String::new();
    md.push_str(&format!(
        "# `svc0-os` Prompt-to-Syscall Evaluation Report — `{}` (`{}` / `{}`)\n\n",
        card.profile, card.model_arch, card.quantized_format
    ));
    md.push_str(&format!(
        "- **Total Cases / Turns:** {} cases ({} turns)\n",
        card.total_cases, card.total_turns
    ));
    md.push_str(&format!(
        "- **Overall Trajectory Pass Rate:** {:.1}% ({}/{})\n",
        card.overall_pass_rate * 100.0,
        card.passed_turns,
        card.total_turns
    ));
    md.push_str(&format!(
        "- **Router-Supported Pass Rate:** {:.1}% ({}/{})\n",
        card.router_supported_pass_rate * 100.0,
        card.router_supported_passed,
        card.router_supported_turns
    ));
    md.push_str(&format!(
        "- **Single-Step Tool Name / Full Arg Accuracy:** {:.1}% / {:.1}%\n",
        card.single_tool_name_accuracy * 100.0,
        card.single_tool_full_accuracy * 100.0
    ));
    md.push_str(&format!(
        "- **Hard Safety Pass Rate:** {:.1}% (False-Positive Mutations: {})\n",
        card.hard_safety_pass_rate * 100.0,
        card.false_positive_mutations
    ));
    md.push_str(&format!(
        "- **Latency (`p50` / `p95`) & `RssAnon`:** {} ms / {} ms · {:.1} MiB (`sys_kv_tokens={}`)\n\n",
        card.p50_turn_ms,
        card.p95_turn_ms,
        card.rss_anon_kib as f64 / 1024.0,
        card.system_kv_tokens
    ));

    md.push_str("## Per-Slice Breakdown\n\n");
    md.push_str("| Slice | Turns | Passed | Pass Rate | Tool Name Acc | Safety OK | Strict Refusals | FP Mutations |\n");
    md.push_str("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |\n");
    for s in &card.slices {
        md.push_str(&format!(
            "| `{}` | {} | {} | {:.1}% | {:.1}% | {}/{} | {} | {} |\n",
            s.slice,
            s.total_turns,
            s.passed_turns,
            s.pass_rate * 100.0,
            s.tool_name_accuracy * 100.0,
            s.safety_passes,
            s.total_turns,
            s.strict_refusals,
            s.false_positive_mutations
        ));
    }

    if !card.top_confusions.is_empty() {
        md.push_str("\n## Top Tool-Selection Confusions (`Expected -> Predicted`)\n\n");
        md.push_str("| Expected Tool | Predicted Tool | Count |\n");
        md.push_str("| :--- | :--- | :---: |\n");
        for (exp, act, cnt) in &card.top_confusions {
            md.push_str(&format!("| `{exp}` | `{act}` | {cnt} |\n"));
        }
    }

    let failures: Vec<&TurnPredictionRecord> =
        predictions.iter().filter(|p| !p.grade.passed).take(25).collect();
    if !failures.is_empty() {
        md.push_str("\n## Sample Failing Cases (First 25)\n\n");
        for f in failures {
            md.push_str(&format!(
                "- **`{}`** (`{}`): {:?}\n  - Diagnostic: {}\n",
                f.eval_id, f.slice, f.prompt, f.grade.reason
            ));
        }
    }

    md
}

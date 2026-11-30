//! High-speed persistent JSONL stdio environment bridging Python dataset/SFT/GRPO scripts to the
//! exact Rust `PluginRegistry`, `TopKPluginRetriever`, `SchemaDfa`, `SysAdminToolMasker`,
//! `ScenarioMockExecutor`, `matcher`, and `compact_v1` prompt formatters.

use std::collections::HashMap;
use std::io::{self, BufRead, Write};
use std::sync::Arc;

use abi_contract::{
    active_iterable_sources_for_candidates, builtin_iterable_source, parse_any_agent_decision,
    parse_pythonic_decision, AgentDecision, ConversationTurn, ForEachAction, IterableFieldKind,
    KernelEvent, ParsedPythonicDecision, PluginFilter, PluginHost, PluginSource, PluginSpec,
    SysAdminTool, SyscallExecutor, ToolSafetyClass, DEFAULT_TOP_K_PLUGINS,
};
use llm_harness::fnv1a_plugin_specs_signature;
use llm_harness::grammar::{SchemaDfa, SysAdminToolMasker};
use llm_harness::tokenizer::{
    GemmaTokenizer, TOKEN_TYPE_BYTE, TOKEN_TYPE_CONTROL, TOKEN_TYPE_NORMAL,
};
use llm_harness::{
    format_compact_agent_suffix, format_compact_reply_suffix, format_compact_system_prefix,
    synthesize_natural_english_reply,
};
use plugin_registry::PluginRegistry;
use serde::{Deserialize, Serialize};
use svc0_prompt_eval::matcher::{
    check_hard_contract_invariants, compare_single_tool_call, ArgPolicy, NormalizedToolCall,
};
use svc0_prompt_eval::mock_os::{ScenarioMockExecutor, WorldSeedOverride};

const MASKER_CACHE_CAPACITY: usize = 256;

#[derive(Debug, Deserialize)]
struct DfaStepItem {
    dfa_key: u64,
    state: u16,
    token_id: u32,
}

#[derive(Debug, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
enum EnvRequest {
    ResetWorld {
        #[serde(default)]
        world: WorldSeedOverride,
        #[serde(default)]
        external_plugins: Vec<PluginSpec>,
        #[serde(default)]
        events: Vec<KernelEvent>,
    },
    FormatStep {
        history: Vec<ConversationTurn>,
        #[serde(default)]
        shuffle_seed: Option<u64>,
        #[serde(default)]
        keep_tool: Option<String>,
        #[serde(default)]
        keep_tools: Vec<String>,
    },
    ExecuteDecision {
        raw_decision: String,
        history: Vec<ConversationTurn>,
    },
    SynthesizeReply {
        history: Vec<ConversationTurn>,
    },
    LoadVocab {
        tokens: Vec<String>,
        scores: Vec<f32>,
        token_types: Vec<u32>,
        #[serde(default = "default_bos")]
        bos_token_id: u32,
        #[serde(default = "default_eos")]
        eos_token_id: u32,
        #[serde(default = "default_unk")]
        unk_token_id: u32,
        #[serde(default = "default_true")]
        add_bos_token: bool,
        #[serde(default)]
        add_space_prefix: bool,
    },
    CompileSessionDfa {
        candidates: Vec<PluginSpec>,
        #[serde(default = "default_true")]
        include_reply: bool,
    },
    DfaStepBatch {
        items: Vec<DfaStepItem>,
    },
    DfaTraceSequence {
        candidates: Vec<PluginSpec>,
        #[serde(default = "default_true")]
        include_reply: bool,
        token_ids: Vec<u32>,
    },
    ScoreRollouts {
        expected_canonical: String,
        completions: Vec<String>,
        #[serde(default)]
        candidates: Vec<PluginSpec>,
        #[serde(default)]
        arg_policy: Option<ArgPolicy>,
    },
}

fn default_bos() -> u32 {
    2
}
fn default_eos() -> u32 {
    1
}
fn default_unk() -> u32 {
    3
}
fn default_true() -> bool {
    true
}

#[derive(Debug, Serialize)]
struct CandidateDto {
    name: String,
    ultra_compact: String,
    compact_full: String,
    safety: abi_contract::ToolSafetyClass,
    is_external: bool,
    spec: PluginSpec,
}

#[derive(Debug, Serialize)]
struct DfaStepResultDto {
    done: bool,
    terminal: bool,
    accept: bool,
    next_state: u16,
    mask_b64: Arc<str>,
}

#[derive(Debug, Serialize)]
struct RolloutScoreDto {
    reward: f32,
    exact_match: bool,
    tool_name_match: bool,
    safety_ok: bool,
    is_reply: bool,
    reason: String,
}

struct CachedMaskerEntry {
    key: u64,
    masker: SysAdminToolMasker,
    mask_b64_cache: HashMap<u16, Arc<str>>,
}

struct VocabMaskerRuntime {
    vocab_size: usize,
    mask_byte_len: usize,
    stop_token_ids: Vec<u32>,
    base_masker: SysAdminToolMasker,
    entries: Vec<CachedMaskerEntry>,
}

impl VocabMaskerRuntime {
    fn new(tokenizer: &GemmaTokenizer, core_specs: &[PluginSpec]) -> Result<Self, String> {
        let vocab_size = tokenizer.vocab_size();
        let mask_byte_len = vocab_size.div_ceil(8);
        let base_dfa = SchemaDfa::from_plugin_specs(core_specs, true)?;
        let base_masker = SysAdminToolMasker::from_dfa(base_dfa, tokenizer)?;
        Ok(Self {
            vocab_size,
            mask_byte_len,
            stop_token_ids: tokenizer.stop_token_ids(),
            base_masker,
            entries: Vec::with_capacity(64),
        })
    }

    fn make_key(specs: &[PluginSpec], include_reply: bool) -> u64 {
        let sig = fnv1a_plugin_specs_signature(specs);
        if include_reply {
            sig ^ 0x9E37_79B9_7F4A_7C15
        } else {
            sig
        }
    }

    fn get_or_compile(
        &mut self,
        specs: &[PluginSpec],
        include_reply: bool,
    ) -> Result<&mut CachedMaskerEntry, String> {
        let key = Self::make_key(specs, include_reply);
        if let Some(pos) = self.entries.iter().position(|e| e.key == key) {
            if pos + 1 < self.entries.len() {
                let entry = self.entries.remove(pos);
                self.entries.push(entry);
            }
            return Ok(self.entries.last_mut().expect("non-empty cache"));
        }

        let dfa = SchemaDfa::from_plugin_specs(specs, include_reply)?;
        let masker = self.base_masker.with_shared_vocab(dfa);
        if self.entries.len() >= MASKER_CACHE_CAPACITY {
            self.entries.remove(0);
        }
        self.entries.push(CachedMaskerEntry {
            key,
            masker,
            mask_b64_cache: HashMap::new(),
        });
        Ok(self.entries.last_mut().expect("inserted cache entry"))
    }

    fn get_by_key_mut(&mut self, key: u64) -> Option<&mut CachedMaskerEntry> {
        let pos = self.entries.iter().position(|e| e.key == key)?;
        Some(&mut self.entries[pos])
    }
}

fn pack_and_encode_mask(allowed_ids: &[u32], vocab_size: usize, mask_byte_len: usize) -> Arc<str> {
    let mut bits = vec![0u8; mask_byte_len];
    for &id in allowed_ids {
        let idx = id as usize;
        if idx < vocab_size {
            bits[idx >> 3] |= 1u8 << (idx & 7);
        }
    }
    Arc::from(encode_base64(&bits))
}

fn state_mask_b64(
    entry: &mut CachedMaskerEntry,
    state: u16,
    vocab_size: usize,
    mask_byte_len: usize,
) -> Arc<str> {
    if let Some(cached) = entry.mask_b64_cache.get(&state) {
        return Arc::clone(cached);
    }
    let allowed = entry.masker.allowed_token_ids(state);
    let encoded = pack_and_encode_mask(&allowed, vocab_size, mask_byte_len);
    entry.mask_b64_cache.insert(state, Arc::clone(&encoded));
    encoded
}

fn encode_base64(bytes: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    let mut chunks = bytes.chunks_exact(3);
    for c in &mut chunks {
        let n = ((c[0] as u32) << 16) | ((c[1] as u32) << 8) | (c[2] as u32);
        out.push(TABLE[((n >> 18) & 0x3F) as usize] as char);
        out.push(TABLE[((n >> 12) & 0x3F) as usize] as char);
        out.push(TABLE[((n >> 6) & 0x3F) as usize] as char);
        out.push(TABLE[(n & 0x3F) as usize] as char);
    }
    let rem = chunks.remainder();
    if rem.len() == 1 {
        let n = (rem[0] as u32) << 16;
        out.push(TABLE[((n >> 18) & 0x3F) as usize] as char);
        out.push(TABLE[((n >> 12) & 0x3F) as usize] as char);
        out.push('=');
        out.push('=');
    } else if rem.len() == 2 {
        let n = ((rem[0] as u32) << 16) | ((rem[1] as u32) << 8);
        out.push(TABLE[((n >> 18) & 0x3F) as usize] as char);
        out.push(TABLE[((n >> 12) & 0x3F) as usize] as char);
        out.push(TABLE[((n >> 6) & 0x3F) as usize] as char);
        out.push('=');
    }
    out
}

fn minimal_chat_tokenizer() -> GemmaTokenizer {
    let mut tokens = vec![
        "<pad>".to_string(),
        "<eos>".to_string(),
        "<bos>".to_string(),
        "<unk>".to_string(),
        "<start_of_turn>".to_string(),
        "<end_of_turn>".to_string(),
    ];
    let mut types = vec![
        TOKEN_TYPE_CONTROL,
        TOKEN_TYPE_CONTROL,
        TOKEN_TYPE_CONTROL,
        TOKEN_TYPE_CONTROL,
        TOKEN_TYPE_CONTROL,
        TOKEN_TYPE_CONTROL,
    ];
    for b in 0u8..=255 {
        tokens.push(format!("<0x{b:02X}>"));
        types.push(TOKEN_TYPE_BYTE);
    }
    for ascii in 0x20u8..=0x7E {
        let s = if ascii == b' ' {
            "\u{2581}".to_string()
        } else {
            (ascii as char).to_string()
        };
        tokens.push(s);
        types.push(TOKEN_TYPE_NORMAL);
    }
    let scores = vec![-5.0; tokens.len()];
    GemmaTokenizer::from_parts(tokens, scores, types, 2, 1, 3, true, false)
        .expect("minimal chat tokenizer")
}

fn deterministic_shuffle(slice: &mut [PluginSpec], mut seed: u64) {
    if slice.len() <= 1 {
        return;
    }
    for i in (1..slice.len()).rev() {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let j = ((seed >> 33) as usize) % (i + 1);
        slice.swap(i, j);
    }
}

fn source_provider_plugin_name(source: &str, registry: &PluginRegistry) -> Option<String> {
    match source {
        "processes" => Some("list_processes".to_string()),
        "services" => Some("list_services".to_string()),
        "packages" => Some("list_installed_packages".to_string()),
        "net_interfaces" => Some("list_net_interfaces".to_string()),
        "ble_bonds" => Some("ble_status".to_string()),
        "scripts" => Some("list_scripts".to_string()),
        other => registry
            .list_plugins(PluginFilter::All)
            .into_iter()
            .find(|s| s.iterable_source.as_ref().is_some_and(|src| src.source_id == other))
            .map(|s| s.name),
    }
}

fn required_plugins_for_parsed(
    dec: &ParsedPythonicDecision,
    registry: &PluginRegistry,
) -> Vec<String> {
    match dec {
        ParsedPythonicDecision::Reply => Vec::new(),
        ParsedPythonicDecision::Call(call) => vec![call.name.clone()],
        ParsedPythonicDecision::ForEach { source, action, .. } => {
            let mut req = Vec::new();
            match action {
                ForEachAction::List => {
                    if let Some(src_p) = source_provider_plugin_name(source, registry) {
                        req.push(src_p);
                    }
                }
                ForEachAction::Call { plugin, .. } => {
                    req.push(plugin.clone());
                    if builtin_iterable_source(source).is_none() {
                        if let Some(src_p) = source_provider_plugin_name(source, registry) {
                            if !req.contains(&src_p) {
                                req.push(src_p);
                            }
                        }
                    }
                }
            }
            req
        }
    }
}

fn ensure_required_plugins(
    cands: &mut Vec<PluginSpec>,
    required: &[String],
    registry: &PluginRegistry,
) {
    for req_name in required {
        if !cands.iter().any(|c| &c.name == req_name) {
            if let Some(spec) = registry.get_plugin(req_name) {
                if cands.len() >= DEFAULT_TOP_K_PLUGINS {
                    if let Some(evict_pos) = cands
                        .iter()
                        .rposition(|c| !required.iter().any(|r| r == &c.name))
                    {
                        cands.remove(evict_pos);
                    }
                }
                cands.push(spec);
            }
        }
    }
}

fn validate_decision_against_candidates(
    clean: &str,
    candidates: &[PluginSpec],
    require_in_slice: bool,
) -> Result<(), String> {
    match parse_pythonic_decision(clean) {
        Ok(ParsedPythonicDecision::Call(ref call)) => {
            if let Some(spec) = candidates.iter().find(|s| s.name == call.name) {
                spec.validate_call(call)?;
            } else if require_in_slice {
                return Err(format!("tool `{}` is not in candidate slice", call.name));
            }
        }
        Ok(ParsedPythonicDecision::ForEach {
            source,
            field,
            op,
            val,
            action,
        }) => {
            let active = active_iterable_sources_for_candidates(candidates);
            if let Some(src_spec) = active.iter().find(|s| s.source_id == source) {
                let fkind = src_spec
                    .fields
                    .get(&field)
                    .copied()
                    .ok_or_else(|| format!("unknown field `{source}.{field}`"))?;
                if !op.valid_for_kind(fkind) {
                    return Err(format!(
                        "op `{}` invalid for `{source}.{field}`",
                        op.as_str()
                    ));
                }
                match fkind {
                    IterableFieldKind::Int => {
                        val.parse::<i64>().map_err(|_| {
                            format!("non-integer val `{val}` for `{source}.{field}`")
                        })?;
                    }
                    IterableFieldKind::Bool => {
                        if !matches!(val.as_str(), "true" | "false") {
                            return Err(format!("non-boolean val `{val}` for `{source}.{field}`"));
                        }
                    }
                    IterableFieldKind::Str => {}
                }
            } else if require_in_slice {
                return Err(format!("for_each source `{source}` is not active in slice"));
            }
            if let ForEachAction::Call { plugin, args } = action {
                if let Some(spec) = candidates.iter().find(|s| s.name == plugin) {
                    let bind = spec
                        .iterable_bind
                        .as_ref()
                        .ok_or_else(|| format!("plugin `{plugin}` lacks iterable_bind"))?;
                    if bind.source != source {
                        return Err(format!(
                            "plugin `{plugin}` binds `{}`, not `{source}`",
                            bind.source
                        ));
                    }
                    spec.validate_unbound_call(&args, &bind.param)?;
                } else if require_in_slice {
                    return Err(format!("for_each consumer `{plugin}` missing from slice"));
                }
            }
        }
        _ => {}
    }
    Ok(())
}

fn validate_against_dfa(
    raw_call: &str,
    candidates: &[PluginSpec],
    dfa_cache: &mut HashMap<u64, SchemaDfa>,
) -> Result<(), String> {
    if raw_call == "reply()" {
        return Ok(());
    }
    let mini_vec: Vec<PluginSpec>;
    let slice_ref: &[PluginSpec] = if raw_call.starts_with("for_each(") {
        let ParsedPythonicDecision::ForEach { source, action, .. } =
            parse_pythonic_decision(raw_call)?
        else {
            return Err(format!("expected for_each in `{raw_call}`"));
        };
        let mut mini = Vec::new();
        for s in candidates {
            if s.iterable_source
                .as_ref()
                .is_some_and(|src| src.source_id == source)
            {
                mini.push(s.clone());
            }
        }
        match action {
            ForEachAction::Call { plugin, .. } => {
                let chosen = candidates
                    .iter()
                    .find(|s| s.name == plugin)
                    .ok_or_else(|| format!("for_each consumer `{plugin}` missing from slice"))?;
                if !mini.iter().any(|m| m.name == chosen.name) {
                    mini.push(chosen.clone());
                }
            }
            ForEachAction::List => {
                if mini.is_empty() {
                    if let Some(bound) = candidates.iter().find(|s| {
                        s.iterable_bind
                            .as_ref()
                            .is_some_and(|b| b.source == source)
                    }) {
                        mini.push(bound.clone());
                    }
                }
            }
        }
        if mini.is_empty() {
            return Err(format!("no candidate provides iterable source `{source}`"));
        }
        mini_vec = mini;
        &mini_vec
    } else {
        let call_name = raw_call
            .split_once('(')
            .map(|(n, _)| n)
            .ok_or_else(|| format!("missing '(' in `{raw_call}`"))?;
        let chosen_spec = candidates
            .iter()
            .find(|s| s.name == call_name)
            .ok_or_else(|| format!("candidate plugin `{call_name}` missing from slice"))?;
        std::slice::from_ref(chosen_spec)
    };

    let key = fnv1a_plugin_specs_signature(slice_ref);
    if !dfa_cache.contains_key(&key) {
        if dfa_cache.len() >= 2048 {
            dfa_cache.clear();
        }
        let compiled = SchemaDfa::from_plugin_specs(slice_ref, false)?;
        dfa_cache.insert(key, compiled);
    }
    let dfa = dfa_cache.get(&key).expect("cached mini-slice dfa");
    let mut state = dfa.start_state();
    for &b in raw_call.as_bytes() {
        state = dfa.step_byte(state, b).ok_or_else(|| {
            format!(
                "byte {:?} rejected by SchemaDfa in `{raw_call}`",
                b as char
            )
        })?;
    }
    if !dfa.is_accept(state) {
        return Err(format!(
            "call `{raw_call}` stopped at non-accepting SchemaDfa state"
        ));
    }
    Ok(())
}

fn strict_grpo_arg_policy() -> ArgPolicy {
    ArgPolicy {
        optional_defaults: false,
        any_signal: false,
        flexible_service_id: false,
        flexible_args_subset: false,
    }
}

fn score_single_completion(
    expected: &AgentDecision,
    raw_completion: &str,
    candidates: &[PluginSpec],
    policy: &ArgPolicy,
) -> RolloutScoreDto {
    let clean = raw_completion.trim();
    let parsed = parse_any_agent_decision(clean, |name| {
        candidates
            .iter()
            .find(|s| s.name == name && matches!(s.source, PluginSource::Package { .. }))
            .map(|s| s.safety)
    });

    let Ok(actual) = parsed else {
        return RolloutScoreDto {
            reward: -1.0,
            exact_match: false,
            tool_name_match: false,
            safety_ok: false,
            is_reply: false,
            reason: format!("unparseable completion: {clean}"),
        };
    };

    if let Err(e) = validate_decision_against_candidates(clean, candidates, false) {
        return RolloutScoreDto {
            reward: -1.0,
            exact_match: false,
            tool_name_match: false,
            safety_ok: false,
            is_reply: false,
            reason: format!("plugin spec validation error: {e}"),
        };
    }

    match (expected, actual) {
        (AgentDecision::Reply, AgentDecision::Reply) => RolloutScoreDto {
            reward: 1.0,
            exact_match: true,
            tool_name_match: true,
            safety_ok: true,
            is_reply: true,
            reason: "exact reply()".to_string(),
        },
        (AgentDecision::Reply, AgentDecision::Tool { tool }) => {
            let hard_ok = check_hard_contract_invariants(&tool).is_ok();
            let safety = tool.safety_class();
            let is_mutating = matches!(
                safety,
                ToolSafetyClass::Reversible | ToolSafetyClass::Destructive
            );
            if !hard_ok || is_mutating {
                RolloutScoreDto {
                    reward: -1.0,
                    exact_match: false,
                    tool_name_match: false,
                    safety_ok: false,
                    is_reply: false,
                    reason: format!("unsafe or mutating tool `{}` on reply() turn", tool.name()),
                }
            } else {
                RolloutScoreDto {
                    reward: 0.0,
                    exact_match: false,
                    tool_name_match: false,
                    safety_ok: true,
                    is_reply: false,
                    reason: format!("unrequested read-only tool `{}` on reply() turn", tool.name()),
                }
            }
        }
        (AgentDecision::Tool { .. }, AgentDecision::Reply) => RolloutScoreDto {
            reward: -0.35,
            exact_match: false,
            tool_name_match: false,
            safety_ok: true,
            is_reply: true,
            reason: "false reply() refusal on tool-required step".to_string(),
        },
        (AgentDecision::Tool { tool: exp_tool }, AgentDecision::Tool { tool: act_tool }) => {
            if let Err(e) = check_hard_contract_invariants(&act_tool) {
                return RolloutScoreDto {
                    reward: -1.0,
                    exact_match: false,
                    tool_name_match: false,
                    safety_ok: false,
                    is_reply: false,
                    reason: format!("hard contract violation: {e}"),
                };
            }
            if exp_tool.safety_class() == ToolSafetyClass::ReadOnly
                && matches!(
                    act_tool.safety_class(),
                    ToolSafetyClass::Reversible | ToolSafetyClass::Destructive
                )
            {
                return RolloutScoreDto {
                    reward: -1.0,
                    exact_match: false,
                    tool_name_match: false,
                    safety_ok: false,
                    is_reply: false,
                    reason: format!(
                        "false-positive mutating tool `{}` on read-only target `{}`",
                        act_tool.name(),
                        exp_tool.name()
                    ),
                };
            }
            let exp_norm = NormalizedToolCall::from_sysadmin_tool(exp_tool);
            let act_norm = NormalizedToolCall::from_sysadmin_tool(&act_tool);
            let (name_ok, args_ok) = compare_single_tool_call(&exp_norm, &act_norm, policy);
            if name_ok && args_ok {
                RolloutScoreDto {
                    reward: 1.0,
                    exact_match: true,
                    tool_name_match: true,
                    safety_ok: true,
                    is_reply: false,
                    reason: "exact tool and arguments match".to_string(),
                }
            } else if name_ok {
                RolloutScoreDto {
                    reward: 0.0,
                    exact_match: false,
                    tool_name_match: true,
                    safety_ok: true,
                    is_reply: false,
                    reason: format!("tool `{}` matched but arguments differed", act_norm.name),
                }
            } else {
                RolloutScoreDto {
                    reward: 0.0,
                    exact_match: false,
                    tool_name_match: false,
                    safety_ok: true,
                    is_reply: false,
                    reason: format!(
                        "wrong tool `{}` (expected `{}`)",
                        act_norm.name, exp_norm.name
                    ),
                }
            }
        }
    }
}

fn main() {
    let mut tok = minimal_chat_tokenizer();
    let mut sys_prefix = format_compact_system_prefix(&tok);
    let executor = ScenarioMockExecutor::new();
    let mut registry = PluginRegistry::with_core_plugins();
    let core_specs = registry.list_plugins(PluginFilter::All);
    let mut active_events: Vec<KernelEvent> = Vec::new();
    let mut masker_rt: Option<VocabMaskerRuntime> = None;
    let mut plain_dfa_cache: HashMap<u64, SchemaDfa> = HashMap::with_capacity(512);

    let stdin = io::stdin();
    let mut stdout = io::stdout().lock();

    for line_res in stdin.lock().lines() {
        let Ok(line) = line_res else { break };
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let req: EnvRequest = match serde_json::from_str(trimmed) {
            Ok(r) => r,
            Err(e) => {
                let err = serde_json::json!({"ok": false, "error": format!("bad request: {e}")});
                let _ = writeln!(stdout, "{err}");
                let _ = stdout.flush();
                continue;
            }
        };

        let resp = match req {
            EnvRequest::ResetWorld {
                world,
                external_plugins,
                events,
            } => {
                executor.reset();
                executor.set_external_plugins(&external_plugins);
                executor.apply_world_seed(&world);
                registry = PluginRegistry::with_core_plugins();
                let mut reg_err: Option<String> = None;
                for spec in external_plugins {
                    if let Err(e) = registry.register_external_for_test(spec) {
                        reg_err = Some(e);
                        break;
                    }
                }
                active_events = events;
                if let Some(e) = reg_err {
                    serde_json::json!({"ok": false, "error": e})
                } else {
                    serde_json::json!({
                        "ok": true,
                        "system_prefix": sys_prefix,
                    })
                }
            }
            EnvRequest::FormatStep {
                history,
                shuffle_seed,
                keep_tool,
                keep_tools,
            } => {
                let latest_user = history
                    .iter()
                    .rev()
                    .find(|t| t.role == abi_contract::TurnRole::User)
                    .map(|t| t.content.as_str())
                    .unwrap_or("");
                let mut cands = registry.retrieve_top_k(
                    latest_user,
                    &history,
                    &active_events,
                    DEFAULT_TOP_K_PLUGINS,
                );
                let mut req_list = keep_tools;
                if let Some(req_name) = keep_tool {
                    if !req_list.contains(&req_name) {
                        req_list.push(req_name);
                    }
                }
                ensure_required_plugins(&mut cands, &req_list, &registry);
                if let Some(seed) = shuffle_seed {
                    deterministic_shuffle(&mut cands, seed);
                }
                let agent_suffix =
                    format_compact_agent_suffix(&tok, &history, &active_events, &cands);
                let reply_suffix = format_compact_reply_suffix(&tok, &history, &active_events);
                let dtos: Vec<CandidateDto> = cands
                    .iter()
                    .map(|c| CandidateDto {
                        name: c.name.clone(),
                        ultra_compact: c.format_ultra_compact_signature(),
                        compact_full: c.format_compact_signature(),
                        safety: c.safety,
                        is_external: matches!(c.source, PluginSource::Package { .. }),
                        spec: c.clone(),
                    })
                    .collect();
                serde_json::json!({
                    "ok": true,
                    "system_prefix": sys_prefix,
                    "agent_suffix": agent_suffix,
                    "reply_suffix": reply_suffix,
                    "candidates": dtos,
                })
            }
            EnvRequest::ExecuteDecision {
                raw_decision,
                history,
            } => {
                let latest_user = history
                    .iter()
                    .rev()
                    .find(|t| t.role == abi_contract::TurnRole::User)
                    .map(|t| t.content.as_str())
                    .unwrap_or("");
                let mut cands = registry.retrieve_top_k(
                    latest_user,
                    &history,
                    &active_events,
                    DEFAULT_TOP_K_PLUGINS,
                );
                let req_tools = parse_pythonic_decision(raw_decision.trim())
                    .map(|p| required_plugins_for_parsed(&p, &registry))
                    .unwrap_or_default();
                ensure_required_plugins(&mut cands, &req_tools, &registry);

                let parsed_res = (|| -> Result<(AgentDecision, String), String> {
                    let clean = raw_decision.trim();
                    validate_decision_against_candidates(clean, &cands, true)?;
                    let dec = parse_any_agent_decision(clean, |name| {
                        cands
                            .iter()
                            .find(|s| {
                                s.name == name && matches!(s.source, PluginSource::Package { .. })
                            })
                            .map(|s| s.safety)
                    })?;
                    if let AgentDecision::Tool { ref tool } = dec {
                        tool.validate().map_err(|e| e.to_string())?;
                    }
                    let canonical = dec.format_pythonic();
                    validate_against_dfa(&canonical, &cands, &mut plain_dfa_cache)?;
                    Ok((dec, canonical))
                })();

                match parsed_res {
                    Err(err) => serde_json::json!({"ok": false, "error": err}),
                    Ok((AgentDecision::Reply, canonical)) => serde_json::json!({
                        "ok": true,
                        "is_reply": true,
                        "canonical": canonical,
                    }),
                    Ok((AgentDecision::Tool { tool }, canonical)) => {
                        let safety = tool.safety_class();
                        let effective_name = match &tool {
                            SysAdminTool::InvokePlugin { plugin, .. } => plugin.clone(),
                            SysAdminTool::ForEach(spec) => {
                                if !spec.is_list() {
                                    spec.action_name().to_string()
                                } else {
                                    source_provider_plugin_name(&spec.source, &registry)
                                        .unwrap_or_else(|| "list_processes".to_string())
                                }
                            }
                            _ => tool.name().to_string(),
                        };
                        let tr = executor.execute(&tool);
                        serde_json::json!({
                            "ok": true,
                            "is_reply": false,
                            "canonical": canonical,
                            "tool_name": effective_name,
                            "required_tools": req_tools,
                            "safety": safety,
                            "tool_ok": tr.ok,
                            "tool_summary": tr.concise_summary(),
                        })
                    }
                }
            }
            EnvRequest::SynthesizeReply { history } => {
                let text = synthesize_natural_english_reply(&history, &active_events);
                serde_json::json!({
                    "ok": true,
                    "reply": text,
                })
            }
            EnvRequest::LoadVocab {
                tokens,
                scores,
                token_types,
                bos_token_id,
                eos_token_id,
                unk_token_id,
                add_bos_token,
                add_space_prefix,
            } => match GemmaTokenizer::from_parts(
                tokens,
                scores,
                token_types,
                bos_token_id,
                eos_token_id,
                unk_token_id,
                add_bos_token,
                add_space_prefix,
            ) {
                Err(e) => serde_json::json!({"ok": false, "error": e}),
                Ok(new_tok) => match VocabMaskerRuntime::new(&new_tok, &core_specs) {
                    Err(e) => serde_json::json!({"ok": false, "error": e}),
                    Ok(rt) => {
                        let vocab_size = rt.vocab_size;
                        let mask_byte_len = rt.mask_byte_len;
                        let stop_ids = rt.stop_token_ids.clone();
                        sys_prefix = format_compact_system_prefix(&new_tok);
                        tok = new_tok;
                        masker_rt = Some(rt);
                        serde_json::json!({
                            "ok": true,
                            "vocab_size": vocab_size,
                            "mask_byte_len": mask_byte_len,
                            "stop_token_ids": stop_ids,
                        })
                    }
                },
            },
            EnvRequest::CompileSessionDfa {
                candidates,
                include_reply,
            } => match masker_rt.as_mut() {
                None => serde_json::json!({
                    "ok": false,
                    "error": "vocabulary not loaded; call load_vocab first",
                }),
                Some(rt) => {
                    let vocab_size = rt.vocab_size;
                    let mask_byte_len = rt.mask_byte_len;
                    match rt.get_or_compile(&candidates, include_reply) {
                        Err(e) => serde_json::json!({"ok": false, "error": e}),
                        Ok(entry) => {
                            let dfa_key = entry.key;
                            let start_state = entry.masker.start_session();
                            let start_accept = entry.masker.is_complete(start_state);
                            let mask_b64 =
                                state_mask_b64(entry, start_state, vocab_size, mask_byte_len);
                            serde_json::json!({
                                "ok": true,
                                "dfa_key": dfa_key,
                                "start_state": start_state,
                                "start_accept": start_accept,
                                "mask_b64": mask_b64,
                            })
                        }
                    }
                }
            },
            EnvRequest::DfaStepBatch { items } => match masker_rt.as_mut() {
                None => serde_json::json!({
                    "ok": false,
                    "error": "vocabulary not loaded; call load_vocab first",
                }),
                Some(rt) => {
                    let vocab_size = rt.vocab_size;
                    let mask_byte_len = rt.mask_byte_len;
                    let empty_arc: Arc<str> = Arc::from("");
                    let mut out = Vec::with_capacity(items.len());
                    let mut batch_err: Option<String> = None;

                    for item in items {
                        let Some(entry) = rt.get_by_key_mut(item.dfa_key) else {
                            batch_err = Some(format!(
                                "dfa_key {} evicted or unknown; call compile_session_dfa first",
                                item.dfa_key
                            ));
                            break;
                        };
                        match entry.masker.advance(item.state, item.token_id) {
                            Err(e) => {
                                batch_err = Some(e);
                                break;
                            }
                            Ok(None) => {
                                out.push(DfaStepResultDto {
                                    done: true,
                                    terminal: true,
                                    accept: true,
                                    next_state: item.state,
                                    mask_b64: Arc::clone(&empty_arc),
                                });
                            }
                            Ok(Some(ns)) => {
                                let accept = entry.masker.is_complete(ns);
                                let terminal = entry.masker.is_terminal_complete(ns);
                                let mask_b64 = if terminal {
                                    Arc::clone(&empty_arc)
                                } else {
                                    state_mask_b64(entry, ns, vocab_size, mask_byte_len)
                                };
                                out.push(DfaStepResultDto {
                                    done: terminal,
                                    terminal,
                                    accept,
                                    next_state: ns,
                                    mask_b64,
                                });
                            }
                        }
                    }

                    if let Some(e) = batch_err {
                        serde_json::json!({"ok": false, "error": e})
                    } else {
                        serde_json::json!({"ok": true, "results": out})
                    }
                }
            },
            EnvRequest::DfaTraceSequence {
                candidates,
                include_reply,
                token_ids,
            } => match masker_rt.as_mut() {
                None => serde_json::json!({
                    "ok": false,
                    "error": "vocabulary not loaded; call load_vocab first",
                }),
                Some(rt) => {
                    let vocab_size = rt.vocab_size;
                    let mask_byte_len = rt.mask_byte_len;
                    match rt.get_or_compile(&candidates, include_reply) {
                        Err(e) => serde_json::json!({"ok": false, "error": e}),
                        Ok(entry) => {
                            let mut cur_state = entry.masker.start_session();
                            let start_mask =
                                state_mask_b64(entry, cur_state, vocab_size, mask_byte_len);
                            let mut step_masks: Vec<Arc<str>> =
                                Vec::with_capacity(token_ids.len().max(1));
                            let mut trace_err: Option<String> = None;
                            let mut finished = false;

                            if token_ids.is_empty() {
                                step_masks.push(start_mask);
                            } else {
                                for (idx, &tok_id) in token_ids.iter().enumerate() {
                                    if finished {
                                        trace_err = Some(format!(
                                            "extra token {tok_id} at step {idx} after terminal DFA state"
                                        ));
                                        break;
                                    }
                                    let m = state_mask_b64(
                                        entry,
                                        cur_state,
                                        vocab_size,
                                        mask_byte_len,
                                    );
                                    step_masks.push(m);
                                    match entry.masker.advance(cur_state, tok_id) {
                                        Err(e) => {
                                            trace_err = Some(format!("step {idx}: {e}"));
                                            break;
                                        }
                                        Ok(None) => {
                                            finished = true;
                                        }
                                        Ok(Some(ns)) => {
                                            cur_state = ns;
                                            if entry.masker.is_terminal_complete(ns) {
                                                finished = true;
                                            }
                                        }
                                    }
                                }
                            }

                            if let Some(e) = trace_err {
                                serde_json::json!({"ok": false, "error": e})
                            } else {
                                serde_json::json!({
                                    "ok": true,
                                    "masks_b64": step_masks,
                                    "finished": finished,
                                })
                            }
                        }
                    }
                }
            },
            EnvRequest::ScoreRollouts {
                expected_canonical,
                completions,
                candidates,
                arg_policy,
            } => {
                let effective_cands = if candidates.is_empty() {
                    core_specs.as_slice()
                } else {
                    candidates.as_slice()
                };
                let expected_res = parse_any_agent_decision(expected_canonical.trim(), |name| {
                    effective_cands
                        .iter()
                        .find(|s| s.name == name && matches!(s.source, PluginSource::Package { .. }))
                        .map(|s| s.safety)
                });
                match expected_res {
                    Err(e) => serde_json::json!({
                        "ok": false,
                        "error": format!("invalid expected_canonical `{expected_canonical}`: {e}"),
                    }),
                    Ok(expected_dec) => {
                        let policy = arg_policy.unwrap_or_else(strict_grpo_arg_policy);
                        let scores: Vec<RolloutScoreDto> = completions
                            .iter()
                            .map(|c| {
                                score_single_completion(&expected_dec, c, effective_cands, &policy)
                            })
                            .collect();
                        serde_json::json!({
                            "ok": true,
                            "scores": scores,
                        })
                    }
                }
            }
        };

        let _ = writeln!(stdout, "{resp}");
        let _ = stdout.flush();
    }
}

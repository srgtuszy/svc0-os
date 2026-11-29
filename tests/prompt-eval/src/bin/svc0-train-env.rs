//! High-speed persistent JSONL stdio environment bridging Python rollout/SFT/DPO scripts to the
//! exact Rust `PluginRegistry`, `TopKPluginRetriever`, `SchemaDfa`, `ScenarioMockExecutor`,
//! and `compact_v1` prompt formatters (`format_compact_agent_suffix` / `format_compact_reply_suffix`).

use std::io::{self, BufRead, Write};

use abi_contract::{
    parse_any_agent_decision, parse_pythonic_decision, AgentDecision, ConversationTurn,
    KernelEvent, ParsedPythonicDecision, PluginHost, PluginSource, PluginSpec, SyscallExecutor,
    DEFAULT_TOP_K_PLUGINS,
};
use llm_harness::grammar::SchemaDfa;
use llm_harness::tokenizer::{GemmaTokenizer, TOKEN_TYPE_BYTE, TOKEN_TYPE_CONTROL, TOKEN_TYPE_NORMAL};
use llm_harness::{
    format_compact_agent_suffix, format_compact_reply_suffix, format_compact_system_prefix,
    synthesize_natural_english_reply,
};
use plugin_registry::PluginRegistry;
use serde::{Deserialize, Serialize};
use svc0_prompt_eval::mock_os::{ScenarioMockExecutor, WorldSeedOverride};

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
    },
    ExecuteDecision {
        raw_decision: String,
        history: Vec<ConversationTurn>,
    },
    SynthesizeReply {
        history: Vec<ConversationTurn>,
    },
}

#[derive(Debug, Serialize)]
struct CandidateDto {
    name: String,
    ultra_compact: String,
    compact_full: String,
    safety: abi_contract::ToolSafetyClass,
    is_external: bool,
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

fn validate_against_dfa(raw_call: &str, candidates: &[PluginSpec]) -> Result<(), String> {
    let dfa = SchemaDfa::from_plugin_specs(candidates, true)?;
    let mut state = dfa.start_state();
    for &b in raw_call.as_bytes() {
        state = dfa
            .step_byte(state, b)
            .ok_or_else(|| format!("byte {:?} rejected by SchemaDfa in `{raw_call}`", b as char))?;
    }
    if !dfa.is_accept(state) {
        return Err(format!("call `{raw_call}` stopped at non-accepting SchemaDfa state"));
    }
    Ok(())
}

fn main() {
    let tok = minimal_chat_tokenizer();
    let sys_prefix = format_compact_system_prefix(&tok);
    let executor = ScenarioMockExecutor::new();
    let mut registry = PluginRegistry::with_core_plugins();
    let mut active_events: Vec<KernelEvent> = Vec::new();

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
                if let Some(req_name) = &keep_tool {
                    if !cands.iter().any(|c| &c.name == req_name) {
                        if let Some(spec) = registry.get_plugin(req_name) {
                            if cands.len() >= DEFAULT_TOP_K_PLUGINS {
                                cands.pop();
                            }
                            cands.push(spec);
                        }
                    }
                }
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
                // If teacher called a valid registered plugin outside initial BM25 top-8, allow
                // inspecting its spec so we can decide whether to inject it or reject cleanly.
                if let Ok(ParsedPythonicDecision::Call(ref call)) =
                    parse_pythonic_decision(raw_decision.trim())
                {
                    if !cands.iter().any(|c| c.name == call.name) {
                        if let Some(spec) = registry.get_plugin(&call.name) {
                            if cands.len() >= DEFAULT_TOP_K_PLUGINS {
                                cands.pop();
                            }
                            cands.push(spec);
                        }
                    }
                }

                let parsed_res = (|| -> Result<(AgentDecision, String), String> {
                    let clean = raw_decision.trim();
                    if let Ok(ParsedPythonicDecision::Call(ref call)) = parse_pythonic_decision(clean)
                    {
                        let spec = cands
                            .iter()
                            .find(|s| s.name == call.name)
                            .ok_or_else(|| format!("tool `{}` is not registered", call.name))?;
                        spec.validate_call(call)?;
                    }
                    let dec = parse_any_agent_decision(clean, |name| {
                        cands
                            .iter()
                            .find(|s| s.name == name && matches!(s.source, PluginSource::Package { .. }))
                            .map(|s| s.safety)
                    })?;
                    if let AgentDecision::Tool { ref tool } = dec {
                        tool.validate().map_err(|e| e.to_string())?;
                    }
                    let canonical = dec.format_pythonic();
                    validate_against_dfa(&canonical, &cands)?;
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
                        let tr = executor.execute(&tool);
                        serde_json::json!({
                            "ok": true,
                            "is_reply": false,
                            "canonical": canonical,
                            "tool_name": tool.name(),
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
        };

        let _ = writeln!(stdout, "{resp}");
        let _ = stdout.flush();
    }
}

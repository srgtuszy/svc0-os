//! Stateless-KV-reuse invariant for the live Pythonic router (`GemmaLlmHarness`).
//!
//! Since the plugin refactor, the Top-K `<start_function_declaration>` blocks live in the per-turn
//! suffix (not the static KV prefix), and `generate_engine_constrained_raw_suffix` reuses the
//! longest common token prefix of the previous suffix (`session.tracked_suffix`). That reuse must be
//! a pure optimisation: the decoded call for a prompt must be identical whether the harness is
//! fresh, warmed up in forward order, or warmed up in reverse order.

use abi_contract::LlmConstrainedEngine;
use llm_harness::GemmaLlmHarness;
use verifier_llm_stress::tiny_model_path;

const PROMPTS: [&str; 6] = [
    "check disk space",
    "show the last kernel log messages",
    "set the cpu governor to performance",
    "how much memory is free?",
    "kill process 4242",
    "set the cpu governor to powersave",
];

#[test]
fn router_decode_is_independent_of_kv_reuse_history() {
    let Some(path) = tiny_model_path() else { return };

    let fresh: Vec<String> = PROMPTS
        .iter()
        .map(|p| {
            let h = GemmaLlmHarness::load_from_path(&path).expect("load fresh harness");
            h.infer_tool(p, &[]).expect("fresh inference").raw_json
        })
        .collect();

    let warm = GemmaLlmHarness::load_from_path(&path).expect("load warm harness");
    let forward: Vec<String> = PROMPTS
        .iter()
        .map(|p| warm.infer_tool(p, &[]).expect("forward inference").raw_json)
        .collect();
    let mut reverse: Vec<String> = PROMPTS
        .iter()
        .rev()
        .map(|p| warm.infer_tool(p, &[]).expect("reverse inference").raw_json)
        .collect();
    reverse.reverse();

    let mut report = Vec::new();
    let mut mismatches = 0usize;
    for (i, p) in PROMPTS.iter().enumerate() {
        let ok = fresh[i] == forward[i] && fresh[i] == reverse[i];
        mismatches += usize::from(!ok);
        report.push(format!(
            "{} {p:?}\n    fresh  ={}\n    forward={}\n    reverse={}",
            if ok { "==" } else { "!=" },
            fresh[i],
            forward[i],
            reverse[i]
        ));
    }
    eprintln!("{}", report.join("\n"));
    assert_eq!(mismatches, 0, "KV-reuse history changes router decodes:\n{}", report.join("\n"));

    // Semantic sanity on fresh decodes: explicit enum intent must be honoured.
    assert!(fresh[2].contains("\"performance\""), "governor=performance misrouted: {}", fresh[2]);
    assert!(fresh[5].contains("\"powersave\""), "governor=powersave misrouted: {}", fresh[5]);
}

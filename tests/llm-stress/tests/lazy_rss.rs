//! FunctionGemma-270M must fit the 512 MB VM tier: anonymous RSS after load and after a
//! Tier-1 inference stays < 350 MiB (weights/embeddings page-cache backed, not heap-copied).

use abi_contract::LlmConstrainedEngine;
use llm_harness::GemmaLlmHarness;
use verifier_llm_stress::tiny_model_path;

fn status_kib(key: &str) -> u64 {
    std::fs::read_to_string("/proc/self/status")
        .unwrap()
        .lines()
        .find(|l| l.starts_with(key))
        .and_then(|l| l.split_whitespace().nth(1)?.parse().ok())
        .unwrap_or(0)
}

#[test]
fn functiongemma_anon_rss_fits_512mb_tier() {
    let Some(path) = tiny_model_path() else { return };
    let base = status_kib("RssAnon:");
    let h = GemmaLlmHarness::load_from_path(&path).expect("load");
    let after_load = status_kib("RssAnon:");
    let out = h.infer_tool("how much memory is free?", &[]).expect("infer");
    let after_infer = status_kib("RssAnon:");
    let file = status_kib("RssFile:");
    eprintln!(
        "RssAnon base={base} KiB load={after_load} KiB infer={after_infer} KiB RssFile={file} KiB VmLck={} KiB | {} ({} tok, {} ms, {:.2} tok/s)",
        status_kib("VmLck:"), out.raw_json, out.generated_tokens, out.elapsed_ms, out.tokens_per_sec
    );
    assert_eq!(status_kib("VmLck:"), 0, "weights must not be mlocked");
    for (what, v) in [("after load", after_load), ("after inference", after_infer)] {
        assert!(v.saturating_sub(base) < 350 * 1024, "RssAnon {what} grew by {} KiB (>= 350 MiB)", v - base);
    }
}

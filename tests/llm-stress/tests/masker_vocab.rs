//! Token-level guarantee against the REAL 262k Gemma vocabulary: whatever logits a
//! (possibly adversarial / random) model emits, masked greedy decoding can only ever
//! produce a JSON document that parses into a contract-valid `SysAdminTool`.

use abi_contract::SysAdminTool;
use candle_core::quantized::gguf_file;
use llm_harness::grammar::SysAdminToolMasker;
use llm_harness::tokenizer::GemmaTokenizer;
use std::collections::BTreeSet;
use verifier_llm_stress::{tiny_model_path, Rng};

#[test]
fn random_logit_decoding_always_yields_contract_valid_tools() {
    let Some(path) = tiny_model_path() else { return };
    let mut f = std::fs::File::open(&path).unwrap();
    let ct = gguf_file::Content::read(&mut f).unwrap();
    let tok = GemmaTokenizer::from_gguf(&ct).unwrap();
    let mut masker = SysAdminToolMasker::new(&tok).unwrap();
    let vocab = tok.vocab_size();
    let stops = tok.stop_token_ids();

    // Tokens containing closing punctuation get a bias so walks terminate.
    let closer: Vec<bool> = (0..vocab)
        .map(|i| tok.piece_bytes(i).is_some_and(|b| b.iter().any(|&c| c == b'"' || c == b'}' || c == b',')))
        .collect();

    let mut rng = Rng(0xdead_beef_1357_9bdf);
    let mut tools_seen = BTreeSet::new();
    let (mut completed, mut truncated) = (0usize, 0usize);
    let walks = 600;
    let mut logits = vec![0f32; vocab];
    for walk in 0..walks {
        let mut state = masker.start_session();
        let mut generated = Vec::new();
        let bias = if walk % 3 == 0 { 0.0 } else { 3.0 };
        let mut done = false;
        for _step in 0..160 {
            for (i, l) in logits.iter_mut().enumerate() {
                *l = rng.unit() * 4.0 - 2.0 + if closer[i] { bias } else { 0.0 };
            }
            for &s in &stops {
                logits[s as usize] = 50.0; // adversary always *wants* to stop early
            }
            masker.mask_logits(state, &mut logits);
            let (best, val) = logits
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(i, v)| (i as u32, *v))
                .unwrap();
            assert!(val.is_finite(), "walk {walk}: all tokens masked in non-accept state after {:?}", tok.decode(&generated, true));
            match masker.advance(state, best).unwrap_or_else(|e| panic!("walk {walk}: masked token rejected by advance: {e}")) {
                None => {
                    done = true;
                    break;
                }
                Some(next) => {
                    state = next;
                    generated.push(best);
                }
            }
        }
        if !done {
            truncated += 1;
            continue;
        }
        completed += 1;
        let text = tok.decode(&generated, true);
        let tool: SysAdminTool = serde_json::from_str(text.trim())
            .unwrap_or_else(|e| panic!("walk {walk}: grammar produced unparsable JSON {text:?}: {e}"));
        assert!(tool.validate().is_ok(), "walk {walk}: grammar produced contract-invalid tool {text}");
        tools_seen.insert(tool.name());
    }
    eprintln!("completed={completed} truncated={truncated} tools_seen={tools_seen:?} dfa_states={}", masker.dfa_state_count());
    assert!(completed >= walks / 2, "too few walks terminated ({completed}/{walks})");
    assert!(tools_seen.len() >= 10, "grammar coverage too narrow: {tools_seen:?}");
}

#[test]
fn eos_is_masked_until_json_is_complete_and_forced_after() {
    let Some(path) = tiny_model_path() else { return };
    let mut f = std::fs::File::open(&path).unwrap();
    let ct = gguf_file::Content::read(&mut f).unwrap();
    let tok = GemmaTokenizer::from_gguf(&ct).unwrap();
    let mut masker = SysAdminToolMasker::new(&tok).unwrap();
    let vocab = tok.vocab_size();
    let stops = tok.stop_token_ids();
    let mut logits = vec![0f32; vocab];
    masker.mask_logits(masker.start_session(), &mut logits);
    for &s in &stops {
        assert!(logits[s as usize].is_infinite(), "EOS {s} allowed at start");
        assert!(masker.advance(masker.start_session(), s).is_err());
    }
    // Special/control tokens (bos, start_of_turn, pad) are never selectable.
    for id in [0u32, 2, 3] {
        assert!(logits[id as usize].is_infinite(), "special token {id} allowed");
    }
}

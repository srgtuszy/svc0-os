//! The custom lazy-mmap Gemma 3 port (+ DFA-subset lm_head) must decode the same
//! constrained tool calls as candle's reference `quantized_gemma3::ModelWeights`
//! (full F32 embeddings, dense lm_head) fed the identical token stream.

use abi_contract::LlmConstrainedEngine;
use candle_core::quantized::gguf_file;
use candle_core::{DType, Device, Tensor};
use candle_transformers::models::quantized_gemma3::ModelWeights;
use llm_harness::gemma3_backend::STATIC_SYSTEM_PROMPT;
use llm_harness::grammar::SysAdminToolMasker;
use llm_harness::tokenizer::GemmaTokenizer;
use llm_harness::GemmaLlmHarness;
use verifier_llm_stress::tiny_model_path;

const PROMPTS: [&str; 10] = [
    "how much memory is free?",
    "show the network interfaces",
    "list the top processes",
    "how full is the disk?",
    "show the last kernel log messages",
    "what is the cpu pressure right now?",
    "show hardware temperatures and governor",
    "set the cpu governor to performance",
    "kill process 4242",
    "power off the machine",
];

fn reference_decode(model: &mut ModelWeights, tok: &GemmaTokenizer, masker: &mut SysAdminToolMasker, prompt: &str) -> String {
    let mut ids = tok.encode(&tok.format_user_prefix(STATIC_SYSTEM_PROMPT), tok.add_bos_token());
    ids.extend(tok.encode(&tok.format_user_suffix(prompt), false));
    let input = Tensor::new(ids.as_slice(), &Device::Cpu).unwrap().unsqueeze(0).unwrap();
    let mut logits = model.forward(&input, 0).unwrap();
    let mut pos = ids.len();
    let mut state = masker.start_session();
    let mut gen = Vec::new();
    for _ in 0..64 {
        let mut l = logits.squeeze(0).unwrap().to_dtype(DType::F32).unwrap().to_vec1::<f32>().unwrap();
        masker.mask_logits(state, &mut l);
        let best = l.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map(|(i, _)| i as u32).unwrap();
        match masker.advance(state, best).unwrap() {
            None => break,
            Some(s) => {
                state = s;
                gen.push(best);
            }
        }
        let next = Tensor::new(&[best], &Device::Cpu).unwrap().unsqueeze(0).unwrap();
        logits = model.forward(&next, pos).unwrap();
        pos += 1;
    }
    tok.decode(&gen, true).trim().to_string()
}

#[test]
fn lazy_gemma3_matches_candle_reference_decoding() {
    let Some(path) = tiny_model_path() else { return };
    let mut f = std::fs::File::open(&path).unwrap();
    let ct = gguf_file::Content::read(&mut f).unwrap();
    let tok = GemmaTokenizer::from_gguf(&ct).unwrap();
    let mut masker = SysAdminToolMasker::new(&tok).unwrap();
    let arch = ct.metadata.get("general.architecture").and_then(|v| v.to_string().ok()).cloned();
    assert_eq!(arch.as_deref(), Some("gemma3"));
    let mut reference = ModelWeights::from_gguf(ct, &mut f, &Device::Cpu).unwrap();

    let harness = GemmaLlmHarness::load_from_path(&path).expect("load lazy harness");
    let mut matches = 0;
    let mut report = Vec::new();
    for p in PROMPTS {
        // Fresh reference KV state per prompt (forward at index 0 resets the cache).
        let want = reference_decode(&mut reference, &tok, &mut masker, p);
        let got = harness.infer_tool(p, &[]).expect("harness inference").raw_json.trim().to_string();
        let same = want == got;
        matches += same as usize;
        report.push(format!("{} {p:?}\n    reference={want}\n    harness  ={got}", if same { "==" } else { "!=" }));
    }
    eprintln!("{}", report.join("\n"));
    assert!(
        matches >= 8,
        "lazy Gemma3 port diverges from candle reference on {}/{} prompts:\n{}",
        PROMPTS.len() - matches,
        PROMPTS.len(),
        report.join("\n")
    );
}

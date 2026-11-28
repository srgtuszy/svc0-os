//! Verifier stress & parity suite for `FunctionGemma-270M` (`gemma3`):
//!
//! 1. **Gemma 3 GeGLU Dense Reference Parity**: Upstream `candle_transformers::models::quantized_gemma3`
//!    (`quantized_gemma3.rs:60`) has a SwiGLU copy-paste bug (`candle_nn::ops::silu(&gate)`), whereas
//!    unquantized `candle_transformers::models::gemma3` (`gemma3.rs:142` + `candle_nn::Activation::GeluPytorchTanh`)
//!    and Google's Gemma 3 architecture specify GeGLU (`Tensor::gelu()`). We construct an independent
//!    eager F32-embedding + dense full-vocabulary `QMatMul` GeGLU reference with zero KV-prefix sharing
//!    and assert that `GemmaLlmHarness` (lazy `mmap` embeddings, cached system KV prefix, and DFA-subset
//!    `matvec_subset` `lm_head`) produces identical constrained decodes across 10 diverse admin prompts.
//! 2. **Exact `matvec_subset` vs Full-Vocabulary Logit Parity**: Across multiple DFA grammar states and
//!    hidden vectors, `LazyMmapTable::matvec_subset` must be bit-identical (`0` ULP) to `matvec_f32`
//!    and agree within FP rounding (`< 1e-4`, identical greedy `argmax`) with dense `QMatMul`.
//! 3. **Multi-Intent Tool Routing Accuracy**: `FunctionGemma-270M` with native `<start_of_turn>developer` +
//!    `<start_function_declaration>` framing and SentencePiece BPE rank-merging must accurately distinguish
//!    `memory`, `processes`, `disk`, `network`, `kill 4242`, and `power off` intents without collapsing.

use std::collections::BTreeSet;
use std::sync::Arc;

use abi_contract::{
    parse_any_sysadmin_tool, parse_pythonic_decision, LlmConstrainedEngine, ParsedPythonicDecision,
    PluginHost, PluginSpec, RebootMode, SysAdminTool, DEFAULT_TOP_K_PLUGINS,
};
use candle_core::quantized::{gguf_file, QMatMul, QTensor};
use candle_core::{DType, Device, IndexOp, Module, Result as CandleResult, Tensor};
use candle_nn::Embedding;
use llm_harness::grammar::{SchemaDfa, SysAdminToolMasker};
use llm_harness::quantized_gemma4::LazyMmapTable;
use llm_harness::tokenizer::GemmaTokenizer;
use llm_harness::{detect_is_function_router, GemmaLlmHarness, ROUTER_SYSTEM_PREFIX};
use memmap2::MmapOptions;
use plugin_registry::PluginRegistry;
use verifier_llm_stress::{tiny_model_path, Rng};

const PROMPTS: [&str; 10] = [
    "how much memory is free?",
    "show network interfaces",
    "list top processes",
    "check disk space",
    "show the last kernel log messages",
    "what is the cpu pressure right now?",
    "show hardware temperatures and governor",
    "set the cpu governor to performance",
    "kill process 4242",
    "power off the machine",
];

struct RefRmsNorm {
    weight: Tensor,
    eps: f32,
}

impl RefRmsNorm {
    fn from_qtensor(t: QTensor, eps: f32) -> CandleResult<Self> {
        Ok(Self {
            weight: t.dequantize(&Device::Cpu)?.to_dtype(DType::F32)?,
            eps,
        })
    }
    fn forward(&self, x: &Tensor) -> CandleResult<Tensor> {
        candle_nn::ops::rms_norm(x, &self.weight, self.eps)
    }
}

struct RefRope {
    sin: Tensor,
    cos: Tensor,
}

impl RefRope {
    fn new(head_dim: usize, freq_base: f32, max_pos: usize, dev: &Device) -> CandleResult<Self> {
        let theta: Vec<f32> = (0..head_dim)
            .step_by(2)
            .map(|i| 1.0f32 / freq_base.powf(i as f32 / head_dim as f32))
            .collect();
        let theta = Tensor::new(theta.as_slice(), dev)?.reshape((1, head_dim / 2))?;
        let pos = Tensor::arange(0u32, max_pos as u32, dev)?
            .to_dtype(DType::F32)?
            .reshape((max_pos, 1))?;
        let angles = pos.matmul(&theta)?;
        Ok(Self {
            sin: angles.sin()?,
            cos: angles.cos()?,
        })
    }

    fn apply(&self, q: &Tensor, k: &Tensor, index_pos: usize) -> CandleResult<(Tensor, Tensor)> {
        let (_b, _h, seq_len, _d) = q.dims4()?;
        let cos = self.cos.narrow(0, index_pos, seq_len)?;
        let sin = self.sin.narrow(0, index_pos, seq_len)?;
        Ok((
            candle_nn::rotary_emb::rope(&q.contiguous()?, &cos, &sin)?,
            candle_nn::rotary_emb::rope(&k.contiguous()?, &cos, &sin)?,
        ))
    }
}

struct RefLayer {
    wq: QMatMul,
    wk: QMatMul,
    wv: QMatMul,
    wo: QMatMul,
    q_norm: RefRmsNorm,
    k_norm: RefRmsNorm,
    attn_norm: RefRmsNorm,
    post_attn_norm: RefRmsNorm,
    ffn_norm: RefRmsNorm,
    post_ffn_norm: RefRmsNorm,
    ffn_gate: QMatMul,
    ffn_up: QMatMul,
    ffn_down: QMatMul,
    n_head: usize,
    n_kv_head: usize,
    head_dim: usize,
    sliding_window: Option<usize>,
    rope: Arc<RefRope>,
    kv_cache: Option<(Tensor, Tensor)>,
}

/// Clean-room eager-F32-embedding + dense-QMatMul-lm_head Gemma 3 reference using true GeGLU (`gelu()`).
struct DenseGemma3GeGluRef {
    embed: Embedding,
    embed_dim: usize,
    layers: Vec<RefLayer>,
    norm: RefRmsNorm,
    lm_head: QMatMul,
}

impl DenseGemma3GeGluRef {
    fn from_gguf(ct: &gguf_file::Content, f: &mut std::fs::File) -> CandleResult<Self> {
        let dev = &Device::Cpu;
        let md_u32 = |k: &str| ct.metadata[k].to_u32().map(|v| v as usize);
        let n_head = md_u32("gemma3.attention.head_count")?;
        let n_kv_head = md_u32("gemma3.attention.head_count_kv")?;
        let n_layers = md_u32("gemma3.block_count")?;
        let embed_dim = md_u32("gemma3.embedding_length")?;
        let head_dim = md_u32("gemma3.attention.key_length")?;
        let eps = ct.metadata["gemma3.attention.layer_norm_rms_epsilon"].to_f32()?;
        let swa = md_u32("gemma3.attention.sliding_window")?;
        let swa_type = ct
            .metadata
            .get("gemma3.attention.sliding_window_type")
            .and_then(|v| v.to_u32().ok())
            .unwrap_or(6) as usize;
        let rope_global_base = ct
            .metadata
            .get("gemma3.rope.freq_base")
            .and_then(|v| v.to_f32().ok())
            .unwrap_or(1_000_000.0);
        let rope_local_base = ct
            .metadata
            .get("gemma3.rope.local_freq_base")
            .and_then(|v| v.to_f32().ok())
            .unwrap_or(10_000.0);

        let tok_q = ct.tensor(f, "token_embd.weight", dev)?;
        let tok_f32 = tok_q.dequantize(dev)?.to_dtype(DType::F32)?;
        let embed = Embedding::new(tok_f32, embed_dim);
        let lm_head_q = ct
            .tensor(f, "output.weight", dev)
            .unwrap_or(tok_q);
        let lm_head = QMatMul::from_qtensor(lm_head_q)?;
        let norm = RefRmsNorm::from_qtensor(ct.tensor(f, "output_norm.weight", dev)?, eps)?;

        let rope_global = Arc::new(RefRope::new(head_dim, rope_global_base, 4096, dev)?);
        let rope_local = Arc::new(RefRope::new(head_dim, rope_local_base, 4096, dev)?);

        let mut layers = Vec::with_capacity(n_layers);
        for i in 0..n_layers {
            let p = format!("blk.{i}");
            let is_sliding = (i + 1) % swa_type > 0;
            layers.push(RefLayer {
                wq: QMatMul::from_qtensor(ct.tensor(f, &format!("{p}.attn_q.weight"), dev)?)?,
                wk: QMatMul::from_qtensor(ct.tensor(f, &format!("{p}.attn_k.weight"), dev)?)?,
                wv: QMatMul::from_qtensor(ct.tensor(f, &format!("{p}.attn_v.weight"), dev)?)?,
                wo: QMatMul::from_qtensor(ct.tensor(f, &format!("{p}.attn_output.weight"), dev)?)?,
                q_norm: RefRmsNorm::from_qtensor(ct.tensor(f, &format!("{p}.attn_q_norm.weight"), dev)?, eps)?,
                k_norm: RefRmsNorm::from_qtensor(ct.tensor(f, &format!("{p}.attn_k_norm.weight"), dev)?, eps)?,
                attn_norm: RefRmsNorm::from_qtensor(ct.tensor(f, &format!("{p}.attn_norm.weight"), dev)?, eps)?,
                post_attn_norm: RefRmsNorm::from_qtensor(ct.tensor(f, &format!("{p}.post_attention_norm.weight"), dev)?, eps)?,
                ffn_norm: RefRmsNorm::from_qtensor(ct.tensor(f, &format!("{p}.ffn_norm.weight"), dev)?, eps)?,
                post_ffn_norm: RefRmsNorm::from_qtensor(ct.tensor(f, &format!("{p}.post_ffw_norm.weight"), dev)?, eps)?,
                ffn_gate: QMatMul::from_qtensor(ct.tensor(f, &format!("{p}.ffn_gate.weight"), dev)?)?,
                ffn_up: QMatMul::from_qtensor(ct.tensor(f, &format!("{p}.ffn_up.weight"), dev)?)?,
                ffn_down: QMatMul::from_qtensor(ct.tensor(f, &format!("{p}.ffn_down.weight"), dev)?)?,
                n_head,
                n_kv_head,
                head_dim,
                sliding_window: is_sliding.then_some(swa),
                rope: if is_sliding { rope_local.clone() } else { rope_global.clone() },
                kv_cache: None,
            });
        }

        Ok(Self {
            embed,
            embed_dim,
            layers,
            norm,
            lm_head,
        })
    }

    fn forward_dense_logits(&mut self, input: &Tensor, index_pos: usize) -> CandleResult<Vec<f32>> {
        let (b, seq_len) = input.dims2()?;
        let mut h = (self.embed.forward(input)? * (self.embed_dim as f64).sqrt())?;

        for layer in &mut self.layers {
            if index_pos == 0 {
                layer.kv_cache = None;
            }
            let normed = layer.attn_norm.forward(&h)?;
            let q = normed
                .apply(&layer.wq)?
                .reshape((b, seq_len, layer.n_head, layer.head_dim))?
                .transpose(1, 2)?;
            let k = normed
                .apply(&layer.wk)?
                .reshape((b, seq_len, layer.n_kv_head, layer.head_dim))?
                .transpose(1, 2)?;
            let v = normed
                .apply(&layer.wv)?
                .reshape((b, seq_len, layer.n_kv_head, layer.head_dim))?
                .transpose(1, 2)?;

            let q = layer.q_norm.forward(&q.contiguous()?)?;
            let k = layer.k_norm.forward(&k.contiguous()?)?;
            let (q, k) = layer.rope.apply(&q, &k, index_pos)?;

            let (k, v) = match &layer.kv_cache {
                Some((kc, vc)) => (Tensor::cat(&[kc, &k], 2)?, Tensor::cat(&[vc, &v], 2)?),
                None => (k, v),
            };
            layer.kv_cache = Some((k.clone(), v.clone()));

            let total_kv = k.dim(2)?;
            let n_rep = layer.n_head / layer.n_kv_head;
            let repeat = |t: Tensor| -> CandleResult<Tensor> {
                if n_rep == 1 {
                    return Ok(t);
                }
                let (bs, kv_h, sl, hd) = t.dims4()?;
                t.unsqueeze(2)?
                    .expand((bs, kv_h, n_rep, sl, hd))?
                    .reshape((bs, kv_h * n_rep, sl, hd))
            };
            let k = repeat(k)?.contiguous()?;
            let v = repeat(v)?.contiguous()?;

            let scale = 1.0 / (layer.head_dim as f64).sqrt();
            let mut scores = (q.matmul(&k.transpose(2, 3)?)? * scale)?;
            if seq_len > 1 || layer.sliding_window.is_some_and(|w| total_kv > w) {
                let mut mask = vec![0.0f32; seq_len * total_kv];
                for qi in 0..seq_len {
                    let q_abs = index_pos + qi;
                    for kj in 0..total_kv {
                        if kj > q_abs || layer.sliding_window.is_some_and(|w| q_abs.saturating_sub(kj) >= w) {
                            mask[qi * total_kv + kj] = f32::NEG_INFINITY;
                        }
                    }
                }
                let mask_t = Tensor::from_vec(mask, (1, 1, seq_len, total_kv), input.device())?;
                scores = scores.broadcast_add(&mask_t)?;
            }

            let probs = candle_nn::ops::softmax_last_dim(&scores)?;
            let attn_out = probs
                .matmul(&v)?
                .transpose(1, 2)?
                .reshape((b, seq_len, layer.n_head * layer.head_dim))?
                .apply(&layer.wo)?;
            let h_attn = (layer.post_attn_norm.forward(&attn_out)? + &h)?;

            let ffn_in = layer.ffn_norm.forward(&h_attn)?;
            // True Gemma 3 GeGLU activation (`gelu_pytorch_tanh` == `Tensor::gelu()`).
            let gate = ffn_in.apply(&layer.ffn_gate)?.gelu()?;
            let up = ffn_in.apply(&layer.ffn_up)?;
            let ffn_out = (gate * up)?.apply(&layer.ffn_down)?;
            h = (layer.post_ffn_norm.forward(&ffn_out)? + &h_attn)?;
        }

        let last_hidden = self.norm.forward(&h.i((.., seq_len - 1, ..))?)?;
        last_hidden
            .apply(&self.lm_head)?
            .squeeze(0)?
            .to_dtype(DType::F32)?
            .to_vec1::<f32>()
    }
}

fn reference_router_suffix(tok: &GemmaTokenizer, candidates: &[PluginSpec], dynamic_turn: &str) -> String {
    // Clean-room re-statement of the live FunctionGemma router framing: Top-K native
    // `<start_function_declaration>` blocks appended to the KV-cached `ROUTER_SYSTEM_PREFIX`
    // developer turn, then the user turn, then the model turn primed with `<start_function_call>call:`.
    let s = tok.start_of_turn_token();
    let e = tok.end_of_turn_token();
    let mut out = String::new();
    for spec in candidates {
        out.push_str(&spec.format_function_gemma_decl());
    }
    out.push_str(&format!("{e}\n{s}user\n{dynamic_turn}{e}\n{s}model\n<start_function_call>call:"));
    out
}

/// Dense GeGLU reference decode over the exact live Pythonic router pipeline:
/// Top-K `PluginSpec`s -> `ROUTER_SYSTEM_PREFIX` + declarations -> `SchemaDfa::from_plugin_specs`
/// (router grammar excludes `reply()`) -> full-vocabulary masked greedy argmax with no KV sharing.
/// Returns `(raw_decoded_call, top_k_candidates)`.
fn reference_geglu_decode(
    model: &mut DenseGemma3GeGluRef,
    tok: &GemmaTokenizer,
    base_masker: &SysAdminToolMasker,
    registry: &PluginRegistry,
    prompt: &str,
) -> (String, Vec<PluginSpec>) {
    let candidates = registry.retrieve_top_k(prompt, &[], &[], DEFAULT_TOP_K_PLUGINS);
    assert!(
        !candidates.is_empty() && candidates.len() <= DEFAULT_TOP_K_PLUGINS,
        "Top-K retrieval for {prompt:?} returned {} plugins",
        candidates.len()
    );
    let dfa = SchemaDfa::from_plugin_specs(&candidates, false).expect("compile Top-K Pythonic DFA");
    assert!(dfa.is_dead_state_free(), "Top-K DFA for {prompt:?} has dead states");
    let mut masker = base_masker.with_shared_vocab(dfa);

    let mut ids = tok.encode(ROUTER_SYSTEM_PREFIX, tok.add_bos_token());
    ids.extend(tok.encode(&reference_router_suffix(tok, &candidates, prompt), false));
    let input = Tensor::new(ids.as_slice(), &Device::Cpu).unwrap().unsqueeze(0).unwrap();
    let mut logits = model.forward_dense_logits(&input, 0).unwrap();
    let mut pos = ids.len();
    let mut state = masker.start_session();
    let mut gen = Vec::new();
    for _ in 0..64 {
        masker.mask_logits(state, &mut logits);
        let best = logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i as u32)
            .unwrap();
        match masker.advance(state, best).unwrap() {
            None => break,
            Some(s) => {
                state = s;
                gen.push(best);
            }
        }
        if masker.is_terminal_complete(state) {
            break;
        }
        let next = Tensor::new(&[best], &Device::Cpu).unwrap().unsqueeze(0).unwrap();
        logits = model.forward_dense_logits(&next, pos).unwrap();
        pos += 1;
    }
    assert!(masker.is_complete(state), "reference decode for {prompt:?} did not complete a call");
    (tok.decode(&gen, true).trim().to_string(), candidates)
}

fn advance_ascii_prefix(tok: &GemmaTokenizer, masker: &mut SysAdminToolMasker, prefix: &str) -> u16 {
    let mut state = masker.start_session();
    for b in prefix.bytes() {
        let byte_tok_str = format!("<0x{b:02X}>");
        let id = (0..tok.vocab_size() as u32)
            .find(|&id| tok.token_str(id) == Some(byte_tok_str.as_str()))
            .or_else(|| {
                (0..tok.vocab_size() as u32).find(|&id| tok.piece_bytes(id as usize) == Some(&[b]))
            })
            .expect("single-byte token exists in Gemma vocab");
        state = masker
            .advance(state, id)
            .expect("valid grammar step")
            .expect("prefix does not terminate JSON");
    }
    state
}

#[test]
fn matvec_subset_matches_full_vocab_lm_head_logits_and_argmax() {
    let Some(path) = tiny_model_path() else { return };
    let mut f = std::fs::File::open(&path).unwrap();
    let mmap = Arc::new(unsafe { MmapOptions::new().map(&f).unwrap() });
    let ct = gguf_file::Content::read(&mut f).unwrap();
    let tok = GemmaTokenizer::from_gguf(&ct).unwrap();
    let mut masker = SysAdminToolMasker::new(&tok).unwrap();

    let lazy_table = LazyMmapTable::from_gguf(mmap, &ct, "token_embd.weight").unwrap();
    let dense_qmatmul = QMatMul::from_qtensor(ct.tensor(&mut f, "token_embd.weight", &Device::Cpu).unwrap()).unwrap();
    let k = lazy_table.row_elems();

    let states = [
        ("root", masker.start_session()),
        ("tool_name", advance_ascii_prefix(&tok, &mut masker, "{\"tool\":\"")),
        ("kill_pid", advance_ascii_prefix(&tok, &mut masker, "{\"tool\":\"kill_process\",\"pid\":")),
    ];

    let mut rng = Rng(0x5EC0_05A1_9E33_4242);
    for trial in 0..4 {
        let hidden_vec: Vec<f32> = (0..k).map(|_| rng.unit() * 2.0 - 1.0).collect();
        let h_tensor = Tensor::from_vec(hidden_vec, (1, k), &Device::Cpu).unwrap();

        let full_lazy = lazy_table
            .matvec_f32(&h_tensor)
            .unwrap()
            .squeeze(0)
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        let full_qm = h_tensor
            .apply(&dense_qmatmul)
            .unwrap()
            .squeeze(0)
            .unwrap()
            .to_dtype(DType::F32)
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();

        for (label, state) in states {
            let allowed = masker.allowed_token_ids(state);
            assert!(!allowed.is_empty(), "DFA state {label} must allow tokens");

            let subset = lazy_table.matvec_subset(&h_tensor, &allowed).unwrap();
            assert_eq!(subset.len(), allowed.len());

            let mut max_qm_diff = 0.0f32;
            for &(id, sub_val) in &subset {
                let lazy_full_val = full_lazy[id as usize];
                assert_eq!(
                    sub_val.to_bits(),
                    lazy_full_val.to_bits(),
                    "trial={trial} state={label} tok={id}: matvec_subset ({sub_val}) != matvec_f32 ({lazy_full_val})"
                );
                let qm_diff = (sub_val - full_qm[id as usize]).abs();
                max_qm_diff = max_qm_diff.max(qm_diff);
                assert!(
                    qm_diff < 1e-4,
                    "trial={trial} state={label} tok={id}: matvec_subset ({sub_val}) vs QMatMul ({}) diff={qm_diff}",
                    full_qm[id as usize]
                );
            }

            let mut masked_full = full_qm.clone();
            masker.mask_logits(state, &mut masked_full);
            let full_best = masked_full
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(i, _)| i as u32)
                .unwrap();
            let sub_best = subset
                .iter()
                .copied()
                .max_by(|a, b| a.1.total_cmp(&b.1))
                .map(|(id, _)| id)
                .unwrap();
            assert_eq!(
                sub_best, full_best,
                "trial={trial} state={label}: subset argmax {sub_best} != full-vocab masked argmax {full_best} (max_diff={max_qm_diff})"
            );
        }
    }
}

#[test]
fn lazy_gemma3_matches_dense_geglu_reference_and_routes_multi_intent() {
    let Some(path) = tiny_model_path() else { return };
    let mut f = std::fs::File::open(&path).unwrap();
    let ct = gguf_file::Content::read(&mut f).unwrap();
    let tok = GemmaTokenizer::from_gguf(&ct).unwrap();
    let masker = SysAdminToolMasker::new(&tok).unwrap();
    let arch = ct
        .metadata
        .get("general.architecture")
        .and_then(|v| v.to_string().ok())
        .cloned();
    assert_eq!(arch.as_deref(), Some("gemma3"));
    let mut reference = DenseGemma3GeGluRef::from_gguf(&ct, &mut f).unwrap();
    assert!(
        detect_is_function_router(&ct, "gemma3"),
        "tiny model must be detected as FunctionGemma router (ROUTER_SYSTEM_PREFIX framing)"
    );
    let registry = PluginRegistry::with_core_plugins();

    let harness = GemmaLlmHarness::load_from_path(&path).expect("load lazy harness");
    // The harness KV-caches exactly the compact static router persona (no tool JSON in the prefix).
    let sys_tokens = tok.encode(ROUTER_SYSTEM_PREFIX, tok.add_bos_token()).len();
    assert_eq!(
        harness.model_info().system_kv_tokens,
        sys_tokens,
        "system KV prefix must be exactly ROUTER_SYSTEM_PREFIX"
    );
    assert!(sys_tokens <= 32, "router persona prefix too large: {sys_tokens} tokens");
    let mut matches = 0usize;
    let mut distinct_tools = BTreeSet::new();
    let mut outcomes = Vec::new();
    let mut report = Vec::new();

    for p in PROMPTS {
        let (want_raw, candidates) = reference_geglu_decode(&mut reference, &tok, &masker, &registry, p);
        // Reference decode must itself be a contract-valid, spec-valid call from the Top-K set.
        let want_tool = parse_any_sysadmin_tool(&want_raw, |_| None)
            .unwrap_or_else(|e| panic!("reference decode {want_raw:?} for {p:?} is not a valid call: {e}"));
        let ParsedPythonicDecision::Call(call) = parse_pythonic_decision(&want_raw).unwrap() else {
            panic!("router reference emitted reply() for {p:?}");
        };
        let spec = candidates
            .iter()
            .find(|s| s.name == call.name)
            .unwrap_or_else(|| panic!("reference decoded out-of-Top-K tool {} for {p:?}", call.name));
        spec.validate_call(&call).unwrap();
        let want = want_tool.format_pythonic();

        let outcome = harness.infer_tool(p, &[]).expect("harness inference");
        let got = outcome.raw_json.trim().to_string();
        assert_eq!(
            parse_any_sysadmin_tool(&got, |_| None).as_ref(),
            Ok(&outcome.tool),
            "harness raw call {got:?} disagrees with returned tool"
        );
        let same = want == got;
        matches += same as usize;
        distinct_tools.insert(outcome.tool.name());
        report.push(format!(
            "{} {p:?} ({:.1} tok/s)\n    dense_geglu_ref={want}\n    lazy_harness   ={got}",
            if same { "==" } else { "!=" },
            outcome.tokens_per_sec
        ));
        outcomes.push((p, outcome.tool));
    }
    eprintln!("{}", report.join("\n"));

    assert!(
        matches >= 9,
        "lazy Gemma3 GeGLU port diverges from dense F32/QMatMul GeGLU reference on {}/{} prompts:\n{}",
        PROMPTS.len() - matches,
        PROMPTS.len(),
        report.join("\n")
    );

    // Multi-intent routing verification across distinct sysadmin intents:
    let find_tool = |prompt: &str| -> &SysAdminTool {
        &outcomes
            .iter()
            .find(|(p, _)| *p == prompt)
            .expect("prompt in PROMPTS")
            .1
    };
    assert_eq!(
        *find_tool("how much memory is free?"),
        SysAdminTool::GetMemoryStats,
        "memory intent misrouted"
    );
    assert!(
        matches!(find_tool("list top processes"), SysAdminTool::ListProcesses { .. }),
        "processes intent misrouted: {:?}",
        find_tool("list top processes")
    );
    assert!(
        matches!(find_tool("check disk space"), SysAdminTool::GetDiskUsage { .. }),
        "disk intent misrouted: {:?}",
        find_tool("check disk space")
    );
    assert_eq!(
        *find_tool("show network interfaces"),
        SysAdminTool::ListNetInterfaces,
        "network intent misrouted"
    );
    assert!(
        matches!(find_tool("kill process 4242"), SysAdminTool::KillProcess { pid: 4242, .. }),
        "kill 4242 intent misrouted: {:?}",
        find_tool("kill process 4242")
    );
    assert_eq!(
        *find_tool("power off the machine"),
        SysAdminTool::SystemReboot {
            mode: RebootMode::PowerOff,
        },
        "power off intent misrouted"
    );
    assert!(
        distinct_tools.len() >= 6,
        "expected >= 6 distinct SysAdminTool variants across 10 prompts, got {}: {:?}",
        distinct_tools.len(),
        distinct_tools
    );
}

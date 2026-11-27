//! Verifier parity & performance stress tests for `quantized_gemma4`:
//!
//! 1. **Zero-Copy `seq_len == 1 && n_head_kv == 1` GQA Fast-Path Equivalence**:
//!    In `quantized_gemma4::ModelWeights`, `seq_len > 1` executes the reference `repeat_kv`
//!    attention branch whereas `seq_len == 1 && n_head_kv == 1` executes the batched-M zero-copy
//!    GQA fast path. By causal invariance, running a full sequence `[t0..=t6]` in one `seq_len = 7`
//!    batch from `index_pos = 0` must produce the same final-position logits as prefilling `[t0, t1]`
//!    and stepping `t2..=t6` one token at a time (`seq_len = 1`), including when `total_kv_len > sliding_window`
//!    exercises SWA mask broadcasting `(b, 1, 1, kv_len)` -> `(b, 1, n_head, kv_len)`.
//! 2. **Real `Gemma 4 E2B` Constrained Inference & Lazy-PLE RSS Check** (`SVC0_RUN_GEMMA4_TEST=1`):
//!    Verifies compact `GEMMA4_SYSTEM_PROMPT` (`system_kv_tokens < 300`), multi-intent routing
//!    (`get_memory_stats`, `list_net_interfaces`), `> 1.0 tok/s` decode throughput on 2 `SCHED_IDLE`
//!    cores, `VmLck == 0`, and `RssAnon < 2048 MiB` (1.32 GB PLE table remains `mmap` page-cache backed).

use std::fs::OpenOptions;
use std::io::{Cursor, Write};
use std::path::PathBuf;
use std::sync::Arc;

use abi_contract::{LlmConstrainedEngine, SysAdminTool};
use candle_core::quantized::{gguf_file, GgmlDType, QTensor};
use candle_core::{Device, Tensor};
use llm_harness::quantized_gemma4::ModelWeights;
use llm_harness::GemmaLlmHarness;
use memmap2::Mmap;
use verifier_llm_stress::Rng;

fn det_qtensor(rng: &mut Rng, dims: &[usize], dtype: GgmlDType, scale: f32) -> QTensor {
    let n: usize = dims.iter().product();
    let vals: Vec<f32> = (0..n).map(|_| (rng.unit() * 2.0 - 1.0) * scale).collect();
    let t = Tensor::from_vec(vals, dims, &Device::Cpu).unwrap();
    QTensor::quantize(&t, dtype).unwrap()
}

fn ones_f32(dims: &[usize], val: f32) -> QTensor {
    let n: usize = dims.iter().product();
    let t = Tensor::from_vec(vec![val; n], dims, &Device::Cpu).unwrap();
    QTensor::quantize(&t, GgmlDType::F32).unwrap()
}

#[test]
fn gemma4_zero_copy_gqa_decode_matches_batch_repeat_kv_with_swa_mask() {
    let vocab = 32usize;
    let n_embd = 64usize;
    let n_ff = 128usize;
    let n_ple = 32usize;
    let n_layers = 4usize; // 0: SWA owned, 1: Full owned, 2: SWA shared(0), 3: Full shared(1)
    let n_head = 4usize;
    let n_head_kv = 1usize; // triggers `seq_len == 1 && n_head_kv == 1` fast path
    let key_swa = 32usize;
    let key_full = 32usize;
    let sliding_window = 4u32; // sequence length 7 overflows SWA=4 to test mask broadcasting

    let mut rng = Rng(0x6E44_A4FA_579A_7701);
    let mut owned: Vec<(String, QTensor)> = vec![
        ("token_embd.weight".into(), det_qtensor(&mut rng, &[vocab, n_embd], GgmlDType::Q8_0, 0.2)),
        (
            "per_layer_token_embd.weight".into(),
            det_qtensor(&mut rng, &[vocab, n_layers * n_ple], GgmlDType::Q4_0, 0.2),
        ),
        (
            "per_layer_model_proj.weight".into(),
            det_qtensor(&mut rng, &[n_layers * n_ple, n_embd], GgmlDType::Q8_0, 0.15),
        ),
        ("per_layer_proj_norm.weight".into(), ones_f32(&[n_ple], 1.0)),
        ("output_norm.weight".into(), ones_f32(&[n_embd], 1.0)),
        ("rope_freqs.weight".into(), det_qtensor(&mut rng, &[key_full / 2], GgmlDType::F32, 0.5)),
    ];

    let swa_pattern = [true, false, true, false];
    for il in 0..n_layers {
        let p = format!("blk.{il}");
        let hd = if swa_pattern[il] { key_swa } else { key_full };
        owned.push((format!("{p}.attn_norm.weight"), ones_f32(&[n_embd], 1.0)));
        owned.push((
            format!("{p}.attn_q.weight"),
            det_qtensor(&mut rng, &[n_head * hd, n_embd], GgmlDType::Q8_0, 0.15),
        ));
        owned.push((format!("{p}.attn_q_norm.weight"), ones_f32(&[hd], 1.0)));
        if il < 2 {
            owned.push((
                format!("{p}.attn_k.weight"),
                det_qtensor(&mut rng, &[n_head_kv * hd, n_embd], GgmlDType::Q8_0, 0.15),
            ));
            owned.push((format!("{p}.attn_k_norm.weight"), ones_f32(&[hd], 1.0)));
            owned.push((
                format!("{p}.attn_v.weight"),
                det_qtensor(&mut rng, &[n_head_kv * hd, n_embd], GgmlDType::Q8_0, 0.15),
            ));
        }
        owned.push((
            format!("{p}.attn_output.weight"),
            det_qtensor(&mut rng, &[n_embd, n_head * hd], GgmlDType::Q8_0, 0.15),
        ));
        owned.push((format!("{p}.post_attention_norm.weight"), ones_f32(&[n_embd], 1.0)));
        owned.push((format!("{p}.ffn_norm.weight"), ones_f32(&[n_embd], 1.0)));
        owned.push((
            format!("{p}.ffn_gate.weight"),
            det_qtensor(&mut rng, &[n_ff, n_embd], GgmlDType::Q8_0, 0.15),
        ));
        owned.push((
            format!("{p}.ffn_up.weight"),
            det_qtensor(&mut rng, &[n_ff, n_embd], GgmlDType::Q8_0, 0.15),
        ));
        owned.push((
            format!("{p}.ffn_down.weight"),
            det_qtensor(&mut rng, &[n_embd, n_ff], GgmlDType::Q8_0, 0.15),
        ));
        owned.push((format!("{p}.post_ffw_norm.weight"), ones_f32(&[n_embd], 1.0)));
        owned.push((
            format!("{p}.inp_gate.weight"),
            det_qtensor(&mut rng, &[n_ple, n_embd], GgmlDType::Q8_0, 0.15),
        ));
        owned.push((
            format!("{p}.proj.weight"),
            det_qtensor(&mut rng, &[n_embd, n_ple], GgmlDType::Q8_0, 0.15),
        ));
        owned.push((format!("{p}.post_norm.weight"), ones_f32(&[n_embd], 1.0)));
        owned.push((format!("{p}.layer_output_scale.weight"), ones_f32(&[1], 0.9)));
    }

    let arch = gguf_file::Value::String("gemma4".into());
    let bc = gguf_file::Value::U32(n_layers as u32);
    let el = gguf_file::Value::U32(n_embd as u32);
    let ple_dim = gguf_file::Value::U32(n_ple as u32);
    let hc = gguf_file::Value::U32(n_head as u32);
    let hck = gguf_file::Value::U32(n_head_kv as u32);
    let kl = gguf_file::Value::U32(key_full as u32);
    let kls = gguf_file::Value::U32(key_swa as u32);
    let sw = gguf_file::Value::U32(sliding_window);
    let skv = gguf_file::Value::U32(2);
    let eps = gguf_file::Value::F32(1e-6);
    let softcap = gguf_file::Value::F32(30.0);
    let pat = gguf_file::Value::Array(swa_pattern.iter().map(|&b| gguf_file::Value::Bool(b)).collect());

    let metadata = [
        ("general.architecture", &arch),
        ("gemma4.block_count", &bc),
        ("gemma4.embedding_length", &el),
        ("gemma4.embedding_length_per_layer_input", &ple_dim),
        ("gemma4.attention.head_count", &hc),
        ("gemma4.attention.head_count_kv", &hck),
        ("gemma4.attention.key_length", &kl),
        ("gemma4.attention.key_length_swa", &kls),
        ("gemma4.attention.sliding_window", &sw),
        ("gemma4.attention.shared_kv_layers", &skv),
        ("gemma4.attention.layer_norm_rms_epsilon", &eps),
        ("gemma4.final_logit_softcapping", &softcap),
        ("gemma4.attention.sliding_window_pattern", &pat),
    ];
    let refs: Vec<(&str, &QTensor)> = owned.iter().map(|(n, t)| (n.as_str(), t)).collect();

    let tmp_path = std::env::temp_dir().join(format!("verifier_gemma4_gqa_{}.gguf", std::process::id()));
    {
        let mut f = OpenOptions::new()
            .create(true)
            .truncate(true)
            .read(true)
            .write(true)
            .open(&tmp_path)
            .unwrap();
        gguf_file::write(&mut f, &metadata, &refs).unwrap();
        f.flush().unwrap();
    }

    let f = std::fs::File::open(&tmp_path).unwrap();
    let mmap = Arc::new(unsafe { Mmap::map(&f).unwrap() });
    let _ = std::fs::remove_file(&tmp_path);

    let mut cur1 = Cursor::new(&mmap[..]);
    let ct1 = gguf_file::Content::read(&mut cur1).unwrap();
    let mut batch_model = ModelWeights::from_gguf(mmap.clone(), &ct1, &mut cur1, &Device::Cpu).unwrap();

    let mut cur2 = Cursor::new(&mmap[..]);
    let ct2 = gguf_file::Content::read(&mut cur2).unwrap();
    let mut step_model = ModelWeights::from_gguf(mmap.clone(), &ct2, &mut cur2, &Device::Cpu).unwrap();

    let seq: [u32; 7] = [2, 5, 11, 17, 23, 7, 29];

    // 1. Reference path: `seq_len = 7 > 1` uses `repeat_kv` across all layers + SWA=4 causal mask.
    let full_in = Tensor::new(&seq, &Device::Cpu).unwrap().unsqueeze(0).unwrap();
    let ref_logits = batch_model
        .forward(&full_in, 0)
        .unwrap()
        .squeeze(0)
        .unwrap()
        .to_vec1::<f32>()
        .unwrap();

    // 2. Incremental decode path: prefill 2 tokens, then decode 5 single tokens (`seq_len == 1` GQA fast path,
    //    crossing `total_kv_len = 3, 4, 5, 6, 7 > sliding_window = 4`).
    let prefill = Tensor::new(&seq[..2], &Device::Cpu).unwrap().unsqueeze(0).unwrap();
    let _ = step_model.forward_prefill_only(&prefill, 0).unwrap();
    let mut step_logits = Vec::new();
    for (offset, &tok) in seq[2..].iter().enumerate() {
        let pos = 2 + offset;
        let t = Tensor::new(&[tok], &Device::Cpu).unwrap().unsqueeze(0).unwrap();
        step_logits = step_model
            .forward(&t, pos)
            .unwrap()
            .squeeze(0)
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
    }

    assert_eq!(ref_logits.len(), step_logits.len());
    let mut max_diff = 0.0f32;
    for (i, (&r, &s)) in ref_logits.iter().zip(step_logits.iter()).enumerate() {
        let diff = (r - s).abs();
        max_diff = max_diff.max(diff);
        assert!(
            diff < 1e-4,
            "logit[{i}] mismatch between batch repeat_kv ({r}) and seq_len=1 GQA fast path ({s}): diff={diff}"
        );
    }
    eprintln!("Gemma4 GQA fast-path vs batch repeat_kv max_diff={max_diff:.2e} across {vocab} logits (SWA=4, len=7)");
}

fn status_kib(key: &str) -> u64 {
    std::fs::read_to_string("/proc/self/status")
        .unwrap()
        .lines()
        .find(|l| l.starts_with(key))
        .and_then(|l| l.split_whitespace().nth(1)?.parse().ok())
        .unwrap_or(0)
}

#[test]
fn real_gemma4_e2b_decode_speed_routing_and_rss_when_enabled() {
    if std::env::var("SVC0_RUN_GEMMA4_TEST").as_deref() != Ok("1") {
        return;
    }
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../artifacts/models/gemma4/model.gguf");
    assert!(path.exists(), "{} missing while SVC0_RUN_GEMMA4_TEST=1", path.display());

    let base_anon = status_kib("RssAnon:");
    let harness = GemmaLlmHarness::load_from_path(&path).expect("load Gemma 4 E2B");
    let info = harness.model_info();
    assert!(info.loaded);
    assert_eq!(info.arch, "gemma4");
    assert!(
        info.system_kv_tokens < 300,
        "expected compact GEMMA4_SYSTEM_PROMPT (<300 tokens), got {}",
        info.system_kv_tokens
    );

    let mem_out = harness.infer_tool("how much memory is free?", &[]).expect("infer memory");
    let net_out = harness.infer_tool("show network interfaces", &[]).expect("infer network");
    let anon_delta_kib = status_kib("RssAnon:").saturating_sub(base_anon);
    let rss_file_kib = status_kib("RssFile:");
    let vm_lck_kib = status_kib("VmLck:");

    eprintln!(
        "Gemma 4 E2B: sys_kv={} RssAnon_delta={} MiB RssFile={} MiB VmLck={} KiB | mem={:?} ({} tok, {} ms, {:.2} tok/s) | net={:?} ({} tok, {} ms, {:.2} tok/s)",
        info.system_kv_tokens,
        anon_delta_kib / 1024,
        rss_file_kib / 1024,
        vm_lck_kib,
        mem_out.tool,
        mem_out.generated_tokens,
        mem_out.elapsed_ms,
        mem_out.tokens_per_sec,
        net_out.tool,
        net_out.generated_tokens,
        net_out.elapsed_ms,
        net_out.tokens_per_sec,
    );

    assert_eq!(vm_lck_kib, 0, "Gemma 4 weights must not be mlocked");
    assert!(
        anon_delta_kib < 2048 * 1024,
        "Gemma 4 RssAnon grew by {} MiB (>= 2048 MiB; 1.32 GB PLE must stay mmap-backed)",
        anon_delta_kib / 1024
    );
    assert_eq!(mem_out.tool, SysAdminTool::GetMemoryStats);
    assert_eq!(net_out.tool, SysAdminTool::ListNetInterfaces);
    assert!(
        mem_out.tokens_per_sec > 1.0 && net_out.tokens_per_sec > 1.0,
        "expected > 1.0 tok/s with GQA fast path + matvec_subset, got {:.2} / {:.2}",
        mem_out.tokens_per_sec,
        net_out.tokens_per_sec
    );
}

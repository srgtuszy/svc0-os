//! Zero-allocation pure-Rust `Gemma 4` (`E2B` / PLE + Shared-KV) GGUF inference engine.
//!
//! All 2D weight tensors (`Q4_0`, `Q8_0`, `BF16`) execute directly over read-only `mmap`
//! without copying weights to anonymous heap (`RssAnon`), while a persistent `Gemma4Session`
//! reuses pre-allocated scratch buffers and flat KV caches across turns with zero allocations.

use crate::gguf::{EngineError, GgufModelFile, MmapMatrix, QuantType, Result};
use crate::ops::{
    gqa_attention_into, par_fused_geglu_batch, par_lm_head_masked_argmax, par_lm_head_subset,
    par_matmul_batch, par_matvec, LayerKvCache, RopeTable,
};
use crate::pool::TwoCorePool;
use crate::simd::{
    apply_rope_heads_inplace, gelu_tanh, quantize_row_q8, rms_norm_and_quantize_q8,
    rms_norm_heads_inplace, rms_norm_into, rms_norm_unweighted_heads_inplace, Q8Block,
};

#[derive(Debug, Clone)]
pub struct Gemma4EngineConfig {
    pub block_count: usize,
    pub n_embd: usize,
    pub n_ple: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub key_length: usize,
    pub key_length_swa: usize,
    pub sliding_window: usize,
    pub sliding_window_pattern: Vec<bool>,
    pub n_layer_kv_from_start: usize,
    pub rms_norm_eps: f32,
    pub rope_freq_base: f32,
    pub rope_freq_base_swa: f32,
    pub final_logit_softcapping: Option<f32>,
    pub max_q_dim: usize,
    pub max_kv_dim: usize,
    pub max_n_ff: usize,
}

impl Gemma4EngineConfig {
    pub fn from_gguf(f: &GgufModelFile) -> Result<Self> {
        let block_count = f.meta_usize("gemma4.block_count")?;
        let n_embd = f.meta_usize("gemma4.embedding_length")?;
        let n_head = f.meta_usize("gemma4.attention.head_count")?;
        let n_head_kv = f.meta_usize("gemma4.attention.head_count_kv")?;
        let key_length = f.meta_usize("gemma4.attention.key_length").unwrap_or(512);
        let key_length_swa = f
            .meta_usize("gemma4.attention.key_length_swa")
            .unwrap_or(256);
        let sliding_window = f
            .meta_usize("gemma4.attention.sliding_window")
            .unwrap_or(512);
        let n_ple = f
            .meta_usize("gemma4.embedding_length_per_layer_input")
            .unwrap_or(256);
        let shared_kv_layers = f
            .meta_usize("gemma4.attention.shared_kv_layers")
            .unwrap_or(0);
        let n_layer_kv_from_start = block_count.saturating_sub(shared_kv_layers);

        let rms_norm_eps = f
            .meta_f32_any(&["gemma4.attention.layer_norm_rms_epsilon"])
            .unwrap_or(1e-6);
        let rope_freq_base = f
            .meta_f32_any(&["gemma4.rope.freq_base", "gemma4.attention.rope_freq_base"])
            .unwrap_or(1_000_000.0);
        let rope_freq_base_swa = f
            .meta_f32_any(&[
                "gemma4.rope.freq_base_swa",
                "gemma4.rope.local_freq_base",
                "gemma4.attention.rope_freq_base_swa",
            ])
            .unwrap_or(10_000.0);
        let final_logit_softcapping = f.meta_f32_any(&["gemma4.final_logit_softcapping"]);

        let sliding_window_pattern = match f
            .metadata
            .get("gemma4.attention.sliding_window_pattern")
            .and_then(|v| v.to_bool_vec())
        {
            Some(v) if v.len() == block_count => v,
            _ => (0..block_count).map(|il| (il + 1) % 6 != 0).collect(),
        };

        let max_q_dim = n_head * key_length.max(key_length_swa);
        let max_kv_dim = n_head_kv * key_length.max(key_length_swa);

        Ok(Self {
            block_count,
            n_embd,
            n_ple,
            n_head,
            n_head_kv,
            key_length,
            key_length_swa,
            sliding_window,
            sliding_window_pattern,
            n_layer_kv_from_start,
            rms_norm_eps,
            rope_freq_base,
            rope_freq_base_swa,
            final_logit_softcapping,
            max_q_dim,
            max_kv_dim,
            max_n_ff: 0,
        })
    }
}

#[derive(Debug, Clone)]
enum LayerKvSource {
    Owned {
        attn_k: MmapMatrix,
        attn_k_norm: Vec<f32>,
        attn_v: Option<MmapMatrix>,
    },
    Shared {
        donor_layer: usize,
    },
}

#[derive(Debug, Clone)]
struct Gemma4LayerWeights {
    is_swa: bool,
    head_dim: usize,
    n_ff: usize,
    attn_norm: Vec<f32>,
    attn_q: MmapMatrix,
    attn_q_norm: Vec<f32>,
    kv_source: LayerKvSource,
    attn_output: MmapMatrix,
    post_attention_norm: Vec<f32>,
    ffn_norm: Vec<f32>,
    ffn_gate: MmapMatrix,
    ffn_up: MmapMatrix,
    ffn_down: MmapMatrix,
    post_ffw_norm: Vec<f32>,
    inp_gate: MmapMatrix,
    proj: MmapMatrix,
    post_norm: Vec<f32>,
    layer_output_scale: f32,
}

/// Immutable `mmap`-backed Gemma 4 model weights (`< 500 KiB` anonymous heap).
#[derive(Debug)]
pub struct Gemma4Engine {
    cfg: Gemma4EngineConfig,
    token_embd: MmapMatrix,
    ple_token_embd: MmapMatrix,
    per_layer_model_proj: MmapMatrix,
    per_layer_proj_norm: Vec<f32>,
    layers: Vec<Gemma4LayerWeights>,
    output_norm: Vec<f32>,
    output_head: MmapMatrix,
    rope_swa: RopeTable,
    rope_full: RopeTable,
}

/// Persistent mutable inference state (`KvCache` + pre-allocated scratch buffers)
/// owned by the worker thread; supports `O(1)` zero-copy system & rolling prefix reuse.
pub struct Gemma4Session {
    kv_caches: Vec<LayerKvCache>,
    rope_swa: RopeTable,
    rope_full: RopeTable,
    pub system_kv_tokens: usize,
    pub tracked_suffix: Vec<u32>,
    // Pre-allocated scratch arena (grown only if a prompt batch `seq_len` exceeds prior high-water mark):
    inp_l: Vec<f32>,
    cur_f32: Vec<f32>,
    cur_q8: Vec<Q8Block>,
    ple_all: Vec<f32>,
    ple_proj: Vec<f32>,
    ple_tok_row: Vec<f32>,
    q_buf: Vec<f32>,
    k_buf: Vec<f32>,
    v_buf: Vec<f32>,
    attn_raw: Vec<f32>,
    attn_q8: Vec<Q8Block>,
    attn_proj: Vec<f32>,
    ffn_mid_f32: Vec<f32>,
    ffn_mid_q8: Vec<Q8Block>,
    ffn_out: Vec<f32>,
    ple_gate: Vec<f32>,
    ple_q8: Vec<Q8Block>,
    ple_proj_out: Vec<f32>,
    scores_scratch: Vec<f32>,
    last_normed_f32: Vec<f32>,
    last_normed_q8: Vec<Q8Block>,
}

impl Gemma4Engine {
    pub fn from_gguf(f: &GgufModelFile) -> Result<Self> {
        let mut cfg = Gemma4EngineConfig::from_gguf(f)?;
        let token_embd = f.matrix("token_embd.weight")?;
        let ple_token_embd = f.matrix("per_layer_token_embd.weight")?;
        let per_layer_model_proj = f.matrix("per_layer_model_proj.weight")?;
        let per_layer_proj_norm = f.read_1d_f32("per_layer_proj_norm.weight")?;
        let output_norm = f.read_1d_f32("output_norm.weight")?;
        let output_head = f
            .optional_matrix("output.weight")?
            .unwrap_or_else(|| token_embd.clone());
        let rope_freqs = f.optional_1d_f32("rope_freqs.weight")?;

        let rope_swa = RopeTable::new(cfg.key_length_swa, cfg.rope_freq_base_swa, None, 2048);
        let rope_full = RopeTable::new(cfg.key_length, cfg.rope_freq_base, rope_freqs, 2048);

        let mut max_n_ff = 0usize;
        let mut layers = Vec::with_capacity(cfg.block_count);
        for il in 0..cfg.block_count {
            let p = format!("blk.{il}");
            let is_swa = cfg.sliding_window_pattern[il];
            let head_dim = if is_swa {
                cfg.key_length_swa
            } else {
                cfg.key_length
            };
            let attn_norm = f.read_1d_f32(&format!("{p}.attn_norm.weight"))?;
            let attn_q = f.matrix(&format!("{p}.attn_q.weight"))?;
            let attn_q_norm = f.read_1d_f32(&format!("{p}.attn_q_norm.weight"))?;

            let kv_source = if il < cfg.n_layer_kv_from_start {
                let attn_k = f.matrix(&format!("{p}.attn_k.weight"))?;
                let attn_k_norm = f.read_1d_f32(&format!("{p}.attn_k_norm.weight"))?;
                let attn_v = f.optional_matrix(&format!("{p}.attn_v.weight"))?;
                LayerKvSource::Owned {
                    attn_k,
                    attn_k_norm,
                    attn_v,
                }
            } else {
                let donor_layer = (0..cfg.n_layer_kv_from_start)
                    .rev()
                    .find(|&cand| cfg.sliding_window_pattern[cand] == is_swa)
                    .unwrap_or_else(|| {
                        cfg.n_layer_kv_from_start
                            .saturating_sub(if is_swa { 2 } else { 1 })
                    });
                LayerKvSource::Shared { donor_layer }
            };

            let attn_output = f.matrix(&format!("{p}.attn_output.weight"))?;
            let post_attention_norm = f.read_1d_f32(&format!("{p}.post_attention_norm.weight"))?;
            let ffn_norm = f.read_1d_f32(&format!("{p}.ffn_norm.weight"))?;
            let ffn_gate = f.matrix(&format!("{p}.ffn_gate.weight"))?;
            let ffn_up = f.matrix(&format!("{p}.ffn_up.weight"))?;
            let ffn_down = f.matrix(&format!("{p}.ffn_down.weight"))?;
            let post_ffw_norm = f.read_1d_f32(&format!("{p}.post_ffw_norm.weight"))?;
            let inp_gate = f.matrix(&format!("{p}.inp_gate.weight"))?;
            let proj = f.matrix(&format!("{p}.proj.weight"))?;
            let post_norm = f.read_1d_f32(&format!("{p}.post_norm.weight"))?;
            let scale_vec = f.read_1d_f32(&format!("{p}.layer_output_scale.weight"))?;
            let layer_output_scale = scale_vec.first().copied().unwrap_or(1.0);

            let n_ff = ffn_gate.rows();
            if n_ff > max_n_ff {
                max_n_ff = n_ff;
            }

            layers.push(Gemma4LayerWeights {
                is_swa,
                head_dim,
                n_ff,
                attn_norm,
                attn_q,
                attn_q_norm,
                kv_source,
                attn_output,
                post_attention_norm,
                ffn_norm,
                ffn_gate,
                ffn_up,
                ffn_down,
                post_ffw_norm,
                inp_gate,
                proj,
                post_norm,
                layer_output_scale,
            });
        }
        cfg.max_n_ff = max_n_ff;

        Ok(Self {
            cfg,
            token_embd,
            ple_token_embd,
            per_layer_model_proj,
            per_layer_proj_norm,
            layers,
            output_norm,
            output_head,
            rope_swa,
            rope_full,
        })
    }

    pub fn config(&self) -> &Gemma4EngineConfig {
        &self.cfg
    }

    pub fn quant_format(&self) -> &'static str {
        self.layers
            .first()
            .map(|l| l.ffn_gate.dtype().as_str())
            .unwrap_or("gguf")
    }

    pub fn new_session(&self, initial_kv_cap: usize) -> Gemma4Session {
        let cap = initial_kv_cap.max(512);
        let mut kv_caches = Vec::with_capacity(self.cfg.n_layer_kv_from_start);
        for il in 0..self.cfg.n_layer_kv_from_start {
            let kv_stride = self.cfg.n_head_kv * self.layers[il].head_dim;
            kv_caches.push(LayerKvCache::with_capacity(kv_stride, cap));
        }

        let n_embd = self.cfg.n_embd;
        let n_ple = self.cfg.n_ple;
        let n_layers = self.cfg.block_count;
        Gemma4Session {
            kv_caches,
            rope_swa: self.rope_swa.clone(),
            rope_full: self.rope_full.clone(),
            system_kv_tokens: 0,
            tracked_suffix: Vec::with_capacity(1024),
            inp_l: vec![0.0; n_embd],
            cur_f32: vec![0.0; n_embd],
            cur_q8: vec![Q8Block::zero(); n_embd / 32],
            ple_all: vec![0.0; n_layers * n_ple],
            ple_proj: vec![0.0; n_layers * n_ple],
            ple_tok_row: vec![0.0; n_layers * n_ple],
            q_buf: vec![0.0; self.cfg.max_q_dim],
            k_buf: vec![0.0; self.cfg.max_kv_dim],
            v_buf: vec![0.0; self.cfg.max_kv_dim],
            attn_raw: vec![0.0; self.cfg.max_q_dim],
            attn_q8: vec![Q8Block::zero(); self.cfg.max_q_dim / 32],
            attn_proj: vec![0.0; n_embd],
            ffn_mid_f32: vec![0.0; self.cfg.max_n_ff],
            ffn_mid_q8: vec![Q8Block::zero(); self.cfg.max_n_ff / 32],
            ffn_out: vec![0.0; n_embd],
            ple_gate: vec![0.0; n_ple],
            ple_q8: vec![Q8Block::zero(); n_ple / 32],
            ple_proj_out: vec![0.0; n_embd],
            scores_scratch: vec![0.0; cap],
            last_normed_f32: vec![0.0; n_embd],
            last_normed_q8: vec![Q8Block::zero(); n_embd / 32],
        }
    }

    /// Run hidden states for `tokens` at `start_pos`, leaving the normalized final token hidden
    /// state in `session.last_normed_f32` / `session.last_normed_q8`.
    /// Perform **zero heap allocations** whenever `seq_len` and `start_pos + seq_len` fit within
    /// `session`'s high-water capacities (guaranteed on every single-token decode step).
    pub fn forward_hidden(
        &self,
        session: &mut Gemma4Session,
        tokens: &[u32],
        start_pos: usize,
        pool: &TwoCorePool,
    ) -> Result<()> {
        let seq_len = tokens.len();
        if seq_len == 0 {
            return Err(EngineError::Runtime("empty token slice".into()));
        }
        let end_pos = start_pos + seq_len;
        let n_embd = self.cfg.n_embd;
        let n_ple = self.cfg.n_ple;
        let n_layers = self.cfg.block_count;
        let ple_row_len = n_layers * n_ple;
        let eps = self.cfg.rms_norm_eps;

        session.ensure_scratch(seq_len, end_pos, &self.cfg);

        // 1. Token embeddings + lazy PLE pre-projection
        let emb_scale = (n_embd as f32).sqrt();
        let inv_emb_scale = 1.0f32 / emb_scale;
        let ple_scale = (n_ple as f32).sqrt();
        let inv_sqrt2 = std::f32::consts::FRAC_1_SQRT_2;

        for (s, &tok) in tokens.iter().enumerate() {
            let dst = &mut session.inp_l[s * n_embd..(s + 1) * n_embd];
            self.token_embd.dequantize_row_into(tok as usize, dst)?;
            for v in dst.iter_mut() {
                *v *= emb_scale;
            }
        }

        let need_q8_proj = matches!(
            self.per_layer_model_proj.dtype(),
            QuantType::Q4_0 | QuantType::Q8_0
        );
        if need_q8_proj {
            let nb = n_embd / 32;
            for s in 0..seq_len {
                quantize_row_q8(
                    &session.inp_l[s * n_embd..(s + 1) * n_embd],
                    &mut session.cur_q8[s * nb..(s + 1) * nb],
                );
            }
        }

        par_matmul_batch(
            pool,
            &self.per_layer_model_proj,
            &session.inp_l[..seq_len * n_embd],
            if need_q8_proj {
                &session.cur_q8[..seq_len * (n_embd / 32)]
            } else {
                &[]
            },
            seq_len,
            &mut session.ple_proj[..seq_len * ple_row_len],
        );

        for (s, &tok) in tokens.iter().enumerate() {
            self.ple_token_embd
                .dequantize_row_into(tok as usize, &mut session.ple_tok_row)?;
            let proj_tok = &mut session.ple_proj[s * ple_row_len..(s + 1) * ple_row_len];
            for v in proj_tok.iter_mut() {
                *v *= inv_emb_scale;
            }
            let out_tok = &mut session.ple_all[s * ple_row_len..(s + 1) * ple_row_len];
            for il in 0..n_layers {
                let p_sl = &proj_tok[il * n_ple..(il + 1) * n_ple];
                let t_sl = &session.ple_tok_row[il * n_ple..(il + 1) * n_ple];
                let o_sl = &mut out_tok[il * n_ple..(il + 1) * n_ple];
                rms_norm_into(p_sl, &self.per_layer_proj_norm, eps, o_sl);
                for j in 0..n_ple {
                    o_sl[j] = (o_sl[j] + t_sl[j] * ple_scale) * inv_sqrt2;
                }
            }
        }

        // 2. Transformer blocks
        let nb_emb = n_embd / 32;
        for (il, layer) in self.layers.iter().enumerate() {
            let hd = layer.head_dim;
            let q_dim = self.cfg.n_head * hd;
            let kv_dim = self.cfg.n_head_kv * hd;
            let rope = if layer.is_swa {
                &session.rope_swa
            } else {
                &session.rope_full
            };

            for s in 0..seq_len {
                rms_norm_and_quantize_q8(
                    &session.inp_l[s * n_embd..(s + 1) * n_embd],
                    &layer.attn_norm,
                    eps,
                    &mut session.cur_f32[s * n_embd..(s + 1) * n_embd],
                    &mut session.cur_q8[s * nb_emb..(s + 1) * nb_emb],
                );
            }

            par_matmul_batch(
                pool,
                &layer.attn_q,
                &session.cur_f32[..seq_len * n_embd],
                &session.cur_q8[..seq_len * nb_emb],
                seq_len,
                &mut session.q_buf[..seq_len * q_dim],
            );

            for s in 0..seq_len {
                let q_tok = &mut session.q_buf[s * q_dim..(s + 1) * q_dim];
                rms_norm_heads_inplace(q_tok, &layer.attn_q_norm, eps);
                let (cos, sin) = rope.cos_sin_at(start_pos + s);
                apply_rope_heads_inplace(q_tok, hd, cos, sin);
            }

            let kv_idx = match &layer.kv_source {
                LayerKvSource::Owned {
                    attn_k,
                    attn_k_norm,
                    attn_v,
                } => {
                    par_matmul_batch(
                        pool,
                        attn_k,
                        &session.cur_f32[..seq_len * n_embd],
                        &session.cur_q8[..seq_len * nb_emb],
                        seq_len,
                        &mut session.k_buf[..seq_len * kv_dim],
                    );
                    if let Some(vp) = attn_v {
                        par_matmul_batch(
                            pool,
                            vp,
                            &session.cur_f32[..seq_len * n_embd],
                            &session.cur_q8[..seq_len * nb_emb],
                            seq_len,
                            &mut session.v_buf[..seq_len * kv_dim],
                        );
                    } else {
                        session.v_buf[..seq_len * kv_dim]
                            .copy_from_slice(&session.k_buf[..seq_len * kv_dim]);
                    }

                    for s in 0..seq_len {
                        let k_tok = &mut session.k_buf[s * kv_dim..(s + 1) * kv_dim];
                        let v_tok = &mut session.v_buf[s * kv_dim..(s + 1) * kv_dim];
                        rms_norm_heads_inplace(k_tok, attn_k_norm, eps);
                        let (cos, sin) = rope.cos_sin_at(start_pos + s);
                        apply_rope_heads_inplace(k_tok, hd, cos, sin);
                        rms_norm_unweighted_heads_inplace(v_tok, hd, eps);
                        session.kv_caches[il].write_pos(start_pos + s, k_tok, v_tok);
                    }
                    il
                }
                LayerKvSource::Shared { donor_layer } => *donor_layer,
            };

            gqa_attention_into(
                &session.q_buf[..seq_len * q_dim],
                &session.kv_caches[kv_idx],
                start_pos,
                seq_len,
                self.cfg.n_head,
                self.cfg.n_head_kv,
                hd,
                1.0,
                layer.is_swa.then_some(self.cfg.sliding_window),
                &mut session.scores_scratch,
                &mut session.attn_raw[..seq_len * q_dim],
            );

            let nb_q = q_dim / 32;
            for s in 0..seq_len {
                quantize_row_q8(
                    &session.attn_raw[s * q_dim..(s + 1) * q_dim],
                    &mut session.attn_q8[s * nb_q..(s + 1) * nb_q],
                );
            }
            par_matmul_batch(
                pool,
                &layer.attn_output,
                &session.attn_raw[..seq_len * q_dim],
                &session.attn_q8[..seq_len * nb_q],
                seq_len,
                &mut session.attn_proj[..seq_len * n_embd],
            );

            for s in 0..seq_len {
                rms_norm_into(
                    &session.attn_proj[s * n_embd..(s + 1) * n_embd],
                    &layer.post_attention_norm,
                    eps,
                    &mut session.cur_f32[s * n_embd..(s + 1) * n_embd],
                );
                let res = &mut session.inp_l[s * n_embd..(s + 1) * n_embd];
                let add = &session.cur_f32[s * n_embd..(s + 1) * n_embd];
                for i in 0..n_embd {
                    res[i] += add[i];
                }
            }

            // GeGLU FFN
            let n_ff = layer.n_ff;
            let nb_ff = n_ff / 32;
            for s in 0..seq_len {
                rms_norm_and_quantize_q8(
                    &session.inp_l[s * n_embd..(s + 1) * n_embd],
                    &layer.ffn_norm,
                    eps,
                    &mut session.cur_f32[s * n_embd..(s + 1) * n_embd],
                    &mut session.cur_q8[s * nb_emb..(s + 1) * nb_emb],
                );
            }
            par_fused_geglu_batch(
                pool,
                &layer.ffn_gate,
                &layer.ffn_up,
                &session.cur_f32[..seq_len * n_embd],
                &session.cur_q8[..seq_len * nb_emb],
                seq_len,
                &mut session.ffn_mid_f32[..seq_len * n_ff],
            );
            for s in 0..seq_len {
                quantize_row_q8(
                    &session.ffn_mid_f32[s * n_ff..(s + 1) * n_ff],
                    &mut session.ffn_mid_q8[s * nb_ff..(s + 1) * nb_ff],
                );
            }
            par_matmul_batch(
                pool,
                &layer.ffn_down,
                &session.ffn_mid_f32[..seq_len * n_ff],
                &session.ffn_mid_q8[..seq_len * nb_ff],
                seq_len,
                &mut session.ffn_out[..seq_len * n_embd],
            );
            for s in 0..seq_len {
                rms_norm_into(
                    &session.ffn_out[s * n_embd..(s + 1) * n_embd],
                    &layer.post_ffw_norm,
                    eps,
                    &mut session.cur_f32[s * n_embd..(s + 1) * n_embd],
                );
                let res = &mut session.inp_l[s * n_embd..(s + 1) * n_embd];
                let add = &session.cur_f32[s * n_embd..(s + 1) * n_embd];
                for i in 0..n_embd {
                    res[i] += add[i];
                }
                quantize_row_q8(res, &mut session.cur_q8[s * nb_emb..(s + 1) * nb_emb]);
            }

            // Per-Layer Embedding (PLE) residual + layer_output_scale
            let nb_ple = n_ple / 32;
            par_matmul_batch(
                pool,
                &layer.inp_gate,
                &session.inp_l[..seq_len * n_embd],
                &session.cur_q8[..seq_len * nb_emb],
                seq_len,
                &mut session.ple_gate[..seq_len * n_ple],
            );
            for s in 0..seq_len {
                let g_sl = &mut session.ple_gate[s * n_ple..(s + 1) * n_ple];
                let p_sl = &session.ple_all[(s * n_layers + il) * n_ple..(s * n_layers + il + 1) * n_ple];
                for i in 0..n_ple {
                    g_sl[i] = gelu_tanh(g_sl[i]) * p_sl[i];
                }
                quantize_row_q8(g_sl, &mut session.ple_q8[s * nb_ple..(s + 1) * nb_ple]);
            }
            par_matmul_batch(
                pool,
                &layer.proj,
                &session.ple_gate[..seq_len * n_ple],
                &session.ple_q8[..seq_len * nb_ple],
                seq_len,
                &mut session.ple_proj_out[..seq_len * n_embd],
            );

            let out_scale = layer.layer_output_scale;
            for s in 0..seq_len {
                rms_norm_into(
                    &session.ple_proj_out[s * n_embd..(s + 1) * n_embd],
                    &layer.post_norm,
                    eps,
                    &mut session.cur_f32[s * n_embd..(s + 1) * n_embd],
                );
                let res = &mut session.inp_l[s * n_embd..(s + 1) * n_embd];
                let add = &session.cur_f32[s * n_embd..(s + 1) * n_embd];
                for i in 0..n_embd {
                    res[i] = (res[i] + add[i]) * out_scale;
                }
            }
        }

        // 3. Final output norm on last token
        let last_in = &session.inp_l[(seq_len - 1) * n_embd..seq_len * n_embd];
        rms_norm_and_quantize_q8(
            last_in,
            &self.output_norm,
            eps,
            &mut session.last_normed_f32,
            &mut session.last_normed_q8,
        );
        Ok(())
    }

    pub fn forward_subset(
        &self,
        session: &mut Gemma4Session,
        tokens: &[u32],
        start_pos: usize,
        allowed_ids: &[u32],
        pool: &TwoCorePool,
        out_pairs: &mut Vec<(u32, f32)>,
    ) -> Result<()> {
        self.forward_hidden(session, tokens, start_pos, pool)?;
        par_lm_head_subset(
            pool,
            &self.output_head,
            &session.last_normed_f32,
            &session.last_normed_q8,
            allowed_ids,
            self.cfg.final_logit_softcapping,
            out_pairs,
        );
        Ok(())
    }

    pub fn forward_masked_argmax(
        &self,
        session: &mut Gemma4Session,
        tokens: &[u32],
        start_pos: usize,
        allowed_mask: &[bool],
        pool: &TwoCorePool,
    ) -> Result<Option<u32>> {
        self.forward_hidden(session, tokens, start_pos, pool)?;
        Ok(par_lm_head_masked_argmax(
            pool,
            &self.output_head,
            &session.last_normed_f32,
            &session.last_normed_q8,
            allowed_mask,
        ))
    }

    pub fn forward_dense_logits(
        &self,
        session: &mut Gemma4Session,
        tokens: &[u32],
        start_pos: usize,
        pool: &TwoCorePool,
        out_logits: &mut Vec<f32>,
    ) -> Result<()> {
        self.forward_hidden(session, tokens, start_pos, pool)?;
        out_logits.resize(self.output_head.rows(), 0.0);
        par_matvec(
            pool,
            &self.output_head,
            &session.last_normed_f32,
            &session.last_normed_q8,
            out_logits,
        );
        if let Some(sc) = self.cfg.final_logit_softcapping {
            for v in out_logits.iter_mut() {
                *v = (*v / sc).tanh() * sc;
            }
        }
        Ok(())
    }
}

impl Gemma4Session {
    fn ensure_scratch(&mut self, seq_len: usize, end_pos: usize, cfg: &Gemma4EngineConfig) {
        self.rope_swa.ensure_pos(end_pos);
        self.rope_full.ensure_pos(end_pos);
        for kv in &mut self.kv_caches {
            kv.ensure_capacity(end_pos);
        }
        if self.scores_scratch.len() < end_pos {
            self.scores_scratch.resize(end_pos.next_power_of_two(), 0.0);
        }
        let n_embd = cfg.n_embd;
        let n_ple = cfg.n_ple;
        let ple_row = cfg.block_count * n_ple;
        grow_f32(&mut self.inp_l, seq_len * n_embd);
        grow_f32(&mut self.cur_f32, seq_len * n_embd);
        grow_q8(&mut self.cur_q8, seq_len * (n_embd / 32));
        grow_f32(&mut self.ple_all, seq_len * ple_row);
        grow_f32(&mut self.ple_proj, seq_len * ple_row);
        grow_f32(&mut self.q_buf, seq_len * cfg.max_q_dim);
        grow_f32(&mut self.k_buf, seq_len * cfg.max_kv_dim);
        grow_f32(&mut self.v_buf, seq_len * cfg.max_kv_dim);
        grow_f32(&mut self.attn_raw, seq_len * cfg.max_q_dim);
        grow_q8(&mut self.attn_q8, seq_len * (cfg.max_q_dim / 32));
        grow_f32(&mut self.attn_proj, seq_len * n_embd);
        grow_f32(&mut self.ffn_mid_f32, seq_len * cfg.max_n_ff);
        grow_q8(&mut self.ffn_mid_q8, seq_len * (cfg.max_n_ff / 32));
        grow_f32(&mut self.ffn_out, seq_len * n_embd);
        grow_f32(&mut self.ple_gate, seq_len * n_ple);
        grow_q8(&mut self.ple_q8, seq_len * (n_ple / 32));
        grow_f32(&mut self.ple_proj_out, seq_len * n_embd);
    }
}

#[inline]
pub(crate) fn grow_f32(buf: &mut Vec<f32>, need: usize) {
    if buf.len() < need {
        buf.resize(need, 0.0);
    }
}

#[inline]
pub(crate) fn grow_q8(buf: &mut Vec<Q8Block>, need: usize) {
    if buf.len() < need {
        buf.resize(need, Q8Block::zero());
    }
}

//! Zero-allocation pure-Rust `Gemma 3` (`FunctionGemma-270M` + `Gemma 3 1B/4B`) GGUF engine.
//!
//! Executes directly over `mmap`-backed `Q8_0`/`Q4_0` weights (`< 50 MiB` anonymous RSS),
//! reuses system + rolling KV prefixes in `O(1)` without cloning KV buffers, skips masked
//! SWA (`512`) history positions, and parallelizes projections across 2 `SCHED_IDLE` cores.

use crate::gemma4::{grow_f32, grow_q8};
use crate::gguf::{EngineError, GgufModelFile, MmapMatrix, Result};
use crate::ops::{
    gqa_attention_into, par_fused_geglu_batch, par_lm_head_masked_argmax, par_lm_head_subset,
    par_matmul_batch, par_matvec, LayerKvCache, RopeTable,
};
use crate::pool::TwoCorePool;
use crate::simd::{
    apply_rope_heads_inplace, quantize_row_q8, rms_norm_and_quantize_q8, rms_norm_heads_inplace,
    rms_norm_into, Q8Block,
};

#[derive(Debug, Clone)]
pub struct Gemma3EngineConfig {
    pub block_count: usize,
    pub n_embd: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub q_dim: usize,
    pub kv_dim: usize,
    pub sliding_window: usize,
    pub sliding_window_type: usize,
    pub rms_norm_eps: f32,
    pub rope_freq_base: f32,
    pub rope_freq_base_sliding: f32,
    pub final_logit_softcapping: Option<f32>,
    pub max_n_ff: usize,
}

impl Gemma3EngineConfig {
    pub fn from_gguf(f: &GgufModelFile) -> Result<Self> {
        let prefix = ["gemma3", "gemma2", "gemma", "gemma-embedding"]
            .iter()
            .copied()
            .find(|p| f.metadata.contains_key(&format!("{p}.attention.head_count")))
            .unwrap_or("gemma3");

        let meta_u = |s: &str| f.meta_usize(&format!("{prefix}.{s}"));
        let n_head = meta_u("attention.head_count")?;
        let n_head_kv = meta_u("attention.head_count_kv")?;
        let block_count = meta_u("block_count")?;
        let n_embd = meta_u("embedding_length")?;
        let head_dim = meta_u("attention.key_length")?;
        let sliding_window = meta_u("attention.sliding_window").unwrap_or(512);
        let sliding_window_type = meta_u("attention.sliding_window_type").unwrap_or(6);

        let rms_norm_eps = f
            .meta_f32_any(&[&format!("{prefix}.attention.layer_norm_rms_epsilon")])
            .unwrap_or(1e-6);
        let rope_freq_base = f
            .meta_f32_any(&[&format!("{prefix}.rope.freq_base")])
            .unwrap_or(1_000_000.0);
        let rope_freq_base_sliding = f
            .meta_f32_any(&[&format!("{prefix}.rope.local_freq_base")])
            .unwrap_or(10_000.0);
        let final_logit_softcapping =
            f.meta_f32_any(&[&format!("{prefix}.final_logit_softcapping")]);

        Ok(Self {
            block_count,
            n_embd,
            n_head,
            n_head_kv,
            head_dim,
            q_dim: n_head * head_dim,
            kv_dim: n_head_kv * head_dim,
            sliding_window,
            sliding_window_type,
            rms_norm_eps,
            rope_freq_base,
            rope_freq_base_sliding,
            final_logit_softcapping,
            max_n_ff: 0,
        })
    }
}

#[derive(Debug, Clone)]
struct Gemma3LayerWeights {
    is_sliding: bool,
    n_ff: usize,
    attn_norm: Vec<f32>,
    attn_q: MmapMatrix,
    attn_k: MmapMatrix,
    attn_v: MmapMatrix,
    attn_output: MmapMatrix,
    attn_q_norm: Vec<f32>,
    attn_k_norm: Vec<f32>,
    post_attention_norm: Vec<f32>,
    ffn_norm: Vec<f32>,
    ffn_gate: MmapMatrix,
    ffn_up: MmapMatrix,
    ffn_down: MmapMatrix,
    post_ffw_norm: Vec<f32>,
}

#[derive(Debug)]
pub struct Gemma3Engine {
    cfg: Gemma3EngineConfig,
    token_embd: MmapMatrix,
    layers: Vec<Gemma3LayerWeights>,
    output_norm: Vec<f32>,
    output_head: MmapMatrix,
    rope_global: RopeTable,
    rope_sliding: RopeTable,
}

pub struct Gemma3Session {
    kv_caches: Vec<LayerKvCache>,
    rope_global: RopeTable,
    rope_sliding: RopeTable,
    pub system_kv_tokens: usize,
    pub tracked_suffix: Vec<u32>,
    inp_l: Vec<f32>,
    cur_f32: Vec<f32>,
    cur_q8: Vec<Q8Block>,
    q_buf: Vec<f32>,
    k_buf: Vec<f32>,
    v_buf: Vec<f32>,
    attn_raw: Vec<f32>,
    attn_q8: Vec<Q8Block>,
    attn_proj: Vec<f32>,
    ffn_mid_f32: Vec<f32>,
    ffn_mid_q8: Vec<Q8Block>,
    ffn_out: Vec<f32>,
    scores_scratch: Vec<f32>,
    last_normed_f32: Vec<f32>,
    last_normed_q8: Vec<Q8Block>,
}

impl Gemma3Engine {
    pub fn from_gguf(f: &GgufModelFile) -> Result<Self> {
        let mut cfg = Gemma3EngineConfig::from_gguf(f)?;
        let token_embd = f.matrix("token_embd.weight")?;
        let output_norm = f.read_1d_f32("output_norm.weight")?;
        let output_head = f
            .optional_matrix("output.weight")?
            .unwrap_or_else(|| token_embd.clone());

        let rope_global = RopeTable::new(cfg.head_dim, cfg.rope_freq_base, None, 2048);
        let rope_sliding = RopeTable::new(cfg.head_dim, cfg.rope_freq_base_sliding, None, 2048);

        let mut max_n_ff = 0usize;
        let mut layers = Vec::with_capacity(cfg.block_count);
        for il in 0..cfg.block_count {
            let p = format!("blk.{il}");
            let is_sliding = (il + 1) % cfg.sliding_window_type > 0;
            let ffn_gate = f.matrix(&format!("{p}.ffn_gate.weight"))?;
            let n_ff = ffn_gate.rows();
            if n_ff > max_n_ff {
                max_n_ff = n_ff;
            }

            layers.push(Gemma3LayerWeights {
                is_sliding,
                n_ff,
                attn_norm: f.read_1d_f32(&format!("{p}.attn_norm.weight"))?,
                attn_q: f.matrix(&format!("{p}.attn_q.weight"))?,
                attn_k: f.matrix(&format!("{p}.attn_k.weight"))?,
                attn_v: f.matrix(&format!("{p}.attn_v.weight"))?,
                attn_output: f.matrix(&format!("{p}.attn_output.weight"))?,
                attn_q_norm: f.read_1d_f32(&format!("{p}.attn_q_norm.weight"))?,
                attn_k_norm: f.read_1d_f32(&format!("{p}.attn_k_norm.weight"))?,
                post_attention_norm: f.read_1d_f32(&format!("{p}.post_attention_norm.weight"))?,
                ffn_norm: f.read_1d_f32(&format!("{p}.ffn_norm.weight"))?,
                ffn_gate,
                ffn_up: f.matrix(&format!("{p}.ffn_up.weight"))?,
                ffn_down: f.matrix(&format!("{p}.ffn_down.weight"))?,
                post_ffw_norm: f.read_1d_f32(&format!("{p}.post_ffw_norm.weight"))?,
            });
        }
        cfg.max_n_ff = max_n_ff;

        Ok(Self {
            cfg,
            token_embd,
            layers,
            output_norm,
            output_head,
            rope_global,
            rope_sliding,
        })
    }

    pub fn config(&self) -> &Gemma3EngineConfig {
        &self.cfg
    }

    pub fn quant_format(&self) -> &'static str {
        self.layers
            .first()
            .map(|l| l.ffn_gate.dtype().as_str())
            .unwrap_or("gguf")
    }

    pub fn new_session(&self, initial_kv_cap: usize) -> Gemma3Session {
        let cap = initial_kv_cap.max(1536);
        let kv_caches = (0..self.cfg.block_count)
            .map(|_| LayerKvCache::with_capacity(self.cfg.kv_dim, cap))
            .collect();
        let n_embd = self.cfg.n_embd;
        Gemma3Session {
            kv_caches,
            rope_global: self.rope_global.clone(),
            rope_sliding: self.rope_sliding.clone(),
            system_kv_tokens: 0,
            tracked_suffix: Vec::with_capacity(1024),
            inp_l: vec![0.0; n_embd],
            cur_f32: vec![0.0; n_embd],
            cur_q8: vec![Q8Block::zero(); n_embd / 32],
            q_buf: vec![0.0; self.cfg.q_dim],
            k_buf: vec![0.0; self.cfg.kv_dim],
            v_buf: vec![0.0; self.cfg.kv_dim],
            attn_raw: vec![0.0; self.cfg.q_dim],
            attn_q8: vec![Q8Block::zero(); self.cfg.q_dim / 32],
            attn_proj: vec![0.0; n_embd],
            ffn_mid_f32: vec![0.0; self.cfg.max_n_ff],
            ffn_mid_q8: vec![Q8Block::zero(); self.cfg.max_n_ff / 32],
            ffn_out: vec![0.0; n_embd],
            scores_scratch: vec![0.0; cap],
            last_normed_f32: vec![0.0; n_embd],
            last_normed_q8: vec![Q8Block::zero(); n_embd / 32],
        }
    }

    pub fn forward_hidden(
        &self,
        session: &mut Gemma3Session,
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
        let nb_emb = n_embd / 32;
        let q_dim = self.cfg.q_dim;
        let kv_dim = self.cfg.kv_dim;
        let hd = self.cfg.head_dim;
        let eps = self.cfg.rms_norm_eps;
        let attn_scale = 1.0f32 / (hd as f32).sqrt();

        session.ensure_scratch(seq_len, end_pos, &self.cfg);

        let emb_scale = (n_embd as f32).sqrt();
        for (s, &tok) in tokens.iter().enumerate() {
            let dst = &mut session.inp_l[s * n_embd..(s + 1) * n_embd];
            self.token_embd.dequantize_row_into(tok as usize, dst)?;
            for v in dst.iter_mut() {
                *v *= emb_scale;
            }
        }

        for (il, layer) in self.layers.iter().enumerate() {
            let rope = if layer.is_sliding {
                &session.rope_sliding
            } else {
                &session.rope_global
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

            // Q, K, V all reuse the single pre-quantized `cur_q8` buffer!
            par_matmul_batch(
                pool,
                &layer.attn_q,
                &session.cur_f32[..seq_len * n_embd],
                &session.cur_q8[..seq_len * nb_emb],
                seq_len,
                &mut session.q_buf[..seq_len * q_dim],
            );
            par_matmul_batch(
                pool,
                &layer.attn_k,
                &session.cur_f32[..seq_len * n_embd],
                &session.cur_q8[..seq_len * nb_emb],
                seq_len,
                &mut session.k_buf[..seq_len * kv_dim],
            );
            par_matmul_batch(
                pool,
                &layer.attn_v,
                &session.cur_f32[..seq_len * n_embd],
                &session.cur_q8[..seq_len * nb_emb],
                seq_len,
                &mut session.v_buf[..seq_len * kv_dim],
            );

            for s in 0..seq_len {
                let q_tok = &mut session.q_buf[s * q_dim..(s + 1) * q_dim];
                let k_tok = &mut session.k_buf[s * kv_dim..(s + 1) * kv_dim];
                let v_tok = &session.v_buf[s * kv_dim..(s + 1) * kv_dim];
                rms_norm_heads_inplace(q_tok, &layer.attn_q_norm, eps);
                rms_norm_heads_inplace(k_tok, &layer.attn_k_norm, eps);
                let (cos, sin) = rope.cos_sin_at(start_pos + s);
                apply_rope_heads_inplace(q_tok, hd, cos, sin);
                apply_rope_heads_inplace(k_tok, hd, cos, sin);
                session.kv_caches[il].write_pos(start_pos + s, k_tok, v_tok);
            }

            gqa_attention_into(
                &session.q_buf[..seq_len * q_dim],
                &session.kv_caches[il],
                start_pos,
                seq_len,
                self.cfg.n_head,
                self.cfg.n_head_kv,
                hd,
                attn_scale,
                layer.is_sliding.then_some(self.cfg.sliding_window),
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

            // Fused GeGLU FFN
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
            }
        }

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
        session: &mut Gemma3Session,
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
        session: &mut Gemma3Session,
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
        session: &mut Gemma3Session,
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

impl Gemma3Session {
    fn ensure_scratch(&mut self, seq_len: usize, end_pos: usize, cfg: &Gemma3EngineConfig) {
        self.rope_global.ensure_pos(end_pos);
        self.rope_sliding.ensure_pos(end_pos);
        for kv in &mut self.kv_caches {
            kv.ensure_capacity(end_pos);
        }
        if self.scores_scratch.len() < end_pos {
            self.scores_scratch.resize(end_pos.next_power_of_two(), 0.0);
        }
        let n_embd = cfg.n_embd;
        grow_f32(&mut self.inp_l, seq_len * n_embd);
        grow_f32(&mut self.cur_f32, seq_len * n_embd);
        grow_q8(&mut self.cur_q8, seq_len * (n_embd / 32));
        grow_f32(&mut self.q_buf, seq_len * cfg.q_dim);
        grow_f32(&mut self.k_buf, seq_len * cfg.kv_dim);
        grow_f32(&mut self.v_buf, seq_len * cfg.kv_dim);
        grow_f32(&mut self.attn_raw, seq_len * cfg.q_dim);
        grow_q8(&mut self.attn_q8, seq_len * (cfg.q_dim / 32));
        grow_f32(&mut self.attn_proj, seq_len * n_embd);
        grow_f32(&mut self.ffn_mid_f32, seq_len * cfg.max_n_ff);
        grow_q8(&mut self.ffn_mid_q8, seq_len * (cfg.max_n_ff / 32));
        grow_f32(&mut self.ffn_out, seq_len * n_embd);
    }
}

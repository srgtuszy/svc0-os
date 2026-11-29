//! Pure-Rust `quantized_gemma4` GGUF inference engine for `Gemma 4 E2B`.
//!
//! Implements `docs/gemma4-gguf-spec.md`:
//! - Lazy `mmap(2)` single-row `Q4_0`/`Q8_0` dequantization for `per_layer_token_embd.weight`
//!   and `token_embd.weight` so the 1.32 GB PLE table stays 100% page-cache backed.
//! - GGUF `RmsNorm` convention (`rms_norm(x, eps) * weight`, NO `+ 1.0` offset).
//! - Unweighted `V` RMS norm, `scale = 1.0` attention, SWA + Full `rope_freqs.weight` RoPE.
//! - Shared-KV donor reuse (`n_layer_kv_from_start - (is_swa ? 2 : 1)`).
//! - Per-Layer Embedding (`inp_gate`, `proj`, `post_norm`), `layer_output_scale`, and
//!   `final_logit_softcapping = 30.0`.

use candle_core::quantized::k_quants::{BlockQ4_0, BlockQ8_0, GgmlType};
use candle_core::quantized::{gguf_file, GgmlDType, QMatMul, QTensor};
use candle_core::{DType, Device, IndexOp, Module, Result, Tensor, D};
use half::{bf16, f16};
use memmap2::Mmap;
use std::io::Cursor;
use std::sync::Arc;

// ---------------------------------------------------------------------------
// Lazy mmap Row-Dequantized Embedding Table
// ---------------------------------------------------------------------------

/// Read-only `mmap`-backed embedding table that dequantizes only requested token rows on demand.
#[derive(Debug, Clone)]
pub struct LazyMmapTable {
    mmap: Arc<Mmap>,
    data_offset: usize,
    vocab_size: usize,
    row_elems: usize,
    row_bytes: usize,
    dtype: GgmlDType,
}

impl LazyMmapTable {
    pub fn from_gguf(
        mmap: Arc<Mmap>,
        ct: &gguf_file::Content,
        tensor_name: &str,
    ) -> Result<Self> {
        let info = ct
            .tensor_infos
            .get(tensor_name)
            .ok_or_else(|| candle_core::Error::Msg(format!("missing tensor `{tensor_name}`")))?;
        let dims = info.shape.dims();
        if dims.len() != 2 {
            candle_core::bail!(
                "expected 2D shape for `{tensor_name}`, got {:?}",
                dims
            );
        }
        let vocab_size = dims[0];
        let row_elems = dims[1];
        let block_size = info.ggml_dtype.block_size();
        if !row_elems.is_multiple_of(block_size) {
            candle_core::bail!(
                "row_elems {row_elems} of `{tensor_name}` not divisible by block_size {block_size}"
            );
        }
        let row_bytes = (row_elems / block_size) * info.ggml_dtype.type_size();
        let data_offset = ct
            .tensor_data_offset
            .checked_add(info.offset)
            .and_then(|v| usize::try_from(v).ok())
            .ok_or_else(|| candle_core::Error::Msg(format!("offset overflow for `{tensor_name}`")))?;
        let total_bytes = vocab_size
            .checked_mul(row_bytes)
            .ok_or_else(|| candle_core::Error::Msg(format!("size overflow for `{tensor_name}`")))?;
        let end = data_offset
            .checked_add(total_bytes)
            .ok_or_else(|| candle_core::Error::Msg(format!("end overflow for `{tensor_name}`")))?;
        if end > mmap.len() {
            candle_core::bail!(
                "tensor `{tensor_name}` requires bytes up to {end}, mmap len is {}",
                mmap.len()
            );
        }
        match info.ggml_dtype {
            GgmlDType::Q4_0
            | GgmlDType::Q8_0
            | GgmlDType::F32
            | GgmlDType::F16
            | GgmlDType::BF16 => {}
            other => candle_core::bail!(
                "unsupported dtype {other:?} for lazy mmap table `{tensor_name}`"
            ),
        }

        Ok(Self {
            mmap,
            data_offset,
            vocab_size,
            row_elems,
            row_bytes,
            dtype: info.ggml_dtype,
        })
    }

    pub fn row_elems(&self) -> usize {
        self.row_elems
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    pub fn dtype(&self) -> GgmlDType {
        self.dtype
    }

    /// Dequantize only the rows corresponding to `token_ids` into a `[len, row_elems]` F32 tensor.
    pub fn lookup_rows(&self, token_ids: &[u32], device: &Device) -> Result<Tensor> {
        let mut out = vec![0.0f32; token_ids.len() * self.row_elems];
        for (i, &tok_id) in token_ids.iter().enumerate() {
            let idx = tok_id as usize;
            if idx >= self.vocab_size {
                candle_core::bail!(
                    "token id {idx} out of bounds for vocab_size {}",
                    self.vocab_size
                );
            }
            let start = self.data_offset + idx * self.row_bytes;
            let raw = &self.mmap[start..start + self.row_bytes];
            let dst = &mut out[i * self.row_elems..(i + 1) * self.row_elems];
            dequantize_row(self.dtype, raw, dst)?;
        }
        Tensor::from_vec(out, (token_ids.len(), self.row_elems), device)
    }

    /// Compute tied `lm_head` matrix-vector product (`[b, row_elems] @ W^T -> [b, vocab_size]`)
    /// directly over the read-only `mmap` backing without copying `token_embd.weight` to heap.
    pub fn matvec_f32(&self, x: &Tensor) -> Result<Tensor> {
        let x_f32 = x.to_dtype(DType::F32)?.contiguous()?;
        let dims = x_f32.dims();
        let (batch, k) = match dims {
            [b, k] => (*b, *k),
            [b, s, k] => (*b * *s, *k),
            _ => candle_core::bail!("unexpected lm_head input shape {:?}", dims),
        };
        if k != self.row_elems {
            candle_core::bail!("lm_head input dim {k} != row_elems {}", self.row_elems);
        }
        let x_vec = x_f32.flatten_all()?.to_vec1::<f32>()?;
        let mut out = vec![0.0f32; batch * self.vocab_size];

        for b in 0..batch {
            let rhs = &x_vec[b * k..(b + 1) * k];
            let dst = &mut out[b * self.vocab_size..(b + 1) * self.vocab_size];
            self.matvec_single_row(rhs, dst)?;
        }

        match dims {
            [b, _] => Tensor::from_vec(out, (*b, self.vocab_size), x.device()),
            [b, s, _] => Tensor::from_vec(out, (*b, *s, self.vocab_size), x.device()),
            _ => unreachable!(),
        }
    }

    /// Compute tied `lm_head` logits ONLY for `allowed_ids`, leaving all other ~262k vocab rows
    /// untouched in the page cache (`mmap`) for >200x compute reduction and minimal `RssFile`.
    pub fn matvec_subset(&self, x: &Tensor, allowed_ids: &[u32]) -> Result<Vec<(u32, f32)>> {
        let x_f32 = x.to_dtype(DType::F32)?.contiguous()?;
        let x_vec = x_f32.flatten_all()?.to_vec1::<f32>()?;
        let k = self.row_elems;
        if x_vec.len() != k {
            candle_core::bail!(
                "matvec_subset expected single hidden vector of len {k}, got {}",
                x_vec.len()
            );
        }
        let mut out = Vec::with_capacity(allowed_ids.len());
        let row_bytes = self.row_bytes;

        match self.dtype {
            GgmlDType::Q8_0 => {
                let nb = k / 32;
                let mut rhs_q = vec![BlockQ8_0::zeros(); nb];
                BlockQ8_0::from_float(&x_vec, &mut rhs_q);
                let aligned_base = (self.mmap[self.data_offset..].as_ptr() as usize)
                    .is_multiple_of(std::mem::align_of::<BlockQ8_0>())
                    && row_bytes.is_multiple_of(std::mem::align_of::<BlockQ8_0>());
                let mut scratch = if aligned_base {
                    Vec::new()
                } else {
                    vec![BlockQ8_0::zeros(); nb]
                };

                for &tok_id in allowed_ids {
                    let idx = tok_id as usize;
                    if idx >= self.vocab_size {
                        continue;
                    }
                    let start = self.data_offset + idx * row_bytes;
                    let r = &self.mmap[start..start + row_bytes];
                    let dot = if aligned_base {
                        // SAFETY: `aligned_base` guarantees 2-byte alignment and `start + row_bytes <= mmap.len()`.
                        let blocks = unsafe {
                            std::slice::from_raw_parts(r.as_ptr() as *const BlockQ8_0, nb)
                        };
                        BlockQ8_0::vec_dot(k, blocks, &rhs_q)
                    } else {
                        // SAFETY: `scratch` is an aligned `[BlockQ8_0; nb]` buffer of exact byte length `row_bytes`.
                        unsafe {
                            std::ptr::copy_nonoverlapping(
                                r.as_ptr(),
                                scratch.as_mut_ptr() as *mut u8,
                                row_bytes,
                            );
                        }
                        BlockQ8_0::vec_dot(k, &scratch, &rhs_q)
                    };
                    out.push((tok_id, dot));
                }
            }
            GgmlDType::Q4_0 => {
                let nb = k / 32;
                let mut rhs_q = vec![BlockQ8_0::zeros(); nb];
                BlockQ8_0::from_float(&x_vec, &mut rhs_q);
                let aligned_base = (self.mmap[self.data_offset..].as_ptr() as usize)
                    .is_multiple_of(std::mem::align_of::<BlockQ4_0>())
                    && row_bytes.is_multiple_of(std::mem::align_of::<BlockQ4_0>());
                let mut scratch = if aligned_base {
                    Vec::new()
                } else {
                    vec![BlockQ4_0::zeros(); nb]
                };
                for &tok_id in allowed_ids {
                    let idx = tok_id as usize;
                    if idx >= self.vocab_size {
                        continue;
                    }
                    let start = self.data_offset + idx * row_bytes;
                    let r = &self.mmap[start..start + row_bytes];
                    let dot = if aligned_base {
                        // SAFETY: `aligned_base` guarantees `BlockQ4_0` alignment and `start + row_bytes <= mmap.len()`.
                        let blocks = unsafe {
                            std::slice::from_raw_parts(r.as_ptr() as *const BlockQ4_0, nb)
                        };
                        BlockQ4_0::vec_dot(k, blocks, &rhs_q)
                    } else {
                        // SAFETY: `scratch` is an aligned `[BlockQ4_0; nb]` buffer of exact byte length `row_bytes`.
                        unsafe {
                            std::ptr::copy_nonoverlapping(
                                r.as_ptr(),
                                scratch.as_mut_ptr() as *mut u8,
                                row_bytes,
                            );
                        }
                        BlockQ4_0::vec_dot(k, &scratch, &rhs_q)
                    };
                    out.push((tok_id, dot));
                }
            }
            _ => {
                let mut row_f32 = vec![0.0f32; k];
                for &tok_id in allowed_ids {
                    let idx = tok_id as usize;
                    if idx >= self.vocab_size {
                        continue;
                    }
                    let start = self.data_offset + idx * row_bytes;
                    let r = &self.mmap[start..start + row_bytes];
                    dequantize_row(self.dtype, r, &mut row_f32)?;
                    let dot: f32 = row_f32.iter().zip(x_vec.iter()).map(|(a, b)| a * b).sum();
                    out.push((tok_id, dot));
                }
            }
        }
        Ok(out)
    }

    fn matvec_single_row(&self, rhs: &[f32], dst: &mut [f32]) -> Result<()> {
        let k = self.row_elems;
        let table_bytes = &self.mmap[self.data_offset..self.data_offset + self.vocab_size * self.row_bytes];
        match self.dtype {
            GgmlDType::Q8_0 => {
                let nb = k / 32;
                let mut rhs_q = vec![BlockQ8_0::zeros(); nb];
                BlockQ8_0::from_float(rhs, &mut rhs_q);
                let rhs_q_ref = &rhs_q;
                let row_bytes = self.row_bytes;
                let aligned = (table_bytes.as_ptr() as usize)
                    .is_multiple_of(std::mem::align_of::<BlockQ8_0>())
                    && row_bytes.is_multiple_of(std::mem::align_of::<BlockQ8_0>());

                let run_chunk = |start_row: usize, out_chunk: &mut [f32]| {
                    if aligned {
                        let mut i = 0;
                        while i + 4 <= out_chunk.len() {
                            let r0 = &table_bytes[(start_row + i) * row_bytes..];
                            let r1 = &table_bytes[(start_row + i + 1) * row_bytes..];
                            let r2 = &table_bytes[(start_row + i + 2) * row_bytes..];
                            let r3 = &table_bytes[(start_row + i + 3) * row_bytes..];
                            // SAFETY: `aligned` verifies 2-byte alignment of `table_bytes` and `row_bytes`;
                            // `table_bytes` length covers `vocab_size * row_bytes` where `row_bytes == nb * size_of::<BlockQ8_0>()`.
                            let (b0, b1, b2, b3) = unsafe {
                                (
                                    std::slice::from_raw_parts(r0.as_ptr() as *const BlockQ8_0, nb),
                                    std::slice::from_raw_parts(r1.as_ptr() as *const BlockQ8_0, nb),
                                    std::slice::from_raw_parts(r2.as_ptr() as *const BlockQ8_0, nb),
                                    std::slice::from_raw_parts(r3.as_ptr() as *const BlockQ8_0, nb),
                                )
                            };
                            let (d0, d1, d2, d3) = BlockQ8_0::vec_dot_4(k, b0, b1, b2, b3, rhs_q_ref);
                            out_chunk[i] = d0;
                            out_chunk[i + 1] = d1;
                            out_chunk[i + 2] = d2;
                            out_chunk[i + 3] = d3;
                            i += 4;
                        }
                        while i < out_chunk.len() {
                            let r = &table_bytes[(start_row + i) * row_bytes..];
                            // SAFETY: Same alignment and bounds invariant as above.
                            let b = unsafe {
                                std::slice::from_raw_parts(r.as_ptr() as *const BlockQ8_0, nb)
                            };
                            out_chunk[i] = BlockQ8_0::vec_dot(k, b, rhs_q_ref);
                            i += 1;
                        }
                    } else {
                        let mut scratch = vec![BlockQ8_0::zeros(); nb];
                        for (i, out_val) in out_chunk.iter_mut().enumerate() {
                            let r = &table_bytes[(start_row + i) * row_bytes..(start_row + i + 1) * row_bytes];
                            // SAFETY: `scratch` is a valid aligned `[BlockQ8_0; nb]` buffer of exact byte length `row_bytes`.
                            unsafe {
                                std::ptr::copy_nonoverlapping(
                                    r.as_ptr(),
                                    scratch.as_mut_ptr() as *mut u8,
                                    row_bytes,
                                );
                            }
                            *out_val = BlockQ8_0::vec_dot(k, &scratch, rhs_q_ref);
                        }
                    }
                };

                if dst.len() >= 8192 {
                    let mid = dst.len() / 2;
                    let (lo, hi) = dst.split_at_mut(mid);
                    std::thread::scope(|s| {
                        s.spawn(|| run_chunk(0, lo));
                        run_chunk(mid, hi);
                    });
                } else {
                    run_chunk(0, dst);
                }
            }
            GgmlDType::Q4_0 => {
                let nb = k / 32;
                let mut rhs_q = vec![BlockQ8_0::zeros(); nb];
                BlockQ8_0::from_float(rhs, &mut rhs_q);
                let mut scratch = vec![BlockQ4_0::zeros(); nb];
                for (i, out_val) in dst.iter_mut().enumerate() {
                    let r = &table_bytes[i * self.row_bytes..(i + 1) * self.row_bytes];
                    // SAFETY: `scratch` is a valid aligned `[BlockQ4_0; nb]` buffer of exact byte length `row_bytes`.
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            r.as_ptr(),
                            scratch.as_mut_ptr() as *mut u8,
                            self.row_bytes,
                        );
                    }
                    *out_val = BlockQ4_0::vec_dot(k, &scratch, &rhs_q);
                }
            }
            _ => {
                let mut row_f32 = vec![0.0f32; k];
                for (i, out_val) in dst.iter_mut().enumerate() {
                    let r = &table_bytes[i * self.row_bytes..(i + 1) * self.row_bytes];
                    dequantize_row(self.dtype, r, &mut row_f32)?;
                    *out_val = row_f32.iter().zip(rhs.iter()).map(|(a, b)| a * b).sum();
                }
            }
        }
        Ok(())
    }
}

fn dequantize_row(dtype: GgmlDType, raw: &[u8], dst: &mut [f32]) -> Result<()> {
    match dtype {
        GgmlDType::Q4_0 => {
            const BLOCK_BYTES: usize = 18;
            const QK: usize = 32;
            let nb = dst.len() / QK;
            for b in 0..nb {
                let blk = &raw[b * BLOCK_BYTES..(b + 1) * BLOCK_BYTES];
                let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
                let qs = &blk[2..18];
                for j in 0..16 {
                    let x0 = (qs[j] & 0x0F) as i16 - 8;
                    let x1 = (qs[j] >> 4) as i16 - 8;
                    dst[b * QK + j] = (x0 as f32) * d;
                    dst[b * QK + j + 16] = (x1 as f32) * d;
                }
            }
        }
        GgmlDType::Q8_0 => {
            const BLOCK_BYTES: usize = 34;
            const QK: usize = 32;
            let nb = dst.len() / QK;
            for b in 0..nb {
                let blk = &raw[b * BLOCK_BYTES..(b + 1) * BLOCK_BYTES];
                let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
                let qs = &blk[2..34];
                for j in 0..32 {
                    dst[b * QK + j] = (qs[j] as i8 as f32) * d;
                }
            }
        }
        GgmlDType::F32 => {
            for (i, chunk) in raw.chunks_exact(4).enumerate() {
                dst[i] = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            }
        }
        GgmlDType::F16 => {
            for (i, chunk) in raw.chunks_exact(2).enumerate() {
                dst[i] = f16::from_le_bytes([chunk[0], chunk[1]]).to_f32();
            }
        }
        GgmlDType::BF16 => {
            for (i, chunk) in raw.chunks_exact(2).enumerate() {
                dst[i] = bf16::from_le_bytes([chunk[0], chunk[1]]).to_f32();
            }
        }
        other => candle_core::bail!("unsupported lazy row dtype {other:?}"),
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Normalization, RoPE & Helpers
// ---------------------------------------------------------------------------

/// GGUF-convention RmsNorm: `rms_norm(x, eps) * weight` (NO `+ 1.0` offset).
#[derive(Debug, Clone)]
struct GgufRmsNorm {
    weight: Tensor,
    eps: f32,
}

impl GgufRmsNorm {
    fn from_qtensor(t: QTensor, eps: f64) -> Result<Self> {
        let weight = t.dequantize(&Device::Cpu)?.to_dtype(DType::F32)?;
        Ok(Self {
            weight,
            eps: eps as f32,
        })
    }
}

impl Module for GgufRmsNorm {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let orig_dtype = x.dtype();
        let x_f32 = if orig_dtype != DType::F32 {
            x.to_dtype(DType::F32)?
        } else {
            x.clone()
        };
        let normed = candle_nn::ops::rms_norm(&x_f32, &self.weight, self.eps)?;
        if orig_dtype != DType::F32 {
            normed.to_dtype(orig_dtype)
        } else {
            Ok(normed)
        }
    }
}

/// Unweighted RMS normalization used for `V` in Gemma 4 attention.
fn pure_rms_norm_no_weight(v: &Tensor, eps: f64) -> Result<Tensor> {
    let orig_dtype = v.dtype();
    let v_f32 = v.to_dtype(DType::F32)?;
    let mean_sq = v_f32.sqr()?.mean_keepdim(D::Minus1)?;
    let rms = (mean_sq + eps)?.sqrt()?;
    let normed = v_f32.broadcast_div(&rms)?;
    if orig_dtype != DType::F32 {
        normed.to_dtype(orig_dtype)
    } else {
        Ok(normed)
    }
}

fn repeat_kv(x: Tensor, n_rep: usize) -> Result<Tensor> {
    if n_rep == 1 {
        return Ok(x);
    }
    let (b_sz, n_kv_head, seq_len, head_dim) = x.dims4()?;
    x.unsqueeze(2)?
        .expand((b_sz, n_kv_head, n_rep, seq_len, head_dim))?
        .reshape((b_sz, n_kv_head * n_rep, seq_len, head_dim))
}

#[derive(Debug, Clone)]
struct Gemma4RotaryEmbedding {
    sin: Tensor,
    cos: Tensor,
}

impl Gemma4RotaryEmbedding {
    fn new(
        head_dim: usize,
        rope_base: f32,
        freq_factors: Option<&[f32]>,
        max_seq_len: usize,
        device: &Device,
    ) -> Result<Self> {
        let half_dim = head_dim / 2;
        let mut inv_freq = Vec::with_capacity(half_dim);
        for i in 0..half_dim {
            let base_theta = 1.0f32 / rope_base.powf((2 * i) as f32 / head_dim as f32);
            let scaled = match freq_factors {
                Some(factors) => {
                    let f = factors.get(i).copied().unwrap_or(1.0);
                    if f == 0.0 {
                        0.0
                    } else {
                        base_theta / f
                    }
                }
                None => base_theta,
            };
            inv_freq.push(scaled);
        }
        let inv_freq = Tensor::from_vec(inv_freq, (1, half_dim), device)?;
        let t = Tensor::arange(0u32, max_seq_len as u32, device)?
            .to_dtype(DType::F32)?
            .reshape((max_seq_len, 1))?;
        let freqs = t.matmul(&inv_freq)?;
        Ok(Self {
            sin: freqs.sin()?,
            cos: freqs.cos()?,
        })
    }

    fn apply(&self, x: &Tensor, index_pos: usize) -> Result<Tensor> {
        let (_b, _h, seq_len, _d) = x.dims4()?;
        let cos = self.cos.narrow(0, index_pos, seq_len)?;
        let sin = self.sin.narrow(0, index_pos, seq_len)?;
        candle_nn::rotary_emb::rope(&x.contiguous()?, &cos, &sin)
    }
}

// ---------------------------------------------------------------------------
// Gemma 4 Config & Layers
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct Gemma4Config {
    pub block_count: usize,
    pub n_embd: usize,
    pub n_embd_per_layer: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub key_length: usize,
    pub key_length_swa: usize,
    pub sliding_window: usize,
    pub sliding_window_pattern: Vec<bool>,
    pub n_layer_kv_from_start: usize,
    pub rms_norm_eps: f64,
    pub rope_freq_base: f32,
    pub rope_freq_base_swa: f32,
    pub final_logit_softcapping: Option<f64>,
}

fn md_u32(ct: &gguf_file::Content, key: &str) -> Result<usize> {
    let val = ct
        .metadata
        .get(key)
        .ok_or_else(|| candle_core::Error::Msg(format!("missing GGUF key `{key}`")))?;
    Ok(val.to_u64()? as usize)
}

fn md_f32_opt(ct: &gguf_file::Content, keys: &[&str]) -> Option<f32> {
    for &k in keys {
        if let Some(v) = ct.metadata.get(k) {
            if let Ok(f) = v.to_f32() {
                return Some(f);
            }
            if let Ok(f) = v.to_f64() {
                return Some(f as f32);
            }
        }
    }
    None
}

impl Gemma4Config {
    pub fn from_gguf(ct: &gguf_file::Content) -> Result<Self> {
        let block_count = md_u32(ct, "gemma4.block_count")?;
        let n_embd = md_u32(ct, "gemma4.embedding_length")?;
        let n_head = md_u32(ct, "gemma4.attention.head_count")?;
        let n_head_kv = md_u32(ct, "gemma4.attention.head_count_kv")?;
        let key_length = md_u32(ct, "gemma4.attention.key_length").unwrap_or(512);
        let key_length_swa = md_u32(ct, "gemma4.attention.key_length_swa").unwrap_or(256);
        let sliding_window = md_u32(ct, "gemma4.attention.sliding_window").unwrap_or(512);
        let n_embd_per_layer =
            md_u32(ct, "gemma4.embedding_length_per_layer_input").unwrap_or(256);
        let shared_kv_layers = md_u32(ct, "gemma4.attention.shared_kv_layers").unwrap_or(0);
        let n_layer_kv_from_start = block_count.saturating_sub(shared_kv_layers);

        let rms_norm_eps = md_f32_opt(ct, &["gemma4.attention.layer_norm_rms_epsilon"])
            .unwrap_or(1e-6) as f64;
        let rope_freq_base =
            md_f32_opt(ct, &["gemma4.rope.freq_base", "gemma4.attention.rope_freq_base"])
                .unwrap_or(1_000_000.0);
        let rope_freq_base_swa = md_f32_opt(
            ct,
            &[
                "gemma4.rope.freq_base_swa",
                "gemma4.rope.local_freq_base",
                "gemma4.attention.rope_freq_base_swa",
            ],
        )
        .unwrap_or(10_000.0);
        let final_logit_softcapping =
            md_f32_opt(ct, &["gemma4.final_logit_softcapping"]).map(|v| v as f64);

        let sliding_window_pattern = match ct.metadata.get("gemma4.attention.sliding_window_pattern")
        {
            Some(v) => v
                .to_vec()?
                .iter()
                .map(|b| b.to_bool())
                .collect::<Result<Vec<bool>>>()?,
            None => (0..block_count).map(|il| (il + 1) % 5 != 0).collect(),
        };
        if sliding_window_pattern.len() != block_count {
            candle_core::bail!(
                "sliding_window_pattern length {} != block_count {}",
                sliding_window_pattern.len(),
                block_count
            );
        }

        Ok(Self {
            block_count,
            n_embd,
            n_embd_per_layer,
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
        })
    }
}

#[derive(Debug, Clone)]
enum KvSource {
    Owned {
        attn_k: QMatMul,
        attn_k_norm: GgufRmsNorm,
        attn_v: Option<QMatMul>,
    },
    Shared {
        donor_layer: usize,
    },
}

#[derive(Debug, Clone)]
struct Gemma4Layer {
    is_swa: bool,
    head_dim: usize,
    n_head: usize,
    n_head_kv: usize,
    sliding_window: usize,
    rms_norm_eps: f64,
    attn_norm: GgufRmsNorm,
    attn_q: QMatMul,
    attn_q_norm: GgufRmsNorm,
    kv_source: KvSource,
    attn_output: QMatMul,
    post_attention_norm: GgufRmsNorm,
    ffn_norm: GgufRmsNorm,
    ffn_gate: QMatMul,
    ffn_up: QMatMul,
    ffn_down: QMatMul,
    post_ffw_norm: GgufRmsNorm,
    inp_gate: QMatMul,
    proj: QMatMul,
    post_norm: GgufRmsNorm,
    layer_output_scale: Tensor,
    rope: Arc<Gemma4RotaryEmbedding>,
}

#[derive(Debug, Clone)]
enum TiedOrOwnedHead {
    LazyTied(LazyMmapTable),
    Owned(QMatMul),
}

impl TiedOrOwnedHead {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        match self {
            Self::LazyTied(tbl) => tbl.matvec_f32(x),
            Self::Owned(qm) => x.apply(qm),
        }
    }

    fn forward_subset(&self, x: &Tensor, allowed_ids: &[u32]) -> Result<Vec<(u32, f32)>> {
        match self {
            Self::LazyTied(tbl) => tbl.matvec_subset(x, allowed_ids),
            Self::Owned(qm) => {
                let dense = x.apply(qm)?.squeeze(0)?.to_dtype(DType::F32)?.to_vec1::<f32>()?;
                Ok(allowed_ids
                    .iter()
                    .filter_map(|&id| dense.get(id as usize).map(|&v| (id, v)))
                    .collect())
            }
        }
    }
}

/// Custom pure-Rust Gemma 4 quantized GGUF model with lazy `mmap` PLE lookup and shared-KV cache.
#[derive(Debug, Clone)]
pub struct ModelWeights {
    config: Gemma4Config,
    token_embd_lazy: LazyMmapTable,
    ple_token_embd_lazy: LazyMmapTable,
    per_layer_model_proj: QMatMul,
    per_layer_proj_norm: GgufRmsNorm,
    layers: Vec<Gemma4Layer>,
    output_norm: GgufRmsNorm,
    output: TiedOrOwnedHead,
    /// KV cache indexed by `layer_idx` (`0..n_layer_kv_from_start` store `(K, V)`).
    kv_caches: Vec<Option<(Tensor, Tensor)>>,
}

impl ModelWeights {
    pub fn from_gguf(
        mmap: Arc<Mmap>,
        ct: &gguf_file::Content,
        reader: &mut Cursor<&[u8]>,
        device: &Device,
    ) -> Result<Self> {
        let config = Gemma4Config::from_gguf(ct)?;
        let eps = config.rms_norm_eps;

        let token_embd_lazy = LazyMmapTable::from_gguf(mmap.clone(), ct, "token_embd.weight")?;
        let ple_token_embd_lazy =
            LazyMmapTable::from_gguf(mmap, ct, "per_layer_token_embd.weight")?;

        let per_layer_model_proj =
            QMatMul::from_qtensor(ct.tensor(reader, "per_layer_model_proj.weight", device)?)?;
        let per_layer_proj_norm =
            GgufRmsNorm::from_qtensor(ct.tensor(reader, "per_layer_proj_norm.weight", device)?, eps)?;

        let output_norm =
            GgufRmsNorm::from_qtensor(ct.tensor(reader, "output_norm.weight", device)?, eps)?;
        let output = match ct.tensor(reader, "output.weight", device) {
            Ok(t) => TiedOrOwnedHead::Owned(QMatMul::from_qtensor(t)?),
            Err(_) => TiedOrOwnedHead::LazyTied(token_embd_lazy.clone()),
        };

        let rope_freqs_vec: Option<Vec<f32>> = match ct.tensor(reader, "rope_freqs.weight", device)
        {
            Ok(t) => Some(t.dequantize(device)?.to_dtype(DType::F32)?.to_vec1::<f32>()?),
            Err(_) => None,
        };

        const MAX_CACHED_POS: usize = 4096;
        let rope_swa = Arc::new(Gemma4RotaryEmbedding::new(
            config.key_length_swa,
            config.rope_freq_base_swa,
            None,
            MAX_CACHED_POS,
            device,
        )?);
        let rope_full = Arc::new(Gemma4RotaryEmbedding::new(
            config.key_length,
            config.rope_freq_base,
            rope_freqs_vec.as_deref(),
            MAX_CACHED_POS,
            device,
        )?);

        let mut layers = Vec::with_capacity(config.block_count);
        for il in 0..config.block_count {
            let p = format!("blk.{il}");
            let is_swa = config.sliding_window_pattern[il];
            let head_dim = if is_swa {
                config.key_length_swa
            } else {
                config.key_length
            };
            let rope = if is_swa {
                rope_swa.clone()
            } else {
                rope_full.clone()
            };

            let attn_norm =
                GgufRmsNorm::from_qtensor(ct.tensor(reader, &format!("{p}.attn_norm.weight"), device)?, eps)?;
            let attn_q = QMatMul::from_qtensor(ct.tensor(reader, &format!("{p}.attn_q.weight"), device)?)?;
            let attn_q_norm =
                GgufRmsNorm::from_qtensor(ct.tensor(reader, &format!("{p}.attn_q_norm.weight"), device)?, eps)?;

            let kv_source = if il < config.n_layer_kv_from_start {
                let attn_k =
                    QMatMul::from_qtensor(ct.tensor(reader, &format!("{p}.attn_k.weight"), device)?)?;
                let attn_k_norm = GgufRmsNorm::from_qtensor(
                    ct.tensor(reader, &format!("{p}.attn_k_norm.weight"), device)?,
                    eps,
                )?;
                let attn_v = ct
                    .tensor(reader, &format!("{p}.attn_v.weight"), device)
                    .ok()
                    .map(QMatMul::from_qtensor)
                    .transpose()?;
                KvSource::Owned {
                    attn_k,
                    attn_k_norm,
                    attn_v,
                }
            } else {
                // Donor formula: `n_layer_kv_from_start - (is_swa ? 2 : 1)` when standard 5:1 pattern holds,
                // or nearest preceding KV-producing layer with matching `is_swa` flag.
                let donor_layer = (0..config.n_layer_kv_from_start)
                    .rev()
                    .find(|&cand| config.sliding_window_pattern[cand] == is_swa)
                    .unwrap_or_else(|| {
                        config
                            .n_layer_kv_from_start
                            .saturating_sub(if is_swa { 2 } else { 1 })
                    });
                KvSource::Shared { donor_layer }
            };

            let attn_output =
                QMatMul::from_qtensor(ct.tensor(reader, &format!("{p}.attn_output.weight"), device)?)?;
            let post_attention_norm = GgufRmsNorm::from_qtensor(
                ct.tensor(reader, &format!("{p}.post_attention_norm.weight"), device)?,
                eps,
            )?;

            let ffn_norm =
                GgufRmsNorm::from_qtensor(ct.tensor(reader, &format!("{p}.ffn_norm.weight"), device)?, eps)?;
            let ffn_gate =
                QMatMul::from_qtensor(ct.tensor(reader, &format!("{p}.ffn_gate.weight"), device)?)?;
            let ffn_up =
                QMatMul::from_qtensor(ct.tensor(reader, &format!("{p}.ffn_up.weight"), device)?)?;
            let ffn_down =
                QMatMul::from_qtensor(ct.tensor(reader, &format!("{p}.ffn_down.weight"), device)?)?;
            let post_ffw_norm = GgufRmsNorm::from_qtensor(
                ct.tensor(reader, &format!("{p}.post_ffw_norm.weight"), device)?,
                eps,
            )?;

            let inp_gate =
                QMatMul::from_qtensor(ct.tensor(reader, &format!("{p}.inp_gate.weight"), device)?)?;
            let proj = QMatMul::from_qtensor(ct.tensor(reader, &format!("{p}.proj.weight"), device)?)?;
            let post_norm =
                GgufRmsNorm::from_qtensor(ct.tensor(reader, &format!("{p}.post_norm.weight"), device)?, eps)?;
            let layer_output_scale = ct
                .tensor(reader, &format!("{p}.layer_output_scale.weight"), device)?
                .dequantize(device)?
                .to_dtype(DType::F32)?;

            layers.push(Gemma4Layer {
                is_swa,
                head_dim,
                n_head: config.n_head,
                n_head_kv: config.n_head_kv,
                sliding_window: config.sliding_window,
                rms_norm_eps: eps,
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
                rope,
            });
        }

        let kv_caches = vec![None; config.n_layer_kv_from_start];

        Ok(Self {
            config,
            token_embd_lazy,
            ple_token_embd_lazy,
            per_layer_model_proj,
            per_layer_proj_norm,
            layers,
            output_norm,
            output,
            kv_caches,
        })
    }

    pub fn config(&self) -> &Gemma4Config {
        &self.config
    }

    pub fn clear_kv_cache(&mut self) {
        for slot in &mut self.kv_caches {
            *slot = None;
        }
    }

    /// Snapshot current per-layer `(K, V)` tensors for incremental prefix reuse across ReAct steps.
    pub fn snapshot_kv_caches(&self) -> Vec<Option<(Tensor, Tensor)>> {
        self.kv_caches.clone()
    }

    /// Restore per-layer `(K, V)` tensors narrowed to `prefix_len` (`O(1)` zero-copy views).
    pub fn restore_kv_prefix(
        &mut self,
        cached: &[Option<(Tensor, Tensor)>],
        prefix_len: usize,
    ) -> Result<()> {
        if cached.len() != self.kv_caches.len() {
            candle_core::bail!(
                "KV cache layer count mismatch: {} != {}",
                cached.len(),
                self.kv_caches.len()
            );
        }
        for (dst, src) in self.kv_caches.iter_mut().zip(cached.iter()) {
            *dst = match src {
                Some((k, v)) if prefix_len > 0 => {
                    Some((k.narrow(2, 0, prefix_len)?, v.narrow(2, 0, prefix_len)?))
                }
                _ => None,
            };
        }
        Ok(())
    }

    /// Forward pass returning `[b_sz, vocab_size]` logits for the last token in `tokens`.
    pub fn forward(&mut self, tokens: &Tensor, index_pos: usize) -> Result<Tensor> {
        let normed = self.forward_hidden(tokens, index_pos)?;
        let logits = self.output.forward(&normed)?;
        match self.config.final_logit_softcapping {
            Some(sc) => (logits / sc)?.tanh()? * sc,
            None => Ok(logits),
        }
    }

    /// Prefill tokens into KV cache without projecting `lm_head` over the 262k vocab.
    pub fn forward_prefill_only(&mut self, tokens: &Tensor, index_pos: usize) -> Result<()> {
        let _ = self.forward_hidden(tokens, index_pos)?;
        Ok(())
    }

    /// Forward pass computing `lm_head` logits ONLY for `allowed_ids`.
    pub fn forward_subset(
        &mut self,
        tokens: &Tensor,
        index_pos: usize,
        allowed_ids: &[u32],
    ) -> Result<Vec<(u32, f32)>> {
        let normed = self.forward_hidden(tokens, index_pos)?;
        let mut pairs = self.output.forward_subset(&normed, allowed_ids)?;
        if let Some(sc) = self.config.final_logit_softcapping {
            let sc_f32 = sc as f32;
            for (_, v) in &mut pairs {
                *v = (*v / sc_f32).tanh() * sc_f32;
            }
        }
        Ok(pairs)
    }

    fn forward_hidden(&mut self, tokens: &Tensor, index_pos: usize) -> Result<Tensor> {
        let (b_sz, seq_len) = tokens.dims2()?;
        let device = tokens.device();
        let flat_ids = tokens.flatten_all()?.to_vec1::<u32>()?;

        // 1. Input embeddings + lazy PLE pre-projection
        let n_embd = self.config.n_embd;
        let n_ple = self.config.n_embd_per_layer;
        let n_layers = self.config.block_count;

        let tok_emb = self
            .token_embd_lazy
            .lookup_rows(&flat_ids, device)?
            .reshape((b_sz, seq_len, n_embd))?;
        let mut inp_l = (tok_emb * (n_embd as f64).sqrt())?;

        let ple_tok = (self
            .ple_token_embd_lazy
            .lookup_rows(&flat_ids, device)?
            .reshape((b_sz, seq_len, n_layers, n_ple))?
            * (n_ple as f64).sqrt())?;

        let ple_proj = (inp_l.apply(&self.per_layer_model_proj)? * (1.0 / (n_embd as f64).sqrt()))?
            .reshape((b_sz, seq_len, n_layers, n_ple))?;
        let ple_proj = self.per_layer_proj_norm.forward(&ple_proj)?;
        let inp_per_layer = ((ple_proj + ple_tok)? * (1.0 / 2.0f64.sqrt()))?;

        if index_pos == 0 {
            self.clear_kv_cache();
        }

        // 2. Transformer blocks
        for (il, layer) in self.layers.iter().enumerate() {
            let cur = layer.attn_norm.forward(&inp_l)?;

            let q = cur
                .apply(&layer.attn_q)?
                .reshape((b_sz, seq_len, layer.n_head, layer.head_dim))?
                .transpose(1, 2)?;
            let q = layer.attn_q_norm.forward(&q.contiguous()?)?;
            let q = layer.rope.apply(&q, index_pos)?;

            let (k, v) = match &layer.kv_source {
                KvSource::Owned {
                    attn_k,
                    attn_k_norm,
                    attn_v,
                } => {
                    let k_raw = cur.apply(attn_k)?;
                    let v_raw = match attn_v {
                        Some(vp) => cur.apply(vp)?,
                        None => k_raw.clone(),
                    };
                    let k = k_raw
                        .reshape((b_sz, seq_len, layer.n_head_kv, layer.head_dim))?
                        .transpose(1, 2)?;
                    let k = attn_k_norm.forward(&k.contiguous()?)?;
                    let k = layer.rope.apply(&k, index_pos)?;

                    let v = v_raw
                        .reshape((b_sz, seq_len, layer.n_head_kv, layer.head_dim))?
                        .transpose(1, 2)?;
                    let v = pure_rms_norm_no_weight(&v, layer.rms_norm_eps)?;

                    let (k_full, v_full) = match &self.kv_caches[il] {
                        Some((kc, vc)) if index_pos > 0 => (
                            Tensor::cat(&[kc, &k], 2)?,
                            Tensor::cat(&[vc, &v], 2)?,
                        ),
                        _ => (k, v),
                    };
                    self.kv_caches[il] = Some((k_full.clone(), v_full.clone()));
                    (k_full, v_full)
                }
                KvSource::Shared { donor_layer } => self.kv_caches[*donor_layer]
                    .clone()
                    .ok_or_else(|| {
                        candle_core::Error::Msg(format!(
                            "missing shared KV cache in donor layer {donor_layer} for layer {il}"
                        ))
                    })?,
            };

            let total_kv_len = k.dim(2)?;
            let n_rep = layer.n_head / layer.n_head_kv;

            let attn_out = if layer.n_head_kv == 1 {
                // Zero-copy GQA fast path for BOTH prefill (`seq_len > 1`) and decode (`seq_len == 1`):
                // fold `seq_len * n_head` into M of a single batched GEMM against shared single-head K/V,
                // avoiding 70x `repeat_kv(k/v, 8).contiguous()` heap allocations per forward pass.
                let q_g = if seq_len == 1 {
                    q.reshape((b_sz, 1, layer.n_head, layer.head_dim))?
                } else {
                    q.transpose(1, 2)?
                        .contiguous()?
                        .reshape((b_sz, 1, seq_len * layer.n_head, layer.head_dim))?
                };
                let attn_scores_flat = q_g.matmul(&k.transpose(2, 3)?)?;
                let mut attn_weights =
                    attn_scores_flat.reshape((b_sz, seq_len, layer.n_head, total_kv_len))?;
                if let Some(mask) = prepare_gemma4_mask(
                    b_sz,
                    seq_len,
                    total_kv_len,
                    index_pos,
                    layer.is_swa.then_some(layer.sliding_window),
                    device,
                )? {
                    // `mask` has shape `(b_sz, 1, seq_len, total_kv_len)` -> transpose(1, 2) = `(b_sz, seq_len, 1, total_kv_len)`
                    attn_weights = attn_weights.broadcast_add(&mask.transpose(1, 2)?)?;
                }
                let attn_probs = candle_nn::ops::softmax_last_dim(&attn_weights)?
                    .reshape((b_sz, 1, seq_len * layer.n_head, total_kv_len))?;
                attn_probs
                    .matmul(&v)?
                    .reshape((b_sz, seq_len, layer.n_head * layer.head_dim))?
                    .apply(&layer.attn_output)?
            } else {
                let k_rep = repeat_kv(k, n_rep)?.contiguous()?;
                let v_rep = repeat_kv(v, n_rep)?.contiguous()?;

                // Gemma 4 attention uses `scale = 1.0` because Q and K are both RMS-normalized.
                let mut attn_weights = q.matmul(&k_rep.transpose(2, 3)?)?;

                if let Some(mask) = prepare_gemma4_mask(
                    b_sz,
                    seq_len,
                    total_kv_len,
                    index_pos,
                    layer.is_swa.then_some(layer.sliding_window),
                    device,
                )? {
                    attn_weights = attn_weights.broadcast_add(&mask)?;
                }

                let attn_probs = candle_nn::ops::softmax_last_dim(&attn_weights)?;
                attn_probs
                    .matmul(&v_rep)?
                    .transpose(1, 2)?
                    .reshape((b_sz, seq_len, layer.n_head * layer.head_dim))?
                    .apply(&layer.attn_output)?
            };
            let attn_out = layer.post_attention_norm.forward(&attn_out)?;
            let attn_res = (&inp_l + attn_out)?;

            // GeGLU FFN
            let ffn_in = layer.ffn_norm.forward(&attn_res)?;
            let gate = ffn_in.apply(&layer.ffn_gate)?.gelu()?;
            let up = ffn_in.apply(&layer.ffn_up)?;
            let ffn_out = (gate * up)?.apply(&layer.ffn_down)?;
            let ffn_out = layer.post_ffw_norm.forward(&ffn_out)?;
            let post_ffn = (attn_res + ffn_out)?;

            // Per-Layer Embedding (PLE) residual
            let ple_gate = post_ffn.apply(&layer.inp_gate)?.gelu()?;
            let ple_slice = inp_per_layer.i((.., .., il, ..))?;
            let gated_ple = (ple_gate * ple_slice)?;
            let ple_proj = layer.post_norm.forward(&gated_ple.apply(&layer.proj)?)?;
            let post_ple = (post_ffn + ple_proj)?;

            // Layer output scalar
            inp_l = post_ple.broadcast_mul(&layer.layer_output_scale)?;
        }

        // 3. Final norm of last token
        let last_hidden = inp_l.i((.., seq_len - 1, ..))?;
        self.output_norm.forward(&last_hidden)
    }
}

fn prepare_gemma4_mask(
    b_sz: usize,
    seq_len: usize,
    total_kv_len: usize,
    index_pos: usize,
    sliding_window: Option<usize>,
    device: &Device,
) -> Result<Option<Tensor>> {
    let needs_causal = seq_len > 1;
    let needs_window = sliding_window.is_some_and(|w| total_kv_len > w);
    if !needs_causal && !needs_window {
        return Ok(None);
    }
    let mut data = vec![0.0f32; seq_len * total_kv_len];
    for i in 0..seq_len {
        let q_abs = index_pos + i;
        for j in 0..total_kv_len {
            let masked = j > q_abs
                || sliding_window.is_some_and(|w| q_abs.saturating_sub(j) >= w);
            if masked {
                data[i * total_kv_len + j] = f32::NEG_INFINITY;
            }
        }
    }
    let mask = Tensor::from_vec(data, (1, 1, seq_len, total_kv_len), device)?
        .expand((b_sz, 1, seq_len, total_kv_len))?;
    Ok(Some(mask))
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::quantized::k_quants::{BlockQ4_0, GgmlType};
    use std::fs::{File, OpenOptions};
    use std::io::Write;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

    struct TempTestFile {
        path: PathBuf,
    }

    impl TempTestFile {
        fn create(tag: &str) -> (Self, File) {
            let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "svc0_gemma4_test_{tag}_{}_{seq}.gguf",
                std::process::id()
            ));
            let file = OpenOptions::new()
                .create(true)
                .truncate(true)
                .read(true)
                .write(true)
                .open(&path)
                .expect("create temp test file");
            (Self { path }, file)
        }
    }

    impl Drop for TempTestFile {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.path);
        }
    }

    fn make_f32_qtensor(data: Vec<f32>, dims: &[usize]) -> QTensor {
        let t = Tensor::from_vec(data, dims, &Device::Cpu).unwrap();
        QTensor::quantize(&t, GgmlDType::F32).unwrap()
    }

    fn make_q4_0_qtensor(data: Vec<f32>, dims: &[usize]) -> QTensor {
        let t = Tensor::from_vec(data, dims, &Device::Cpu).unwrap();
        QTensor::quantize(&t, GgmlDType::Q4_0).unwrap()
    }

    fn make_q8_0_qtensor(data: Vec<f32>, dims: &[usize]) -> QTensor {
        let t = Tensor::from_vec(data, dims, &Device::Cpu).unwrap();
        QTensor::quantize(&t, GgmlDType::Q8_0).unwrap()
    }

    #[test]
    fn lazy_mmap_q4_0_row_lookup_matches_full_dequant() {
        let vocab = 8usize;
        let row_elems = 64usize; // 2 blocks of 32
        let weights: Vec<f32> = (0..(vocab * row_elems))
            .map(|i| ((i as f32) * 0.125).sin() * 2.0)
            .collect();

        let mut blocks = vec![BlockQ4_0::zeros(); (vocab * row_elems) / 32];
        BlockQ4_0::from_float(&weights, &mut blocks);
        let qtensor = QTensor::new(
            candle_core::quantized::QStorage::Cpu(Box::new(blocks)),
            (vocab, row_elems),
        )
        .unwrap();
        let full_dequant = qtensor.dequantize(&Device::Cpu).unwrap();

        let (_guard, mut f) = TempTestFile::create("ple");
        gguf_file::write(
            &mut f,
            &[("general.architecture", &gguf_file::Value::String("gemma4".into()))],
            &[("per_layer_token_embd.weight", &qtensor)],
        )
        .unwrap();
        f.flush().unwrap();

        // SAFETY: Read-only mmap over freshly written temp file.
        let mmap = Arc::new(unsafe { Mmap::map(&f).unwrap() });
        let mut cursor = Cursor::new(&mmap[..]);
        let ct = gguf_file::Content::read(&mut cursor).unwrap();
        let table = LazyMmapTable::from_gguf(mmap, &ct, "per_layer_token_embd.weight").unwrap();

        let picked = [5u32, 2u32, 7u32];
        let lazy_rows = table.lookup_rows(&picked, &Device::Cpu).unwrap();
        assert_eq!(lazy_rows.dims(), &[3, row_elems]);

        for (i, &tok) in picked.iter().enumerate() {
            let expected = full_dequant.i(tok as usize).unwrap().to_vec1::<f32>().unwrap();
            let actual = lazy_rows.i(i).unwrap().to_vec1::<f32>().unwrap();
            assert_eq!(actual, expected, "row mismatch at token {tok}");
        }
    }

    #[test]
    fn lazy_mmap_q8_0_matvec_matches_qmatmul() {
        let vocab = 12usize;
        let k = 64usize;
        let weights: Vec<f32> = (0..(vocab * k))
            .map(|i| ((i as f32) * 0.07).cos() * 1.5)
            .collect();
        let qtensor = make_q8_0_qtensor(weights, &[vocab, k]);

        let (_guard, mut f) = TempTestFile::create("q8_matvec");
        gguf_file::write(
            &mut f,
            &[("general.architecture", &gguf_file::Value::String("gemma3".into()))],
            &[("token_embd.weight", &qtensor)],
        )
        .unwrap();
        f.flush().unwrap();

        // SAFETY: Read-only mmap over freshly written temp file.
        let mmap = Arc::new(unsafe { Mmap::map(&f).unwrap() });
        let mut cursor = Cursor::new(&mmap[..]);
        let ct = gguf_file::Content::read(&mut cursor).unwrap();
        let table = LazyMmapTable::from_gguf(mmap, &ct, "token_embd.weight").unwrap();

        let qm = QMatMul::from_qtensor(qtensor).unwrap();
        let x = Tensor::from_vec(
            (0..k).map(|i| ((i as f32) * 0.13).sin()).collect::<Vec<f32>>(),
            (1, k),
            &Device::Cpu,
        )
        .unwrap();

        let expected = x.apply(&qm).unwrap().squeeze(0).unwrap().to_vec1::<f32>().unwrap();
        let actual = table.matvec_f32(&x).unwrap().squeeze(0).unwrap().to_vec1::<f32>().unwrap();
        assert_eq!(actual.len(), expected.len());
        for (i, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
            assert!((a - e).abs() < 1e-4, "mismatch at {i}: actual={a} expected={e}");
        }

        let subset_ids = [1u32, 5u32, 10u32];
        let subset = table.matvec_subset(&x, &subset_ids).unwrap();
        assert_eq!(subset.len(), 3);
        for &(id, val) in &subset {
            assert!(
                (val - expected[id as usize]).abs() < 1e-4,
                "subset mismatch at id={id}: actual={val} expected={}",
                expected[id as usize]
            );
        }
    }

    #[test]
    fn synthetic_gemma4_gguf_forward_with_shared_kv_and_ple_succeeds() {
        // Synthetic 4-layer Gemma4 (2 KV-producing: 0=SWA, 1=Full; 2 shared: 2=SWA->0, 3=Full->1)
        let vocab = 16usize;
        let n_embd = 32usize;
        let n_ff = 64usize;
        let n_ple = 32usize;
        let n_layers = 4usize;
        let n_head = 2usize;
        let n_head_kv = 1usize;
        let key_swa = 16usize;
        let key_full = 32usize;

        let tok_embd = make_q8_0_qtensor(vec![0.05; vocab * n_embd], &[vocab, n_embd]);
        let ple_tok = make_q4_0_qtensor(vec![0.05; vocab * (n_layers * n_ple)], &[vocab, n_layers * n_ple]);
        let ple_proj = make_f32_qtensor(vec![0.02; (n_layers * n_ple) * n_embd], &[n_layers * n_ple, n_embd]);
        let ple_proj_norm = make_f32_qtensor(vec![1.0; n_ple], &[n_ple]);
        let out_norm = make_f32_qtensor(vec![1.0; n_embd], &[n_embd]);
        let rope_freqs = make_f32_qtensor(vec![1.0; key_full / 2], &[key_full / 2]);

        let mut owned_tensors: Vec<(String, QTensor)> = vec![
            ("token_embd.weight".into(), tok_embd),
            ("per_layer_token_embd.weight".into(), ple_tok),
            ("per_layer_model_proj.weight".into(), ple_proj),
            ("per_layer_proj_norm.weight".into(), ple_proj_norm),
            ("output_norm.weight".into(), out_norm),
            ("rope_freqs.weight".into(), rope_freqs),
        ];

        let swa_pattern = [true, false, true, false];
        for il in 0..n_layers {
            let p = format!("blk.{il}");
            let hd = if swa_pattern[il] { key_swa } else { key_full };
            owned_tensors.push((format!("{p}.attn_norm.weight"), make_f32_qtensor(vec![1.0; n_embd], &[n_embd])));
            owned_tensors.push((format!("{p}.attn_q.weight"), make_q4_0_qtensor(vec![0.02; (n_head * hd) * n_embd], &[n_head * hd, n_embd])));
            owned_tensors.push((format!("{p}.attn_q_norm.weight"), make_f32_qtensor(vec![1.0; hd], &[hd])));
            if il < 2 {
                owned_tensors.push((format!("{p}.attn_k.weight"), make_q4_0_qtensor(vec![0.02; (n_head_kv * hd) * n_embd], &[n_head_kv * hd, n_embd])));
                owned_tensors.push((format!("{p}.attn_k_norm.weight"), make_f32_qtensor(vec![1.0; hd], &[hd])));
                owned_tensors.push((format!("{p}.attn_v.weight"), make_q4_0_qtensor(vec![0.02; (n_head_kv * hd) * n_embd], &[n_head_kv * hd, n_embd])));
            }
            owned_tensors.push((format!("{p}.attn_output.weight"), make_q4_0_qtensor(vec![0.02; n_embd * (n_head * hd)], &[n_embd, n_head * hd])));
            owned_tensors.push((format!("{p}.post_attention_norm.weight"), make_f32_qtensor(vec![1.0; n_embd], &[n_embd])));
            owned_tensors.push((format!("{p}.ffn_norm.weight"), make_f32_qtensor(vec![1.0; n_embd], &[n_embd])));
            owned_tensors.push((format!("{p}.ffn_gate.weight"), make_q4_0_qtensor(vec![0.02; n_ff * n_embd], &[n_ff, n_embd])));
            owned_tensors.push((format!("{p}.ffn_up.weight"), make_q4_0_qtensor(vec![0.02; n_ff * n_embd], &[n_ff, n_embd])));
            owned_tensors.push((format!("{p}.ffn_down.weight"), make_q4_0_qtensor(vec![0.02; n_embd * n_ff], &[n_embd, n_ff])));
            owned_tensors.push((format!("{p}.post_ffw_norm.weight"), make_f32_qtensor(vec![1.0; n_embd], &[n_embd])));
            owned_tensors.push((format!("{p}.inp_gate.weight"), make_q4_0_qtensor(vec![0.02; n_ple * n_embd], &[n_ple, n_embd])));
            owned_tensors.push((format!("{p}.proj.weight"), make_q4_0_qtensor(vec![0.02; n_embd * n_ple], &[n_embd, n_ple])));
            owned_tensors.push((format!("{p}.post_norm.weight"), make_f32_qtensor(vec![1.0; n_embd], &[n_embd])));
            owned_tensors.push((format!("{p}.layer_output_scale.weight"), make_f32_qtensor(vec![1.0], &[1])));
        }

        let arch = gguf_file::Value::String("gemma4".into());
        let bc = gguf_file::Value::U32(n_layers as u32);
        let el = gguf_file::Value::U32(n_embd as u32);
        let ple_dim = gguf_file::Value::U32(n_ple as u32);
        let hc = gguf_file::Value::U32(n_head as u32);
        let hck = gguf_file::Value::U32(n_head_kv as u32);
        let kl = gguf_file::Value::U32(key_full as u32);
        let kls = gguf_file::Value::U32(key_swa as u32);
        let sw = gguf_file::Value::U32(512);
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
        let tensor_refs: Vec<(&str, &QTensor)> =
            owned_tensors.iter().map(|(n, t)| (n.as_str(), t)).collect();

        let (_guard, mut f) = TempTestFile::create("synth_model");
        gguf_file::write(&mut f, &metadata, &tensor_refs).unwrap();
        f.flush().unwrap();

        // SAFETY: Read-only mmap over freshly written synthetic GGUF test file.
        let mmap = Arc::new(unsafe { Mmap::map(&f).unwrap() });
        let mut cursor = Cursor::new(&mmap[..]);
        let ct = gguf_file::Content::read(&mut cursor).unwrap();
        let mut model = ModelWeights::from_gguf(mmap.clone(), &ct, &mut cursor, &Device::Cpu).unwrap();

        // Prefill 3 tokens at pos=0, then decode 1 token at pos=3
        let prompt = Tensor::new(&[1u32, 2, 3], &Device::Cpu).unwrap().unsqueeze(0).unwrap();
        let logits1 = model.forward(&prompt, 0).unwrap();
        assert_eq!(logits1.dims(), &[1, vocab]);

        let next = Tensor::new(&[4u32], &Device::Cpu).unwrap().unsqueeze(0).unwrap();
        let logits2 = model.forward(&next, 3).unwrap();
        assert_eq!(logits2.dims(), &[1, vocab]);

        // Verify softcapping bounds (-30.0..=30.0) and finite values
        let vals = logits2.squeeze(0).unwrap().to_vec1::<f32>().unwrap();
        assert!(vals.iter().all(|v| v.is_finite() && v.abs() <= 30.0001));
    }

    #[test]
    fn profile_real_gemma4_e2b_decode_if_present() {
        if std::env::var("SVC0_RUN_GEMMA4_TEST").as_deref() != Ok("1") {
            return;
        }
        let path = std::env::var_os("SVC0_MODEL_PATH")
            .map(PathBuf::from)
            .unwrap_or_else(|| {
                PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                    .join("../../artifacts/models/gemma4/model.gguf")
            });
        if !path.exists() {
            return;
        }
        let harness = crate::GemmaLlmHarness::load_from_path(&path).expect("load Gemma 4 E2B");
        let info = crate::LlmConstrainedEngine::model_info(&harness);
        eprintln!("Gemma 4 E2B loaded: {info:?}");
        for p in ["how much memory is free?", "show network interfaces"] {
            let res = crate::LlmConstrainedEngine::infer_tool(&harness, p, &[]).expect("infer");
            eprintln!("Gemma 4 E2B `{p}` -> {} ({} tok, {}ms, {:.2} tok/s)", res.raw_json, res.generated_tokens, res.elapsed_ms, res.tokens_per_sec);
        }
    }
}

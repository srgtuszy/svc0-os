//! Parallel 2-core linear algebra, pre-allocated KV cache, RoPE tables, and GQA attention
//! shared by the `Gemma 3` and `Gemma 4` zero-allocation engines.

use crate::gguf::MmapMatrix;
use crate::pool::TwoCorePool;
use crate::simd::{
    axpy_f32, dot_f32, fused_geglu_rows_slice, masked_argmax_rows_slice, matvec_rows_slice,
    matvec_single_row, Q8Block,
};

/// Disjoint mutable split helper so 2 threads can write non-overlapping halves of `dst`
/// without `Mutex` overhead.
#[derive(Copy, Clone)]
struct SendMutPtr(*mut f32);

// SAFETY: `par_range` assigns strictly disjoint `[0..mid)` and `[mid..total)` sub-ranges to
// thread 0 and thread 1, synchronized with `Release`/`Acquire` barriers before returning.
unsafe impl Send for SendMutPtr {}
// SAFETY: Same disjoint non-overlapping index invariant across threads 0 and 1.
unsafe impl Sync for SendMutPtr {}

impl SendMutPtr {
    // SAFETY: Caller must guarantee `[start..end)` is disjoint from any concurrent writer and within `len`.
    #[inline]
    unsafe fn subslice(self, start: usize, end: usize) -> &'static mut [f32] {
        std::slice::from_raw_parts_mut(self.0.add(start), end - start)
    }
}

/// Parallel matrix-vector multiply (`y = W * x`) across up to 2 `SCHED_IDLE` cores.
#[inline]
pub fn par_matvec(
    pool: &TwoCorePool,
    mat: &MmapMatrix,
    x_f32: &[f32],
    x_q8: &[Q8Block],
    dst: &mut [f32],
) {
    let rows = mat.rows();
    debug_assert_eq!(dst.len(), rows);
    let ptr = SendMutPtr(dst.as_mut_ptr());
    pool.par_range(rows, 4, 64, |_tid, r0, r1| {
        // SAFETY: `[r0..r1)` is disjoint across thread 0 (`[0..mid)`) and thread 1 (`[mid..rows)`), and `r1 <= dst.len()`.
        let out_sub = unsafe { ptr.subslice(r0, r1) };
        matvec_rows_slice(mat, x_f32, x_q8, r0, r1, out_sub);
    });
}

/// Parallel batched matrix-matrix multiply (`Y[s, :] = W * X[s, :]` for `s in 0..seq_len`).
/// Shares loaded weight rows across `seq_len` positions when `seq_len > 1` by splitting
/// output rows `[0..rows)` across the 2 cores so each core streams its half of `W` from `mmap`.
pub fn par_matmul_batch(
    pool: &TwoCorePool,
    mat: &MmapMatrix,
    x_f32_batch: &[f32],
    x_q8_batch: &[Q8Block],
    seq_len: usize,
    dst_batch: &mut [f32],
) {
    let rows = mat.rows();
    let cols = mat.cols();
    let nb = cols / 32;
    debug_assert_eq!(x_f32_batch.len(), seq_len * cols);
    debug_assert_eq!(dst_batch.len(), seq_len * rows);
    if seq_len == 1 {
        par_matvec(pool, mat, x_f32_batch, x_q8_batch, dst_batch);
        return;
    }

    let ptr = SendMutPtr(dst_batch.as_mut_ptr());
    // Split across output `rows` in L1D-resident 8-row micro-tiles (~7–13 KiB < 32 KiB Zen 4 / 64 KiB Cortex-A76 L1D)
    // so each weight tile is streamed from DRAM/page-cache ONCE across all `seq_len` prefill tokens.
    pool.par_range(rows, 4, 32, |_tid, r_start, r_end| {
        const ROW_TILE: usize = 8;
        let mut rt = r_start;
        while rt < r_end {
            let rt_end = (rt + ROW_TILE).min(r_end);
            for s in 0..seq_len {
                let xf = &x_f32_batch[s * cols..(s + 1) * cols];
                let xq = if x_q8_batch.is_empty() {
                    &[]
                } else {
                    &x_q8_batch[s * nb..(s + 1) * nb]
                };
                // SAFETY: Each thread owns exclusive columns `[rt..rt_end)` within every token row `s * rows + [rt..rt_end)`.
                let out_sub = unsafe { ptr.subslice(s * rows + rt, s * rows + rt_end) };
                matvec_rows_slice(mat, xf, xq, rt, rt_end, out_sub);
            }
            rt = rt_end;
        }
    });
}

/// Parallel fused GeGLU (`dst[s, r] = gelu_tanh(gate[r] . x[s]) * (up[r] . x[s])`) across 2 cores.
pub fn par_fused_geglu_batch(
    pool: &TwoCorePool,
    gate: &MmapMatrix,
    up: &MmapMatrix,
    x_f32_batch: &[f32],
    x_q8_batch: &[Q8Block],
    seq_len: usize,
    dst_batch: &mut [f32],
) {
    let rows = gate.rows();
    let cols = gate.cols();
    let nb = cols / 32;
    debug_assert_eq!(dst_batch.len(), seq_len * rows);
    let ptr = SendMutPtr(dst_batch.as_mut_ptr());

    if seq_len == 1 {
        pool.par_range(rows, 4, 64, |_tid, r0, r1| {
            // SAFETY: `[r0..r1)` is disjoint across threads 0 and 1 and within `dst_batch.len()`.
            let out_sub = unsafe { ptr.subslice(r0, r1) };
            fused_geglu_rows_slice(gate, up, x_f32_batch, x_q8_batch, r0, r1, out_sub);
        });
        return;
    }

    pool.par_range(rows, 4, 32, |_tid, r_start, r_end| {
        // 4 gate rows + 4 up rows (~7–13 KiB) stay 100% L1D-resident across all `seq_len` tokens.
        const ROW_TILE: usize = 4;
        let mut rt = r_start;
        while rt < r_end {
            let rt_end = (rt + ROW_TILE).min(r_end);
            for s in 0..seq_len {
                let xf = &x_f32_batch[s * cols..(s + 1) * cols];
                let xq = if x_q8_batch.is_empty() {
                    &[]
                } else {
                    &x_q8_batch[s * nb..(s + 1) * nb]
                };
                // SAFETY: Each thread owns exclusive columns `[rt..rt_end)` within every row `s`.
                let out_sub = unsafe { ptr.subslice(s * rows + rt, s * rows + rt_end) };
                fused_geglu_rows_slice(gate, up, xf, xq, rt, rt_end, out_sub);
            }
            rt = rt_end;
        }
    });
}

/// Parallel `lm_head` subset dot products (`allowed_ids`).
pub fn par_lm_head_subset(
    pool: &TwoCorePool,
    head: &MmapMatrix,
    x_f32: &[f32],
    x_q8: &[Q8Block],
    allowed_ids: &[u32],
    softcap: Option<f32>,
    out_pairs: &mut Vec<(u32, f32)>,
) {
    out_pairs.clear();
    let vocab = head.rows();
    if allowed_ids.len() < 128 || pool.num_threads() < 2 {
        out_pairs.reserve(allowed_ids.len());
        for &tok_id in allowed_ids {
            let idx = tok_id as usize;
            if idx >= vocab {
                continue;
            }
            let mut v = matvec_single_row(head, idx, x_f32, x_q8);
            if let Some(sc) = softcap {
                v = (v / sc).tanh() * sc;
            }
            out_pairs.push((tok_id, v));
        }
        return;
    }

    out_pairs.resize(allowed_ids.len(), (0, f32::NEG_INFINITY));
    let out_addr = out_pairs.as_mut_ptr() as usize;
    pool.par_range(allowed_ids.len(), 1, 128, |_tid, i0, i1| {
        // SAFETY: `[i0..i1)` is disjoint across threads 0 and 1 and within `out_pairs.len()`.
        let sub = unsafe {
            std::slice::from_raw_parts_mut((out_addr as *mut (u32, f32)).add(i0), i1 - i0)
        };
        for (slot, &tok_id) in sub.iter_mut().zip(&allowed_ids[i0..i1]) {
            let idx = tok_id as usize;
            if idx >= vocab {
                *slot = (tok_id, f32::NEG_INFINITY);
                continue;
            }
            let mut v = matvec_single_row(head, idx, x_f32, x_q8);
            if let Some(sc) = softcap {
                v = (v / sc).tanh() * sc;
            }
            *slot = (tok_id, v);
        }
    });
}

/// Parallel 2-core masked argmax over the full vocabulary (`262,144` rows) without
/// allocating a 1 MiB float vector or evaluating `tanh` softcap on non-winning logits.
pub fn par_lm_head_masked_argmax(
    pool: &TwoCorePool,
    head: &MmapMatrix,
    x_f32: &[f32],
    x_q8: &[Q8Block],
    allowed_mask: &[bool],
) -> Option<u32> {
    let vocab = head.rows();
    if pool.num_threads() < 2 {
        return masked_argmax_rows_slice(head, x_f32, x_q8, allowed_mask, 0, vocab).0;
    }

    let mut partials = [(None::<u32>, f32::NEG_INFINITY); 2];
    let p_addr = partials.as_mut_ptr() as usize;
    pool.par_range(vocab, 4, 256, |tid, r0, r1| {
        let best = masked_argmax_rows_slice(head, x_f32, x_q8, allowed_mask, r0, r1);
        // SAFETY: `tid` is strictly `0` or `1`, indexing distinct elements of `partials`.
        unsafe {
            *(p_addr as *mut (Option<u32>, f32)).add(tid) = best;
        }
    });

    match (partials[0], partials[1]) {
        ((Some(i0), v0), (Some(i1), v1)) => {
            // Tie-break toward lower token index (`>`, matching sequential scan).
            if v1 > v0 {
                Some(i1)
            } else {
                Some(i0)
            }
        }
        ((Some(i0), _), (None, _)) => Some(i0),
        ((None, _), (Some(i1), _)) => Some(i1),
        _ => None,
    }
}

/// Precomputed rotary `(cos, sin)` table (`[max_pos, head_dim / 2]`), grown dynamically if needed.
#[derive(Debug, Clone)]
pub struct RopeTable {
    head_dim: usize,
    rope_base: f32,
    freq_factors: Option<Vec<f32>>,
    inv_freq: Vec<f32>,
    cos: Vec<f32>,
    sin: Vec<f32>,
    cached_positions: usize,
}

impl RopeTable {
    pub fn new(
        head_dim: usize,
        rope_base: f32,
        freq_factors: Option<Vec<f32>>,
        initial_max_pos: usize,
    ) -> Self {
        let half = head_dim / 2;
        let mut inv_freq = Vec::with_capacity(half);
        for i in 0..half {
            let base_theta = 1.0f32 / rope_base.powf((2 * i) as f32 / head_dim as f32);
            let scaled = match &freq_factors {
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
        let mut tbl = Self {
            head_dim,
            rope_base,
            freq_factors,
            inv_freq,
            cos: Vec::new(),
            sin: Vec::new(),
            cached_positions: 0,
        };
        tbl.ensure_pos(initial_max_pos);
        tbl
    }

    pub fn ensure_pos(&mut self, needed_end_pos: usize) {
        if needed_end_pos <= self.cached_positions {
            return;
        }
        let new_max = needed_end_pos.next_power_of_two().max(512);
        let half = self.head_dim / 2;
        self.cos.reserve(new_max * half - self.cos.len());
        self.sin.reserve(new_max * half - self.sin.len());
        for pos in self.cached_positions..new_max {
            let p = pos as f32;
            for &theta in &self.inv_freq {
                let angle = p * theta;
                self.cos.push(angle.cos());
                self.sin.push(angle.sin());
            }
        }
        let _ = (self.rope_base, &self.freq_factors);
        self.cached_positions = new_max;
    }

    #[inline]
    pub fn cos_sin_at(&self, pos: usize) -> (&[f32], &[f32]) {
        let half = self.head_dim / 2;
        let start = pos * half;
        (&self.cos[start..start + half], &self.sin[start..start + half])
    }
}

/// Contiguous pre-allocated per-layer KV cache (`[capacity, kv_stride]` where `kv_stride = n_kv_head * head_dim`)
/// enabling zero-allocation in-place writes during decode (`O(kv_stride)` memcpy, zero `Tensor::cat`!)
/// and `O(1)` zero-copy system/rolling prefix rewinding via integer cursor reset.
#[derive(Debug, Clone)]
pub struct LayerKvCache {
    pub k: Vec<f32>,
    pub v: Vec<f32>,
    pub kv_stride: usize,
    pub capacity: usize,
}

impl LayerKvCache {
    pub fn with_capacity(kv_stride: usize, capacity: usize) -> Self {
        Self {
            k: vec![0.0f32; capacity * kv_stride],
            v: vec![0.0f32; capacity * kv_stride],
            kv_stride,
            capacity,
        }
    }

    #[inline]
    pub fn ensure_capacity(&mut self, needed_pos: usize) {
        if needed_pos <= self.capacity {
            return;
        }
        let new_cap = needed_pos.next_power_of_two().max(512);
        self.k.resize(new_cap * self.kv_stride, 0.0);
        self.v.resize(new_cap * self.kv_stride, 0.0);
        self.capacity = new_cap;
    }

    #[inline]
    pub fn write_pos(&mut self, pos: usize, k_src: &[f32], v_src: &[f32]) {
        let off = pos * self.kv_stride;
        self.k[off..off + self.kv_stride].copy_from_slice(k_src);
        self.v[off..off + self.kv_stride].copy_from_slice(v_src);
    }
}

/// Zero-allocation causal + sliding-window GQA attention over flat `LayerKvCache`.
///
/// Only iterates over the unmasked window `[win_start..=q_abs]`, skipping masked SWA history
/// completely (`0` mask allocations, `2.4x+` speedup when `q_abs > sliding_window`).
#[allow(clippy::too_many_arguments)]
pub fn gqa_attention_into(
    q_seq: &[f32],
    kv: &LayerKvCache,
    start_pos: usize,
    seq_len: usize,
    n_head: usize,
    n_kv_head: usize,
    head_dim: usize,
    scale: f32,
    sliding_window: Option<usize>,
    scores_scratch: &mut [f32],
    attn_out: &mut [f32],
) {
    let q_stride = n_head * head_dim;
    let kv_stride = n_kv_head * head_dim;
    let n_rep = n_head / n_kv_head;
    debug_assert_eq!(q_seq.len(), seq_len * q_stride);
    debug_assert_eq!(attn_out.len(), seq_len * q_stride);

    for s in 0..seq_len {
        let q_abs = start_pos + s;
        let win_start = match sliding_window {
            Some(w) if q_abs >= w => q_abs - w + 1,
            _ => 0,
        };
        let win_len = q_abs - win_start + 1;
        let scores = &mut scores_scratch[..win_len];
        let q_tok = &q_seq[s * q_stride..(s + 1) * q_stride];
        let out_tok = &mut attn_out[s * q_stride..(s + 1) * q_stride];

        for h in 0..n_head {
            let kv_h = h / n_rep;
            let q_h = &q_tok[h * head_dim..(h + 1) * head_dim];
            let out_h = &mut out_tok[h * head_dim..(h + 1) * head_dim];

            for (idx, j) in (win_start..=q_abs).enumerate() {
                let k_off = j * kv_stride + kv_h * head_dim;
                let k_j = &kv.k[k_off..k_off + head_dim];
                scores[idx] = dot_f32(q_h, k_j) * scale;
            }

            crate::simd::softmax_inplace(scores);
            out_h.fill(0.0);
            for (idx, j) in (win_start..=q_abs).enumerate() {
                let prob = scores[idx];
                if prob == 0.0 {
                    continue;
                }
                let v_off = j * kv_stride + kv_h * head_dim;
                let v_j = &kv.v[v_off..v_off + head_dim];
                axpy_f32(prob, v_j, out_h);
            }
        }
    }
}

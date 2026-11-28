//! Hardware-accelerated pure-Rust SIMD microkernels (`AVX2+FMA+F16C` on `x86_64`,
//! `NEON+SDOT` on `aarch64`, plus bit-verified safe scalar fallbacks).
//!
//! Zero heap allocations occur inside any function in this module.

use crate::gguf::{MmapMatrix, QuantType};
use half::{bf16, f16};

/// Pre-quantized 32-element `Q8_0` activation block with pre-converted `f32` scale
/// (`f16::from_f32(amax / 127.0).to_f32()`, matching GGML `BlockQ8_0` to 0 ULPs)
/// and precomputed signed sum `bsum = sum(qs[0..32])` for fast `Q4_0` zero-point correction.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Q8Block {
    pub qs: [i8; 32],
    pub d: f32,
    pub bsum: i32,
}

impl Default for Q8Block {
    fn default() -> Self {
        Self::zero()
    }
}

impl Q8Block {
    #[inline]
    pub const fn zero() -> Self {
        Self {
            qs: [0i8; 32],
            d: 0.0,
            bsum: 0,
        }
    }
}

/// Quantize a contiguous `f32` row (`len` divisible by 32) into `Q8Block`s.
#[inline]
pub fn quantize_row_q8(src: &[f32], dst: &mut [Q8Block]) {
    debug_assert_eq!(src.len(), dst.len() * 32);
    for (chunk, out) in src.chunks_exact(32).zip(dst.iter_mut()) {
        let mut amax = 0.0f32;
        for &v in chunk {
            let a = v.abs();
            if a > amax {
                amax = a;
            }
        }
        if amax == 0.0 {
            *out = Q8Block::zero();
            continue;
        }
        let d_raw = amax / 127.0;
        let id = 1.0 / d_raw;
        let d = f16::from_f32(d_raw).to_f32();
        let mut bsum = 0i32;
        for j in 0..32 {
            let q = (chunk[j] * id).round().clamp(-127.0, 127.0) as i8;
            out.qs[j] = q;
            bsum += q as i32;
        }
        out.d = d;
        out.bsum = bsum;
    }
}

/// Fused GGUF `RmsNorm` (`rms_norm(x, eps) * weight`) + immediate `Q8Block` quantization.
#[inline]
pub fn rms_norm_and_quantize_q8(
    x: &[f32],
    weight: &[f32],
    eps: f32,
    normed_out: &mut [f32],
    q8_out: &mut [Q8Block],
) {
    rms_norm_into(x, weight, eps, normed_out);
    quantize_row_q8(normed_out, q8_out);
}

/// GGUF `RmsNorm`: `out[i] = (x[i] / sqrt(mean(x^2) + eps)) * weight[i]`.
#[inline]
pub fn rms_norm_into(x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) {
    debug_assert_eq!(x.len(), weight.len());
    debug_assert_eq!(x.len(), out.len());
    let n = x.len();
    let sum_sq = sum_squares_f32(x);
    let inv_rms = 1.0f32 / ((sum_sq / (n as f32)) + eps).sqrt();
    for i in 0..n {
        out[i] = (x[i] * inv_rms) * weight[i];
    }
}

/// In-place GGUF `RmsNorm` over contiguous heads (`[n_heads, head_dim]`).
#[inline]
pub fn rms_norm_heads_inplace(buf: &mut [f32], weight: &[f32], eps: f32) {
    let hd = weight.len();
    for head in buf.chunks_exact_mut(hd) {
        let sum_sq = sum_squares_f32(head);
        let inv_rms = 1.0f32 / ((sum_sq / (hd as f32)) + eps).sqrt();
        for i in 0..hd {
            head[i] = (head[i] * inv_rms) * weight[i];
        }
    }
}

/// Unweighted in-place `RmsNorm` used on `V` heads in Gemma 4 (`out = x / sqrt(mean(x^2) + eps)`).
#[inline]
pub fn rms_norm_unweighted_heads_inplace(buf: &mut [f32], head_dim: usize, eps: f32) {
    for head in buf.chunks_exact_mut(head_dim) {
        let sum_sq = sum_squares_f32(head);
        let inv_rms = 1.0f32 / ((sum_sq / (head_dim as f32)) + eps).sqrt();
        for v in head.iter_mut() {
            *v *= inv_rms;
        }
    }
}

/// Apply half-split NeoX rotary embedding (`candle_nn::rotary_emb::rope` convention) in-place
/// across `buf` (`[n_heads, head_dim]`) using `cos` and `sin` (`[head_dim / 2]`).
#[inline]
pub fn apply_rope_heads_inplace(buf: &mut [f32], head_dim: usize, cos: &[f32], sin: &[f32]) {
    let half = head_dim / 2;
    debug_assert_eq!(cos.len(), half);
    debug_assert_eq!(sin.len(), half);
    for head in buf.chunks_exact_mut(head_dim) {
        let (lo, hi) = head.split_at_mut(half);
        for i in 0..half {
            let x1 = lo[i];
            let x2 = hi[i];
            let c = cos[i];
            let s = sin[i];
            lo[i] = x1 * c - x2 * s;
            hi[i] = x2 * c + x1 * s;
        }
    }
}

/// PyTorch-tanh GELU (`0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))`),
/// matching `candle_core::Tensor::gelu()` across Gemma 3 and Gemma 4 GeGLU layers.
#[inline(always)]
pub fn gelu_tanh(x: f32) -> f32 {
    const SQRT_2_OVER_PI: f32 = 0.797_884_6;
    const COEF: f32 = 0.044_715;
    let inner = SQRT_2_OVER_PI * (x + COEF * x * x * x);
    if inner >= 9.5 {
        x
    } else if inner <= -9.5 {
        0.0
    } else {
        0.5 * x * (1.0 + inner.tanh())
    }
}

/// Numerically stable in-place softmax over `scores`.
#[inline]
pub fn softmax_inplace(scores: &mut [f32]) {
    if scores.is_empty() {
        return;
    }
    let mut max_v = f32::NEG_INFINITY;
    for &s in scores.iter() {
        if s > max_v {
            max_v = s;
        }
    }
    let mut sum = 0.0f32;
    for s in scores.iter_mut() {
        let e = (*s - max_v).exp();
        *s = e;
        sum += e;
    }
    let inv = 1.0f32 / sum;
    for s in scores.iter_mut() {
        *s *= inv;
    }
}

#[inline]
pub fn sum_squares_f32(xs: &[f32]) -> f32 {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
    {
        // SAFETY: `avx2` and `fma` are compile-time enabled; slice bounds checked via `len`.
        return unsafe { x86_avx2::sum_squares_avx2(xs) };
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        // SAFETY: `neon` is baseline on aarch64; slice bounds checked via `len`.
        return unsafe { arm_neon::sum_squares_neon(xs) };
    }
    #[allow(unreachable_code)]
    {
        let mut s0 = 0.0f32;
        let mut s1 = 0.0f32;
        let mut s2 = 0.0f32;
        let mut s3 = 0.0f32;
        let mut chunks = xs.chunks_exact(4);
        for c in &mut chunks {
            s0 += c[0] * c[0];
            s1 += c[1] * c[1];
            s2 += c[2] * c[2];
            s3 += c[3] * c[3];
        }
        let mut rem = (s0 + s1) + (s2 + s3);
        for &v in chunks.remainder() {
            rem += v * v;
        }
        rem
    }
}

#[inline]
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
    {
        // SAFETY: `avx2` and `fma` are compile-time enabled; `a.len() == b.len()` enforced below.
        return unsafe { x86_avx2::dot_f32_avx2(a, b) };
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        // SAFETY: `neon` is baseline on aarch64; `a.len() == b.len()` enforced below.
        return unsafe { arm_neon::dot_f32_neon(a, b) };
    }
    #[allow(unreachable_code)]
    dot_f32_scalar(a, b)
}

#[inline]
pub fn axpy_f32(alpha: f32, x: &[f32], y: &mut [f32]) {
    debug_assert_eq!(x.len(), y.len());
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
    {
        // SAFETY: `avx2` and `fma` are compile-time enabled; slice lengths verified inside.
        unsafe { x86_avx2::axpy_f32_avx2(alpha, x, y) };
        return;
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        // SAFETY: `neon` is baseline on aarch64; slice lengths verified inside.
        unsafe { arm_neon::axpy_f32_neon(alpha, x, y) };
        return;
    }
    #[allow(unreachable_code)]
    {
        for (yi, &xi) in y.iter_mut().zip(x.iter()) {
            *yi += alpha * xi;
        }
    }
}

/// Compute `out[row - row_start] = dot(W[row], x)` for `row in row_start..row_end`
/// using 4-row register-blocked SIMD microkernels.
pub fn matvec_rows_slice(
    mat: &MmapMatrix,
    x_f32: &[f32],
    x_q8: &[Q8Block],
    row_start: usize,
    row_end: usize,
    dst: &mut [f32],
) {
    debug_assert_eq!(dst.len(), row_end - row_start);
    debug_assert_eq!(x_f32.len(), mat.cols());
    let row_bytes = mat.row_bytes();
    let all = mat.as_bytes();

    match mat.dtype() {
        QuantType::Q4_0 => {
            let nb = mat.cols() / 32;
            debug_assert_eq!(x_q8.len(), nb);
            let mut r = row_start;
            while r + 4 <= row_end {
                let r0 = &all[r * row_bytes..(r + 1) * row_bytes];
                let r1 = &all[(r + 1) * row_bytes..(r + 2) * row_bytes];
                let r2 = &all[(r + 2) * row_bytes..(r + 3) * row_bytes];
                let r3 = &all[(r + 3) * row_bytes..(r + 4) * row_bytes];
                let d4 = vec_dot_q4_0_q8_4rows(r0, r1, r2, r3, x_q8);
                let idx = r - row_start;
                dst[idx..idx + 4].copy_from_slice(&d4);
                r += 4;
            }
            while r < row_end {
                let row = &all[r * row_bytes..(r + 1) * row_bytes];
                dst[r - row_start] = vec_dot_q4_0_q8_1row(row, x_q8);
                r += 1;
            }
        }
        QuantType::Q8_0 => {
            let nb = mat.cols() / 32;
            debug_assert_eq!(x_q8.len(), nb);
            let mut r = row_start;
            while r + 4 <= row_end {
                let r0 = &all[r * row_bytes..(r + 1) * row_bytes];
                let r1 = &all[(r + 1) * row_bytes..(r + 2) * row_bytes];
                let r2 = &all[(r + 2) * row_bytes..(r + 3) * row_bytes];
                let r3 = &all[(r + 3) * row_bytes..(r + 4) * row_bytes];
                let d4 = vec_dot_q8_0_q8_4rows(r0, r1, r2, r3, x_q8);
                let idx = r - row_start;
                dst[idx..idx + 4].copy_from_slice(&d4);
                r += 4;
            }
            while r < row_end {
                let row = &all[r * row_bytes..(r + 1) * row_bytes];
                dst[r - row_start] = vec_dot_q8_0_q8_1row(row, x_q8);
                r += 1;
            }
        }
        QuantType::BF16 => {
            let mut r = row_start;
            while r + 4 <= row_end {
                let r0 = &all[r * row_bytes..(r + 1) * row_bytes];
                let r1 = &all[(r + 1) * row_bytes..(r + 2) * row_bytes];
                let r2 = &all[(r + 2) * row_bytes..(r + 3) * row_bytes];
                let r3 = &all[(r + 3) * row_bytes..(r + 4) * row_bytes];
                let d4 = vec_dot_bf16_f32_4rows(r0, r1, r2, r3, x_f32);
                let idx = r - row_start;
                dst[idx..idx + 4].copy_from_slice(&d4);
                r += 4;
            }
            while r < row_end {
                let row = &all[r * row_bytes..(r + 1) * row_bytes];
                dst[r - row_start] = vec_dot_bf16_f32_1row(row, x_f32);
                r += 1;
            }
        }
        QuantType::F16 => {
            for r in row_start..row_end {
                let row = &all[r * row_bytes..(r + 1) * row_bytes];
                dst[r - row_start] = vec_dot_f16_f32_scalar(row, x_f32);
            }
        }
        QuantType::F32 => {
            for r in row_start..row_end {
                let row = &all[r * row_bytes..(r + 1) * row_bytes];
                dst[r - row_start] = vec_dot_f32_bytes(row, x_f32);
            }
        }
        QuantType::Unsupported(_) => {
            dst.fill(0.0);
        }
    }
}

/// Fused GeGLU row range: `dst[i] = gelu_tanh(dot(gate[r], x)) * dot(up[r], x)`
/// without materializing separate `gate` and `up` intermediate vectors.
pub fn fused_geglu_rows_slice(
    gate: &MmapMatrix,
    up: &MmapMatrix,
    x_f32: &[f32],
    x_q8: &[Q8Block],
    row_start: usize,
    row_end: usize,
    dst: &mut [f32],
) {
    debug_assert_eq!(dst.len(), row_end - row_start);
    debug_assert_eq!(gate.dtype(), up.dtype());
    debug_assert_eq!(gate.cols(), up.cols());
    let rb = gate.row_bytes();
    let g_all = gate.as_bytes();
    let u_all = up.as_bytes();

    match gate.dtype() {
        QuantType::Q4_0 => {
            let mut r = row_start;
            while r + 4 <= row_end {
                let g4 = vec_dot_q4_0_q8_4rows(
                    &g_all[r * rb..(r + 1) * rb],
                    &g_all[(r + 1) * rb..(r + 2) * rb],
                    &g_all[(r + 2) * rb..(r + 3) * rb],
                    &g_all[(r + 3) * rb..(r + 4) * rb],
                    x_q8,
                );
                let u4 = vec_dot_q4_0_q8_4rows(
                    &u_all[r * rb..(r + 1) * rb],
                    &u_all[(r + 1) * rb..(r + 2) * rb],
                    &u_all[(r + 2) * rb..(r + 3) * rb],
                    &u_all[(r + 3) * rb..(r + 4) * rb],
                    x_q8,
                );
                let idx = r - row_start;
                for k in 0..4 {
                    dst[idx + k] = gelu_tanh(g4[k]) * u4[k];
                }
                r += 4;
            }
            while r < row_end {
                let gv = vec_dot_q4_0_q8_1row(&g_all[r * rb..(r + 1) * rb], x_q8);
                let uv = vec_dot_q4_0_q8_1row(&u_all[r * rb..(r + 1) * rb], x_q8);
                dst[r - row_start] = gelu_tanh(gv) * uv;
                r += 1;
            }
        }
        QuantType::Q8_0 => {
            let mut r = row_start;
            while r + 4 <= row_end {
                let g4 = vec_dot_q8_0_q8_4rows(
                    &g_all[r * rb..(r + 1) * rb],
                    &g_all[(r + 1) * rb..(r + 2) * rb],
                    &g_all[(r + 2) * rb..(r + 3) * rb],
                    &g_all[(r + 3) * rb..(r + 4) * rb],
                    x_q8,
                );
                let u4 = vec_dot_q8_0_q8_4rows(
                    &u_all[r * rb..(r + 1) * rb],
                    &u_all[(r + 1) * rb..(r + 2) * rb],
                    &u_all[(r + 2) * rb..(r + 3) * rb],
                    &u_all[(r + 3) * rb..(r + 4) * rb],
                    x_q8,
                );
                let idx = r - row_start;
                for k in 0..4 {
                    dst[idx + k] = gelu_tanh(g4[k]) * u4[k];
                }
                r += 4;
            }
            while r < row_end {
                let gv = vec_dot_q8_0_q8_1row(&g_all[r * rb..(r + 1) * rb], x_q8);
                let uv = vec_dot_q8_0_q8_1row(&u_all[r * rb..(r + 1) * rb], x_q8);
                dst[r - row_start] = gelu_tanh(gv) * uv;
                r += 1;
            }
        }
        _ => {
            let mut g_tmp = [0.0f32; 1];
            let mut u_tmp = [0.0f32; 1];
            for r in row_start..row_end {
                matvec_rows_slice(gate, x_f32, x_q8, r, r + 1, &mut g_tmp);
                matvec_rows_slice(up, x_f32, x_q8, r, r + 1, &mut u_tmp);
                dst[r - row_start] = gelu_tanh(g_tmp[0]) * u_tmp[0];
            }
        }
    }
}

/// Single-row dot product for `lm_head` subset evaluation (`allowed_ids`).
#[inline]
pub fn matvec_single_row(mat: &MmapMatrix, row: usize, x_f32: &[f32], x_q8: &[Q8Block]) -> f32 {
    let raw = mat.row_slice(row);
    match mat.dtype() {
        QuantType::Q4_0 => vec_dot_q4_0_q8_1row(raw, x_q8),
        QuantType::Q8_0 => vec_dot_q8_0_q8_1row(raw, x_q8),
        QuantType::BF16 => vec_dot_bf16_f32_1row(raw, x_f32),
        QuantType::F16 => vec_dot_f16_f32_scalar(raw, x_f32),
        QuantType::F32 => vec_dot_f32_bytes(raw, x_f32),
        QuantType::Unsupported(_) => 0.0,
    }
}

/// Compute local `(best_id, best_raw_dot)` over `row_start..row_end` where `allowed_mask[r]` is true,
/// avoiding writing 262,144 floats to memory or running 262,144 monotonic `tanh` softcaps!
pub fn masked_argmax_rows_slice(
    mat: &MmapMatrix,
    x_f32: &[f32],
    x_q8: &[Q8Block],
    allowed_mask: &[bool],
    row_start: usize,
    row_end: usize,
) -> (Option<u32>, f32) {
    let mut best_id: Option<u32> = None;
    let mut best_val = f32::NEG_INFINITY;
    let rb = mat.row_bytes();
    let all = mat.as_bytes();

    let mut update = |r: usize, val: f32| {
        if allowed_mask.get(r).copied().unwrap_or(false) && val.is_finite() && val > best_val {
            best_val = val;
            best_id = Some(r as u32);
        }
    };

    match mat.dtype() {
        QuantType::Q8_0 => {
            let mut r = row_start;
            while r + 4 <= row_end {
                let m0 = allowed_mask.get(r).copied().unwrap_or(false);
                let m1 = allowed_mask.get(r + 1).copied().unwrap_or(false);
                let m2 = allowed_mask.get(r + 2).copied().unwrap_or(false);
                let m3 = allowed_mask.get(r + 3).copied().unwrap_or(false);
                if m0 || m1 || m2 || m3 {
                    let d4 = vec_dot_q8_0_q8_4rows(
                        &all[r * rb..(r + 1) * rb],
                        &all[(r + 1) * rb..(r + 2) * rb],
                        &all[(r + 2) * rb..(r + 3) * rb],
                        &all[(r + 3) * rb..(r + 4) * rb],
                        x_q8,
                    );
                    for k in 0..4 {
                        update(r + k, d4[k]);
                    }
                }
                r += 4;
            }
            while r < row_end {
                if allowed_mask.get(r).copied().unwrap_or(false) {
                    update(r, vec_dot_q8_0_q8_1row(&all[r * rb..(r + 1) * rb], x_q8));
                }
                r += 1;
            }
        }
        QuantType::Q4_0 => {
            let mut r = row_start;
            while r + 4 <= row_end {
                let m0 = allowed_mask.get(r).copied().unwrap_or(false);
                let m1 = allowed_mask.get(r + 1).copied().unwrap_or(false);
                let m2 = allowed_mask.get(r + 2).copied().unwrap_or(false);
                let m3 = allowed_mask.get(r + 3).copied().unwrap_or(false);
                if m0 || m1 || m2 || m3 {
                    let d4 = vec_dot_q4_0_q8_4rows(
                        &all[r * rb..(r + 1) * rb],
                        &all[(r + 1) * rb..(r + 2) * rb],
                        &all[(r + 2) * rb..(r + 3) * rb],
                        &all[(r + 3) * rb..(r + 4) * rb],
                        x_q8,
                    );
                    for k in 0..4 {
                        update(r + k, d4[k]);
                    }
                }
                r += 4;
            }
            while r < row_end {
                if allowed_mask.get(r).copied().unwrap_or(false) {
                    update(r, vec_dot_q4_0_q8_1row(&all[r * rb..(r + 1) * rb], x_q8));
                }
                r += 1;
            }
        }
        _ => {
            for r in row_start..row_end {
                if allowed_mask.get(r).copied().unwrap_or(false) {
                    update(r, matvec_single_row(mat, r, x_f32, x_q8));
                }
            }
        }
    }

    (best_id, best_val)
}

// ---------------------------------------------------------------------------
// Dispatch Wrappers + Portable Safe Scalar Reference Kernels
// ---------------------------------------------------------------------------

#[inline]
pub fn vec_dot_q4_0_q8_1row(w_bytes: &[u8], x_q8: &[Q8Block]) -> f32 {
    debug_assert_eq!(w_bytes.len(), x_q8.len() * 18);
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
    {
        // SAFETY: `avx2` and `fma` are compile-time enabled; `w_bytes` length validated against `x_q8.len() * 18`.
        return unsafe { x86_avx2::vec_dot_q4_0_q8_1row_avx2(w_bytes, x_q8) };
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "dotprod"))]
    {
        // SAFETY: `dotprod` is compile-time enabled (`-C target-cpu=cortex-a76`); slice bounds checked inside.
        return unsafe { arm_neon::vec_dot_q4_0_q8_1row_dotprod(w_bytes, x_q8) };
    }
    #[allow(unreachable_code)]
    vec_dot_q4_0_q8_scalar(w_bytes, x_q8)
}

#[inline]
pub fn vec_dot_q4_0_q8_4rows(
    r0: &[u8],
    r1: &[u8],
    r2: &[u8],
    r3: &[u8],
    x_q8: &[Q8Block],
) -> [f32; 4] {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
    {
        // SAFETY: `avx2` and `fma` are compile-time enabled; row slice bounds checked inside.
        return unsafe { x86_avx2::vec_dot_q4_0_q8_4rows_avx2(r0, r1, r2, r3, x_q8) };
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "dotprod"))]
    {
        // SAFETY: `dotprod` is compile-time enabled (`-C target-cpu=cortex-a76`); row slice bounds checked inside.
        return unsafe { arm_neon::vec_dot_q4_0_q8_4rows_dotprod(r0, r1, r2, r3, x_q8) };
    }
    #[allow(unreachable_code)]
    [
        vec_dot_q4_0_q8_scalar(r0, x_q8),
        vec_dot_q4_0_q8_scalar(r1, x_q8),
        vec_dot_q4_0_q8_scalar(r2, x_q8),
        vec_dot_q4_0_q8_scalar(r3, x_q8),
    ]
}

#[inline]
pub fn vec_dot_q8_0_q8_1row(w_bytes: &[u8], x_q8: &[Q8Block]) -> f32 {
    debug_assert_eq!(w_bytes.len(), x_q8.len() * 34);
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
    {
        // SAFETY: `avx2` and `fma` are compile-time enabled; slice bounds checked inside.
        return unsafe { x86_avx2::vec_dot_q8_0_q8_1row_avx2(w_bytes, x_q8) };
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "dotprod"))]
    {
        // SAFETY: `dotprod` is compile-time enabled (`-C target-cpu=cortex-a76`); slice bounds checked inside.
        return unsafe { arm_neon::vec_dot_q8_0_q8_1row_dotprod(w_bytes, x_q8) };
    }
    #[allow(unreachable_code)]
    vec_dot_q8_0_q8_scalar(w_bytes, x_q8)
}

#[inline]
pub fn vec_dot_q8_0_q8_4rows(
    r0: &[u8],
    r1: &[u8],
    r2: &[u8],
    r3: &[u8],
    x_q8: &[Q8Block],
) -> [f32; 4] {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
    {
        // SAFETY: `avx2` and `fma` are compile-time enabled; row slice bounds checked inside.
        return unsafe { x86_avx2::vec_dot_q8_0_q8_4rows_avx2(r0, r1, r2, r3, x_q8) };
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "dotprod"))]
    {
        // SAFETY: `dotprod` is compile-time enabled (`-C target-cpu=cortex-a76`); row slice bounds checked inside.
        return unsafe { arm_neon::vec_dot_q8_0_q8_4rows_dotprod(r0, r1, r2, r3, x_q8) };
    }
    #[allow(unreachable_code)]
    [
        vec_dot_q8_0_q8_scalar(r0, x_q8),
        vec_dot_q8_0_q8_scalar(r1, x_q8),
        vec_dot_q8_0_q8_scalar(r2, x_q8),
        vec_dot_q8_0_q8_scalar(r3, x_q8),
    ]
}

#[inline]
pub fn vec_dot_bf16_f32_1row(w_bytes: &[u8], x_f32: &[f32]) -> f32 {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
    {
        // SAFETY: `avx2` and `fma` are compile-time enabled; slice bounds checked inside.
        return unsafe { x86_avx2::vec_dot_bf16_f32_1row_avx2(w_bytes, x_f32) };
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        // SAFETY: `neon` is baseline on aarch64; slice bounds checked inside.
        return unsafe { arm_neon::vec_dot_bf16_f32_1row_neon(w_bytes, x_f32) };
    }
    #[allow(unreachable_code)]
    vec_dot_bf16_f32_scalar(w_bytes, x_f32)
}

#[inline]
pub fn vec_dot_bf16_f32_4rows(
    r0: &[u8],
    r1: &[u8],
    r2: &[u8],
    r3: &[u8],
    x_f32: &[f32],
) -> [f32; 4] {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
    {
        // SAFETY: `avx2` and `fma` are compile-time enabled; slice bounds checked inside.
        return unsafe { x86_avx2::vec_dot_bf16_f32_4rows_avx2(r0, r1, r2, r3, x_f32) };
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        // SAFETY: `neon` is baseline on aarch64; slice bounds checked inside.
        return unsafe { arm_neon::vec_dot_bf16_f32_4rows_neon(r0, r1, r2, r3, x_f32) };
    }
    #[allow(unreachable_code)]
    [
        vec_dot_bf16_f32_scalar(r0, x_f32),
        vec_dot_bf16_f32_scalar(r1, x_f32),
        vec_dot_bf16_f32_scalar(r2, x_f32),
        vec_dot_bf16_f32_scalar(r3, x_f32),
    ]
}

pub fn vec_dot_q4_0_q8_scalar(w_bytes: &[u8], x_q8: &[Q8Block]) -> f32 {
    let mut sum = 0.0f32;
    for (wb, xb) in w_bytes.chunks_exact(18).zip(x_q8.iter()) {
        let dw = f16::from_le_bytes([wb[0], wb[1]]).to_f32();
        let mut isum = 0i32;
        for j in 0..16 {
            let byte = wb[2 + j];
            let lo = (byte & 0x0F) as i32 - 8;
            let hi = (byte >> 4) as i32 - 8;
            isum += lo * (xb.qs[j] as i32) + hi * (xb.qs[j + 16] as i32);
        }
        sum += (isum as f32) * (dw * xb.d);
    }
    sum
}

pub fn vec_dot_q8_0_q8_scalar(w_bytes: &[u8], x_q8: &[Q8Block]) -> f32 {
    let mut sum = 0.0f32;
    for (wb, xb) in w_bytes.chunks_exact(34).zip(x_q8.iter()) {
        let dw = f16::from_le_bytes([wb[0], wb[1]]).to_f32();
        let mut isum = 0i32;
        for j in 0..32 {
            isum += (wb[2 + j] as i8 as i32) * (xb.qs[j] as i32);
        }
        sum += (isum as f32) * (dw * xb.d);
    }
    sum
}

pub fn vec_dot_bf16_f32_scalar(w_bytes: &[u8], x_f32: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    for (chunk, &xv) in w_bytes.chunks_exact(2).zip(x_f32.iter()) {
        let wv = bf16::from_le_bytes([chunk[0], chunk[1]]).to_f32();
        sum += wv * xv;
    }
    sum
}

pub fn vec_dot_f16_f32_scalar(w_bytes: &[u8], x_f32: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    for (chunk, &xv) in w_bytes.chunks_exact(2).zip(x_f32.iter()) {
        let wv = f16::from_le_bytes([chunk[0], chunk[1]]).to_f32();
        sum += wv * xv;
    }
    sum
}

pub fn vec_dot_f32_bytes(w_bytes: &[u8], x_f32: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    for (chunk, &xv) in w_bytes.chunks_exact(4).zip(x_f32.iter()) {
        let wv = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        sum += wv * xv;
    }
    sum
}

pub fn dot_f32_scalar(a: &[f32], b: &[f32]) -> f32 {
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    let n = a.len().min(b.len());
    let mut i = 0;
    while i + 4 <= n {
        s0 += a[i] * b[i];
        s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2];
        s3 += a[i + 3] * b[i + 3];
        i += 4;
    }
    let mut sum = (s0 + s1) + (s2 + s3);
    while i < n {
        sum += a[i] * b[i];
        i += 1;
    }
    sum
}

// ---------------------------------------------------------------------------
// x86_64 AVX2 + FMA Microkernels (`-C target-cpu=x86-64-v3`)
// ---------------------------------------------------------------------------

#[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
mod x86_avx2 {
    use super::Q8Block;
    use core::arch::x86_64::*;
    use half::f16;

    // SAFETY: Caller guarantees `avx2` + `fma` are active; `a` has 8 lanes.
    #[inline(always)]
    unsafe fn hsum256_ps(v: __m256) -> f32 {
        let hi = _mm256_extractf128_ps::<1>(v);
        let lo = _mm256_castps256_ps128(v);
        let sum128 = _mm_add_ps(lo, hi);
        let shuf = _mm_movehdup_ps(sum128);
        let sums = _mm_add_ps(sum128, shuf);
        let shuf2 = _mm_movehl_ps(sums, sums);
        _mm_cvtss_f32(_mm_add_ss(sums, shuf2))
    }

    // SAFETY: Caller guarantees `avx2` is active; reduces 8 x `i32` lanes to scalar `i32`.
    #[inline(always)]
    unsafe fn hsum256_epi32(v: __m256i) -> i32 {
        let lo = _mm256_castsi256_si128(v);
        let hi = _mm256_extracti128_si256::<1>(v);
        let s1 = _mm_add_epi32(lo, hi);
        let s2 = _mm_add_epi32(s1, _mm_srli_si128::<8>(s1));
        let s3 = _mm_add_epi32(s2, _mm_srli_si128::<4>(s2));
        _mm_cvtsi128_si32(s3)
    }

    // SAFETY: Caller guarantees `avx2` is active; packs four 8-lane `i32` vectors into `[sum0, sum1, sum2, sum3]`.
    #[inline(always)]
    unsafe fn hpack4_epi32(v0: __m256i, v1: __m256i, v2: __m256i, v3: __m256i) -> __m128i {
        let h01 = _mm256_hadd_epi32(v0, v1);
        let h23 = _mm256_hadd_epi32(v2, v3);
        let h0123 = _mm256_hadd_epi32(h01, h23);
        _mm_add_epi32(
            _mm256_castsi256_si128(h0123),
            _mm256_extracti128_si256::<1>(h0123),
        )
    }

    // SAFETY: Caller guarantees `wb` points to at least 18 readable bytes (`2`-byte scale + `16` nibble bytes).
    #[inline(always)]
    unsafe fn q4_unsigned_dot_block(
        wb: *const u8,
        q256: __m256i,
        mask_0f: __m128i,
        ones_16: __m256i,
    ) -> (f32, __m256i) {
        let dw_bits = u16::from_le_bytes([*wb, *wb.add(1)]);
        let dw = f16::from_bits(dw_bits).to_f32();
        let raw16 = _mm_loadu_si128(wb.add(2) as *const __m128i);
        let lo16 = _mm_and_si128(raw16, mask_0f);
        let hi16 = _mm_and_si128(_mm_srli_epi16(raw16, 4), mask_0f);
        let u256 = _mm256_set_m128i(hi16, lo16);
        let prod16 = _mm256_maddubs_epi16(u256, q256);
        let prod32 = _mm256_madd_epi16(prod16, ones_16);
        (dw, prod32)
    }

    // SAFETY: Caller guarantees `wb` points to at least 34 readable bytes (`2`-byte scale + `32` `i8` bytes).
    #[inline(always)]
    unsafe fn q8_signed_dot_block(
        wb: *const u8,
        q256: __m256i,
        ones_16: __m256i,
    ) -> (f32, __m256i) {
        let dw_bits = u16::from_le_bytes([*wb, *wb.add(1)]);
        let dw = f16::from_bits(dw_bits).to_f32();
        let w256 = _mm256_loadu_si256(wb.add(2) as *const __m256i);
        let aw = _mm256_abs_epi8(w256);
        let sx = _mm256_sign_epi8(q256, w256);
        let prod16 = _mm256_maddubs_epi16(aw, sx);
        let prod32 = _mm256_madd_epi16(prod16, ones_16);
        (dw, prod32)
    }

    // SAFETY: `avx2` + `fma` required; `w_bytes.len() >= x_q8.len() * 18` asserted before raw pointer offsets.
    pub unsafe fn vec_dot_q4_0_q8_1row_avx2(w_bytes: &[u8], x_q8: &[Q8Block]) -> f32 {
        let nb = x_q8.len();
        assert!(w_bytes.len() >= nb * 18);
        let mask_0f = _mm_set1_epi8(0x0F);
        let ones_16 = _mm256_set1_epi16(1);
        let w_base = w_bytes.as_ptr();
        let mut acc = 0.0f32;

        for (b, xb) in x_q8.iter().enumerate() {
            let q256 = _mm256_loadu_si256(xb.qs.as_ptr() as *const __m256i);
            let (dw, prod32) = q4_unsigned_dot_block(w_base.add(b * 18), q256, mask_0f, ones_16);
            let u_sum = hsum256_epi32(prod32);
            let signed_sum = u_sum - 8 * xb.bsum;
            acc = (signed_sum as f32).mul_add(dw * xb.d, acc);
        }
        acc
    }

    // SAFETY: `avx2` + `fma` required; all 4 row slices verified to have `>= x_q8.len() * 18` bytes.
    pub unsafe fn vec_dot_q4_0_q8_4rows_avx2(
        r0: &[u8],
        r1: &[u8],
        r2: &[u8],
        r3: &[u8],
        x_q8: &[Q8Block],
    ) -> [f32; 4] {
        let nb = x_q8.len();
        let need = nb * 18;
        assert!(r0.len() >= need && r1.len() >= need && r2.len() >= need && r3.len() >= need);
        let mask_0f = _mm_set1_epi8(0x0F);
        let ones_16 = _mm256_set1_epi16(1);
        let p0 = r0.as_ptr();
        let p1 = r1.as_ptr();
        let p2 = r2.as_ptr();
        let p3 = r3.as_ptr();
        let mut acc4 = _mm_setzero_ps();

        for (b, xb) in x_q8.iter().enumerate() {
            let off = b * 18;
            let q256 = _mm256_loadu_si256(xb.qs.as_ptr() as *const __m256i);
            let (dw0, v0) = q4_unsigned_dot_block(p0.add(off), q256, mask_0f, ones_16);
            let (dw1, v1) = q4_unsigned_dot_block(p1.add(off), q256, mask_0f, ones_16);
            let (dw2, v2) = q4_unsigned_dot_block(p2.add(off), q256, mask_0f, ones_16);
            let (dw3, v3) = q4_unsigned_dot_block(p3.add(off), q256, mask_0f, ones_16);

            let u4 = hpack4_epi32(v0, v1, v2, v3);
            let s4 = _mm_sub_epi32(u4, _mm_set1_epi32(8 * xb.bsum));
            let f4 = _mm_cvtepi32_ps(s4);
            let scales = _mm_mul_ps(_mm_set_ps(dw3, dw2, dw1, dw0), _mm_set1_ps(xb.d));
            acc4 = _mm_fmadd_ps(f4, scales, acc4);
        }

        let mut out = [0.0f32; 4];
        _mm_storeu_ps(out.as_mut_ptr(), acc4);
        out
    }

    // SAFETY: `avx2` + `fma` required; `w_bytes.len() >= x_q8.len() * 34` asserted before raw pointer offsets.
    pub unsafe fn vec_dot_q8_0_q8_1row_avx2(w_bytes: &[u8], x_q8: &[Q8Block]) -> f32 {
        let nb = x_q8.len();
        assert!(w_bytes.len() >= nb * 34);
        let ones_16 = _mm256_set1_epi16(1);
        let w_base = w_bytes.as_ptr();
        let mut acc = 0.0f32;

        for (b, xb) in x_q8.iter().enumerate() {
            let q256 = _mm256_loadu_si256(xb.qs.as_ptr() as *const __m256i);
            let (dw, prod32) = q8_signed_dot_block(w_base.add(b * 34), q256, ones_16);
            let isum = hsum256_epi32(prod32);
            acc = (isum as f32).mul_add(dw * xb.d, acc);
        }
        acc
    }

    // SAFETY: `avx2` + `fma` required; all 4 row slices verified to have `>= x_q8.len() * 34` bytes.
    pub unsafe fn vec_dot_q8_0_q8_4rows_avx2(
        r0: &[u8],
        r1: &[u8],
        r2: &[u8],
        r3: &[u8],
        x_q8: &[Q8Block],
    ) -> [f32; 4] {
        let nb = x_q8.len();
        let need = nb * 34;
        assert!(r0.len() >= need && r1.len() >= need && r2.len() >= need && r3.len() >= need);
        let ones_16 = _mm256_set1_epi16(1);
        let p0 = r0.as_ptr();
        let p1 = r1.as_ptr();
        let p2 = r2.as_ptr();
        let p3 = r3.as_ptr();
        let mut acc4 = _mm_setzero_ps();

        for (b, xb) in x_q8.iter().enumerate() {
            let off = b * 34;
            let q256 = _mm256_loadu_si256(xb.qs.as_ptr() as *const __m256i);
            let (dw0, v0) = q8_signed_dot_block(p0.add(off), q256, ones_16);
            let (dw1, v1) = q8_signed_dot_block(p1.add(off), q256, ones_16);
            let (dw2, v2) = q8_signed_dot_block(p2.add(off), q256, ones_16);
            let (dw3, v3) = q8_signed_dot_block(p3.add(off), q256, ones_16);

            let s4 = hpack4_epi32(v0, v1, v2, v3);
            let f4 = _mm_cvtepi32_ps(s4);
            let scales = _mm_mul_ps(_mm_set_ps(dw3, dw2, dw1, dw0), _mm_set1_ps(xb.d));
            acc4 = _mm_fmadd_ps(f4, scales, acc4);
        }

        let mut out = [0.0f32; 4];
        _mm_storeu_ps(out.as_mut_ptr(), acc4);
        out
    }

    // SAFETY: `avx2` + `fma` required; `w_bytes.len() >= x_f32.len() * 2` verified before unaligned loads.
    pub unsafe fn vec_dot_bf16_f32_1row_avx2(w_bytes: &[u8], x_f32: &[f32]) -> f32 {
        let n = x_f32.len();
        assert!(w_bytes.len() >= n * 2);
        let wp = w_bytes.as_ptr();
        let xp = x_f32.as_ptr();
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut i = 0usize;
        while i + 16 <= n {
            let b0 = _mm_loadu_si128(wp.add(i * 2) as *const __m128i);
            let b1 = _mm_loadu_si128(wp.add((i + 8) * 2) as *const __m128i);
            let w0 = _mm256_castsi256_ps(_mm256_slli_epi32::<16>(_mm256_cvtepu16_epi32(b0)));
            let w1 = _mm256_castsi256_ps(_mm256_slli_epi32::<16>(_mm256_cvtepu16_epi32(b1)));
            let x0 = _mm256_loadu_ps(xp.add(i));
            let x1 = _mm256_loadu_ps(xp.add(i + 8));
            acc0 = _mm256_fmadd_ps(w0, x0, acc0);
            acc1 = _mm256_fmadd_ps(w1, x1, acc1);
            i += 16;
        }
        let mut sum = hsum256_ps(_mm256_add_ps(acc0, acc1));
        while i < n {
            let bits = u16::from_le_bytes([*wp.add(i * 2), *wp.add(i * 2 + 1)]);
            let wv = f32::from_bits((bits as u32) << 16);
            sum = wv.mul_add(*xp.add(i), sum);
            i += 1;
        }
        sum
    }

    // SAFETY: `avx2` + `fma` required; all 4 row slices verified to have `>= x_f32.len() * 2` bytes.
    pub unsafe fn vec_dot_bf16_f32_4rows_avx2(
        r0: &[u8],
        r1: &[u8],
        r2: &[u8],
        r3: &[u8],
        x_f32: &[f32],
    ) -> [f32; 4] {
        let n = x_f32.len();
        let need = n * 2;
        assert!(r0.len() >= need && r1.len() >= need && r2.len() >= need && r3.len() >= need);
        let p0 = r0.as_ptr();
        let p1 = r1.as_ptr();
        let p2 = r2.as_ptr();
        let p3 = r3.as_ptr();
        let xp = x_f32.as_ptr();

        let mut a0 = _mm256_setzero_ps();
        let mut a1 = _mm256_setzero_ps();
        let mut a2 = _mm256_setzero_ps();
        let mut a3 = _mm256_setzero_ps();
        let mut i = 0usize;
        while i + 8 <= n {
            let xv = _mm256_loadu_ps(xp.add(i));
            let w0 = _mm256_castsi256_ps(_mm256_slli_epi32::<16>(_mm256_cvtepu16_epi32(
                _mm_loadu_si128(p0.add(i * 2) as *const __m128i),
            )));
            let w1 = _mm256_castsi256_ps(_mm256_slli_epi32::<16>(_mm256_cvtepu16_epi32(
                _mm_loadu_si128(p1.add(i * 2) as *const __m128i),
            )));
            let w2 = _mm256_castsi256_ps(_mm256_slli_epi32::<16>(_mm256_cvtepu16_epi32(
                _mm_loadu_si128(p2.add(i * 2) as *const __m128i),
            )));
            let w3 = _mm256_castsi256_ps(_mm256_slli_epi32::<16>(_mm256_cvtepu16_epi32(
                _mm_loadu_si128(p3.add(i * 2) as *const __m128i),
            )));
            a0 = _mm256_fmadd_ps(w0, xv, a0);
            a1 = _mm256_fmadd_ps(w1, xv, a1);
            a2 = _mm256_fmadd_ps(w2, xv, a2);
            a3 = _mm256_fmadd_ps(w3, xv, a3);
            i += 8;
        }
        let mut out = [
            hsum256_ps(a0),
            hsum256_ps(a1),
            hsum256_ps(a2),
            hsum256_ps(a3),
        ];
        while i < n {
            let xv = *xp.add(i);
            for (k, p) in [p0, p1, p2, p3].into_iter().enumerate() {
                let bits = u16::from_le_bytes([*p.add(i * 2), *p.add(i * 2 + 1)]);
                out[k] = f32::from_bits((bits as u32) << 16).mul_add(xv, out[k]);
            }
            i += 1;
        }
        out
    }

    // SAFETY: `avx2` + `fma` required; bounds checked via `xs.len()`.
    pub unsafe fn sum_squares_avx2(xs: &[f32]) -> f32 {
        let n = xs.len();
        let p = xs.as_ptr();
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut i = 0usize;
        while i + 16 <= n {
            let v0 = _mm256_loadu_ps(p.add(i));
            let v1 = _mm256_loadu_ps(p.add(i + 8));
            acc0 = _mm256_fmadd_ps(v0, v0, acc0);
            acc1 = _mm256_fmadd_ps(v1, v1, acc1);
            i += 16;
        }
        let mut sum = hsum256_ps(_mm256_add_ps(acc0, acc1));
        while i < n {
            let v = *p.add(i);
            sum = v.mul_add(v, sum);
            i += 1;
        }
        sum
    }

    // SAFETY: `avx2` + `fma` required; `n = a.len().min(b.len())` guards all loads.
    pub unsafe fn dot_f32_avx2(a: &[f32], b: &[f32]) -> f32 {
        let n = a.len().min(b.len());
        let ap = a.as_ptr();
        let bp = b.as_ptr();
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut i = 0usize;
        while i + 16 <= n {
            acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(ap.add(i)), _mm256_loadu_ps(bp.add(i)), acc0);
            acc1 = _mm256_fmadd_ps(
                _mm256_loadu_ps(ap.add(i + 8)),
                _mm256_loadu_ps(bp.add(i + 8)),
                acc1,
            );
            i += 16;
        }
        let mut sum = hsum256_ps(_mm256_add_ps(acc0, acc1));
        while i < n {
            sum = (*ap.add(i)).mul_add(*bp.add(i), sum);
            i += 1;
        }
        sum
    }

    // SAFETY: `avx2` + `fma` required; `n = x.len().min(y.len())` guards all loads/stores.
    pub unsafe fn axpy_f32_avx2(alpha: f32, x: &[f32], y: &mut [f32]) {
        let n = x.len().min(y.len());
        let xp = x.as_ptr();
        let yp = y.as_mut_ptr();
        let av = _mm256_set1_ps(alpha);
        let mut i = 0usize;
        while i + 16 <= n {
            let y0 = _mm256_loadu_ps(yp.add(i));
            let y1 = _mm256_loadu_ps(yp.add(i + 8));
            _mm256_storeu_ps(yp.add(i), _mm256_fmadd_ps(av, _mm256_loadu_ps(xp.add(i)), y0));
            _mm256_storeu_ps(
                yp.add(i + 8),
                _mm256_fmadd_ps(av, _mm256_loadu_ps(xp.add(i + 8)), y1),
            );
            i += 16;
        }
        while i < n {
            *yp.add(i) = alpha.mul_add(*xp.add(i), *yp.add(i));
            i += 1;
        }
    }
}

// ---------------------------------------------------------------------------
// aarch64 NEON + ARMv8.2 DotProd (`sdot`) Microkernels (`-C target-cpu=cortex-a76`)
// ---------------------------------------------------------------------------

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
mod arm_neon {
    use super::Q8Block;
    use core::arch::aarch64::*;
    use half::f16;

    #[cfg(target_feature = "dotprod")]
    // SAFETY: `target_feature = "dotprod"` guarantees ARMv8.2 `sdot` support on Cortex-A76+.
    #[inline(always)]
    unsafe fn neon_sdot(mut acc: int32x4_t, a: int8x16_t, b: int8x16_t) -> int32x4_t {
        // SAFETY: Pure register-to-register ASIMD `sdot` with zero memory or stack side effects.
        unsafe {
            core::arch::asm!(
                "sdot {acc:v}.4s, {a:v}.16b, {b:v}.16b",
                acc = inout(vreg) acc,
                a = in(vreg) a,
                b = in(vreg) b,
                options(pure, nomem, nostack),
            );
        }
        acc
    }

    #[cfg(target_feature = "dotprod")]
    // SAFETY: Caller guarantees `wb` points to at least 18 readable bytes (`2`-byte scale + `16` nibble bytes).
    #[inline(always)]
    unsafe fn q4_sdot_block(
        wb: *const u8,
        x0: int8x16_t,
        x1: int8x16_t,
        mask_0f: uint8x16_t,
        eight: int8x16_t,
    ) -> (f32, int32x4_t) {
        let dw = f16::from_bits(u16::from_le_bytes([*wb, *wb.add(1)])).to_f32();
        let raw = vld1q_u8(wb.add(2));
        let lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(raw, mask_0f)), eight);
        let hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8::<4>(raw)), eight);
        let s = neon_sdot(neon_sdot(vdupq_n_s32(0), lo, x0), hi, x1);
        (dw, s)
    }

    #[cfg(target_feature = "dotprod")]
    // SAFETY: Caller guarantees `wb` points to at least 34 readable bytes (`2`-byte scale + `32` `i8` bytes).
    #[inline(always)]
    unsafe fn q8_sdot_block(wb: *const u8, x0: int8x16_t, x1: int8x16_t) -> (f32, int32x4_t) {
        let dw = f16::from_bits(u16::from_le_bytes([*wb, *wb.add(1)])).to_f32();
        let w0 = vld1q_s8(wb.add(2) as *const i8);
        let w1 = vld1q_s8(wb.add(18) as *const i8);
        let s = neon_sdot(neon_sdot(vdupq_n_s32(0), w0, x0), w1, x1);
        (dw, s)
    }

    #[cfg(target_feature = "dotprod")]
    // SAFETY: `dotprod` enabled; `w_bytes.len() >= x_q8.len() * 18` asserted before raw loads.
    pub unsafe fn vec_dot_q4_0_q8_1row_dotprod(w_bytes: &[u8], x_q8: &[Q8Block]) -> f32 {
        let nb = x_q8.len();
        assert!(w_bytes.len() >= nb * 18);
        let mask_0f = vdupq_n_u8(0x0F);
        let eight = vdupq_n_s8(8);
        let wp = w_bytes.as_ptr();
        let mut acc = 0.0f32;
        for (b, xb) in x_q8.iter().enumerate() {
            let x0 = vld1q_s8(xb.qs.as_ptr());
            let x1 = vld1q_s8(xb.qs.as_ptr().add(16));
            let (dw, s) = q4_sdot_block(wp.add(b * 18), x0, x1, mask_0f, eight);
            acc = (vaddvq_s32(s) as f32).mul_add(dw * xb.d, acc);
        }
        acc
    }

    #[cfg(target_feature = "dotprod")]
    // SAFETY: `dotprod` enabled; all 4 row slices verified to have `>= x_q8.len() * 18` bytes.
    pub unsafe fn vec_dot_q4_0_q8_4rows_dotprod(
        r0: &[u8],
        r1: &[u8],
        r2: &[u8],
        r3: &[u8],
        x_q8: &[Q8Block],
    ) -> [f32; 4] {
        let nb = x_q8.len();
        let need = nb * 18;
        assert!(r0.len() >= need && r1.len() >= need && r2.len() >= need && r3.len() >= need);
        let mask_0f = vdupq_n_u8(0x0F);
        let eight = vdupq_n_s8(8);
        let p0 = r0.as_ptr();
        let p1 = r1.as_ptr();
        let p2 = r2.as_ptr();
        let p3 = r3.as_ptr();
        let mut acc4 = vdupq_n_f32(0.0);

        for (b, xb) in x_q8.iter().enumerate() {
            let off = b * 18;
            let x0 = vld1q_s8(xb.qs.as_ptr());
            let x1 = vld1q_s8(xb.qs.as_ptr().add(16));
            let (dw0, v0) = q4_sdot_block(p0.add(off), x0, x1, mask_0f, eight);
            let (dw1, v1) = q4_sdot_block(p1.add(off), x0, x1, mask_0f, eight);
            let (dw2, v2) = q4_sdot_block(p2.add(off), x0, x1, mask_0f, eight);
            let (dw3, v3) = q4_sdot_block(p3.add(off), x0, x1, mask_0f, eight);

            let sum4 = vpaddq_s32(vpaddq_s32(v0, v1), vpaddq_s32(v2, v3));
            let f4 = vcvtq_f32_s32(sum4);
            let dw_arr = [dw0 * xb.d, dw1 * xb.d, dw2 * xb.d, dw3 * xb.d];
            let scales = vld1q_f32(dw_arr.as_ptr());
            acc4 = vfmaq_f32(acc4, f4, scales);
        }

        let mut out = [0.0f32; 4];
        vst1q_f32(out.as_mut_ptr(), acc4);
        out
    }

    #[cfg(target_feature = "dotprod")]
    // SAFETY: `dotprod` enabled; `w_bytes.len() >= x_q8.len() * 34` asserted before raw loads.
    pub unsafe fn vec_dot_q8_0_q8_1row_dotprod(w_bytes: &[u8], x_q8: &[Q8Block]) -> f32 {
        let nb = x_q8.len();
        assert!(w_bytes.len() >= nb * 34);
        let wp = w_bytes.as_ptr();
        let mut acc = 0.0f32;
        for (b, xb) in x_q8.iter().enumerate() {
            let x0 = vld1q_s8(xb.qs.as_ptr());
            let x1 = vld1q_s8(xb.qs.as_ptr().add(16));
            let (dw, s) = q8_sdot_block(wp.add(b * 34), x0, x1);
            acc = (vaddvq_s32(s) as f32).mul_add(dw * xb.d, acc);
        }
        acc
    }

    #[cfg(target_feature = "dotprod")]
    // SAFETY: `dotprod` enabled; all 4 row slices verified to have `>= x_q8.len() * 34` bytes.
    pub unsafe fn vec_dot_q8_0_q8_4rows_dotprod(
        r0: &[u8],
        r1: &[u8],
        r2: &[u8],
        r3: &[u8],
        x_q8: &[Q8Block],
    ) -> [f32; 4] {
        let nb = x_q8.len();
        let need = nb * 34;
        assert!(r0.len() >= need && r1.len() >= need && r2.len() >= need && r3.len() >= need);
        let p0 = r0.as_ptr();
        let p1 = r1.as_ptr();
        let p2 = r2.as_ptr();
        let p3 = r3.as_ptr();
        let mut acc4 = vdupq_n_f32(0.0);

        for (b, xb) in x_q8.iter().enumerate() {
            let off = b * 34;
            let x0 = vld1q_s8(xb.qs.as_ptr());
            let x1 = vld1q_s8(xb.qs.as_ptr().add(16));
            let (dw0, v0) = q8_sdot_block(p0.add(off), x0, x1);
            let (dw1, v1) = q8_sdot_block(p1.add(off), x0, x1);
            let (dw2, v2) = q8_sdot_block(p2.add(off), x0, x1);
            let (dw3, v3) = q8_sdot_block(p3.add(off), x0, x1);

            let sum4 = vpaddq_s32(vpaddq_s32(v0, v1), vpaddq_s32(v2, v3));
            let f4 = vcvtq_f32_s32(sum4);
            let dw_arr = [dw0 * xb.d, dw1 * xb.d, dw2 * xb.d, dw3 * xb.d];
            let scales = vld1q_f32(dw_arr.as_ptr());
            acc4 = vfmaq_f32(acc4, f4, scales);
        }

        let mut out = [0.0f32; 4];
        vst1q_f32(out.as_mut_ptr(), acc4);
        out
    }

    // SAFETY: Baseline aarch64 NEON; `w_bytes.len() >= x_f32.len() * 2` verified before unaligned loads.
    pub unsafe fn vec_dot_bf16_f32_1row_neon(w_bytes: &[u8], x_f32: &[f32]) -> f32 {
        let n = x_f32.len();
        assert!(w_bytes.len() >= n * 2);
        let wp = w_bytes.as_ptr();
        let xp = x_f32.as_ptr();
        let mut acc0 = vdupq_n_f32(0.0);
        let mut acc1 = vdupq_n_f32(0.0);
        let mut i = 0usize;
        while i + 8 <= n {
            let u0 = vld1_u16(wp.add(i * 2) as *const u16);
            let u1 = vld1_u16(wp.add((i + 4) * 2) as *const u16);
            let w0 = vreinterpretq_f32_u32(vshll_n_u16::<16>(u0));
            let w1 = vreinterpretq_f32_u32(vshll_n_u16::<16>(u1));
            acc0 = vfmaq_f32(acc0, w0, vld1q_f32(xp.add(i)));
            acc1 = vfmaq_f32(acc1, w1, vld1q_f32(xp.add(i + 4)));
            i += 8;
        }
        let mut sum = vaddvq_f32(vaddq_f32(acc0, acc1));
        while i < n {
            let bits = u16::from_le_bytes([*wp.add(i * 2), *wp.add(i * 2 + 1)]);
            sum = f32::from_bits((bits as u32) << 16).mul_add(*xp.add(i), sum);
            i += 1;
        }
        sum
    }

    // SAFETY: Baseline aarch64 NEON; all 4 row slices verified to have `>= x_f32.len() * 2` bytes.
    pub unsafe fn vec_dot_bf16_f32_4rows_neon(
        r0: &[u8],
        r1: &[u8],
        r2: &[u8],
        r3: &[u8],
        x_f32: &[f32],
    ) -> [f32; 4] {
        let n = x_f32.len();
        let need = n * 2;
        assert!(r0.len() >= need && r1.len() >= need && r2.len() >= need && r3.len() >= need);
        let p0 = r0.as_ptr();
        let p1 = r1.as_ptr();
        let p2 = r2.as_ptr();
        let p3 = r3.as_ptr();
        let xp = x_f32.as_ptr();
        let mut a0 = vdupq_n_f32(0.0);
        let mut a1 = vdupq_n_f32(0.0);
        let mut a2 = vdupq_n_f32(0.0);
        let mut a3 = vdupq_n_f32(0.0);
        let mut i = 0usize;
        while i + 4 <= n {
            let xv = vld1q_f32(xp.add(i));
            let w0 = vreinterpretq_f32_u32(vshll_n_u16::<16>(vld1_u16(p0.add(i * 2) as *const u16)));
            let w1 = vreinterpretq_f32_u32(vshll_n_u16::<16>(vld1_u16(p1.add(i * 2) as *const u16)));
            let w2 = vreinterpretq_f32_u32(vshll_n_u16::<16>(vld1_u16(p2.add(i * 2) as *const u16)));
            let w3 = vreinterpretq_f32_u32(vshll_n_u16::<16>(vld1_u16(p3.add(i * 2) as *const u16)));
            a0 = vfmaq_f32(a0, w0, xv);
            a1 = vfmaq_f32(a1, w1, xv);
            a2 = vfmaq_f32(a2, w2, xv);
            a3 = vfmaq_f32(a3, w3, xv);
            i += 4;
        }
        let mut out = [
            vaddvq_f32(a0),
            vaddvq_f32(a1),
            vaddvq_f32(a2),
            vaddvq_f32(a3),
        ];
        while i < n {
            let xv = *xp.add(i);
            for (k, p) in [p0, p1, p2, p3].into_iter().enumerate() {
                let bits = u16::from_le_bytes([*p.add(i * 2), *p.add(i * 2 + 1)]);
                out[k] = f32::from_bits((bits as u32) << 16).mul_add(xv, out[k]);
            }
            i += 1;
        }
        out
    }

    // SAFETY: Baseline aarch64 NEON; `xs.len()` bounds all loads.
    pub unsafe fn sum_squares_neon(xs: &[f32]) -> f32 {
        let n = xs.len();
        let p = xs.as_ptr();
        let mut a0 = vdupq_n_f32(0.0);
        let mut a1 = vdupq_n_f32(0.0);
        let mut i = 0usize;
        while i + 8 <= n {
            let v0 = vld1q_f32(p.add(i));
            let v1 = vld1q_f32(p.add(i + 4));
            a0 = vfmaq_f32(a0, v0, v0);
            a1 = vfmaq_f32(a1, v1, v1);
            i += 8;
        }
        let mut sum = vaddvq_f32(vaddq_f32(a0, a1));
        while i < n {
            let v = *p.add(i);
            sum = v.mul_add(v, sum);
            i += 1;
        }
        sum
    }

    // SAFETY: Baseline aarch64 NEON; `n = a.len().min(b.len())` bounds all loads.
    pub unsafe fn dot_f32_neon(a: &[f32], b: &[f32]) -> f32 {
        let n = a.len().min(b.len());
        let ap = a.as_ptr();
        let bp = b.as_ptr();
        let mut a0 = vdupq_n_f32(0.0);
        let mut a1 = vdupq_n_f32(0.0);
        let mut i = 0usize;
        while i + 8 <= n {
            a0 = vfmaq_f32(a0, vld1q_f32(ap.add(i)), vld1q_f32(bp.add(i)));
            a1 = vfmaq_f32(a1, vld1q_f32(ap.add(i + 4)), vld1q_f32(bp.add(i + 4)));
            i += 8;
        }
        let mut sum = vaddvq_f32(vaddq_f32(a0, a1));
        while i < n {
            sum = (*ap.add(i)).mul_add(*bp.add(i), sum);
            i += 1;
        }
        sum
    }

    // SAFETY: Baseline aarch64 NEON; `n = x.len().min(y.len())` bounds all loads/stores.
    pub unsafe fn axpy_f32_neon(alpha: f32, x: &[f32], y: &mut [f32]) {
        let n = x.len().min(y.len());
        let xp = x.as_ptr();
        let yp = y.as_mut_ptr();
        let av = vdupq_n_f32(alpha);
        let mut i = 0usize;
        while i + 8 <= n {
            let y0 = vld1q_f32(yp.add(i));
            let y1 = vld1q_f32(yp.add(i + 4));
            vst1q_f32(yp.add(i), vfmaq_f32(y0, av, vld1q_f32(xp.add(i))));
            vst1q_f32(yp.add(i + 4), vfmaq_f32(y1, av, vld1q_f32(xp.add(i + 4))));
            i += 8;
        }
        while i < n {
            *yp.add(i) = alpha.mul_add(*xp.add(i), *yp.add(i));
            i += 1;
        }
    }
}

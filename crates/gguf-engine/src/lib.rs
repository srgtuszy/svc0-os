//! Pure-Rust, zero-C/C++, zero-allocation GGUF inference engine (`crates/gguf-engine`).
//!
//! Designed specifically for `svc0-os` bare-kernel `PID 1` inference on both
//! `aarch64` (`-C target-cpu=cortex-a76`, Raspberry Pi 5 NEON + `sdot`) and
//! `x86_64` (`-C target-cpu=x86-64-v3`, AVX2 + FMA).

pub mod gemma3;
pub mod gemma4;
pub mod gguf;
pub mod ops;
pub mod pool;
pub mod simd;

pub use gemma3::{Gemma3Engine, Gemma3EngineConfig, Gemma3Session};
pub use gemma4::{Gemma4Engine, Gemma4EngineConfig, Gemma4Session};
pub use gguf::{EngineError, GgufModelFile, MmapMatrix, QuantType, Result};
pub use pool::TwoCorePool;

#[cfg(test)]
mod tests {
    use super::*;
    use half::{bf16, f16};

    #[test]
    fn simd_q4_0_and_q8_0_and_bf16_match_scalar_to_float_precision() {
        let cols = 256usize;
        let nb = cols / 32;
        let x_f32: Vec<f32> = (0..cols)
            .map(|i| ((i as f32 * 0.173).sin() * 2.5) - 0.3)
            .collect();
        let mut x_q8 = vec![simd::Q8Block::zero(); nb];
        simd::quantize_row_q8(&x_f32, &mut x_q8);

        // 4 synthetic Q4_0 rows (`18` bytes/block)
        let mut q4_rows = vec![vec![0u8; nb * 18]; 4];
        for (r, row) in q4_rows.iter_mut().enumerate() {
            for b in 0..nb {
                let d = f16::from_f32(0.05 + 0.01 * ((r + b) as f32));
                row[b * 18..b * 18 + 2].copy_from_slice(&d.to_le_bytes());
                for j in 0..16 {
                    let lo = ((r * 7 + b * 3 + j) & 0x0F) as u8;
                    let hi = ((r * 11 + b * 5 + j * 3) & 0x0F) as u8;
                    row[b * 18 + 2 + j] = lo | (hi << 4);
                }
            }
        }
        let d4_q4 = simd::vec_dot_q4_0_q8_4rows(
            &q4_rows[0],
            &q4_rows[1],
            &q4_rows[2],
            &q4_rows[3],
            &x_q8,
        );
        for r in 0..4 {
            let s1 = simd::vec_dot_q4_0_q8_1row(&q4_rows[r], &x_q8);
            let s_ref = simd::vec_dot_q4_0_q8_scalar(&q4_rows[r], &x_q8);
            assert!(
                (d4_q4[r] - s_ref).abs() < 1e-4 && (s1 - s_ref).abs() < 1e-4,
                "Q4_0 mismatch row {r}: d4={} s1={s1} ref={s_ref}",
                d4_q4[r]
            );
        }

        // 4 synthetic Q8_0 rows (`34` bytes/block, including -128 edge value!)
        let mut q8_rows = vec![vec![0u8; nb * 34]; 4];
        for (r, row) in q8_rows.iter_mut().enumerate() {
            for b in 0..nb {
                let d = f16::from_f32(0.02 + 0.005 * ((r + b) as f32));
                row[b * 34..b * 34 + 2].copy_from_slice(&d.to_le_bytes());
                for j in 0..32 {
                    let v: i8 = if j == 0 && b == 0 {
                        -128
                    } else {
                        (((r * 13 + b * 7 + j * 5) % 255) as i16 - 127) as i8
                    };
                    row[b * 34 + 2 + j] = v as u8;
                }
            }
        }
        let d4_q8 = simd::vec_dot_q8_0_q8_4rows(
            &q8_rows[0],
            &q8_rows[1],
            &q8_rows[2],
            &q8_rows[3],
            &x_q8,
        );
        for r in 0..4 {
            let s1 = simd::vec_dot_q8_0_q8_1row(&q8_rows[r], &x_q8);
            let s_ref = simd::vec_dot_q8_0_q8_scalar(&q8_rows[r], &x_q8);
            assert!(
                (d4_q8[r] - s_ref).abs() < 1e-4 && (s1 - s_ref).abs() < 1e-4,
                "Q8_0 mismatch row {r}: d4={} s1={s1} ref={s_ref}",
                d4_q8[r]
            );
        }

        // 4 synthetic BF16 rows (`2` bytes/elem)
        let mut bf_rows = vec![vec![0u8; cols * 2]; 4];
        for (r, row) in bf_rows.iter_mut().enumerate() {
            for c in 0..cols {
                let w = bf16::from_f32(((r * 19 + c * 3) as f32 * 0.07).cos() * 0.4);
                row[c * 2..c * 2 + 2].copy_from_slice(&w.to_le_bytes());
            }
        }
        let d4_bf = simd::vec_dot_bf16_f32_4rows(
            &bf_rows[0],
            &bf_rows[1],
            &bf_rows[2],
            &bf_rows[3],
            &x_f32,
        );
        for r in 0..4 {
            let s1 = simd::vec_dot_bf16_f32_1row(&bf_rows[r], &x_f32);
            let s_ref = simd::vec_dot_bf16_f32_scalar(&bf_rows[r], &x_f32);
            assert!(
                (d4_bf[r] - s_ref).abs() < 1e-4 && (s1 - s_ref).abs() < 1e-4,
                "BF16 mismatch row {r}: d4={} s1={s1} ref={s_ref}",
                d4_bf[r]
            );
        }
    }

    #[test]
    fn two_core_pool_splits_and_joins_cleanly() {
        let pool = TwoCorePool::new(&[0, 1]);
        let n = 128usize;
        let mut out = vec![0usize; n];
        let ptr = out.as_mut_ptr() as usize;
        pool.par_range(n, 4, 16, |_tid, r0, r1| {
            // SAFETY: Disjoint `[r0..r1)` sub-ranges across threads 0 and 1.
            let sub = unsafe { std::slice::from_raw_parts_mut((ptr as *mut usize).add(r0), r1 - r0) };
            for (i, slot) in sub.iter_mut().enumerate() {
                *slot = (r0 + i) * 3 + 1;
            }
        });
        for (i, &v) in out.iter().enumerate() {
            assert_eq!(v, i * 3 + 1);
        }
    }
}

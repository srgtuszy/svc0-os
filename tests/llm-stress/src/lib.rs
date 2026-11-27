//! Verifier-owned black-box stress harness for `llm-harness`: shared helpers.

use std::path::PathBuf;

/// Path of the FunctionGemma-270M GGUF used for real-vocabulary / real-inference checks.
/// Override with `SVC0_TINY_GGUF`. Missing model is a hard failure unless
/// `SVC0_ALLOW_NO_MODEL=1` is set explicitly (no silent skips in the merge gate).
pub fn tiny_model_path() -> Option<PathBuf> {
    let p = std::env::var_os("SVC0_TINY_GGUF").map(PathBuf::from).unwrap_or_else(|| {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../artifacts/models/tiny/model.gguf")
    });
    if p.exists() {
        return Some(p);
    }
    if std::env::var("SVC0_ALLOW_NO_MODEL").as_deref() == Ok("1") {
        eprintln!("WARNING: {} missing; real-model checks skipped by SVC0_ALLOW_NO_MODEL=1", p.display());
        return None;
    }
    panic!("{} missing (run `just models tiny` or set SVC0_ALLOW_NO_MODEL=1)", p.display());
}

/// Tiny deterministic xorshift64* RNG (no external crates).
pub struct Rng(pub u64);

impl Rng {
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    pub fn below(&mut self, n: usize) -> usize {
        (self.next_u64() % n as u64) as usize
    }
    pub fn unit(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32
    }
}

//! Gemma 3 (`FunctionGemma-270M-IT-Q8_0`) inference backend with zero-copy
//! system-prompt KV prefix caching.

use candle_core::quantized::gguf_file;
use candle_core::{DType, Device, Tensor};
use candle_transformers::models::quantized_gemma3::ModelWeights;
use std::io::Cursor;

use crate::grammar::SysAdminToolMasker;
use crate::tokenizer::GemmaTokenizer;

/// Static system prompt evaluated once at load time and cached in the KV prefix.
pub const STATIC_SYSTEM_PROMPT: &str = "\
Map the Linux admin request to ONE JSON SysAdminTool:\n\
- top processes by memory/CPU: {\"tool\":\"list_processes\",\"limit\":10}\n\
- RAM/memory stats: {\"tool\":\"get_memory_stats\"}\n\
- disk/storage space: {\"tool\":\"get_disk_usage\",\"path\":\"/models\"}\n\
- network interfaces/IPs: {\"tool\":\"list_net_interfaces\"}\n\
- CPU/mem/IO PSI pressure: {\"tool\":\"get_psi_pressure\"}\n\
- kernel dmesg/kmsg logs: {\"tool\":\"read_kernel_logs\",\"lines\":15}\n\
- CPU governor/thermals: {\"tool\":\"get_hardware_telemetry\"}\n\
- interface up/down/MTU: {\"tool\":\"set_link_state\",\"iface\":\"eth0\",\"up\":false}\n\
- set CPU governor: {\"tool\":\"set_cpu_governor\",\"governor\":\"performance\"}\n\
- set sysctl: {\"tool\":\"write_sysctl\",\"key\":\"vm.swappiness\",\"value\":\"10\"}\n\
- kill PID: {\"tool\":\"kill_process\",\"pid\":42,\"signal\":\"SIGKILL\"}\n\
- reboot/poweroff: {\"tool\":\"system_reboot\",\"mode\":\"power_off\"}\n\
Reply with ONLY raw JSON.";

/// Gemma 3 backend wrapping `candle_transformers::models::quantized_gemma3::ModelWeights`
/// with a pre-evaluated system-prompt KV cache snapshot.
pub struct Gemma3Backend {
    base_model: ModelWeights,
    system_kv_tokens: usize,
}

impl Gemma3Backend {
    /// Load `quantized_gemma3::ModelWeights` from GGUF over `mmap` and evaluate the
    /// static system prompt once to cache its KV prefix across turns.
    pub fn from_gguf(
        ct: gguf_file::Content,
        cursor: &mut Cursor<&[u8]>,
        tokenizer: &GemmaTokenizer,
    ) -> Result<Self, String> {
        let mut base_model = ModelWeights::from_gguf(ct, cursor, &Device::Cpu)
            .map_err(|e| format!("failed to load gemma3 weights: {e}"))?;

        let sys_text = tokenizer.format_user_prefix(STATIC_SYSTEM_PROMPT);
        let sys_tokens = tokenizer.encode(&sys_text, tokenizer.add_bos_token());
        let system_kv_tokens = sys_tokens.len();

        let sys_tensor = Tensor::new(sys_tokens.as_slice(), &Device::Cpu)
            .and_then(|t| t.unsqueeze(0))
            .map_err(|e| format!("failed to build system prefix tensor: {e}"))?;

        // Populate base_model's internal KV cache once at boot.
        base_model
            .forward(&sys_tensor, 0)
            .map_err(|e| format!("gemma3 system prompt prefill failed: {e}"))?;

        Ok(Self {
            base_model,
            system_kv_tokens,
        })
    }

    pub fn system_kv_tokens(&self) -> usize {
        self.system_kv_tokens
    }

    /// Run a grammar-constrained decode session starting from the cached system-prompt KV prefix.
    pub fn generate_constrained(
        &self,
        tokenizer: &GemmaTokenizer,
        masker: &mut SysAdminToolMasker,
        dynamic_user_turn: &str,
        max_gen_tokens: usize,
    ) -> Result<(String, usize), String> {
        // O(1) Arc refcount clone of weights + cached system KV tensors.
        let mut session = self.base_model.clone();

        let suffix_text = tokenizer.format_user_suffix(dynamic_user_turn);
        let suffix_tokens = tokenizer.encode(&suffix_text, false);
        if suffix_tokens.is_empty() {
            return Err("encoded user turn suffix is empty".to_string());
        }

        // Feed dynamic turn suffix one token at a time (seq_len=1 avoids Candle's
        // quantized_gemma3::LayerWeights::mask index_pos>0 bug while reusing KV cache).
        let mut pos = self.system_kv_tokens;
        let mut last_logits = None;
        for &tok in &suffix_tokens {
            let input = Tensor::new(&[tok], &Device::Cpu)
                .and_then(|t| t.unsqueeze(0))
                .map_err(|e| format!("tensor error: {e}"))?;
            let logits = session
                .forward(&input, pos)
                .map_err(|e| format!("gemma3 prefill step failed: {e}"))?;
            pos += 1;
            last_logits = Some(logits);
        }

        let mut logits = last_logits.ok_or_else(|| "missing prefill logits".to_string())?;
        let mut dfa_state = masker.start_session();
        let mut generated = Vec::with_capacity(max_gen_tokens);

        for _step in 0..max_gen_tokens {
            let mut logits_vec = logits
                .squeeze(0)
                .and_then(|t| t.to_dtype(DType::F32))
                .and_then(|t| t.to_vec1::<f32>())
                .map_err(|e| format!("failed to extract logits: {e}"))?;

            masker.mask_logits(dfa_state, &mut logits_vec);

            let (next_tok, best_logit) = logits_vec
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .ok_or_else(|| "empty vocabulary logits".to_string())?;
            if !best_logit.is_finite() {
                return Err("all grammar-masked logits were -inf".to_string());
            }

            let next_tok_u32 = next_tok as u32;
            match masker.advance(dfa_state, next_tok_u32)? {
                None => break,
                Some(next_state) => {
                    dfa_state = next_state;
                    generated.push(next_tok_u32);
                }
            }

            let input = Tensor::new(&[next_tok_u32], &Device::Cpu)
                .and_then(|t| t.unsqueeze(0))
                .map_err(|e| format!("tensor error: {e}"))?;
            logits = session
                .forward(&input, pos)
                .map_err(|e| format!("gemma3 decode step failed: {e}"))?;
            pos += 1;
        }

        if !masker.is_complete(dfa_state) {
            let partial = tokenizer.decode(&generated, true);
            return Err(format!(
                "decode reached max_gen_tokens ({max_gen_tokens}) before completing JSON: `{partial}`"
            ));
        }

        Ok((tokenizer.decode(&generated, true), generated.len()))
    }
}

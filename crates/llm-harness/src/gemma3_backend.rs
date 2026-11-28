//! Gemma 3 (`FunctionGemma-270M-IT-Q8_0`) inference backend with lazy `mmap`
//! embeddings + tied `lm_head` and zero-copy system-prompt KV prefix caching.
//!
//! Avoids `candle_transformers::models::quantized_gemma3::ModelWeights`'s eager
//! 640 MiB F32 `token_embd.weight` dequantization so the 278 MB model fits comfortably
//! inside a 512 MB RAM VM (~100 MiB anonymous heap RSS).

use candle_core::quantized::{gguf_file, QMatMul};
use candle_core::{DType, Device, IndexOp, Module, Result, Tensor};
use memmap2::Mmap;
use std::io::Cursor;
use std::sync::Arc;
use std::time::Instant;

use crate::grammar::SysAdminToolMasker;
use crate::quantized_gemma4::LazyMmapTable;
use crate::tokenizer::GemmaTokenizer;

/// Split prompt-prefill (TTFT) vs autoregressive token-decode timings for a single pass.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct GenerationTimings {
    pub prefill_tokens: usize,
    pub prefill_us: u64,
    pub decode_tokens: usize,
    pub decode_us: u64,
}

/// Static system prompt evaluated once at load time and cached in the KV prefix for
/// `FunctionGemma-270M` (`is_function_router == true`).
/// Uses compact FunctionGemma `<start_of_turn>developer` + `<start_function_declaration>`
/// framing so `RssAnon` stays well under 350 MiB while routing all `v0.2.0` telemetry,
/// network, package, service, and managed-file intents.
pub const STATIC_SYSTEM_PROMPT: &str = "\
<start_of_turn>developer
Output JSON {\"tool\": ...} matching one declaration:
<start_function_declaration>declaration:list_processes{description:<escape>list top processes eating memory or CPU by RSS<escape>,parameters:{properties:{limit:{type:<escape>INTEGER<escape>}},type:<escape>OBJECT<escape>}}<end_function_declaration>\
<start_function_declaration>declaration:get_memory_stats{description:<escape>read free RAM and system memory usage<escape>,parameters:{type:<escape>OBJECT<escape>}}<end_function_declaration>\
<start_function_declaration>declaration:get_disk_usage{description:<escape>check free disk space on path /<escape>,parameters:{properties:{path:{type:<escape>STRING<escape>}},type:<escape>OBJECT<escape>}}<end_function_declaration>\
<start_function_declaration>declaration:list_net_interfaces{description:<escape>show network interfaces eth0 lo and IP addresses<escape>,parameters:{type:<escape>OBJECT<escape>}}<end_function_declaration>\
<start_function_declaration>declaration:get_psi_pressure{description:<escape>check cpu pressure right now<escape>,parameters:{type:<escape>OBJECT<escape>}}<end_function_declaration>\
<start_function_declaration>declaration:read_kernel_logs{description:<escape>show last 10 kernel log messages<escape>,parameters:{properties:{lines:{type:<escape>INTEGER<escape>}},type:<escape>OBJECT<escape>}}<end_function_declaration>\
<start_function_declaration>declaration:get_hardware_telemetry{description:<escape>read CPU governor and temperatures<escape>,parameters:{type:<escape>OBJECT<escape>}}<end_function_declaration>\
<start_function_declaration>declaration:search_packages{description:<escape>search Alpine packages by keyword<escape>,parameters:{properties:{query:{type:<escape>STRING<escape>}},required:[<escape>query<escape>],type:<escape>OBJECT<escape>}}<end_function_declaration>\
<start_function_declaration>declaration:list_installed_packages{description:<escape>list installed Alpine packages<escape>,parameters:{type:<escape>OBJECT<escape>}}<end_function_declaration>\
<start_function_declaration>declaration:install_package{description:<escape>install Alpine package by name<escape>,parameters:{properties:{name:{type:<escape>STRING<escape>}},required:[<escape>name<escape>],type:<escape>OBJECT<escape>}}<end_function_declaration>\
<start_function_declaration>declaration:remove_package{description:<escape>remove installed Alpine package<escape>,parameters:{properties:{name:{type:<escape>STRING<escape>}},required:[<escape>name<escape>],type:<escape>OBJECT<escape>}}<end_function_declaration>\
<start_function_declaration>declaration:list_services{description:<escape>list supervised services<escape>,parameters:{type:<escape>OBJECT<escape>}}<end_function_declaration>\
<start_function_declaration>declaration:read_service_logs{description:<escape>read logs for a service<escape>,parameters:{properties:{service:{type:<escape>STRING<escape>}},required:[<escape>service<escape>],type:<escape>OBJECT<escape>}}<end_function_declaration>\
<start_function_declaration>declaration:upsert_service{description:<escape>create or start daemon service with binary on port<escape>,parameters:{properties:{binary:{type:<escape>STRING<escape>},port:{type:<escape>INTEGER<escape>},service:{type:<escape>STRING<escape>}},required:[<escape>binary<escape>,<escape>service<escape>],type:<escape>OBJECT<escape>}}<end_function_declaration>\
<start_function_declaration>declaration:control_service{description:<escape>start stop or restart service<escape>,parameters:{properties:{action:{enum:[<escape>start<escape>,<escape>stop<escape>,<escape>restart<escape>],type:<escape>STRING<escape>},service:{type:<escape>STRING<escape>}},required:[<escape>action<escape>,<escape>service<escape>],type:<escape>OBJECT<escape>}}<end_function_declaration>\
<start_function_declaration>declaration:run_package_binary{description:<escape>run installed binary command<escape>,parameters:{properties:{binary:{type:<escape>STRING<escape>}},required:[<escape>binary<escape>],type:<escape>OBJECT<escape>}}<end_function_declaration>\
<start_function_declaration>declaration:read_config_file{description:<escape>read config file path<escape>,parameters:{properties:{file_path:{type:<escape>STRING<escape>}},required:[<escape>file_path<escape>],type:<escape>OBJECT<escape>}}<end_function_declaration>\
<start_function_declaration>declaration:write_managed_file{description:<escape>write content to managed file path<escape>,parameters:{properties:{content:{type:<escape>STRING<escape>},file_path:{type:<escape>STRING<escape>}},required:[<escape>content<escape>,<escape>file_path<escape>],type:<escape>OBJECT<escape>}}<end_function_declaration>\
<start_function_declaration>declaration:gpio_read{description:<escape>read GPIO pin<escape>,parameters:{properties:{pin:{type:<escape>INTEGER<escape>}},required:[<escape>pin<escape>],type:<escape>OBJECT<escape>}}<end_function_declaration>\
<start_function_declaration>declaration:gpio_write{description:<escape>drive GPIO pin high or low<escape>,parameters:{properties:{high:{type:<escape>BOOLEAN<escape>},pin:{type:<escape>INTEGER<escape>}},required:[<escape>high<escape>,<escape>pin<escape>],type:<escape>OBJECT<escape>}}<end_function_declaration>\
<start_function_declaration>declaration:i2c_read_reg{description:<escape>read I2C register<escape>,parameters:{properties:{addr:{type:<escape>INTEGER<escape>},bus:{type:<escape>INTEGER<escape>},reg:{type:<escape>INTEGER<escape>}},required:[<escape>addr<escape>,<escape>bus<escape>,<escape>reg<escape>],type:<escape>OBJECT<escape>}}<end_function_declaration>\
<start_function_declaration>declaration:run_script{description:<escape>execute .svc0 script<escape>,parameters:{properties:{script:{type:<escape>STRING<escape>}},required:[<escape>script<escape>],type:<escape>OBJECT<escape>}}<end_function_declaration>\
<start_function_declaration>declaration:get_wifi_status{description:<escape>check Wi-Fi wireless connection status and SSID<escape>,parameters:{type:<escape>OBJECT<escape>}}<end_function_declaration>\
<start_function_declaration>declaration:scan_wifi_networks{description:<escape>scan nearby Wi-Fi networks and SSIDs<escape>,parameters:{type:<escape>OBJECT<escape>}}<end_function_declaration>\
<start_function_declaration>declaration:connect_wifi{description:<escape>connect Wi-Fi wlan0 to SSID with optional WPA password psk<escape>,parameters:{properties:{psk:{type:<escape>STRING<escape>},ssid:{type:<escape>STRING<escape>}},required:[<escape>ssid<escape>],type:<escape>OBJECT<escape>}}<end_function_declaration>\
<start_function_declaration>declaration:set_link_state{description:<escape>set link state up or down for network interface eth0<escape>,parameters:{properties:{iface:{type:<escape>STRING<escape>},up:{type:<escape>BOOLEAN<escape>}},required:[<escape>iface<escape>,<escape>up<escape>],type:<escape>OBJECT<escape>}}<end_function_declaration>\
<start_function_declaration>declaration:set_cpu_governor{description:<escape>set CPU scaling governor<escape>,parameters:{properties:{governor:{enum:[<escape>performance<escape>,<escape>schedutil<escape>,<escape>powersave<escape>],type:<escape>STRING<escape>}},required:[<escape>governor<escape>],type:<escape>OBJECT<escape>}}<end_function_declaration>\
<start_function_declaration>declaration:write_sysctl{description:<escape>write kernel sysctl key=value<escape>,parameters:{properties:{key:{type:<escape>STRING<escape>},value:{type:<escape>STRING<escape>}},required:[<escape>key<escape>,<escape>value<escape>],type:<escape>OBJECT<escape>}}<end_function_declaration>\
<start_function_declaration>declaration:kill_process{description:<escape>kill process PID with SIGTERM or SIGKILL<escape>,parameters:{properties:{pid:{type:<escape>INTEGER<escape>},signal:{enum:[<escape>SIGTERM<escape>,<escape>SIGKILL<escape>],type:<escape>STRING<escape>}},required:[<escape>pid<escape>,<escape>signal<escape>],type:<escape>OBJECT<escape>}}<end_function_declaration>\
<start_function_declaration>declaration:system_reboot{description:<escape>power off or restart machine<escape>,parameters:{properties:{mode:{enum:[<escape>power_off<escape>,<escape>restart<escape>],type:<escape>STRING<escape>}},required:[<escape>mode<escape>],type:<escape>OBJECT<escape>}}<end_function_declaration><end_of_turn>
<start_of_turn>user";

const MAX_CACHED_POS: usize = 4096;
const DEFAULT_SLIDING_WINDOW_TYPE: usize = 6;
const DEFAULT_ROPE_FREQUENCY: f32 = 1_000_000.0;
const DEFAULT_ROPE_FREQUENCY_SLIDING: f32 = 10_000.0;

#[derive(Debug, Clone)]
struct RmsNorm {
    weight: Tensor,
    eps: f32,
}

impl RmsNorm {
    fn from_qtensor(t: candle_core::quantized::QTensor, eps: f64) -> Result<Self> {
        let weight = t.dequantize(&Device::Cpu)?.to_dtype(DType::F32)?;
        Ok(Self {
            weight,
            eps: eps as f32,
        })
    }
}

impl Module for RmsNorm {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        candle_nn::ops::rms_norm(x, &self.weight, self.eps)
    }
}

#[derive(Debug, Clone)]
struct RotaryEmbedding {
    sin: Tensor,
    cos: Tensor,
}

impl RotaryEmbedding {
    fn new(head_dim: usize, rope_frequency: f32, device: &Device) -> Result<Self> {
        let theta: Vec<f32> = (0..head_dim)
            .step_by(2)
            .map(|i| 1.0f32 / rope_frequency.powf(i as f32 / head_dim as f32))
            .collect();
        let theta = Tensor::new(theta.as_slice(), device)?;
        let idx_theta = Tensor::arange(0, MAX_CACHED_POS as u32, device)?
            .to_dtype(DType::F32)?
            .reshape((MAX_CACHED_POS, 1))?
            .matmul(&theta.reshape((1, theta.elem_count()))?)?;
        Ok(Self {
            sin: idx_theta.sin()?,
            cos: idx_theta.cos()?,
        })
    }

    fn apply_rotary_emb_qkv(
        &self,
        q: &Tensor,
        k: &Tensor,
        index_pos: usize,
    ) -> Result<(Tensor, Tensor)> {
        let (_b, _h, seq_len, _d) = q.dims4()?;
        let cos = self.cos.narrow(0, index_pos, seq_len)?;
        let sin = self.sin.narrow(0, index_pos, seq_len)?;
        let q_embed = candle_nn::rotary_emb::rope(&q.contiguous()?, &cos, &sin)?;
        let k_embed = candle_nn::rotary_emb::rope(&k.contiguous()?, &cos, &sin)?;
        Ok((q_embed, k_embed))
    }
}

#[derive(Debug, Clone)]
struct Mlp {
    gate: QMatMul,
    up: QMatMul,
    down: QMatMul,
}

impl Module for Mlp {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let gate = xs.apply(&self.gate)?.gelu()?;
        let up = xs.apply(&self.up)?;
        (gate * up)?.apply(&self.down)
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
struct LayerWeights {
    attention_wq: QMatMul,
    attention_wk: QMatMul,
    attention_wv: QMatMul,
    attention_wo: QMatMul,
    attention_q_norm: RmsNorm,
    attention_k_norm: RmsNorm,
    attention_norm: RmsNorm,
    post_attention_norm: RmsNorm,
    ffn_norm: RmsNorm,
    post_ffn_norm: RmsNorm,
    mlp: Mlp,
    n_head: usize,
    n_kv_head: usize,
    head_dim: usize,
    q_dim: usize,
    sliding_window_size: Option<usize>,
    rotary_embedding: Arc<RotaryEmbedding>,
    kv_cache: Option<(Tensor, Tensor)>,
}

impl LayerWeights {
    fn prepare_mask(
        &self,
        b_sz: usize,
        seq_len: usize,
        total_kv_len: usize,
        index_pos: usize,
        device: &Device,
    ) -> Result<Option<Tensor>> {
        let needs_causal = seq_len > 1;
        let needs_window = self
            .sliding_window_size
            .is_some_and(|w| total_kv_len > w);
        if !needs_causal && !needs_window {
            return Ok(None);
        }
        let mut data = vec![0.0f32; seq_len * total_kv_len];
        for i in 0..seq_len {
            let q_abs = index_pos + i;
            for j in 0..total_kv_len {
                let masked = j > q_abs
                    || self
                        .sliding_window_size
                        .is_some_and(|w| q_abs.saturating_sub(j) >= w);
                if masked {
                    data[i * total_kv_len + j] = f32::NEG_INFINITY;
                }
            }
        }
        let mask = Tensor::from_vec(data, (1, 1, seq_len, total_kv_len), device)?
            .expand((b_sz, 1, seq_len, total_kv_len))?;
        Ok(Some(mask))
    }

    fn forward_attn(&mut self, x: &Tensor, index_pos: usize) -> Result<Tensor> {
        let (b_sz, seq_len, _) = x.dims3()?;

        let q = x
            .apply(&self.attention_wq)?
            .reshape((b_sz, seq_len, self.n_head, self.head_dim))?
            .transpose(1, 2)?;
        let k = x
            .apply(&self.attention_wk)?
            .reshape((b_sz, seq_len, self.n_kv_head, self.head_dim))?
            .transpose(1, 2)?;
        let v = x
            .apply(&self.attention_wv)?
            .reshape((b_sz, seq_len, self.n_kv_head, self.head_dim))?
            .transpose(1, 2)?;

        let q = self.attention_q_norm.forward(&q.contiguous()?)?;
        let k = self.attention_k_norm.forward(&k.contiguous()?)?;
        let (q, k) = self
            .rotary_embedding
            .apply_rotary_emb_qkv(&q, &k, index_pos)?;

        let (k, v) = match &self.kv_cache {
            Some((k_cache, v_cache)) if index_pos > 0 => (
                Tensor::cat(&[k_cache, &k], 2)?,
                Tensor::cat(&[v_cache, &v], 2)?,
            ),
            _ => (k, v),
        };
        self.kv_cache = Some((k.clone(), v.clone()));

        let total_kv_len = k.dim(2)?;
        let n_rep = self.n_head / self.n_kv_head;
        let k = repeat_kv(k, n_rep)?.contiguous()?;
        let v = repeat_kv(v, n_rep)?.contiguous()?;

        let scale = 1.0 / (self.head_dim as f64).sqrt();
        let mut attn_weights = (q.matmul(&k.transpose(2, 3)?)? * scale)?;
        if let Some(mask) =
            self.prepare_mask(b_sz, seq_len, total_kv_len, index_pos, x.device())?
        {
            attn_weights = attn_weights.broadcast_add(&mask)?;
        }

        let attn_weights = candle_nn::ops::softmax_last_dim(&attn_weights)?;
        let attn_output = attn_weights
            .matmul(&v)?
            .transpose(1, 2)?
            .reshape((b_sz, seq_len, self.q_dim))?;

        attn_output.apply(&self.attention_wo)
    }
}

#[derive(Debug, Clone)]
enum OutputHead {
    LazyTied(LazyMmapTable),
    Owned(QMatMul),
}

impl OutputHead {
    fn forward_dense(&self, x: &Tensor) -> Result<Vec<f32>> {
        match self {
            Self::LazyTied(tbl) => tbl
                .matvec_f32(x)?
                .squeeze(0)?
                .to_dtype(DType::F32)?
                .to_vec1::<f32>(),
            Self::Owned(qm) => x
                .apply(qm)?
                .squeeze(0)?
                .to_dtype(DType::F32)?
                .to_vec1::<f32>(),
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

#[derive(Debug, Clone)]
struct LazyGemma3Model {
    tok_embeddings: LazyMmapTable,
    embedding_length: usize,
    layers: Vec<LayerWeights>,
    norm: RmsNorm,
    output: OutputHead,
}

impl LazyGemma3Model {
    fn from_gguf(
        mmap: Arc<Mmap>,
        ct: &gguf_file::Content,
        reader: &mut Cursor<&[u8]>,
        device: &Device,
    ) -> Result<Self> {
        let prefix = ["gemma3", "gemma2", "gemma", "gemma-embedding"]
            .iter()
            .find(|p| {
                ct.metadata
                    .contains_key(&format!("{p}.attention.head_count"))
            })
            .copied()
            .unwrap_or("gemma3");

        let md_get = |s: &str| {
            let key = format!("{prefix}.{s}");
            ct.metadata
                .get(&key)
                .ok_or_else(|| candle_core::Error::Msg(format!("cannot find {key} in metadata")))
        };

        let head_count = md_get("attention.head_count")?.to_u32()? as usize;
        let head_count_kv = md_get("attention.head_count_kv")?.to_u32()? as usize;
        let block_count = md_get("block_count")?.to_u32()? as usize;
        let embedding_length = md_get("embedding_length")?.to_u32()? as usize;
        let key_length = md_get("attention.key_length")?.to_u32()? as usize;
        let rms_norm_eps = md_get("attention.layer_norm_rms_epsilon")?.to_f32()? as f64;
        let sliding_window_size = md_get("attention.sliding_window")?.to_u32()? as usize;
        let sliding_window_type = md_get("attention.sliding_window_type")
            .and_then(|m| Ok(m.to_u32()? as usize))
            .unwrap_or(DEFAULT_SLIDING_WINDOW_TYPE);
        let rope_freq_base = md_get("rope.freq_base")
            .and_then(|m| m.to_f32())
            .unwrap_or(DEFAULT_ROPE_FREQUENCY);
        let rope_freq_base_sliding = md_get("rope.local_freq_base")
            .and_then(|m| m.to_f32())
            .unwrap_or(DEFAULT_ROPE_FREQUENCY_SLIDING);

        let q_dim = head_count * key_length;
        let tok_embeddings = LazyMmapTable::from_gguf(mmap, ct, "token_embd.weight")?;
        let norm = RmsNorm::from_qtensor(ct.tensor(reader, "output_norm.weight", device)?, rms_norm_eps)?;
        let output = match ct.tensor(reader, "output.weight", device) {
            Ok(t) => OutputHead::Owned(QMatMul::from_qtensor(t)?),
            Err(_) => OutputHead::LazyTied(tok_embeddings.clone()),
        };

        let rope_global = Arc::new(RotaryEmbedding::new(key_length, rope_freq_base, device)?);
        let rope_sliding = Arc::new(RotaryEmbedding::new(
            key_length,
            rope_freq_base_sliding,
            device,
        )?);

        let mut layers = Vec::with_capacity(block_count);
        for layer_idx in 0..block_count {
            let p = format!("blk.{layer_idx}");
            let is_sliding = (layer_idx + 1) % sliding_window_type > 0;
            let sliding_window_size = is_sliding.then_some(sliding_window_size);
            let rotary_embedding = if is_sliding {
                rope_sliding.clone()
            } else {
                rope_global.clone()
            };

            layers.push(LayerWeights {
                attention_wq: QMatMul::from_qtensor(ct.tensor(reader, &format!("{p}.attn_q.weight"), device)?)?,
                attention_wk: QMatMul::from_qtensor(ct.tensor(reader, &format!("{p}.attn_k.weight"), device)?)?,
                attention_wv: QMatMul::from_qtensor(ct.tensor(reader, &format!("{p}.attn_v.weight"), device)?)?,
                attention_wo: QMatMul::from_qtensor(ct.tensor(reader, &format!("{p}.attn_output.weight"), device)?)?,
                attention_q_norm: RmsNorm::from_qtensor(ct.tensor(reader, &format!("{p}.attn_q_norm.weight"), device)?, rms_norm_eps)?,
                attention_k_norm: RmsNorm::from_qtensor(ct.tensor(reader, &format!("{p}.attn_k_norm.weight"), device)?, rms_norm_eps)?,
                attention_norm: RmsNorm::from_qtensor(ct.tensor(reader, &format!("{p}.attn_norm.weight"), device)?, rms_norm_eps)?,
                post_attention_norm: RmsNorm::from_qtensor(ct.tensor(reader, &format!("{p}.post_attention_norm.weight"), device)?, rms_norm_eps)?,
                ffn_norm: RmsNorm::from_qtensor(ct.tensor(reader, &format!("{p}.ffn_norm.weight"), device)?, rms_norm_eps)?,
                post_ffn_norm: RmsNorm::from_qtensor(ct.tensor(reader, &format!("{p}.post_ffw_norm.weight"), device)?, rms_norm_eps)?,
                mlp: Mlp {
                    gate: QMatMul::from_qtensor(ct.tensor(reader, &format!("{p}.ffn_gate.weight"), device)?)?,
                    up: QMatMul::from_qtensor(ct.tensor(reader, &format!("{p}.ffn_up.weight"), device)?)?,
                    down: QMatMul::from_qtensor(ct.tensor(reader, &format!("{p}.ffn_down.weight"), device)?)?,
                },
                n_head: head_count,
                n_kv_head: head_count_kv,
                head_dim: key_length,
                q_dim,
                sliding_window_size,
                rotary_embedding,
                kv_cache: None,
            });
        }

        Ok(Self {
            tok_embeddings,
            embedding_length,
            layers,
            norm,
            output,
        })
    }

    fn forward_prefill_only(&mut self, x: &Tensor, index_pos: usize) -> Result<()> {
        let _ = self.forward_hidden(x, index_pos)?;
        Ok(())
    }

    fn forward_dense(&mut self, x: &Tensor, index_pos: usize) -> Result<Vec<f32>> {
        let normed = self.forward_hidden(x, index_pos)?;
        self.output.forward_dense(&normed)
    }

    fn forward_subset(
        &mut self,
        x: &Tensor,
        index_pos: usize,
        allowed_ids: &[u32],
    ) -> Result<Vec<(u32, f32)>> {
        let normed = self.forward_hidden(x, index_pos)?;
        self.output.forward_subset(&normed, allowed_ids)
    }

    fn forward_hidden(&mut self, x: &Tensor, index_pos: usize) -> Result<Tensor> {
        let (b_sz, seq_len) = x.dims2()?;
        let flat_ids = x.flatten_all()?.to_vec1::<u32>()?;
        let mut layer_in = (self
            .tok_embeddings
            .lookup_rows(&flat_ids, x.device())?
            .reshape((b_sz, seq_len, self.embedding_length))?
            * (self.embedding_length as f64).sqrt())?;

        for layer in &mut self.layers {
            let residual = &layer_in;
            let h = layer.attention_norm.forward(&layer_in)?;
            let h = layer.forward_attn(&h, index_pos)?;
            let h = layer.post_attention_norm.forward(&h)?;
            let h = (h + residual)?;

            let residual = &h;
            let x_ff = layer.ffn_norm.forward(&h)?;
            let x_ff = layer.mlp.forward(&x_ff)?;
            let x_ff = layer.post_ffn_norm.forward(&x_ff)?;
            layer_in = (x_ff + residual)?;
        }

        let last = layer_in.i((.., seq_len - 1, ..))?;
        self.norm.forward(&last)
    }
}

/// Gemma 3 backend with lazy `mmap` embeddings/lm_head and pre-evaluated system KV cache.
pub struct Gemma3Backend {
    base_model: LazyGemma3Model,
    system_kv_tokens: usize,
    system_kv_prefill_ms: u64,
}

impl Gemma3Backend {
    /// Load lazy `Gemma3` weights over `mmap` without running system prompt prefill yet,
    /// allowing callers to drop transient GGUF metadata tables before prefill allocates KV tensors.
    pub fn load_unprefilled(
        mmap: Arc<Mmap>,
        ct: &gguf_file::Content,
        cursor: &mut Cursor<&[u8]>,
    ) -> std::result::Result<Self, String> {
        let base_model = LazyGemma3Model::from_gguf(mmap, ct, cursor, &Device::Cpu)
            .map_err(|e| format!("failed to load gemma3 weights: {e}"))?;
        Ok(Self {
            base_model,
            system_kv_tokens: 0,
            system_kv_prefill_ms: 0,
        })
    }

    /// Evaluate `sys_text` once into the cached KV prefix.
    pub fn prefill_system_prompt(
        &mut self,
        tokenizer: &GemmaTokenizer,
        sys_text: &str,
    ) -> std::result::Result<(), String> {
        let sys_tokens = tokenizer.encode(sys_text, tokenizer.add_bos_token());
        self.system_kv_tokens = sys_tokens.len();

        let sys_tensor = Tensor::new(sys_tokens.as_slice(), &Device::Cpu)
            .and_then(|t| t.unsqueeze(0))
            .map_err(|e| format!("failed to build system prefix tensor: {e}"))?;

        let t_prefill = Instant::now();
        self.base_model
            .forward_prefill_only(&sys_tensor, 0)
            .map_err(|e| format!("gemma3 system prompt prefill failed: {e}"))?;
        self.system_kv_prefill_ms = t_prefill.elapsed().as_millis() as u64;
        Ok(())
    }

    /// Load lazy `Gemma3` weights over `mmap` and evaluate `STATIC_SYSTEM_PROMPT` once.
    pub fn from_gguf(
        mmap: Arc<Mmap>,
        ct: &gguf_file::Content,
        cursor: &mut Cursor<&[u8]>,
        tokenizer: &GemmaTokenizer,
    ) -> std::result::Result<Self, String> {
        let sys_text = tokenizer.format_user_prefix(STATIC_SYSTEM_PROMPT);
        Self::from_gguf_with_prefix_text(mmap, ct, cursor, tokenizer, &sys_text)
    }

    /// Load lazy `Gemma3` weights over `mmap` and evaluate an explicit formatted prefix string
    /// (used for general conversational `Gemma 3 1B/4B` models when `is_function_router == false`).
    pub fn from_gguf_with_prefix_text(
        mmap: Arc<Mmap>,
        ct: &gguf_file::Content,
        cursor: &mut Cursor<&[u8]>,
        tokenizer: &GemmaTokenizer,
        sys_text: &str,
    ) -> std::result::Result<Self, String> {
        let mut backend = Self::load_unprefilled(mmap, ct, cursor)?;
        backend.prefill_system_prompt(tokenizer, sys_text)?;
        Ok(backend)
    }

    pub fn system_kv_tokens(&self) -> usize {
        self.system_kv_tokens
    }

    pub fn system_kv_prefill_ms(&self) -> u64 {
        self.system_kv_prefill_ms
    }

    /// Run a grammar-constrained decode session starting from the cached `STATIC_SYSTEM_PROMPT`
    /// open user turn (`format_user_suffix`).
    pub fn generate_constrained(
        &self,
        tokenizer: &GemmaTokenizer,
        masker: &mut SysAdminToolMasker,
        dynamic_user_turn: &str,
        max_gen_tokens: usize,
    ) -> std::result::Result<(String, usize), String> {
        let (json, timings) = self.generate_constrained_timed(
            tokenizer,
            masker,
            dynamic_user_turn,
            max_gen_tokens,
        )?;
        Ok((json, timings.decode_tokens))
    }

    /// Phase-timed variant of [`Self::generate_constrained`].
    pub fn generate_constrained_timed(
        &self,
        tokenizer: &GemmaTokenizer,
        masker: &mut SysAdminToolMasker,
        dynamic_user_turn: &str,
        max_gen_tokens: usize,
    ) -> std::result::Result<(String, GenerationTimings), String> {
        let suffix_text = tokenizer.format_user_suffix(dynamic_user_turn);
        self.generate_constrained_raw_suffix_timed(tokenizer, masker, &suffix_text, max_gen_tokens)
    }

    /// Run a grammar-constrained decode session over an already turn-formatted suffix string
    /// starting at `self.system_kv_tokens`.
    pub fn generate_constrained_raw_suffix(
        &self,
        tokenizer: &GemmaTokenizer,
        masker: &mut SysAdminToolMasker,
        suffix_text: &str,
        max_gen_tokens: usize,
    ) -> std::result::Result<(String, usize), String> {
        let (json, timings) = self.generate_constrained_raw_suffix_timed(
            tokenizer,
            masker,
            suffix_text,
            max_gen_tokens,
        )?;
        Ok((json, timings.decode_tokens))
    }

    /// Phase-timed variant of [`Self::generate_constrained_raw_suffix`] separating suffix prefill
    /// (`prefill_us` / TTFT) from DFA-masked autoregressive token decode (`decode_us`).
    pub fn generate_constrained_raw_suffix_timed(
        &self,
        tokenizer: &GemmaTokenizer,
        masker: &mut SysAdminToolMasker,
        suffix_text: &str,
        max_gen_tokens: usize,
    ) -> std::result::Result<(String, GenerationTimings), String> {
        // O(1) Arc refcount clone of weights + cached system KV tensors.
        let mut session = self.base_model.clone();

        let suffix_tokens = tokenizer.encode(suffix_text, false);
        if suffix_tokens.is_empty() {
            return Err("encoded user turn suffix is empty".to_string());
        }
        let prefill_tokens = suffix_tokens.len();

        let mut dfa_state = masker.start_session();
        let mut allowed_ids = masker.allowed_token_ids(dfa_state);

        // Batch prefill dynamic suffix tokens directly on top of the cached system KV prefix,
        // computing lm_head ONLY over the DFA-allowed token subset.
        let t_prefill = Instant::now();
        let suffix_tensor = Tensor::new(suffix_tokens.as_slice(), &Device::Cpu)
            .and_then(|t| t.unsqueeze(0))
            .map_err(|e| format!("tensor error: {e}"))?;
        let mut logit_pairs = session
            .forward_subset(&suffix_tensor, self.system_kv_tokens, &allowed_ids)
            .map_err(|e| format!("gemma3 suffix prefill failed: {e}"))?;
        let prefill_us = t_prefill.elapsed().as_micros() as u64;

        let t_decode = Instant::now();
        let mut pos = self.system_kv_tokens + prefill_tokens;
        let mut generated = Vec::with_capacity(max_gen_tokens);

        for _step in 0..max_gen_tokens {
            let (next_tok_u32, best_logit) = logit_pairs
                .iter()
                .copied()
                .max_by(|a, b| a.1.total_cmp(&b.1))
                .ok_or_else(|| "no grammar-allowed logits available".to_string())?;
            if !best_logit.is_finite() {
                return Err("all grammar-masked logits were -inf".to_string());
            }

            match masker.advance(dfa_state, next_tok_u32)? {
                None => break,
                Some(next_state) => {
                    dfa_state = next_state;
                    generated.push(next_tok_u32);
                }
            }

            allowed_ids = masker.allowed_token_ids(dfa_state);
            let input = Tensor::new(&[next_tok_u32], &Device::Cpu)
                .and_then(|t| t.unsqueeze(0))
                .map_err(|e| format!("tensor error: {e}"))?;
            logit_pairs = session
                .forward_subset(&input, pos, &allowed_ids)
                .map_err(|e| format!("gemma3 decode step failed: {e}"))?;
            pos += 1;
        }
        let decode_us = t_decode.elapsed().as_micros() as u64;

        if !masker.is_complete(dfa_state) {
            let partial = tokenizer.decode(&generated, true);
            return Err(format!(
                "decode reached max_gen_tokens ({max_gen_tokens}) before completing JSON: `{partial}`"
            ));
        }

        let timings = GenerationTimings {
            prefill_tokens,
            prefill_us,
            decode_tokens: generated.len(),
            decode_us,
        };
        Ok((tokenizer.decode(&generated, true), timings))
    }

    /// Run greedy unconstrained plain-English token generation starting at `self.system_kv_tokens`,
    /// masking non-stop control/special tokens (`allowed_mask[id] == false`) to `-inf` and invoking
    /// `on_token_id` live as each token is decoded.
    pub fn stream_unconstrained_raw_suffix<F>(
        &self,
        tokenizer: &GemmaTokenizer,
        suffix_text: &str,
        max_gen_tokens: usize,
        allowed_mask: &[bool],
        stop_ids: &[u32],
        on_token_id: F,
    ) -> std::result::Result<(), String>
    where
        F: FnMut(u32),
    {
        let _ = self.stream_unconstrained_raw_suffix_timed(
            tokenizer,
            suffix_text,
            max_gen_tokens,
            allowed_mask,
            stop_ids,
            on_token_id,
        )?;
        Ok(())
    }

    /// Phase-timed variant of [`Self::stream_unconstrained_raw_suffix`].
    pub fn stream_unconstrained_raw_suffix_timed<F>(
        &self,
        tokenizer: &GemmaTokenizer,
        suffix_text: &str,
        max_gen_tokens: usize,
        allowed_mask: &[bool],
        stop_ids: &[u32],
        mut on_token_id: F,
    ) -> std::result::Result<GenerationTimings, String>
    where
        F: FnMut(u32),
    {
        let mut session = self.base_model.clone();
        let suffix_tokens = tokenizer.encode(suffix_text, false);
        if suffix_tokens.is_empty() {
            return Err("encoded reply suffix is empty".to_string());
        }
        let prefill_tokens = suffix_tokens.len();

        let t_prefill = Instant::now();
        let suffix_tensor = Tensor::new(suffix_tokens.as_slice(), &Device::Cpu)
            .and_then(|t| t.unsqueeze(0))
            .map_err(|e| format!("tensor error: {e}"))?;
        let mut logits = session
            .forward_dense(&suffix_tensor, self.system_kv_tokens)
            .map_err(|e| format!("gemma3 reply prefill failed: {e}"))?;
        let prefill_us = t_prefill.elapsed().as_micros() as u64;

        let t_decode = Instant::now();
        let mut pos = self.system_kv_tokens + prefill_tokens;
        let mut decode_tokens = 0usize;

        for _step in 0..max_gen_tokens {
            let Some(next_tok_u32) = select_masked_argmax(&logits, allowed_mask) else {
                break;
            };
            if stop_ids.contains(&next_tok_u32) {
                break;
            }
            decode_tokens += 1;
            on_token_id(next_tok_u32);

            let input = Tensor::new(&[next_tok_u32], &Device::Cpu)
                .and_then(|t| t.unsqueeze(0))
                .map_err(|e| format!("tensor error: {e}"))?;
            logits = session
                .forward_dense(&input, pos)
                .map_err(|e| format!("gemma3 reply decode step failed: {e}"))?;
            pos += 1;
        }
        let decode_us = t_decode.elapsed().as_micros() as u64;

        Ok(GenerationTimings {
            prefill_tokens,
            prefill_us,
            decode_tokens,
            decode_us,
        })
    }
}

pub(crate) fn select_masked_argmax(logits: &[f32], allowed_mask: &[bool]) -> Option<u32> {
    let mut best_id: Option<u32> = None;
    let mut best_val = f32::NEG_INFINITY;
    for (i, &val) in logits.iter().enumerate() {
        if allowed_mask.get(i).copied().unwrap_or(false) && val.is_finite() && val > best_val {
            best_val = val;
            best_id = Some(i as u32);
        }
    }
    best_id
}

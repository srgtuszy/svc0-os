# Pure-Rust Gemma GGUF Reference Specification (`crates/llm-harness`)

Verified empirically against `ggml-org/functiongemma-270m-it-GGUF` (`functiongemma-270m-it-q8_0.gguf`, 278 MB), `ggml-org/gemma-4-E2B-it-GGUF` (`gemma-4-E2B-it-Q4_0.gguf`, 2.71 GB), `candle-core 0.11.1`, and upstream `llama.cpp/src/models/gemma4.cpp`.

---

## 1. Two-Tier Model Profiles

| Profile | File on `/models/model.gguf` | `general.architecture` | Loader in `crates/llm-harness` |
| :--- | :--- | :--- | :--- |
| **`tiny` (Default)** | `functiongemma-270m-it-q8_0.gguf` (278 MB) | `gemma3` | `candle_transformers::models::quantized_gemma3::ModelWeights` |
| **`gemma4` (Edge)** | `gemma-4-E2B-it-Q4_0.gguf` (2.71 GB) | `gemma4` | Custom `quantized_gemma4` in `crates/llm-harness` |

Both GGUF files embed the full SentencePiece/BPE vocabulary inside GGUF metadata (`tokenizer.ggml.tokens`, `tokenizer.ggml.scores`, `tokenizer.ggml.token_type`, `tokenizer.ggml.bos_token_id = 2`, `tokenizer.ggml.eos_token_id = 1`), so **no external `tokenizer.json` file is required**.

---

## 2. `candle-core 0.11.1` GGUF & `mmap` Compatibility Notes

1. **All `Gemma 4 E2B` tensor `ggml_type` IDs are supported in `candle_core::quantized::GgmlDType`:**
   - `0` = `F32` (`output_norm`, `attn_norm`, `rope_freqs`, `layer_output_scale`, etc.)
   - `2` = `Q4_0` (linear weights + `per_layer_token_embd.weight`)
   - `8` = `Q8_0` (`token_embd.weight`)
   - `30` = `BF16` (`per_layer_model_proj.weight` — supported at `candle-core-0.11.1/src/quantized/mod.rs:321`)
2. **Elastic Read-Only `mmap(2)` (Zero `mlock`, Lazy PLE Paging):**
   - Open `/models/model.gguf` and map via `unsafe { memmap2::MmapOptions::new().map(&file) }` (never call `mlock`).
   - Parse the GGUF header over `std::io::Cursor::new(&mmap[..])` **or** keep raw byte offsets for `per_layer_token_embd.weight` (`[8960, 262144]` in `Q4_0`, ~1.32 GB on disk!).
   - **CRITICAL MEMORY OPTIMIZATION:** Do NOT eagerly call `ct.tensor(&mut reader, "per_layer_token_embd.weight", &Device::Cpu)` if that copies 1.32 GB into anonymous heap RAM! Instead, record `per_layer_token_embd.weight`'s byte offset `(tensor_data_offset + info.offset)` inside the `memmap2::Mmap` slice and dequantize **only the single 8,960-element `Q4_0` row (`8960 / 32 * 18 = 5,040 bytes`) per input token ID** on demand directly from the `mmap` slice! That keeps `Gemma 4 E2B` anonymous RSS under ~1.5 GB while leaving the 1.32 GB PLE table 100% page-cache backed over `virtio-blk`!

---

## 3. Exact `Gemma 4 E2B` Hyperparameters & Tensor Names

### GGUF Metadata Keys (`gemma-4-E2B-it-Q4_0.gguf`)
- `gemma4.block_count = 35` (`il in 0..35`)
- `gemma4.embedding_length = 1536` (`n_embd`)
- `gemma4.feed_forward_length = [6144; 15] ++ [12288; 20]` (layers `0..=14` have `n_ff = 6144`; layers `15..=34` have double-wide `n_ff = 12288`)
- `gemma4.attention.head_count = 8` (`n_head`), `gemma4.attention.head_count_kv = 1` (`n_head_kv`)
- `gemma4.attention.sliding_window_pattern`: length-35 bool array (`true` = SWA layer; every 5th layer `il in {4, 9, 14, 19, 24, 29, 34}` is `false` = Full/Global attention)
- **SWA layers (`is_swa == true`):** `head_dim = 256` (`key_length_swa = 256`), `rope_dim = 256`, `rope_freq_base_swa = 10_000.0`, `sliding_window = 512`
- **Full-attention layers (`is_swa == false`):** `head_dim = 512` (`key_length = 512`), `rope_dim = 512`, `rope_freq_base = 1_000_000.0`, scaled per frequency bin by `rope_freqs.weight` (`dims = [256]`, `F32` — `freq_factors` in `ggml_rope_ext`: `theta_i = base^(-2i/d) / freq_factors[i]`)
- `gemma4.attention.layer_norm_rms_epsilon = 1e-6`
- `gemma4.attention.shared_kv_layers = 20` -> `n_layer_kv_from_start = 35 - 20 = 15`
- `gemma4.embedding_length_per_layer_input = 256` (`n_embd_per_layer`)
- `gemma4.final_logit_softcapping = 30.0`

### Global Tensors
- `token_embd.weight`: `[1536, 262144]` (`Q8_0`) — also tied as `output` (`lm_head`) since `output.weight` is absent!
- `output_norm.weight`: `[1536]` (`F32`)
- `rope_freqs.weight`: `[256]` (`F32`) — frequency factors for Full-Attention (`!is_swa`) layers
- `per_layer_token_embd.weight`: `[8960, 262144]` (`Q4_0`, where `8960 = 256 * 35`) — **dequantize lazily per token from `mmap`!**
- `per_layer_model_proj.weight`: `[1536, 8960]` (`BF16`)
- `per_layer_proj_norm.weight`: `[256]` (`F32`)

### Per-Layer Tensors (`blk.{il}.*`)
- Always present (`0..35`):
  - `blk.{il}.attn_norm.weight`: `[1536]` (`F32`)
  - `blk.{il}.attn_q.weight`: `[1536, 8 * head_dim]` (`Q4_0`: `[1536, 2048]` on SWA, `[1536, 4096]` on Full)
  - `blk.{il}.attn_q_norm.weight`: `[head_dim]` (`F32`)
  - `blk.{il}.attn_output.weight`: `[8 * head_dim, 1536]` (`Q4_0`)
  - `blk.{il}.post_attention_norm.weight`: `[1536]` (`F32`)
  - `blk.{il}.ffn_norm.weight`: `[1536]` (`F32`)
  - `blk.{il}.ffn_gate.weight`: `[1536, n_ff]` (`Q4_0`)
  - `blk.{il}.ffn_up.weight`: `[1536, n_ff]` (`Q4_0`)
  - `blk.{il}.ffn_down.weight`: `[n_ff, 1536]` (`Q4_0`)
  - `blk.{il}.post_ffw_norm.weight`: `[1536]` (`F32`)
  - `blk.{il}.inp_gate.weight`: `[1536, 256]` (`Q4_0`) — PLE gate (`LLM_TENSOR_PER_LAYER_INP_GATE`)
  - `blk.{il}.proj.weight`: `[256, 1536]` (`Q4_0`) — PLE down-projection (`LLM_TENSOR_PER_LAYER_PROJ`)
  - `blk.{il}.post_norm.weight`: `[1536]` (`F32`) — PLE post-norm (`LLM_TENSOR_PER_LAYER_POST_NORM`)
  - `blk.{il}.layer_output_scale.weight`: `[1]` (`F32`)
- Only present on KV-producing layers (`il < 15`):
  - `blk.{il}.attn_k.weight`: `[1536, head_dim]` (`Q4_0`)
  - `blk.{il}.attn_k_norm.weight`: `[head_dim]` (`F32`)
  - `blk.{il}.attn_v.weight`: `[1536, head_dim]` (`Q4_0`; if absent on an alternative-attn variant, `Vcur = Kcur` prior to `K_norm`)

---

## 4. Exact Forward-Pass Equations (GGUF Weight Convention)

> **CRITICAL GGUF `RmsNorm` RULE:** Unlike HuggingFace `safetensors` (`x_normed * (w + 1.0)`), GGUF conversion **already baked `+ 1.0` into all norm weights**. Every weighted `RmsNorm` in GGUF is strictly `rms_norm(x, eps) * weight` (**do NOT add `+ 1.0`**).

1. **Input & Per-Layer Input Pre-Projection:**
   - `inpL = embed(token_embd, tokens) * sqrt(1536.0)` (`[seq, 1536]`)
   - Lookup lazy `mmap` rows of `per_layer_token_embd` for `tokens`, reshape to `[seq, 35, 256]`, scale by `sqrt(256.0) = 16.0` -> `ple_tok`.
   - `ple_proj = matmul(inpL, per_layer_model_proj) * (1.0 / sqrt(1536.0))`, reshape to `[seq, 35, 256]`, apply `rms_norm(..., eps) * per_layer_proj_norm`.
   - `inp_per_layer = (ple_proj + ple_tok) * (1.0 / sqrt(2.0))` (`[seq, 35, 256]`).

2. **Transformer Block (`for il in 0..35`):**
   - `cur = rms_norm(inpL, eps) * attn_norm`
   - `Q = rms_norm(reshape(matmul(cur, attn_q), [seq, 8, head_dim]), eps) * attn_q_norm`
   - Apply RoPE to `Q` (standard RoPE `base=10_000` on SWA; proportional/scaled RoPE `base=1_000_000` with `freq_factors = rope_freqs.weight` on Full).
   - **KV Cache & Shared KV Reuse (`llama-model.cpp:2620`):**
     - If `il < 15`:
       - `K = rms_norm(reshape(matmul(cur, attn_k), [seq, 1, head_dim]), eps) * attn_k_norm`, then apply RoPE to `K`.
       - `V = pure_rms_norm_no_weight(reshape(matmul(cur, attn_v), [seq, 1, head_dim]), eps)` (note: `V` uses unweighted `ggml_rms_norm`!).
       - Append `(K, V)` to layer `il`'s KV cache.
     - If `il >= 15`:
       - Reuse the cached `(K_cached, V_cached)` from donor layer `donor = if is_swa(il) { 13 } else { 14 }` (`15 - (is_swa ? 2 : 1)`).
   - **Attention Scale:** `scale = 1.0` (**NOT** `1 / sqrt(head_dim)`, because `Q` and `K` are both RMS-normalized!). Apply causal mask (and sliding window `512` on SWA layers), project via `attn_output`, then `cur = rms_norm(cur, eps) * post_attention_norm`.
   - `attn_out = inpL + cur`
   - **FFN (GeGLU):**
     - `cur = rms_norm(attn_out, eps) * ffn_norm`
     - `cur = matmul(gelu_erf_or_tanh(matmul(cur, ffn_gate)) * matmul(cur, ffn_up), ffn_down)`
     - `cur = rms_norm(cur, eps) * post_ffw_norm`
     - `cur = attn_out + cur`
   - **Per-Layer Embedding Residual (`gemma4.cpp:368-389`):**
     - `pe_in = cur`
     - `gate = gelu(matmul(cur, inp_gate))` (`[seq, 256]`)
     - `gated = gate * inp_per_layer[:, il, :]`
     - `proj = rms_norm(matmul(gated, blk_proj), eps) * post_norm` (`[seq, 1536]`)
     - `cur = pe_in + proj`
   - **Layer Output Scalar:**
     - `inpL = cur * layer_output_scale[0]`

3. **Final Norm, Tied Output & Softcapping:**
   - `cur = rms_norm(inpL_last_token, eps) * output_norm`
   - `logits = matmul(cur, token_embd)`
   - `logits = 30.0 * tanh(logits / 30.0)`

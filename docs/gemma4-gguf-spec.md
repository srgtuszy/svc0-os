# Pure-Rust Gemma GGUF Reference Specification (`crates/gguf-engine` and `crates/llm-harness`)

We checked this specification empirically against `ggml-org/functiongemma-270m-it-GGUF` (`functiongemma-270m-it-q8_0.gguf`, 278 MB), `ggml-org/gemma-4-E2B-it-GGUF` (`gemma-4-E2B-it-Q4_0.gguf`, 2.71 GB), `candle-core 0.11.1`, and upstream `llama.cpp/src/models/gemma4.cpp`.

---

## 1. Model Profiles

| Profile | File on `/models/model.gguf` | `general.architecture` | Pure-Rust Engine |
| :--- | :--- | :--- | :--- |
| **`svc0` (Default Edge)** | `svc0-110m-q8_0.gguf` (`118.3 MiB`, `24,576` vocab, `compact_v1`) | `gemma3` | `gguf_engine::Gemma3Engine` |
| **`tiny` (Stock Baseline)** | `functiongemma-270m-it-q8_0.gguf` (`260.5 MiB`, `262,144` vocab) | `gemma3` | `gguf_engine::Gemma3Engine` |
| **`gemma4` (Large Edge)** | `gemma-4-E2B-it-Q4_0.gguf` (`2.71 GB`, lazy PLE `mmap`) | `gemma4` | `gguf_engine::Gemma4Engine` |

Both GGUF files embed the full SentencePiece or BPE vocabulary in GGUF metadata (`tokenizer.ggml.tokens`, `tokenizer.ggml.scores`, `tokenizer.ggml.token_type`, `tokenizer.ggml.bos_token_id = 2`, `tokenizer.ggml.eos_token_id = 1`). No external `tokenizer.json` file is needed.

---

## 2. GGUF Tensor Types and Lazy `mmap` Paging

1. **Supported `Gemma 4 E2B` tensor `ggml_type` IDs:**
   - `0` = `F32` (`output_norm`, `attn_norm`, `rope_freqs`, `layer_output_scale`, and other norm weights)
   - `2` = `Q4_0` (linear projection weights and `per_layer_token_embd.weight`)
   - `8` = `Q8_0` (`token_embd.weight`)
   - `30` = `BF16` (`per_layer_model_proj.weight`)
2. **Elastic Read-Only `mmap(2)` (Zero `mlock`, Lazy PLE Paging):**
   - Open `/models/model.gguf` and map it read-only with `memmap2::MmapOptions::new().map(&file)`. Never call `mlock`.
   - Record the raw byte offset `(tensor_data_offset + info.offset)` for `per_layer_token_embd.weight` (`[8960, 262144]` in `Q4_0`, ~1.32 GB on disk).
   - Do not copy `per_layer_token_embd.weight` into anonymous heap RAM.
   - Instead, dequantize only one 8,960-element `Q4_0` row (`8960 / 32 * 18 = 5,040 bytes`) per input token directly from `mmap`. This keeps `Gemma 4 E2B` anonymous heap low while the OS page cache backs the 1.32 GB table over `virtio-blk` or NVMe.

---

## 3. Exact `Gemma 4 E2B` Hyperparameters and Tensor Names

### GGUF Metadata Keys (`gemma-4-E2B-it-Q4_0.gguf`)

- `gemma4.block_count = 35` (`il in 0..35`)
- `gemma4.embedding_length = 1536` (`n_embd`)
- `gemma4.feed_forward_length = [6144; 15] ++ [12288; 20]` (layers `0..=14` use `n_ff = 6144`; layers `15..=34` use `n_ff = 12288`)
- `gemma4.attention.head_count = 8` (`n_head`), `gemma4.attention.head_count_kv = 1` (`n_head_kv`)
- `gemma4.attention.sliding_window_pattern`: 35-element boolean array (`true` marks an SWA layer; layers `{4, 9, 14, 19, 24, 29, 34}` use `false` for Full attention)
- **SWA layers (`is_swa == true`)**: `head_dim = 256` (`key_length_swa = 256`), `rope_dim = 256`, `rope_freq_base_swa = 10_000.0`, `sliding_window = 512`
- **Full-attention layers (`is_swa == false`)**: `head_dim = 512` (`key_length = 512`), `rope_dim = 512`, `rope_freq_base = 1_000_000.0`, scaled per frequency bin by `rope_freqs.weight` (`dims = [256]`, `F32`, `theta_i = base^(-2i/d) / freq_factors[i]`)
- `gemma4.attention.layer_norm_rms_epsilon = 1e-6`
- `gemma4.attention.shared_kv_layers = 20` (`n_layer_kv_from_start = 35 - 20 = 15`)
- `gemma4.embedding_length_per_layer_input = 256` (`n_embd_per_layer`)
- `gemma4.final_logit_softcapping = 30.0`

### Global Tensors

- `token_embd.weight`: `[1536, 262144]` (`Q8_0`) — tied as the output `lm_head` because `output.weight` is absent
- `output_norm.weight`: `[1536]` (`F32`)
- `rope_freqs.weight`: `[256]` (`F32`) — frequency factors for Full-attention (`!is_swa`) layers
- `per_layer_token_embd.weight`: `[8960, 262144]` (`Q4_0`, `8960 = 256 * 35`) — read lazily per token from `mmap`
- `per_layer_model_proj.weight`: `[1536, 8960]` (`BF16`)
- `per_layer_proj_norm.weight`: `[256]` (`F32`)

### Per-Layer Tensors (`blk.{il}.*`)

- Present on all layers (`0..35`):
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
- Present only on KV-producing layers (`il < 15`):
  - `blk.{il}.attn_k.weight`: `[1536, head_dim]` (`Q4_0`)
  - `blk.{il}.attn_k_norm.weight`: `[head_dim]` (`F32`)
  - `blk.{il}.attn_v.weight`: `[1536, head_dim]` (`Q4_0`; if absent, `Vcur = Kcur` before `K_norm`)

---

## 4. Exact Forward-Pass Equations (GGUF Weight Convention)

> **CRITICAL GGUF `RmsNorm` RULE:** GGUF conversion adds `+ 1.0` to all norm weights during export. Compute every weighted `RmsNorm` strictly as `rms_norm(x, eps) * weight`. Do not add `+ 1.0`.

1. **Input and Per-Layer Pre-Projection:**
   - `inpL = embed(token_embd, tokens) * sqrt(1536.0)` (`[seq, 1536]`)
   - Read lazy `mmap` rows of `per_layer_token_embd` for `tokens`, reshape to `[seq, 35, 256]`, and multiply by `sqrt(256.0) = 16.0` to get `ple_tok`.
   - Compute `ple_proj = matmul(inpL, per_layer_model_proj) * (1.0 / sqrt(1536.0))`, reshape to `[seq, 35, 256]`, and apply `rms_norm(..., eps) * per_layer_proj_norm`.
   - Compute `inp_per_layer = (ple_proj + ple_tok) * (1.0 / sqrt(2.0))` (`[seq, 35, 256]`).

2. **Transformer Block (`for il in 0..35`):**
   - `cur = rms_norm(inpL, eps) * attn_norm`
   - `Q = rms_norm(reshape(matmul(cur, attn_q), [seq, 8, head_dim]), eps) * attn_q_norm`
   - Apply RoPE to `Q` (standard RoPE `base = 10_000` on SWA; scaled RoPE `base = 1_000_000` with `freq_factors = rope_freqs.weight` on Full).
   - **KV Cache and Shared KV Reuse (`llama-model.cpp:2620`):**
     - If `il < 15`:
       - Compute `K = rms_norm(reshape(matmul(cur, attn_k), [seq, 1, head_dim]), eps) * attn_k_norm`, then apply RoPE to `K`.
       - Compute `V = pure_rms_norm_no_weight(reshape(matmul(cur, attn_v), [seq, 1, head_dim]), eps)` (`V` uses unweighted `ggml_rms_norm`).
       - Append `(K, V)` to layer `il`'s KV cache.
     - If `il >= 15`:
       - Reuse cached `(K_cached, V_cached)` from donor layer `donor = if is_swa(il) { 13 } else { 14 }`.
   - **Attention Scale**: Use `scale = 1.0` (not `1 / sqrt(head_dim)`), because both `Q` and `K` use RMS normalization. Apply causal mask (and sliding window `512` on SWA layers), project via `attn_output`, and compute `cur = rms_norm(cur, eps) * post_attention_norm`.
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

3. **Final Norm, Tied Output, and Softcapping:**
   - `cur = rms_norm(inpL_last_token, eps) * output_norm`
   - `logits = matmul(cur, token_embd)`
   - `logits = 30.0 * tanh(logits / 30.0)`

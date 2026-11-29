#!/usr/bin/env python3
"""Bit-exact PyTorch `Gemma 3` (`270M` -> `110M` 16k-vocab) trainer and GGUF exporter.

Matches `crates/gguf-engine/src/gemma3.rs` equation-for-equation:
  - Tied `token_embd.weight` (`[vocab_size, n_embd]`), input scaled by `sqrt(n_embd)`.
  - GGUF `RmsNorm` convention: `out = (x / sqrt(mean(x^2) + eps)) * weight` (no `+ 1.0`).
  - NeoX half-split rotary embeddings (`rope_freq_base = 1_000_000.0` global, `10_000.0` SWA).
  - Sliding-window causal mask (`window = 512`) on layers where `(il + 1) % 6 > 0`; global on `5, 11, 17`.
  - Per-head `attn_q_norm` and `attn_k_norm` before RoPE; `attn_scale = 1 / sqrt(head_dim)`.
  - Post-attention and post-FFN `RmsNorm` before residual addition.
  - Fused GeGLU (`F.gelu(gate, approximate="tanh") * up`).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import pathlib
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from gguf_io import (
    GGML_TYPE_F32,
    GGML_TYPE_Q4_0,
    GGML_TYPE_Q8_0,
    GgufReader,
    MetaEntry,
    quantize_q4_0,
    quantize_q8_0,
    write_gguf_v3,
)
from vocab_surgery import PrunedVocabBundle, apply_vocab_bundle_to_metadata


@dataclass
class Gemma3ArchConfig:
    vocab_size: int = 16_384
    block_count: int = 18
    n_embd: int = 640
    n_ff: int = 2048
    n_head: int = 4
    n_head_kv: int = 1
    head_dim: int = 256
    sliding_window: int = 512
    sliding_window_type: int = 6
    rms_norm_eps: float = 1e-6
    rope_freq_base: float = 1_000_000.0
    rope_freq_base_sliding: float = 10_000.0
    final_logit_softcapping: float | None = None

    @classmethod
    def from_gguf(cls, reader: GgufReader, vocab_override: int | None = None) -> "Gemma3ArchConfig":
        md = reader.metadata
        vocab = vocab_override or len(md["tokenizer.ggml.tokens"].value)
        softcap_entry = md.get("gemma3.final_logit_softcapping")
        return cls(
            vocab_size=vocab,
            block_count=int(md["gemma3.block_count"].value),
            n_embd=int(md["gemma3.embedding_length"].value),
            n_ff=int(md["gemma3.feed_forward_length"].value),
            n_head=int(md["gemma3.attention.head_count"].value),
            n_head_kv=int(md["gemma3.attention.head_count_kv"].value),
            head_dim=int(md["gemma3.attention.key_length"].value),
            sliding_window=int(md["gemma3.attention.sliding_window"].value)
            if "gemma3.attention.sliding_window" in md
            else 512,
            sliding_window_type=int(md["gemma3.attention.sliding_window_type"].value)
            if "gemma3.attention.sliding_window_type" in md
            else 6,
            rms_norm_eps=float(md["gemma3.attention.layer_norm_rms_epsilon"].value)
            if "gemma3.attention.layer_norm_rms_epsilon" in md
            else 1e-6,
            rope_freq_base=float(md["gemma3.rope.freq_base"].value)
            if "gemma3.rope.freq_base" in md
            else 1_000_000.0,
            rope_freq_base_sliding=float(md["gemma3.rope.local_freq_base"].value)
            if "gemma3.rope.local_freq_base" in md
            else 10_000.0,
            final_logit_softcapping=float(softcap_entry.value) if softcap_entry else None,
        )


class GgufRmsNorm(nn.Module):
    """GGUF convention weighted RMSNorm (`weight` already includes `+ 1.0`)."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        xf = x.float()
        inv_rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        out = (xf * inv_rms) * self.weight
        return out.to(orig_dtype)


def precompute_rope_cos_sin(
    head_dim: int,
    freq_base: float,
    max_seq_len: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    half = head_dim // 2
    idx = torch.arange(0, half, dtype=torch.float32, device=device)
    inv_freq = 1.0 / (freq_base ** ((2.0 * idx) / float(head_dim)))
    positions = torch.arange(0, max_seq_len, dtype=torch.float32, device=device)
    angles = torch.outer(positions, inv_freq)  # [max_seq_len, half]
    return torch.cos(angles), torch.sin(angles)


def apply_neox_rope(
    x: torch.Tensor,  # [B, H, T, D]
    cos: torch.Tensor,  # [T, D/2]
    sin: torch.Tensor,  # [T, D/2]
) -> torch.Tensor:
    orig_dtype = x.dtype
    xf = x.float()
    half = xf.shape[-1] // 2
    x1 = xf[..., :half]
    x2 = xf[..., half:]
    c = cos.unsqueeze(0).unsqueeze(0)  # [1, 1, T, D/2]
    s = sin.unsqueeze(0).unsqueeze(0)
    out1 = x1 * c - x2 * s
    out2 = x2 * c + x1 * s
    return torch.cat([out1, out2], dim=-1).to(orig_dtype)


class Gemma3Block(nn.Module):
    def __init__(self, cfg: Gemma3ArchConfig, layer_idx: int) -> None:
        super().__init__()
        self.cfg = cfg
        self.is_sliding = ((layer_idx + 1) % cfg.sliding_window_type) > 0
        q_dim = cfg.n_head * cfg.head_dim
        kv_dim = cfg.n_head_kv * cfg.head_dim

        self.attn_norm = GgufRmsNorm(cfg.n_embd, cfg.rms_norm_eps)
        self.attn_q = nn.Linear(cfg.n_embd, q_dim, bias=False)
        self.attn_k = nn.Linear(cfg.n_embd, kv_dim, bias=False)
        self.attn_v = nn.Linear(cfg.n_embd, kv_dim, bias=False)
        self.attn_output = nn.Linear(q_dim, cfg.n_embd, bias=False)
        self.attn_q_norm = GgufRmsNorm(cfg.head_dim, cfg.rms_norm_eps)
        self.attn_k_norm = GgufRmsNorm(cfg.head_dim, cfg.rms_norm_eps)
        self.post_attention_norm = GgufRmsNorm(cfg.n_embd, cfg.rms_norm_eps)

        self.ffn_norm = GgufRmsNorm(cfg.n_embd, cfg.rms_norm_eps)
        self.ffn_gate = nn.Linear(cfg.n_embd, cfg.n_ff, bias=False)
        self.ffn_up = nn.Linear(cfg.n_embd, cfg.n_ff, bias=False)
        self.ffn_down = nn.Linear(cfg.n_ff, cfg.n_embd, bias=False)
        self.post_ffw_norm = GgufRmsNorm(cfg.n_embd, cfg.rms_norm_eps)

    def forward(
        self,
        x: torch.Tensor,  # [B, T, n_embd]
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: torch.Tensor,  # [1, 1, T, T] additive float/bf16 or boolean mask
    ) -> torch.Tensor:
        bsz, seqlen, _ = x.shape
        h = self.attn_norm(x)

        q = self.attn_q(h).view(bsz, seqlen, self.cfg.n_head, self.cfg.head_dim).transpose(1, 2)
        k = self.attn_k(h).view(bsz, seqlen, self.cfg.n_head_kv, self.cfg.head_dim).transpose(1, 2)
        v = self.attn_v(h).view(bsz, seqlen, self.cfg.n_head_kv, self.cfg.head_dim).transpose(1, 2)

        q = self.attn_q_norm(q)
        k = self.attn_k_norm(k)
        q = apply_neox_rope(q, cos, sin)
        k = apply_neox_rope(k, cos, sin)

        if self.cfg.n_head != self.cfg.n_head_kv:
            rep = self.cfg.n_head // self.cfg.n_head_kv
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)

        scale = 1.0 / math.sqrt(float(self.cfg.head_dim))
        attn_out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=0.0,
            is_causal=False,
            scale=scale,
        )
        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seqlen, -1)
        attn_proj = self.attn_output(attn_out)
        x = x + self.post_attention_norm(attn_proj)

        h_ff = self.ffn_norm(x)
        geglu = F.gelu(self.ffn_gate(h_ff), approximate="tanh") * self.ffn_up(h_ff)
        ff_out = self.ffn_down(geglu)
        x = x + self.post_ffw_norm(ff_out)
        return x


class Gemma3Model(nn.Module):
    """Exact GGUF-compatible Gemma 3 causal language model."""

    def __init__(self, cfg: Gemma3ArchConfig, max_seq_len: int = 1024) -> None:
        super().__init__()
        self.cfg = cfg
        self.max_seq_len = max_seq_len
        self.emb_scale = math.sqrt(float(cfg.n_embd))

        self.token_embd = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.layers = nn.ModuleList([Gemma3Block(cfg, il) for il in range(cfg.block_count)])
        self.output_norm = GgufRmsNorm(cfg.n_embd, cfg.rms_norm_eps)

        cos_g, sin_g = precompute_rope_cos_sin(
            cfg.head_dim, cfg.rope_freq_base, max_seq_len, torch.device("cpu")
        )
        cos_s, sin_s = precompute_rope_cos_sin(
            cfg.head_dim, cfg.rope_freq_base_sliding, max_seq_len, torch.device("cpu")
        )
        self.register_buffer("cos_global", cos_g, persistent=False)
        self.register_buffer("sin_global", sin_g, persistent=False)
        self.register_buffer("cos_sliding", cos_s, persistent=False)
        self.register_buffer("sin_sliding", sin_s, persistent=False)

    def _build_masks(
        self, seqlen: int, device: torch.device, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor]:
        i = torch.arange(seqlen, device=device).unsqueeze(1)
        j = torch.arange(seqlen, device=device).unsqueeze(0)
        causal_allow = j <= i
        swa_allow = causal_allow & ((i - j) < self.cfg.sliding_window)

        neg_inf = torch.finfo(dtype).min
        global_mask = torch.zeros((1, 1, seqlen, seqlen), device=device, dtype=dtype)
        global_mask.masked_fill_(~causal_allow.unsqueeze(0).unsqueeze(0), neg_inf)

        sliding_mask = torch.zeros((1, 1, seqlen, seqlen), device=device, dtype=dtype)
        sliding_mask.masked_fill_(~swa_allow.unsqueeze(0).unsqueeze(0), neg_inf)
        return global_mask, sliding_mask

    def forward_hidden(self, input_ids: torch.Tensor) -> torch.Tensor:
        _, seqlen = input_ids.shape
        act_dtype = torch.bfloat16 if torch.is_autocast_enabled("cuda") else self.token_embd.weight.dtype
        x = (self.token_embd(input_ids) * self.emb_scale).to(act_dtype)
        cos_g = self.cos_global[:seqlen]
        sin_g = self.sin_global[:seqlen]
        cos_s = self.cos_sliding[:seqlen]
        sin_s = self.sin_sliding[:seqlen]
        g_mask, s_mask = self._build_masks(seqlen, x.device, x.dtype)

        for layer in self.layers:
            if layer.is_sliding:
                x = layer(x, cos_s, sin_s, s_mask)
            else:
                x = layer(x, cos_g, sin_g, g_mask)
        return self.output_norm(x)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        h = self.forward_hidden(input_ids)
        logits = F.linear(h, self.token_embd.weight)
        if self.cfg.final_logit_softcapping is not None:
            sc = self.cfg.final_logit_softcapping
            logits = torch.tanh(logits / sc) * sc
        return logits

    @classmethod
    def from_donor_gguf_and_vocab(
        cls,
        donor_reader: GgufReader,
        vocab_bundle: PrunedVocabBundle | None = None,
        max_seq_len: int = 1024,
        dtype: torch.dtype = torch.float32,
    ) -> "Gemma3Model":
        vocab_size = len(vocab_bundle.tokens) if vocab_bundle else None
        cfg = Gemma3ArchConfig.from_gguf(donor_reader, vocab_override=vocab_size)
        model = cls(cfg, max_seq_len=max_seq_len)

        with torch.no_grad():
            if vocab_bundle is not None:
                emb_np = vocab_bundle.embeddings_f32
            else:
                emb_np = donor_reader.dequantize_f32("token_embd.weight")
            model.token_embd.weight.copy_(torch.from_numpy(emb_np))
            model.output_norm.weight.copy_(torch.from_numpy(donor_reader.dequantize_f32("output_norm.weight")))

            for il in range(cfg.block_count):
                p = f"blk.{il}"
                blk: Gemma3Block = model.layers[il]  # type: ignore[assignment]
                blk.attn_norm.weight.copy_(torch.from_numpy(donor_reader.dequantize_f32(f"{p}.attn_norm.weight")))
                blk.attn_q.weight.copy_(torch.from_numpy(donor_reader.dequantize_f32(f"{p}.attn_q.weight")))
                blk.attn_k.weight.copy_(torch.from_numpy(donor_reader.dequantize_f32(f"{p}.attn_k.weight")))
                blk.attn_v.weight.copy_(torch.from_numpy(donor_reader.dequantize_f32(f"{p}.attn_v.weight")))
                blk.attn_output.weight.copy_(torch.from_numpy(donor_reader.dequantize_f32(f"{p}.attn_output.weight")))
                blk.attn_q_norm.weight.copy_(torch.from_numpy(donor_reader.dequantize_f32(f"{p}.attn_q_norm.weight")))
                blk.attn_k_norm.weight.copy_(torch.from_numpy(donor_reader.dequantize_f32(f"{p}.attn_k_norm.weight")))
                blk.post_attention_norm.weight.copy_(
                    torch.from_numpy(donor_reader.dequantize_f32(f"{p}.post_attention_norm.weight"))
                )
                blk.ffn_norm.weight.copy_(torch.from_numpy(donor_reader.dequantize_f32(f"{p}.ffn_norm.weight")))
                blk.ffn_gate.weight.copy_(torch.from_numpy(donor_reader.dequantize_f32(f"{p}.ffn_gate.weight")))
                blk.ffn_up.weight.copy_(torch.from_numpy(donor_reader.dequantize_f32(f"{p}.ffn_up.weight")))
                blk.ffn_down.weight.copy_(torch.from_numpy(donor_reader.dequantize_f32(f"{p}.ffn_down.weight")))
                blk.post_ffw_norm.weight.copy_(torch.from_numpy(donor_reader.dequantize_f32(f"{p}.post_ffw_norm.weight")))

        # Cast 2D projection & embedding weights to `dtype` (`bfloat16`), keeping 1D `GgufRmsNorm` in `float32`!
        model.token_embd.to(dtype=dtype)
        for blk in model.layers:
            assert isinstance(blk, Gemma3Block)
            for lin in (
                blk.attn_q,
                blk.attn_k,
                blk.attn_v,
                blk.attn_output,
                blk.ffn_gate,
                blk.ffn_up,
                blk.ffn_down,
            ):
                lin.to(dtype=dtype)
        return model

    @torch.no_grad()
    def export_gguf(
        self,
        out_path: pathlib.Path | str,
        donor_metadata: dict[str, MetaEntry],
        vocab_bundle: PrunedVocabBundle,
        quant_mode: str = "q8_0",
        model_name: str = "svc0-110m-it",
    ) -> None:
        """Export model weights to canonical GGUF v3 (`q8_0`, `q4_0`, or `mixed_q8_q4`)."""
        md = apply_vocab_bundle_to_metadata(donor_metadata, vocab_bundle, model_name=model_name)
        tensors: list[tuple[str, tuple[int, ...], int, bytes]] = []

        def pack_2d(name: str, w: torch.Tensor, qtype: int) -> None:
            arr = w.detach().float().cpu().numpy()  # [rows, cols]
            rows, cols = arr.shape
            dims_ggml = (cols, rows)
            raw = quantize_q8_0(arr) if qtype == GGML_TYPE_Q8_0 else quantize_q4_0(arr)
            tensors.append((name, dims_ggml, qtype, raw))

        def pack_1d_f32(name: str, w: torch.Tensor) -> None:
            arr = np.ascontiguousarray(w.detach().float().cpu().numpy(), dtype="<f4")
            tensors.append((name, (arr.shape[0],), GGML_TYPE_F32, arr.tobytes()))

        emb_q = GGML_TYPE_Q8_0 if quant_mode in ("q8_0", "mixed_q8_q4") else GGML_TYPE_Q4_0
        attn_q = GGML_TYPE_Q8_0 if quant_mode in ("q8_0", "mixed_q8_q4") else GGML_TYPE_Q4_0
        ffn_q = GGML_TYPE_Q8_0 if quant_mode == "q8_0" else GGML_TYPE_Q4_0

        pack_2d("token_embd.weight", self.token_embd.weight, emb_q)
        pack_1d_f32("output_norm.weight", self.output_norm.weight)

        for il, layer in enumerate(self.layers):
            assert isinstance(layer, Gemma3Block)
            p = f"blk.{il}"
            pack_1d_f32(f"{p}.attn_norm.weight", layer.attn_norm.weight)
            pack_2d(f"{p}.attn_q.weight", layer.attn_q.weight, attn_q)
            pack_2d(f"{p}.attn_k.weight", layer.attn_k.weight, attn_q)
            pack_2d(f"{p}.attn_v.weight", layer.attn_v.weight, attn_q)
            pack_2d(f"{p}.attn_output.weight", layer.attn_output.weight, attn_q)
            pack_1d_f32(f"{p}.attn_q_norm.weight", layer.attn_q_norm.weight)
            pack_1d_f32(f"{p}.attn_k_norm.weight", layer.attn_k_norm.weight)
            pack_1d_f32(f"{p}.post_attention_norm.weight", layer.post_attention_norm.weight)
            pack_1d_f32(f"{p}.ffn_norm.weight", layer.ffn_norm.weight)
            pack_2d(f"{p}.ffn_gate.weight", layer.ffn_gate.weight, ffn_q)
            pack_2d(f"{p}.ffn_up.weight", layer.ffn_up.weight, ffn_q)
            pack_2d(f"{p}.ffn_down.weight", layer.ffn_down.weight, ffn_q)
            pack_1d_f32(f"{p}.post_ffw_norm.weight", layer.post_ffw_norm.weight)

        write_gguf_v3(out_path, md, tensors)

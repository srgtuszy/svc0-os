#!/usr/bin/env python3
"""Bit-exact PyTorch `Gemma 3` (`270M` -> `110M` 24k-vocab) trainer, KV-cached rollout engine, and GGUF exporter.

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
    vocab_size: int = 24_576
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


@dataclass
class Gemma3KvState:
    """Batched left-padded KV cache across all 18 Gemma 3 blocks (`n_head_kv = 1`)."""

    kv_list: list[tuple[torch.Tensor, torch.Tensor]]
    pad_offsets: torch.Tensor  # [B] int64 left-padding column count per row
    cur_col: int

    def repeat_interleave(self, repeats: int) -> "Gemma3KvState":
        if repeats == 1:
            return self
        return Gemma3KvState(
            kv_list=[
                (k.repeat_interleave(repeats, dim=0), v.repeat_interleave(repeats, dim=0))
                for k, v in self.kv_list
            ],
            pad_offsets=self.pad_offsets.repeat_interleave(repeats, dim=0),
            cur_col=self.cur_col,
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


def apply_neox_rope_batched(
    x: torch.Tensor,  # [B, H, T_new, D]
    cos_table: torch.Tensor,  # [max_seq_len, D/2]
    sin_table: torch.Tensor,  # [max_seq_len, D/2]
    pos_ids: torch.Tensor,  # [B, T_new]
) -> torch.Tensor:
    orig_dtype = x.dtype
    xf = x.float()
    half = xf.shape[-1] // 2
    x1 = xf[..., :half]
    x2 = xf[..., half:]
    c = cos_table[pos_ids].unsqueeze(1)  # [B, 1, T_new, D/2]
    s = sin_table[pos_ids].unsqueeze(1)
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
        attn_mask: torch.Tensor,  # [1, 1, T, T] additive float/bf16 mask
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

    def forward_kv(
        self,
        x: torch.Tensor,  # [B, T_new, n_embd]
        cos_table: torch.Tensor,
        sin_table: torch.Tensor,
        pos_ids: torch.Tensor,  # [B, T_new]
        attn_mask: torch.Tensor,  # [B, 1, T_new, T_tot]
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        bsz, seqlen, _ = x.shape
        h = self.attn_norm(x)

        q = self.attn_q(h).view(bsz, seqlen, self.cfg.n_head, self.cfg.head_dim).transpose(1, 2)
        k_new = self.attn_k(h).view(bsz, seqlen, self.cfg.n_head_kv, self.cfg.head_dim).transpose(1, 2)
        v_new = self.attn_v(h).view(bsz, seqlen, self.cfg.n_head_kv, self.cfg.head_dim).transpose(1, 2)

        q = self.attn_q_norm(q)
        k_new = self.attn_k_norm(k_new)
        q = apply_neox_rope_batched(q, cos_table, sin_table, pos_ids)
        k_new = apply_neox_rope_batched(k_new, cos_table, sin_table, pos_ids)

        if kv_cache is not None:
            k_cat = torch.cat([kv_cache[0], k_new], dim=2)
            v_cat = torch.cat([kv_cache[1], v_new], dim=2)
        else:
            k_cat, v_cat = k_new, v_new

        if self.cfg.n_head != self.cfg.n_head_kv:
            rep = self.cfg.n_head // self.cfg.n_head_kv
            k = k_cat.repeat_interleave(rep, dim=1)
            v = v_cat.repeat_interleave(rep, dim=1)
        else:
            k, v = k_cat, v_cat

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
        return x, (k_cat, v_cat)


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

    def _project_logits(self, h: torch.Tensor) -> torch.Tensor:
        logits = F.linear(h, self.token_embd.weight)
        if self.cfg.final_logit_softcapping is not None:
            sc = self.cfg.final_logit_softcapping
            logits = torch.tanh(logits / sc) * sc
        return logits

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
        act_dtype = (
            torch.bfloat16
            if (input_ids.is_cuda and torch.is_autocast_enabled("cuda"))
            else self.token_embd.weight.dtype
        )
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
        return self._project_logits(h)

    @torch.no_grad()
    def forward_prefill_kv(
        self,
        prompt_ids_list: Sequence[Sequence[int]],
        pad_id: int = 0,
    ) -> tuple[torch.Tensor, Gemma3KvState]:
        """Left-pad a batch of unequal-length prompts, populate all 18 KV caches, and return
        `(last_token_logits [B, V], kv_state)` matching unpadded `forward()` bit-for-bit."""
        device = self.token_embd.weight.device
        bsz = len(prompt_ids_list)
        lengths = [len(p) for p in prompt_ids_list]
        max_len = max(lengths)
        offsets = [max_len - ln for ln in lengths]

        inp_cpu = torch.full((bsz, max_len), pad_id, dtype=torch.long)
        for idx, (seq, off) in enumerate(zip(prompt_ids_list, offsets, strict=True)):
            inp_cpu[idx, off:] = torch.tensor(seq, dtype=torch.long)

        inp = inp_cpu.to(device=device, non_blocking=True)
        pad_offsets = torch.tensor(offsets, dtype=torch.long, device=device)

        act_dtype = (
            torch.bfloat16
            if (device.type == "cuda" and torch.is_autocast_enabled("cuda"))
            else self.token_embd.weight.dtype
        )
        x = (self.token_embd(inp) * self.emb_scale).to(act_dtype)

        cols = torch.arange(max_len, device=device, dtype=torch.long).unsqueeze(0)
        pos_ids = (cols - pad_offsets.unsqueeze(1)).clamp(min=0)

        i = torch.arange(max_len, device=device).view(1, 1, max_len, 1)
        j = torch.arange(max_len, device=device).view(1, 1, 1, max_len)
        off_4d = pad_offsets.view(bsz, 1, 1, 1)
        is_pad_q = i < off_4d
        valid_kv = (j >= off_4d) & (j <= i)
        g_allow = torch.where(is_pad_q, j == i, valid_kv)
        s_allow = torch.where(is_pad_q, j == i, valid_kv & ((i - j) < self.cfg.sliding_window))

        neg_inf = torch.finfo(x.dtype).min
        g_mask = torch.zeros((bsz, 1, max_len, max_len), device=device, dtype=x.dtype)
        g_mask.masked_fill_(~g_allow, neg_inf)
        s_mask = torch.zeros((bsz, 1, max_len, max_len), device=device, dtype=x.dtype)
        s_mask.masked_fill_(~s_allow, neg_inf)

        kv_list: list[tuple[torch.Tensor, torch.Tensor]] = []
        for layer in self.layers:
            assert isinstance(layer, Gemma3Block)
            if layer.is_sliding:
                x, kv = layer.forward_kv(x, self.cos_sliding, self.sin_sliding, pos_ids, s_mask, None)
            else:
                x, kv = layer.forward_kv(x, self.cos_global, self.sin_global, pos_ids, g_mask, None)
            kv_list.append(kv)

        h_last = self.output_norm(x[:, -1:, :])[:, 0, :]
        logits = self._project_logits(h_last)
        return logits, Gemma3KvState(kv_list=kv_list, pad_offsets=pad_offsets, cur_col=max_len)

    @torch.no_grad()
    def forward_step_kv(
        self,
        next_token_ids: torch.Tensor,
        state: Gemma3KvState,
    ) -> tuple[torch.Tensor, Gemma3KvState]:
        """Advance KV-cached batch by 1 token (`[B]` or `[B, 1]`) and return `(logits [B, V], new_state)`."""
        device = self.token_embd.weight.device
        inp = next_token_ids.view(-1, 1).to(device=device, dtype=torch.long)
        bsz = inp.shape[0]
        new_col = state.cur_col
        tot_cols = new_col + 1

        act_dtype = (
            torch.bfloat16
            if (device.type == "cuda" and torch.is_autocast_enabled("cuda"))
            else self.token_embd.weight.dtype
        )
        x = (self.token_embd(inp) * self.emb_scale).to(act_dtype)
        pos_ids = (new_col - state.pad_offsets).clamp(min=0).unsqueeze(1)

        j = torch.arange(tot_cols, device=device).view(1, 1, 1, tot_cols)
        off_4d = state.pad_offsets.view(bsz, 1, 1, 1)
        g_allow = j >= off_4d
        s_allow = g_allow & ((new_col - j) < self.cfg.sliding_window)

        neg_inf = torch.finfo(x.dtype).min
        g_mask = torch.zeros((bsz, 1, 1, tot_cols), device=device, dtype=x.dtype)
        g_mask.masked_fill_(~g_allow, neg_inf)
        s_mask = torch.zeros((bsz, 1, 1, tot_cols), device=device, dtype=x.dtype)
        s_mask.masked_fill_(~s_allow, neg_inf)

        new_kv_list: list[tuple[torch.Tensor, torch.Tensor]] = []
        for il, layer in enumerate(self.layers):
            assert isinstance(layer, Gemma3Block)
            prev_kv = state.kv_list[il]
            if layer.is_sliding:
                x, kv = layer.forward_kv(x, self.cos_sliding, self.sin_sliding, pos_ids, s_mask, prev_kv)
            else:
                x, kv = layer.forward_kv(x, self.cos_global, self.sin_global, pos_ids, g_mask, prev_kv)
            new_kv_list.append(kv)

        h = self.output_norm(x)[:, 0, :]
        logits = self._project_logits(h)
        return logits, Gemma3KvState(kv_list=new_kv_list, pad_offsets=state.pad_offsets, cur_col=tot_cols)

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

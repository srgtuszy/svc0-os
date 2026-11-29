#!/usr/bin/env python3
"""End-to-end ROCm GPU training pipeline for `svc0-110m-q8_0`:
  1. Surgical `262k -> 16,384` vocabulary pruning + `~80` merge-closed atomic `svc0` tokens.
  2. `200`-step frozen-backbone embedding warmup + `~20M`-token `16k`-BPE healing pass.
  3. `1`-epoch donor bake-off (`functiongemma-270m-it` vs `gemma-3-270m-it`) on session-split val.
  4. `3`-epoch completion-only `BF16` SFT with per-epoch Top-8 distractor order shuffling.
  5. Active on-policy hard-negative mining + `1`-epoch RPO-stabilized DPO (`beta = 0.12`).
  6. Canonical GGUF v3 export (`Q8_0` `~118 MB` primary + `mixed_q8_q4` `~78 MB` candidate).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import copy
import json
import math
import multiprocessing
import os
import pathlib
import random
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
EVAL_PY_DIR = REPO_ROOT / "tests" / "prompt-eval-py"
if str(EVAL_PY_DIR) not in sys.path:
    sys.path.insert(0, str(EVAL_PY_DIR))

from gguf_io import GgufReader  # noqa: E402
import leak_guard  # noqa: E402
from pytorch_gemma3 import Gemma3Model  # noqa: E402
from rollout_generator import RustTrainEnvClient  # noqa: E402
from vocab_surgery import (  # noqa: E402
    ExactGemmaTokenizer,
    PrunedVocabBundle,
    build_surgical_16k_vocab,
    encode_target_with_atomics,
)


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def collect_bpe_healing_corpus(guard: leak_guard.HeldOutLeakGuard) -> list[str]:
    """Gather clean English + Linux/systems technical text strictly disjoint from held-out evals."""
    chunks: list[str] = []

    # 1. Non-test documentation and Rust docstrings/comments from the repo (excluding tests/prompt-eval!)
    for rel_glob in ("docs/*.md", "README.md", "DESIGN.md", "examples/**/*.md", "examples/**/*.svc0"):
        for p in sorted(REPO_ROOT.glob(rel_glob)):
            if p.is_file():
                txt = p.read_text(encoding="utf-8", errors="ignore")
                for para in txt.split("\n\n"):
                    para = para.strip()
                    if len(para) >= 40 and not guard.check_prompt(para)[0]:
                        chunks.append(para)

    # 2. System manpages / `/usr/share/doc` plain text if present on Ubuntu 24.04 host
    doc_root = pathlib.Path("/usr/share/doc")
    if doc_root.exists():
        for p in sorted(doc_root.glob("**/README*"))[:400]:
            if p.is_file() and p.stat().st_size <= 128_000 and not p.name.endswith(".gz"):
                txt = p.read_text(encoding="utf-8", errors="ignore")
                for para in txt.split("\n\n"):
                    para = para.strip()
                    if 60 <= len(para) <= 1500 and para.isascii():
                        chunks.append(para)

    # 3. Public WikiText-103 / WikiText-2 clean English articles via HuggingFace `datasets`
    try:
        from datasets import load_dataset

        ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train[:45000]")
        for row in ds:
            txt = (row.get("text") or "").strip()
            if len(txt) >= 80 and not txt.startswith(" ="):
                ascii_txt = txt.encode("ascii", errors="ignore").decode("ascii").strip()
                if len(ascii_txt) >= 80:
                    chunks.append(ascii_txt)
    except Exception as exc:
        print(f"[heal] Note: wikitext-103 fallback to wikitext-2 ({exc})", flush=True)
        try:
            from datasets import load_dataset

            ds2 = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
            for row in ds2:
                txt = (row.get("text") or "").strip()
                if len(txt) >= 80:
                    ascii_txt = txt.encode("ascii", errors="ignore").decode("ascii").strip()
                    if len(ascii_txt) >= 80:
                        chunks.append(ascii_txt)
        except Exception as exc2:
            print(f"[heal] Warning: HF datasets offline ({exc2}); using local corpus.", flush=True)

    print(f"[heal] Collected {len(chunks)} clean English/Linux text paragraphs.", flush=True)
    return chunks


_MP_TOK: ExactGemmaTokenizer | None = None


def _init_mp_tok(tokens: list[str], scores: list[float], token_types: list[int]) -> None:
    global _MP_TOK
    _MP_TOK = ExactGemmaTokenizer(
        tokens,
        scores,
        token_types,
        bos_id=2,
        eos_id=1,
        unk_id=3,
        add_bos=True,
        add_space_prefix=False,
    )


def _encode_chunk_mp(texts: list[str]) -> list[int]:
    assert _MP_TOK is not None
    sep_id = _MP_TOK.eos_id
    out: list[int] = []
    for t in texts:
        ids = _MP_TOK.encode(t, add_bos=True)
        if len(ids) >= 8:
            out.extend(ids)
            out.append(sep_id)
    return out


def build_packed_healing_blocks(
    paragraphs: list[str],
    rollout_texts: list[str],
    tok: ExactGemmaTokenizer,
    target_tokens: int,
    seq_len: int = 512,
    seed: int = 42,
) -> torch.Tensor:
    """Tokenize and pack text into `[N_blocks, seq_len + 1]` causal LM blocks up to `target_tokens`."""
    rng = random.Random(seed)
    combined = list(paragraphs) + list(rollout_texts)
    rng.shuffle(combined)

    n_blocks = max(1, target_tokens // seq_len)
    needed = n_blocks * (seq_len + 1)
    assert tok.end_of_turn_id is not None

    workers = min(8, os.cpu_count() or 4)
    chunk_size = 256
    batches = [combined[i : i + chunk_size] for i in range(0, len(combined), chunk_size)]

    flat_ids: list[int] = []
    t0 = time.monotonic()
    with ProcessPoolExecutor(
        max_workers=workers,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=_init_mp_tok,
        initargs=(tok.tokens, tok.scores, tok.token_types),
    ) as pool:
        while len(flat_ids) < needed:
            for part in pool.map(_encode_chunk_mp, batches):
                flat_ids.extend(part)
                if len(flat_ids) >= needed:
                    break
            if len(flat_ids) < needed:
                rng.shuffle(batches)

    arr = np.asarray(flat_ids[:needed], dtype=np.int64).reshape(n_blocks, seq_len + 1)
    print(
        f"[heal] Packed {n_blocks} blocks ({needed / 1e6:.2f}M tokens) in {time.monotonic() - t0:.1f}s.",
        flush=True,
    )
    return torch.from_numpy(arr)


def run_bpe_healing(
    model: Gemma3Model,
    blocks: torch.Tensor,
    device: torch.device,
    *,
    warmup_emb_steps: int = 200,
    batch_size: int = 24,
    lr: float = 2.5e-5,
) -> None:
    """Warm up newly synthesized atomic embeddings first, then adapt all 18 blocks to 16k BPE splits."""
    model.train()
    n_blocks = blocks.shape[0]
    perm = torch.randperm(n_blocks)

    # Phase A: Freeze transformer blocks for `warmup_emb_steps` so new atomic rows align smoothly
    for p in model.layers.parameters():
        p.requires_grad_(False)
    model.output_norm.weight.requires_grad_(False)
    model.token_embd.weight.requires_grad_(True)

    opt_emb = torch.optim.AdamW([model.token_embd.weight], lr=8e-4, weight_decay=0.0)
    ptr = 0
    t0 = time.monotonic()
    for step in range(warmup_emb_steps):
        if ptr + batch_size > n_blocks:
            perm = torch.randperm(n_blocks)
            ptr = 0
        batch = blocks[perm[ptr : ptr + batch_size]].to(device, non_blocking=True)
        ptr += batch_size
        inp = batch[:, :-1]
        tgt = batch[:, 1:]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = model(inp)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt.reshape(-1))
        opt_emb.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([model.token_embd.weight], 1.0)
        opt_emb.step()
        if (step + 1) % 100 == 0:
            print(f"  [heal-warmup] step={step + 1}/{warmup_emb_steps} loss={loss.item():.4f}", flush=True)

    # Phase B: Unfreeze all 18 layers for full 16k-BPE healing
    for p in model.parameters():
        p.requires_grad_(True)

    total_steps = max(1, n_blocks // batch_size)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=lr * 0.1)

    perm = torch.randperm(n_blocks)
    tok_seen = 0
    for step in range(total_steps):
        batch = blocks[perm[step * batch_size : (step + 1) * batch_size]].to(device, non_blocking=True)
        inp = batch[:, :-1]
        tgt = batch[:, 1:]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = model(inp)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        tok_seen += inp.numel()
        if (step + 1) % 100 == 0 or (step + 1) == total_steps:
            dt = max(0.1, time.monotonic() - t0)
            print(
                f"  [heal-16k] step={step + 1}/{total_steps} tokens={tok_seen / 1e6:.2f}M "
                f"loss={loss.item():.4f} ({tok_seen / dt:,.0f} tok/s)",
                flush=True,
            )


def encode_sft_record(
    rec: dict[str, Any],
    tok: ExactGemmaTokenizer,
    max_seq_len: int = 512,
    prompt_suffix_override: str | None = None,
    atomic_token_ids: dict[str, int] | None = None,
) -> tuple[list[int], list[int]] | None:
    """Encode `(BOS + system_prefix + prompt_suffix) -> (target + <end_of_turn>)` with `-100` prompt mask."""
    assert tok.end_of_turn_id is not None
    sys_ids = tok.encode(rec["system_prefix"], add_bos=True)
    suf_text = prompt_suffix_override if prompt_suffix_override is not None else rec["prompt_suffix"]
    suf_ids = tok.encode(suf_text, add_bos=False)
    if atomic_token_ids:
        raw_tgt = encode_target_with_atomics(tok, atomic_token_ids, rec["target"])
    else:
        raw_tgt = tok.encode(rec["target"], add_bos=False)
    tgt_ids = raw_tgt + [tok.end_of_turn_id]

    if len(tgt_ids) >= max_seq_len - 32:
        return None

    prompt_ids = sys_ids + suf_ids
    if len(prompt_ids) + len(tgt_ids) > max_seq_len:
        # Keep `sys_ids` intact (matches runtime KV prefix!) and trim oldest history tokens in `suf_ids`
        keep_suf = max_seq_len - len(sys_ids) - len(tgt_ids)
        if keep_suf < 16:
            return None
        prompt_ids = sys_ids + suf_ids[-keep_suf:]

    full = prompt_ids + tgt_ids
    inp = full[:-1]
    labels = ([-100] * (len(prompt_ids) - 1)) + tgt_ids
    assert len(inp) == len(labels)
    return inp, labels


def build_epoch_sft_tensors(
    records: list[dict[str, Any]],
    tok: ExactGemmaTokenizer,
    env: RustTrainEnvClient | None,
    epoch_seed: int,
    max_seq_len: int = 512,
    atomic_token_ids: dict[str, int] | None = None,
) -> list[tuple[list[int], list[int]]]:
    """Encode SFT dataset, shuffling Top-8 non-chosen distractors each epoch when `env` is supplied."""
    encoded: list[tuple[list[int], list[int]]] = []
    for idx, rec in enumerate(records):
        suf_override: str | None = None
        if (
            env is not None
            and epoch_seed > 0
            and rec.get("kind") == "agent_step"
            and rec.get("history")
        ):
            env.call(
                {
                    "op": "reset_world",
                    "world": {},
                    "external_plugins": rec.get("external_plugins") or [],
                    "events": [],
                }
            )
            fmt = env.call(
                {
                    "op": "format_step",
                    "history": rec["history"],
                    "shuffle_seed": epoch_seed * 1_000_003 + idx,
                    "keep_tool": rec.get("chosen_tool"),
                }
            )
            if fmt.get("ok"):
                suf_override = fmt["agent_suffix"]
        pair = encode_sft_record(
            rec,
            tok,
            max_seq_len=max_seq_len,
            prompt_suffix_override=suf_override,
            atomic_token_ids=atomic_token_ids,
        )
        if pair is not None:
            encoded.append(pair)
    return encoded


def collate_causal_batch(
    batch: list[tuple[list[int], list[int]]],
    pad_id: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    max_len = max(len(x[0]) for x in batch)
    # Pad length to multiple of 8 for TensorCore/WMMA efficiency on gfx1201
    max_len = ((max_len + 7) // 8) * 8
    bsz = len(batch)
    inp = torch.full((bsz, max_len), pad_id, dtype=torch.long)
    lbl = torch.full((bsz, max_len), -100, dtype=torch.long)
    for i, (x, y) in enumerate(batch):
        inp[i, : len(x)] = torch.tensor(x, dtype=torch.long)
        lbl[i, : len(y)] = torch.tensor(y, dtype=torch.long)
    return inp, lbl


@torch.no_grad()
def evaluate_greedy_agent_accuracy(
    model: Gemma3Model,
    val_records: list[dict[str, Any]],
    tok: ExactGemmaTokenizer,
    device: torch.device,
    max_cases: int = 400,
    atomic_token_ids: dict[str, int] | None = None,
) -> tuple[float, float, list[tuple[dict[str, Any], str]]]:
    """Run greedy decoding on `agent_step` validation records; return `(exact_acc, val_loss, mistakes)`."""
    model.eval()
    assert tok.end_of_turn_id is not None
    eot = tok.end_of_turn_id

    agent_recs = [r for r in val_records if r.get("kind") == "agent_step"]
    if len(agent_recs) > max_cases:
        rng = random.Random(12345)
        agent_recs = rng.sample(agent_recs, k=max_cases)

    correct = 0
    mistakes: list[tuple[dict[str, Any], str]] = []
    losses: list[float] = []

    for rec in agent_recs:
        pair = encode_sft_record(rec, tok, atomic_token_ids=atomic_token_ids)
        if pair is not None:
            inp_t = torch.tensor([pair[0]], dtype=torch.long, device=device)
            lbl_t = torch.tensor([pair[1]], dtype=torch.long, device=device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lg = model(inp_t)
                loss = F.cross_entropy(lg.view(-1, lg.size(-1)), lbl_t.view(-1), ignore_index=-100)
            losses.append(float(loss.item()))

        prompt_ids = tok.encode(rec["system_prefix"], add_bos=True) + tok.encode(
            rec["prompt_suffix"], add_bos=False
        )
        if len(prompt_ids) > 460:
            sys_ids = tok.encode(rec["system_prefix"], add_bos=True)
            prompt_ids = sys_ids + prompt_ids[-(460 - len(sys_ids)) :]

        cur = list(prompt_ids)
        gen_ids: list[int] = []
        for _ in range(32):
            x = torch.tensor([cur], dtype=torch.long, device=device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = model(x)[0, -1]
            next_id = int(torch.argmax(logits).item())
            if next_id in (eot, tok.eos_id, 0):
                break
            gen_ids.append(next_id)
            cur.append(next_id)

        pred_pieces = []
        for gid in gen_ids:
            t_str = tok.tokens[gid]
            t_ty = tok.token_types[gid]
            if t_ty == 6 and t_str.startswith("<0x"):
                pred_pieces.append(chr(int(t_str[3:5], 16)))
            else:
                pred_pieces.append(t_str.replace("\u2581", " "))
        pred_str = "".join(pred_pieces).strip()
        if pred_str == rec["target"].strip():
            correct += 1
        else:
            mistakes.append((rec, pred_str))

    acc = correct / float(max(1, len(agent_recs)))
    mean_loss = float(np.mean(losses)) if losses else 0.0
    return acc, mean_loss, mistakes


def warmup_atomic_embeddings_only(
    model: Gemma3Model,
    train_records: list[dict[str, Any]],
    tok: ExactGemmaTokenizer,
    atomic_token_ids: dict[str, int],
    device: torch.device,
    *,
    steps: int = 350,
    batch_size: int = 32,
    lr: float = 2.5e-3,
    seed: int = 42,
) -> None:
    """Align ONLY newly synthesized atomic token rows while keeping all 18 `FunctionGemma`
    transformer blocks and all 24k donor subword embeddings 100% frozen!"""
    encoded = build_epoch_sft_tensors(
        train_records, tok, None, epoch_seed=0, atomic_token_ids=atomic_token_ids
    )
    if not encoded:
        return
    rng = random.Random(seed)
    rng.shuffle(encoded)

    for p in model.layers.parameters():
        p.requires_grad_(False)
    model.output_norm.weight.requires_grad_(False)
    model.token_embd.weight.requires_grad_(True)

    grad_mask = torch.zeros((model.token_embd.weight.size(0), 1), device=device, dtype=torch.float32)
    for tid in atomic_token_ids.values():
        grad_mask[tid, 0] = 1.0
    hook = model.token_embd.weight.register_hook(lambda g: g * grad_mask)

    opt = torch.optim.AdamW([model.token_embd.weight], lr=lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.1)
    model.train()
    ptr = 0
    t0 = time.monotonic()
    try:
        for step in range(steps):
            if ptr + batch_size > len(encoded):
                rng.shuffle(encoded)
                ptr = 0
            chunk = encoded[ptr : ptr + batch_size]
            ptr += batch_size
            inp, lbl = collate_causal_batch(chunk, pad_id=0)
            inp = inp.to(device, non_blocking=True)
            lbl = lbl.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = model(inp)
                loss = F.cross_entropy(
                    logits.view(-1, logits.size(-1)), lbl.view(-1), ignore_index=-100
                )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([model.token_embd.weight], 1.0)
            opt.step()
            sched.step()
            if (step + 1) % 100 == 0 or (step + 1) == steps:
                print(
                    f"  [atomic-align] step={step + 1}/{steps} loss={loss.item():.4f} ({time.monotonic() - t0:.1f}s)",
                    flush=True,
                )
    finally:
        hook.remove()
        for p in model.parameters():
            p.requires_grad_(True)


def train_sft_epochs(
    model: Gemma3Model,
    train_records: list[dict[str, Any]],
    val_records: list[dict[str, Any]],
    tok: ExactGemmaTokenizer,
    env: RustTrainEnvClient | None,
    device: torch.device,
    *,
    epochs: int,
    batch_size: int = 24,
    lr: float = 1.6e-4,
    backbone_lr: float | None = 3.0e-5,
    seed: int = 100,
    tag: str = "sft",
    atomic_token_ids: dict[str, int] | None = None,
) -> float:
    rng = random.Random(seed)
    sample_encoded = build_epoch_sft_tensors(
        train_records, tok, None, epoch_seed=0, atomic_token_ids=atomic_token_ids
    )
    steps_per_epoch = max(1, (len(sample_encoded) + batch_size - 1) // batch_size)
    total_steps = steps_per_epoch * epochs
    warmup_steps = max(10, int(0.06 * total_steps))

    grad_hook = None
    if backbone_lr is not None and atomic_token_ids:
        # Freeze all 24k original `FunctionGemma` token embeddings so visited vs unvisited
        # subwords suffer zero subspace drift; update ONLY the new structural atomic token rows!
        grad_mask = torch.zeros(
            (model.token_embd.weight.size(0), 1), device=device, dtype=torch.float32
        )
        for tid in atomic_token_ids.values():
            grad_mask[tid, 0] = 1.0
        grad_hook = model.token_embd.weight.register_hook(lambda g: g * grad_mask)
        param_groups = [
            {"params": [model.token_embd.weight], "lr": lr, "weight_decay": 0.0},
            {
                "params": list(model.layers.parameters()) + list(model.output_norm.parameters()),
                "lr": backbone_lr,
                "weight_decay": 0.01,
            },
        ]
        opt = torch.optim.AdamW(param_groups, betas=(0.9, 0.95))
    elif backbone_lr is not None:
        param_groups = [
            {"params": [model.token_embd.weight], "lr": lr, "weight_decay": 0.0},
            {
                "params": list(model.layers.parameters()) + list(model.output_norm.parameters()),
                "lr": backbone_lr,
                "weight_decay": 0.01,
            },
        ]
        opt = torch.optim.AdamW(param_groups, betas=(0.9, 0.95))
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.01)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    global_step = 0
    best_acc = -1.0
    best_key = (-1.0, float("-inf"))
    best_ep_state: dict[str, torch.Tensor] | None = None

    for ep in range(epochs):
        ep_items = (
            sample_encoded
            if ep == 0
            else build_epoch_sft_tensors(
                train_records,
                tok,
                env,
                epoch_seed=seed + ep + 1,
                atomic_token_ids=atomic_token_ids,
            )
        )
        # Sort within mini-windows of 192 samples to minimize padding waste while preserving randomness
        rng.shuffle(ep_items)
        windowed: list[tuple[list[int], list[int]]] = []
        for w in range(0, len(ep_items), 192):
            sub = ep_items[w : w + 192]
            sub.sort(key=lambda item: len(item[0]))
            batches = [sub[i : i + batch_size] for i in range(0, len(sub), batch_size)]
            rng.shuffle(batches)
            for b in batches:
                windowed.extend(b)

        model.train()
        ep_losses: list[float] = []
        t_ep = time.monotonic()
        for b_start in range(0, len(windowed), batch_size):
            chunk = windowed[b_start : b_start + batch_size]
            inp, lbl = collate_causal_batch(chunk, pad_id=0)
            inp = inp.to(device, non_blocking=True)
            lbl = lbl.to(device, non_blocking=True)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = model(inp)
                loss = F.cross_entropy(
                    logits.view(-1, logits.size(-1)),
                    lbl.view(-1),
                    ignore_index=-100,
                    label_smoothing=0.03 if backbone_lr is not None else 0.0,
                )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            global_step += 1
            ep_losses.append(float(loss.item()))

        val_acc, val_loss, _ = evaluate_greedy_agent_accuracy(
            model, val_records, tok, device, max_cases=350, atomic_token_ids=atomic_token_ids
        )
        best_acc = max(best_acc, val_acc)
        cand_key = (round(val_acc, 4), -val_loss)
        if epochs > 1 and cand_key >= best_key:
            best_key = cand_key
            best_ep_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        print(
            f"  [{tag}] epoch={ep + 1}/{epochs} train_loss={np.mean(ep_losses):.4f} "
            f"val_loss={val_loss:.4f} val_exact_acc={val_acc * 100:.2f}% "
            f"({time.monotonic() - t_ep:.1f}s)",
            flush=True,
        )
    if grad_hook is not None:
        grad_hook.remove()
    if best_ep_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_ep_state.items()})
    return best_acc


def build_dpo_pairs(
    model: Gemma3Model,
    train_records: list[dict[str, Any]],
    val_records: list[dict[str, Any]],
    tok: ExactGemmaTokenizer,
    device: torch.device,
    seed: int = 777,
    atomic_token_ids: dict[str, int] | None = None,
) -> list[tuple[list[int], list[int], list[int], list[int]]]:
    """Mine on-policy mistakes + synthetic hard-negative distractor/safety pairs for RPO-DPO."""
    rng = random.Random(seed)
    probe_pool = [r for r in train_records if r.get("kind") == "agent_step"]
    rng.shuffle(probe_pool)
    _, _, mined_mistakes = evaluate_greedy_agent_accuracy(
        model, probe_pool[:2400], tok, device, max_cases=2400, atomic_token_ids=atomic_token_ids
    )
    print(f"[dpo] Mined {len(mined_mistakes)} on-policy error pairs from 2,400 training probes.", flush=True)

    raw_pairs: list[tuple[dict[str, Any], str, str]] = []
    for rec, wrong_pred in mined_mistakes:
        if wrong_pred and wrong_pred != rec["target"]:
            raw_pairs.append((rec, rec["target"], wrong_pred))

    # Add balanced restraint vs action contrast pairs (`120` vs `120` so `reply()` is never over-boosted!)
    restraint_recs = [
        r
        for r in train_records
        if r.get("kind") == "agent_step"
        and r.get("target") == "reply()"
        and r.get("bucket") in ("adversarial", "chitchat")
    ]
    rng.shuffle(restraint_recs)
    fallback_bad_calls = [
        "list_processes()",
        "get_memory_stats()",
        'read_config_file(file_path="/etc/motd")',
        "list_services()",
        "read_kernel_logs()",
        'install_package(name="htop")',
    ]
    for rec in restraint_recs[:120]:
        lines = rec["prompt_suffix"].splitlines()
        hard_tool: str | None = None
        for ln in lines:
            if "(" in ln and not ln.startswith(("<", "Tools:", "Request:", "Result:")):
                tname = ln.split("(", 1)[0].strip()
                if tname and tname.replace("_", "").isalnum():
                    if "()" in ln:
                        hard_tool = f"{tname}()"
                        break
        rej = hard_tool or rng.choice(fallback_bad_calls)
        raw_pairs.append((rec, "reply()", rej))

    tool_recs = [
        r for r in train_records if r.get("kind") == "agent_step" and r.get("target") != "reply()"
    ]
    rng.shuffle(tool_recs)
    for rec in tool_recs[:160]:
        raw_pairs.append((rec, rec["target"], "reply()"))

    encoded_pairs: list[tuple[list[int], list[int], list[int], list[int]]] = []
    for rec, chosen_str, rej_str in raw_pairs:
        rec_c = dict(rec, target=chosen_str)
        rec_r = dict(rec, target=rej_str)
        pc = encode_sft_record(rec_c, tok, atomic_token_ids=atomic_token_ids)
        pr = encode_sft_record(rec_r, tok, atomic_token_ids=atomic_token_ids)
        if pc is not None and pr is not None:
            encoded_pairs.append((pc[0], pc[1], pr[0], pr[1]))

    rng.shuffle(encoded_pairs)
    print(f"[dpo] Total preference pairs compiled: {len(encoded_pairs)}", flush=True)
    return encoded_pairs


def sequence_logprobs(logits: torch.Tensor, labels: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return `(sum_logprob_per_row, mean_nll_per_row)` over `labels != -100`."""
    logp = F.log_softmax(logits.float(), dim=-1)
    mask = labels != -100
    safe_lbl = labels.clamp(min=0)
    tok_logp = logp.gather(dim=-1, index=safe_lbl.unsqueeze(-1)).squeeze(-1)
    tok_logp = tok_logp * mask.float()
    lengths = mask.float().sum(dim=-1).clamp(min=1.0)
    sum_lp = tok_logp.sum(dim=-1)
    mean_nll = -sum_lp / lengths
    return sum_lp, mean_nll


def run_rpo_dpo_epoch(
    model: Gemma3Model,
    dpo_pairs: list[tuple[list[int], list[int], list[int], list[int]]],
    device: torch.device,
    *,
    beta: float = 0.12,
    rpo_alpha: float = 0.20,
    lr: float = 1.5e-5,
    batch_size: int = 12,
) -> None:
    if not dpo_pairs:
        return
    ref_model = copy.deepcopy(model).eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.01)
    total_steps = max(1, (len(dpo_pairs) + batch_size - 1) // batch_size)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=lr * 0.1)

    losses: list[float] = []
    margins: list[float] = []
    t0 = time.monotonic()

    for step, b_start in enumerate(range(0, len(dpo_pairs), batch_size)):
        chunk = dpo_pairs[b_start : b_start + batch_size]
        c_batch = [(x[0], x[1]) for x in chunk]
        r_batch = [(x[2], x[3]) for x in chunk]
        c_inp, c_lbl = collate_causal_batch(c_batch)
        r_inp, r_lbl = collate_causal_batch(r_batch)
        c_inp, c_lbl = c_inp.to(device), c_lbl.to(device)
        r_inp, r_lbl = r_inp.to(device), r_lbl.to(device)

        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _, ref_c_nll = sequence_logprobs(ref_model(c_inp), c_lbl)
            _, ref_r_nll = sequence_logprobs(ref_model(r_inp), r_lbl)
            ref_c_lp = -ref_c_nll
            ref_r_lp = -ref_r_nll

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _, c_nll = sequence_logprobs(model(c_inp), c_lbl)
            _, r_nll = sequence_logprobs(model(r_inp), r_lbl)
            pol_c_lp = -c_nll
            pol_r_lp = -r_nll
            logits_diff = beta * ((pol_c_lp - ref_c_lp) - (pol_r_lp - ref_r_lp))
            dpo_loss = F.softplus(-logits_diff.float()).mean()
            loss = dpo_loss + rpo_alpha * c_nll.float().mean()

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

        losses.append(float(loss.item()))
        margins.append(float((logits_diff > 0).float().mean().item()))
        if (step + 1) % 50 == 0 or (step + 1) == total_steps:
            print(
                f"  [dpo] step={step + 1}/{total_steps} loss={np.mean(losses[-50:]):.4f} "
                f"win_rate={np.mean(margins[-50:]) * 100:.1f}% ({time.monotonic() - t0:.1f}s)",
                flush=True,
            )

    del ref_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main() -> None:
    ap = argparse.ArgumentParser(description="Train surgical 16k-vocab svc0-110m-q8_0 on ROCm GPU.")
    ap.add_argument(
        "--rollouts",
        type=pathlib.Path,
        default=REPO_ROOT / "artifacts" / "train" / "rollouts.jsonl",
    )
    ap.add_argument(
        "--donor-fg",
        type=pathlib.Path,
        default=REPO_ROOT / "artifacts" / "donors" / "functiongemma-270m-it-bf16.gguf",
    )
    ap.add_argument(
        "--donor-g3",
        type=pathlib.Path,
        default=REPO_ROOT / "artifacts" / "donors" / "gemma-3-270m-it-F16.gguf",
    )
    ap.add_argument(
        "--env-bin",
        default=str(REPO_ROOT / "target-prompt-eval" / "release" / "svc0-train-env"),
    )
    ap.add_argument("--heal-tokens", type=int, default=20_000_000)
    ap.add_argument("--sft-epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument(
        "--out-q8",
        type=pathlib.Path,
        default=REPO_ROOT / "artifacts" / "models" / "svc0" / "model.gguf",
    )
    ap.add_argument(
        "--out-mixed",
        type=pathlib.Path,
        default=REPO_ROOT / "artifacts" / "models" / "svc0-mixed" / "model.gguf",
    )
    ap.add_argument("--seed", type=int, default=20261129)
    ap.add_argument(
        "--load-healed",
        type=pathlib.Path,
        default=None,
        help="Optional saved healed_winner.pt checkpoint to skip donor bake-off",
    )
    ap.add_argument(
        "--extra-rollouts",
        type=pathlib.Path,
        default=None,
        help="Optional supplementary rollout JSONL file",
    )
    ap.add_argument("--extra-weight", type=int, default=2)
    ap.add_argument(
        "--surgical-sft",
        action="store_true",
        help="Preserve FunctionGemma copying heads via frozen-backbone atomic alignment + differential-LR SFT",
    )
    ap.add_argument(
        "--export-ckpt",
        type=pathlib.Path,
        default=None,
        help="Directly export an existing sft_best.pt checkpoint to GGUF without retraining",
    )
    args = ap.parse_args()

    set_all_seeds(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[train] Device={device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})", flush=True)

    # 1. Load and leak-audit rollout dataset
    guard = leak_guard.HeldOutLeakGuard.from_datasets_dir()
    all_records: list[dict[str, Any]] = []
    leaked_skipped = 0
    sources: list[tuple[pathlib.Path, int]] = [(args.rollouts, 1)]
    if args.extra_rollouts is not None and args.extra_rollouts.exists():
        sources.append((args.extra_rollouts, max(1, args.extra_weight)))
    for src_path, repeat_w in sources:
        for line in src_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            hist = rec.get("history") or []
            if any(h.get("role") == "user" and guard.check_prompt(h.get("content", ""))[0] for h in hist):
                leaked_skipped += 1
                continue
            for _ in range(repeat_w):
                all_records.append(rec)

    sids = sorted({int(r["session_id"]) for r in all_records})
    rng = random.Random(args.seed)
    rng.shuffle(sids)
    n_val = max(1, int(0.08 * len(sids)))
    val_sids = set(sids[:n_val])
    train_records = [r for r in all_records if int(r["session_id"]) not in val_sids]
    val_records = [r for r in all_records if int(r["session_id"]) in val_sids]
    print(
        f"[train] Loaded {len(all_records)} steps across {len(sids)} sessions "
        f"(train={len(train_records)}, val={len(val_records)}, leak_skipped={leaked_skipped})",
        flush=True,
    )

    # 2. Candidate Donor List
    candidates: list[tuple[str, pathlib.Path]] = []
    if args.donor_fg.exists():
        candidates.append(("functiongemma-270m-it", args.donor_fg))
    if args.donor_g3.exists():
        candidates.append(("gemma-3-270m-it", args.donor_g3))
    if not candidates:
        raise FileNotFoundError("No donor GGUF found in artifacts/donors/")

    best_healed_state: dict[str, torch.Tensor] | None = None
    best_donor_info: tuple[str, PrunedVocabBundle, dict[str, Any]] | None = None

    if args.export_ckpt is not None and args.export_ckpt.exists():
        ckpt = torch.load(args.export_ckpt, map_location="cpu", weights_only=False)
        winner_name = str(ckpt["winner_name"])
        winner_path = dict(candidates)[winner_name]
        with GgufReader(winner_path) as reader:
            winner_bundle = build_surgical_16k_vocab(reader)
            winner_md = dict(reader.metadata)
            final_model = Gemma3Model.from_donor_gguf_and_vocab(reader, winner_bundle, max_seq_len=576)
        final_model.load_state_dict(ckpt["state_dict"])
        print(f"[export] Loaded {args.export_ckpt} ({winner_name}); writing GGUFs...", flush=True)
        final_model.export_gguf(args.out_q8, winner_md, winner_bundle, quant_mode="q8_0", model_name="svc0-110m-q8_0")
        final_model.export_gguf(args.out_mixed, winner_md, winner_bundle, quant_mode="mixed_q8_q4", model_name="svc0-110m-mixed")
        for prof_dir, label, qname in ((args.out_q8.parent, "svc0-110m-q8_0", "svc0"), (args.out_mixed.parent, "svc0-110m-mixed", "svc0-mixed")):
            (prof_dir / "profile.json").write_text(json.dumps({"profile": qname, "name": label, "arch": "gemma3"}, indent=2) + "\n", encoding="utf-8")
        print(f"[export] Done: Q8_0={args.out_q8.stat().st_size / 1048576:.2f} MiB, Mixed={args.out_mixed.stat().st_size / 1048576:.2f} MiB", flush=True)
        return

    if args.surgical_sft:
        winner_name, winner_path = candidates[0]
        print(f"\n=== Surgical Induction-Preserving Donor Init: {winner_name} ({winner_path.name}) ===", flush=True)
        with GgufReader(winner_path) as reader:
            winner_bundle = build_surgical_16k_vocab(reader)
            winner_md = dict(reader.metadata)
            winner_tok = ExactGemmaTokenizer(
                winner_bundle.tokens,
                winner_bundle.scores,
                winner_bundle.token_types,
                bos_id=2,
                eos_id=1,
                unk_id=3,
                add_bos=True,
                add_space_prefix=False,
            )
            init_model = Gemma3Model.from_donor_gguf_and_vocab(
                reader, winner_bundle, max_seq_len=576
            ).to(device)
        warmup_atomic_embeddings_only(
            init_model,
            train_records,
            winner_tok,
            winner_bundle.atomic_token_ids,
            device,
            steps=350,
            batch_size=args.batch_size,
            lr=2.5e-3,
            seed=args.seed,
        )
        best_healed_state = {k: v.detach().cpu().clone() for k, v in init_model.state_dict().items()}
        best_donor_info = (winner_name, winner_bundle, winner_md)
        del init_model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    elif args.load_healed is not None and args.load_healed.exists():
        print(f"\n=== Loading Saved Healed Donor Checkpoint: {args.load_healed} ===", flush=True)
        ckpt = torch.load(args.load_healed, map_location="cpu", weights_only=False)
        winner_name = str(ckpt["winner_name"])
        best_healed_state = ckpt["state_dict"]
        winner_path = dict(candidates)[winner_name]
        with GgufReader(winner_path) as reader:
            winner_bundle = build_surgical_16k_vocab(reader)
            winner_md = dict(reader.metadata)
        best_donor_info = (winner_name, winner_bundle, winner_md)
    else:
        heal_paragraphs = collect_bpe_healing_corpus(guard)
        rollout_surface_texts = [
            f"{r['system_prefix']}{r['prompt_suffix']}{r['target']}<end_of_turn>"
            for r in train_records[::2]
        ]

        bakeoff_results: list[tuple[float, str, pathlib.Path, PrunedVocabBundle, dict[str, Any]]] = []
        best_healed_state = None
        best_score = -1.0
        best_donor_info = None
        cached_heal_blocks: dict[tuple[str, ...], torch.Tensor] = {}

        for name, path in candidates:
            print(f"\n=== Preparing & Bake-Off Testing Donor: {name} ({path.name}) ===", flush=True)
            with GgufReader(path) as reader:
                bundle = build_surgical_16k_vocab(reader)
                donor_md = dict(reader.metadata)
                tok = ExactGemmaTokenizer(
                    bundle.tokens,
                    bundle.scores,
                    bundle.token_types,
                    bos_id=2,
                    eos_id=1,
                    unk_id=3,
                    add_bos=True,
                    add_space_prefix=False,
                )
                single_tok_ok = sum(1 for raw in bundle.atomic_token_ids if len(tok.encode(raw, False)) == 1)
                print(
                    f"[{name}] Surgical vocab={len(bundle.tokens)} "
                    f"atomic_1tok={single_tok_ok}/{len(bundle.atomic_token_ids)}",
                    flush=True,
                )

                model = Gemma3Model.from_donor_gguf_and_vocab(reader, bundle, max_seq_len=576).to(device)

            if args.heal_tokens > 0:
                vocab_key = tuple(bundle.tokens)
                if vocab_key not in cached_heal_blocks:
                    cached_heal_blocks[vocab_key] = build_packed_healing_blocks(
                        heal_paragraphs,
                        rollout_surface_texts,
                        tok,
                        target_tokens=args.heal_tokens,
                        seq_len=512,
                        seed=args.seed,
                    )
                run_bpe_healing(
                    model,
                    cached_heal_blocks[vocab_key],
                    device,
                    warmup_emb_steps=200,
                    batch_size=args.batch_size,
                    lr=2.5e-5,
                )

            healed_snapshot = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

            acc_1ep = train_sft_epochs(
                model,
                train_records,
                val_records,
                tok,
                None,
                device,
                epochs=1,
                batch_size=args.batch_size,
                lr=8e-5,
                seed=args.seed,
                tag=f"bakeoff:{name}",
            )
            bakeoff_results.append((acc_1ep, name, path, bundle, donor_md))
            if acc_1ep > best_score:
                best_score = acc_1ep
                best_healed_state = healed_snapshot
                best_donor_info = (name, bundle, donor_md)

            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()

        assert best_donor_info is not None and best_healed_state is not None
        winner_name, winner_bundle, winner_md = best_donor_info
        print(f"\n=== Bake-Off Winner: {winner_name} (1-epoch val_acc={best_score * 100:.2f}%) ===", flush=True)
        healed_ckpt_path = args.rollouts.parent / "healed_winner.pt"
        torch.save({"winner_name": winner_name, "state_dict": best_healed_state}, healed_ckpt_path)
        print(f"[ckpt] Saved healed donor checkpoint -> {healed_ckpt_path}", flush=True)

    assert best_donor_info is not None and best_healed_state is not None
    winner_name, winner_bundle, winner_md = best_donor_info

    # 3. Full Multi-Epoch SFT with Per-Epoch Top-8 Distractor Shuffling on Winning Healed Donor
    winner_path = dict(candidates)[winner_name]
    with GgufReader(winner_path) as reader:
        final_model = Gemma3Model.from_donor_gguf_and_vocab(
            reader, winner_bundle, max_seq_len=576
        ).to(device)
    final_model.load_state_dict({k: v.to(device) for k, v in best_healed_state.items()})
    del best_healed_state

    winner_tok = ExactGemmaTokenizer(
        winner_bundle.tokens,
        winner_bundle.scores,
        winner_bundle.token_types,
        bos_id=2,
        eos_id=1,
        unk_id=3,
        add_bos=True,
        add_space_prefix=False,
    )

    env = RustTrainEnvClient(args.env_bin)
    try:
        train_sft_epochs(
            final_model,
            train_records,
            val_records,
            winner_tok,
            env,
            device,
            epochs=args.sft_epochs,
            batch_size=args.batch_size,
            lr=1.6e-4 if args.surgical_sft else 8e-5,
            backbone_lr=2.8e-5 if args.surgical_sft else None,
            seed=args.seed + 500,
            tag=f"sft-full:{winner_name}",
            atomic_token_ids=winner_bundle.atomic_token_ids,
        )
    finally:
        env.close()

    pre_dpo_acc, pre_dpo_loss, _ = evaluate_greedy_agent_accuracy(
        final_model,
        val_records,
        winner_tok,
        device,
        max_cases=500,
        atomic_token_ids=winner_bundle.atomic_token_ids,
    )
    print(
        f"\n[train] Pre-DPO validation exact_acc={pre_dpo_acc * 100:.2f}% val_loss={pre_dpo_loss:.4f}",
        flush=True,
    )
    sft_snapshot = {k: v.detach().cpu().clone() for k, v in final_model.state_dict().items()}
    torch.save(
        {"winner_name": winner_name, "state_dict": sft_snapshot},
        args.rollouts.parent / "sft_best.pt",
    )

    # 4. Active On-Policy Hard-Negative Mining + 1-Epoch Length-Normalized RPO-DPO
    dpo_pairs = build_dpo_pairs(
        final_model,
        train_records,
        val_records,
        winner_tok,
        device,
        seed=args.seed + 999,
        atomic_token_ids=winner_bundle.atomic_token_ids,
    )
    run_rpo_dpo_epoch(
        final_model,
        dpo_pairs,
        device,
        beta=0.25,
        rpo_alpha=2.0,
        lr=2e-6,
        batch_size=12,
    )

    final_acc, final_val_loss, _ = evaluate_greedy_agent_accuracy(
        final_model,
        val_records,
        winner_tok,
        device,
        max_cases=500,
        atomic_token_ids=winner_bundle.atomic_token_ids,
    )
    print(
        f"\n[train] Post-DPO validation exact_acc={final_acc * 100:.2f}% val_loss={final_val_loss:.4f}",
        flush=True,
    )
    if (round(final_acc, 4), -final_val_loss) < (round(pre_dpo_acc, 4), -pre_dpo_loss * 1.10):
        print(
            f"[train] Restoring SFT-best weights ({pre_dpo_acc * 100:.2f}% / {pre_dpo_loss:.4f}) over DPO candidate.",
            flush=True,
        )
        final_model.load_state_dict({k: v.to(device) for k, v in sft_snapshot.items()})
    del sft_snapshot

    # 5. Export `Q8_0` (~118 MB primary) and `mixed_q8_q4` (~78 MB candidate) GGUF v3 files
    print(f"[export] Writing primary Q8_0 GGUF -> {args.out_q8}", flush=True)
    final_model.export_gguf(
        args.out_q8,
        winner_md,
        winner_bundle,
        quant_mode="q8_0",
        model_name="svc0-110m-q8_0",
    )
    q8_mib = args.out_q8.stat().st_size / (1024 * 1024)
    print(f"[export] Wrote {args.out_q8} ({q8_mib:.2f} MiB)", flush=True)

    print(f"[export] Writing candidate mixed_q8_q4 GGUF -> {args.out_mixed}", flush=True)
    final_model.export_gguf(
        args.out_mixed,
        winner_md,
        winner_bundle,
        quant_mode="mixed_q8_q4",
        model_name="svc0-110m-mixed",
    )
    mix_mib = args.out_mixed.stat().st_size / (1024 * 1024)
    print(f"[export] Wrote {args.out_mixed} ({mix_mib:.2f} MiB)", flush=True)

    for prof_dir, label, qname in (
        (args.out_q8.parent, "svc0-110m-q8_0", "svc0"),
        (args.out_mixed.parent, "svc0-110m-mixed", "svc0-mixed"),
    ):
        (prof_dir / "profile.json").write_text(
            json.dumps({"profile": qname, "name": label, "arch": "gemma3"}, indent=2) + "\n",
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()

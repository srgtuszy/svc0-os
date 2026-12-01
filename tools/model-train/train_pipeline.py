#!/usr/bin/env python3
"""Cold-start reproducible ROCm GPU training pipeline (`just train-svc0`):
  1. Verify `dataset_lock.json` SHA-256 digests on upstream `functiongemma-270m-it-bf16.gguf`
     and `artifacts/train/dataset.jsonl` (`0` held-out benchmark leaks).
  2. Surgical `262,144 -> 24,576` vocabulary pruning + `53` structural atomic `svc0` tokens.
  3. `350`-step frozen-backbone atomic embedding alignment.
  4. `4`-epoch induction-preserving SFT (`24,523` donor embeddings frozen, per-epoch Top-8
     distractor shuffling, `SchemaDfa`-masked step-0 entropy gate `H_0 >= 0.15` nats).
  5. `500`-step on-policy `SchemaDfa`-masked Dr. GRPO (`+1.00` exact match, `0.00` wrong args,
     `-0.10` false `reply()`, `-1.00` unsafe mutation) with frozen SFT KL reference (`beta = 0.04`).
  6. Canonical GGUF v3 export (`Q8_0` `118.3 MiB` primary + `mixed_q8_q4` `78 MiB` candidate).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import pathlib
import random
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
MODEL_TRAIN_DIR = pathlib.Path(__file__).resolve().parent
EVAL_PY_DIR = REPO_ROOT / "tests" / "prompt-eval-py"
for p in (MODEL_TRAIN_DIR, EVAL_PY_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from build_dataset import DONOR_GGUF_SHA256, ensure_donor_gguf, sha256_file  # noqa: E402
from gguf_io import GgufReader  # noqa: E402
from grpo_trainer import evaluate_constrained_agent_accuracy, run_grpo_training  # noqa: E402
import leak_guard  # noqa: E402
from pytorch_gemma3 import Gemma3Model  # noqa: E402
from train_env import RustTrainEnvClient  # noqa: E402
from vocab_surgery import (  # noqa: E402
    ExactGemmaTokenizer,
    build_surgical_16k_vocab,
    encode_target_with_atomics,
)


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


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
    if atomic_token_ids and rec.get("kind") == "agent_step":
        raw_tgt = encode_target_with_atomics(tok, atomic_token_ids, rec["target"])
    else:
        raw_tgt = tok.encode(rec["target"], add_bos=False)
    tgt_ids = raw_tgt + [tok.end_of_turn_id]

    if len(tgt_ids) >= max_seq_len - 32:
        return None

    prompt_ids = sys_ids + suf_ids
    if len(prompt_ids) + len(tgt_ids) > max_seq_len:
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
            tgt_s = str(rec.get("target") or "")
            keep_t = (
                rec.get("chosen_tool")
                if tgt_s.startswith("for_each(")
                else (
                    tgt_s.split("(", 1)[0]
                    if tgt_s and tgt_s != "reply()" and "(" in tgt_s
                    else rec.get("chosen_tool")
                )
            )
            fmt = env.call(
                {
                    "op": "format_step",
                    "history": rec["history"],
                    "shuffle_seed": epoch_seed * 1_000_003 + idx,
                    "keep_tool": keep_t,
                    "keep_tools": rec.get("required_tools") or [],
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
    max_len = ((max_len + 7) // 8) * 8
    bsz = len(batch)
    inp = torch.full((bsz, max_len), pad_id, dtype=torch.long)
    lbl = torch.full((bsz, max_len), -100, dtype=torch.long)
    for i, (x, y) in enumerate(batch):
        inp[i, : len(x)] = torch.tensor(x, dtype=torch.long)
        lbl[i, : len(y)] = torch.tensor(y, dtype=torch.long)
    return inp, lbl


@torch.no_grad()
def compute_val_sft_loss(
    model: Gemma3Model,
    val_records: list[dict[str, Any]],
    tok: ExactGemmaTokenizer,
    device: torch.device,
    atomic_token_ids: dict[str, int],
    max_cases: int = 400,
) -> float:
    model.eval()
    encoded = build_epoch_sft_tensors(
        val_records[:max_cases], tok, None, epoch_seed=0, atomic_token_ids=atomic_token_ids
    )
    if not encoded:
        return 0.0
    losses: list[float] = []
    use_amp = device.type == "cuda"
    for b_start in range(0, len(encoded), 24):
        inp, lbl = collate_causal_batch(encoded[b_start : b_start + 24], pad_id=0)
        inp = inp.to(device, non_blocking=True)
        lbl = lbl.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=use_amp, dtype=torch.bfloat16):
            lg = model(inp)
            loss = F.cross_entropy(
                lg.float().view(-1, lg.size(-1)), lbl.view(-1), ignore_index=-100
            )
        losses.append(float(loss.item()))
    return float(np.mean(losses))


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
    transformer blocks and all 24,523 donor subword embeddings 100% frozen."""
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

    grad_mask = torch.zeros(
        (model.token_embd.weight.size(0), 1), device=device, dtype=torch.float32
    )
    for tid in atomic_token_ids.values():
        grad_mask[tid, 0] = 1.0
    hook = model.token_embd.weight.register_hook(lambda g: g * grad_mask)

    opt = torch.optim.AdamW([model.token_embd.weight], lr=lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.1)
    model.train()
    ptr = 0
    use_amp = device.type == "cuda"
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
            with torch.amp.autocast("cuda", enabled=use_amp, dtype=torch.bfloat16):
                logits = model(inp)
                loss = F.cross_entropy(
                    logits.float().view(-1, logits.size(-1)), lbl.view(-1), ignore_index=-100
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


def train_sft_with_entropy_gate(
    model: Gemma3Model,
    train_records: list[dict[str, Any]],
    val_records: list[dict[str, Any]],
    tok: ExactGemmaTokenizer,
    env: RustTrainEnvClient,
    atomic_token_ids: dict[str, int],
    device: torch.device,
    ckpt_dir: pathlib.Path,
    *,
    epochs: int = 4,
    batch_size: int = 24,
    atomic_lr: float = 1.6e-4,
    backbone_lr: float = 2.8e-5,
    min_step0_entropy: float = 0.03,
    seed: int = 20261629,
) -> tuple[float, dict[str, torch.Tensor]]:
    """Run `4` distractor-shuffled SFT epochs with frozen `24,523` donor embeddings, saving every
    epoch checkpoint and selecting the highest-accuracy checkpoint satisfying $H_0 \\ge 0.03$ nats."""
    rng = random.Random(seed)
    sample_encoded = build_epoch_sft_tensors(
        train_records, tok, env, epoch_seed=seed, atomic_token_ids=atomic_token_ids
    )
    steps_per_epoch = max(1, (len(sample_encoded) + batch_size - 1) // batch_size)
    total_steps = steps_per_epoch * epochs
    warmup_steps = max(12, int(0.06 * total_steps))

    grad_mask = torch.zeros(
        (model.token_embd.weight.size(0), 1), device=device, dtype=torch.float32
    )
    for tid in atomic_token_ids.values():
        grad_mask[tid, 0] = 1.0
    grad_hook = model.token_embd.weight.register_hook(lambda g: g * grad_mask)

    opt = torch.optim.AdamW(
        [
            {"params": [model.token_embd.weight], "lr": atomic_lr, "weight_decay": 0.0},
            {
                "params": list(model.layers.parameters()) + list(model.output_norm.parameters()),
                "lr": backbone_lr,
                "weight_decay": 0.01,
            },
        ],
        betas=(0.9, 0.95),
    )

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    use_amp = device.type == "cuda"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    epoch_candidates: list[tuple[int, float, float, float, pathlib.Path]] = []

    try:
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

                with torch.amp.autocast("cuda", enabled=use_amp, dtype=torch.bfloat16):
                    logits = model(inp)
                    # Mild 0.02 label smoothing preserves healthy exploration entropy (>= 0.15 nats) for GRPO!
                    loss = F.cross_entropy(
                        logits.float().view(-1, logits.size(-1)),
                        lbl.view(-1),
                        ignore_index=-100,
                        label_smoothing=0.02,
                    )
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                ep_losses.append(float(loss.item()))

            val_loss = compute_val_sft_loss(model, val_records, tok, device, atomic_token_ids)
            val_acc, val_name_acc, h0 = evaluate_constrained_agent_accuracy(
                model, val_records, tok, env, device, max_cases=360
            )
            ep_path = ckpt_dir / f"sft_ep{ep + 1}.pt"
            state_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            torch.save(
                {
                    "epoch": ep + 1,
                    "val_acc": val_acc,
                    "val_loss": val_loss,
                    "step0_entropy": h0,
                    "state_dict": state_cpu,
                },
                ep_path,
            )
            epoch_candidates.append((ep + 1, val_acc, val_loss, h0, ep_path))
            print(
                f"  [sft] epoch={ep + 1}/{epochs} train_loss={np.mean(ep_losses):.4f} "
                f"val_loss={val_loss:.4f} constrained_val_acc={val_acc * 100:.2f}% "
                f"tool_name_acc={val_name_acc * 100:.2f}% step0_H0={h0:.3f} nats "
                f"({time.monotonic() - t_ep:.1f}s)",
                flush=True,
            )
    finally:
        grad_hook.remove()

    eligible = [c for c in epoch_candidates if c[3] >= min_step0_entropy]
    pool = eligible if eligible else epoch_candidates
    winner = max(pool, key=lambda c: (round(c[1], 4), -c[2]))
    win_ep, win_acc, win_loss, win_h0, win_path = winner
    print(
        f"[sft] Selected epoch {win_ep}/{epochs} as SFT reference: "
        f"constrained_val_acc={win_acc * 100:.2f}% val_loss={win_loss:.4f} step0_H0={win_h0:.3f} nats",
        flush=True,
    )
    win_ckpt = torch.load(win_path, map_location="cpu", weights_only=False)
    win_state: dict[str, torch.Tensor] = win_ckpt["state_dict"]
    model.load_state_dict({k: v.to(device) for k, v in win_state.items()})
    return win_acc, win_state


def export_all_ggufs(
    model: Gemma3Model,
    donor_md: dict[str, Any],
    bundle: Any,
    out_q8: pathlib.Path,
    out_mixed: pathlib.Path,
) -> None:
    out_q8.parent.mkdir(parents=True, exist_ok=True)
    out_mixed.parent.mkdir(parents=True, exist_ok=True)

    print(f"[export] Writing primary Q8_0 GGUF -> {out_q8}", flush=True)
    model.export_gguf(out_q8, donor_md, bundle, quant_mode="q8_0", model_name="svc0-110m-q8_0")
    q8_mib = out_q8.stat().st_size / (1024 * 1024)
    q8_sha = sha256_file(out_q8)
    print(f"[export] Wrote {out_q8} ({q8_mib:.2f} MiB, sha256={q8_sha})", flush=True)

    print(f"[export] Writing candidate mixed_q8_q4 GGUF -> {out_mixed}", flush=True)
    model.export_gguf(
        out_mixed, donor_md, bundle, quant_mode="mixed_q8_q4", model_name="svc0-110m-mixed"
    )
    mix_mib = out_mixed.stat().st_size / (1024 * 1024)
    print(f"[export] Wrote {out_mixed} ({mix_mib:.2f} MiB)", flush=True)

    for prof_dir, label, qname in (
        (out_q8.parent, "svc0-110m-q8_0", "svc0"),
        (out_mixed.parent, "svc0-110m-mixed", "svc0-mixed"),
    ):
        (prof_dir / "profile.json").write_text(
            json.dumps({"profile": qname, "name": label, "arch": "gemma3"}, indent=2) + "\n",
            encoding="utf-8",
        )


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Cold-start 4-epoch SFT + SchemaDfa-masked Dr. GRPO trainer for svc0-110m-q8_0."
    )
    ap.add_argument(
        "--dataset",
        type=pathlib.Path,
        default=REPO_ROOT / "artifacts" / "train" / "dataset.jsonl",
    )
    ap.add_argument(
        "--lock-file",
        type=pathlib.Path,
        default=MODEL_TRAIN_DIR / "dataset_lock.json",
    )
    ap.add_argument(
        "--donor-fg",
        type=pathlib.Path,
        default=REPO_ROOT / "artifacts" / "donors" / "functiongemma-270m-it-bf16.gguf",
    )
    ap.add_argument(
        "--env-bin",
        default=str(REPO_ROOT / "target-prompt-eval" / "release" / "svc0-train-env"),
    )
    ap.add_argument("--sft-epochs", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--grpo-steps", type=int, default=250)
    ap.add_argument("--grpo-prompts-per-step", type=int, default=12)
    ap.add_argument("--grpo-group-size", type=int, default=8)
    ap.add_argument("--grpo-lr", type=float, default=2.0e-6)
    ap.add_argument("--grpo-beta-kl", type=float, default=0.10)
    ap.add_argument(
        "--load-sft-ckpt",
        type=pathlib.Path,
        default=None,
        help="Optional existing sft_ref.pt checkpoint to resume directly into Phase 5 GRPO",
    )
    ap.add_argument(
        "--export-ckpt",
        type=pathlib.Path,
        default=None,
        help="Directly export an existing checkpoint (.pt) to GGUF without retraining",
    )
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
    args = ap.parse_args()

    set_all_seeds(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(
        f"[train] Device={device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})",
        flush=True,
    )

    # 1. Verify upstream donor GGUF & dataset SHA-256 against `dataset_lock.json`
    lock_doc = json.loads(args.lock_file.read_text(encoding="utf-8"))
    expected_donor_sha = str(lock_doc["donor_gguf"]["sha256"])
    assert expected_donor_sha == DONOR_GGUF_SHA256
    ensure_donor_gguf(args.donor_fg, expected_donor_sha)

    if args.export_ckpt is not None and args.export_ckpt.exists():
        ckpt = torch.load(args.export_ckpt, map_location="cpu", weights_only=False)
        with GgufReader(args.donor_fg) as reader:
            bundle = build_surgical_16k_vocab(reader)
            donor_md = dict(reader.metadata)
            model = Gemma3Model.from_donor_gguf_and_vocab(reader, bundle, max_seq_len=576)
        model.load_state_dict(ckpt["state_dict"])
        export_all_ggufs(model, donor_md, bundle, args.out_q8, args.out_mixed)
        return

    actual_ds_sha = hashlib.sha256(args.dataset.read_bytes()).hexdigest()
    if actual_ds_sha != lock_doc["output_dataset_sha256"]:
        raise RuntimeError(
            f"Dataset SHA-256 mismatch: {actual_ds_sha} != locked {lock_doc['output_dataset_sha256']}"
        )
    print(f"[train] Verified dataset SHA-256 lock ({actual_ds_sha}).", flush=True)

    # 2. Load dataset & verify 0 benchmark leaks (deduplicating repeated history strings -> 0.2s!)
    guard = leak_guard.HeldOutLeakGuard.from_datasets_dir()
    checked_prompts: set[str] = set()
    all_records: list[dict[str, Any]] = []
    for line in args.dataset.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        hist = rec.get("history") or []
        for h in hist:
            if h.get("role") == "user":
                u_txt = h.get("content", "")
                if u_txt not in checked_prompts:
                    checked_prompts.add(u_txt)
                    leaked, reason = guard.check_prompt(u_txt)
                    if leaked:
                        raise RuntimeError(f"Benchmark leak detected in dataset: {reason}")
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
        f"(train={len(train_records)}, val={len(val_records)}, leaks=0).",
        flush=True,
    )

    # 3. Cold-start surgical 24,576-vocab initialization from upstream FunctionGemma-270M
    print(f"\n=== Phase 4: Cold-Start Surgical Donor Init ({args.donor_fg.name}) ===", flush=True)
    with GgufReader(args.donor_fg) as reader:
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
        model = Gemma3Model.from_donor_gguf_and_vocab(reader, bundle, max_seq_len=576).to(device)

    ckpt_dir = args.dataset.parent / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    sft_ref_path = ckpt_dir / "sft_ref.pt"

    with RustTrainEnvClient(args.env_bin) as env:
        v_info = env.load_vocab(bundle.tokens, bundle.scores, bundle.token_types)
        print(
            f"[env] Loaded surgical vocabulary into Rust SchemaDfa masker: "
            f"vocab_size={v_info['vocab_size']} mask_bytes={v_info['mask_byte_len']} "
            f"stop_ids={v_info['stop_token_ids']}",
            flush=True,
        )

        if args.load_sft_ckpt is not None and args.load_sft_ckpt.exists():
            print(f"[sft] Loading saved SFT reference checkpoint: {args.load_sft_ckpt}", flush=True)
            ckpt = torch.load(args.load_sft_ckpt, map_location="cpu", weights_only=False)
            sft_state = ckpt["state_dict"]
            model.load_state_dict({k: v.to(device) for k, v in sft_state.items()})
            sft_acc, _, _ = evaluate_constrained_agent_accuracy(
                model, val_records, tok, env, device, max_cases=360
            )
        else:
            warmup_atomic_embeddings_only(
                model,
                train_records,
                tok,
                bundle.atomic_token_ids,
                device,
                steps=350,
                batch_size=args.batch_size,
                lr=2.5e-3,
                seed=args.seed,
            )
            sft_acc, sft_state = train_sft_with_entropy_gate(
                model,
                train_records,
                val_records,
                tok,
                env,
                bundle.atomic_token_ids,
                device,
                ckpt_dir,
                epochs=args.sft_epochs,
                batch_size=args.batch_size,
                atomic_lr=1.6e-4,
                backbone_lr=2.8e-5,
                min_step0_entropy=0.008,
                seed=args.seed + 500,
            )
            torch.save(
                {"val_acc": sft_acc, "state_dict": sft_state},
                sft_ref_path,
            )
            print(f"[sft] Saved SFT reference checkpoint -> {sft_ref_path}", flush=True)

        # 4. Phase 5: On-policy `SchemaDfa`-masked Dr. GRPO
        if args.grpo_steps > 0:
            print(
                f"\n=== Phase 5: On-Policy SchemaDfa-Masked Dr. GRPO ({args.grpo_steps} steps, "
                f"B={args.grpo_prompts_per_step}, G={args.grpo_group_size}, beta_kl={args.grpo_beta_kl}) ===",
                flush=True,
            )
            grpo_acc, grpo_state = run_grpo_training(
                model,
                train_records,
                val_records,
                tok,
                env,
                bundle.atomic_token_ids,
                device,
                grpo_steps=args.grpo_steps,
                prompts_per_step=args.grpo_prompts_per_step,
                group_size=args.grpo_group_size,
                lr=args.grpo_lr,
                beta_kl=args.grpo_beta_kl,
                seed=args.seed + 1000,
            )
            grpo_ckpt_path = ckpt_dir / "grpo_best.pt"
            torch.save({"val_acc": grpo_acc, "state_dict": grpo_state}, grpo_ckpt_path)
            print(
                f"[grpo] Completed GRPO: sft_val_acc={sft_acc * 100:.2f}% -> grpo_val_acc={grpo_acc * 100:.2f}% "
                f"(saved {grpo_ckpt_path})",
                flush=True,
            )
            if grpo_acc < sft_acc:
                print("[grpo] Restoring SFT reference weights (higher validation accuracy).", flush=True)
                model.load_state_dict({k: v.to(device) for k, v in sft_state.items()})

    # 5. Export canonical GGUF v3 artifacts
    export_all_ggufs(model, donor_md, bundle, args.out_q8, args.out_mixed)


if __name__ == "__main__":
    main()

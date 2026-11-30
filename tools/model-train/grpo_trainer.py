#!/usr/bin/env python3
"""On-policy `SchemaDfa`-masked Dr. GRPO trainer with exact reference KL (`Phase 5`).

Implements:
  - Batched KV-cached group rollout (`B` prompts x `G` completions) with live Rust `SchemaDfa` masks.
  - Strict outcome-verifiable reward (`+1.00` exact tool + canonical args, `0.00` wrong args/tool,
    `-0.35` false `reply()` refusal, `-1.00` unsafe/mutating tool on `reply()` or `ReadOnly` turns).
  - Guided-GRPO anchor (`y^*` injected if `max(R) < 1.0`) + DAPO zero-variance skip (`std(R) < 1e-4`).
  - Length-unbiased Dr. GRPO clipped surrogate (`eps = 0.20`) + masked quadratic `k2` KL (`beta = 0.10`).
  - Frozen `24,523` `FunctionGemma` donor subword embeddings (`grad_mask` updates only atomic rows).
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
import math
import random
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from pytorch_gemma3 import Gemma3Model
from train_env import RustTrainEnvClient, unpack_masks_b64_to_bool
from vocab_surgery import ExactGemmaTokenizer, encode_target_with_atomics


def decode_token_ids_to_text(tok: ExactGemmaTokenizer, gen_ids: list[int]) -> str:
    pieces: list[str] = []
    for gid in gen_ids:
        if gid < 0 or gid >= len(tok.tokens):
            continue
        t_str = tok.tokens[gid]
        t_ty = tok.token_types[gid]
        if t_ty == 6 and len(t_str) == 6 and t_str.startswith("<0x") and t_str.endswith(">"):
            pieces.append(chr(int(t_str[3:5], 16)))
        elif t_ty in (1, 4):
            pieces.append(t_str.replace("\u2581", " "))
    return "".join(pieces).strip()


def prepare_agent_step_prompt(
    rec: dict[str, Any],
    tok: ExactGemmaTokenizer,
    env: RustTrainEnvClient,
    shuffle_seed: int | None = None,
    max_prompt_tokens: int = 448,
) -> tuple[list[int], list[dict[str, Any]], str] | None:
    """Format an `agent_step` record via `svc0-train-env` and return `(prompt_ids, candidates, target)`."""
    if rec.get("kind") != "agent_step" or not rec.get("history"):
        return None
    target_str = str(rec["target"]).strip()
    keep_name = rec.get("chosen_tool")
    if (
        target_str != "reply()"
        and not target_str.startswith("for_each(")
        and "(" in target_str
    ):
        keep_name = target_str.split("(", 1)[0].strip()

    r_rst = env.call(
        {
            "op": "reset_world",
            "world": {},
            "external_plugins": rec.get("external_plugins") or [],
            "events": [],
        }
    )
    if not r_rst.get("ok"):
        return None
    payload: dict[str, Any] = {
        "op": "format_step",
        "history": rec["history"],
        "keep_tool": keep_name,
        "keep_tools": rec.get("required_tools") or [],
    }
    if shuffle_seed is not None:
        payload["shuffle_seed"] = shuffle_seed
    fmt = env.call(payload)
    if not fmt.get("ok"):
        return None

    sys_ids = tok.encode(fmt["system_prefix"], add_bos=True)
    suf_ids = tok.encode(fmt["agent_suffix"], add_bos=False)
    prompt_ids = sys_ids + suf_ids
    if len(prompt_ids) > max_prompt_tokens:
        keep = max_prompt_tokens - len(sys_ids)
        if keep < 16:
            return None
        prompt_ids = sys_ids + suf_ids[-keep:]

    cands = [c["spec"] for c in fmt["candidates"]]
    cand_names = {c["name"] for c in cands}
    if target_str != "reply()" and keep_name and keep_name not in cand_names:
        return None
    for req_t in rec.get("required_tools") or []:
        if req_t not in cand_names:
            return None
    return prompt_ids, cands, target_str


@torch.no_grad()
def evaluate_constrained_agent_accuracy(
    model: Gemma3Model,
    val_records: list[dict[str, Any]],
    tok: ExactGemmaTokenizer,
    env: RustTrainEnvClient,
    device: torch.device,
    *,
    max_cases: int = 360,
    batch_size: int = 24,
    max_new_tokens: int = 40,
) -> tuple[float, float, float]:
    """Evaluate runtime-exact `SchemaDfa`-constrained greedy accuracy, tool-name accuracy, and
    mean `SchemaDfa`-masked step-0 entropy $H_0$ (in nats) across held-out validation records."""
    model.eval()
    vocab_size = len(tok.tokens)
    agent_recs = [r for r in val_records if r.get("kind") == "agent_step"]
    if len(agent_recs) > max_cases:
        rng = random.Random(202611)
        agent_recs = rng.sample(agent_recs, k=max_cases)

    prepared: list[tuple[list[int], list[dict[str, Any]], str]] = []
    for rec in agent_recs:
        p = prepare_agent_step_prompt(rec, tok, env, shuffle_seed=None)
        if p is not None:
            prepared.append(p)
    if not prepared:
        return 0.0, 0.0, 0.0

    exact_hits = 0
    name_hits = 0
    step0_entropies: list[float] = []

    use_amp = device.type == "cuda"
    for b_start in range(0, len(prepared), batch_size):
        chunk = prepared[b_start : b_start + batch_size]
        bsz = len(chunk)
        prompts = [c[0] for c in chunk]
        cand_lists = [c[1] for c in chunk]
        targets = [c[2] for c in chunk]

        dfa_keys: list[int] = []
        states: list[int] = []
        masks_b64: list[str] = []
        for cands in cand_lists:
            info = env.compile_session_dfa(cands, include_reply=True)
            dfa_keys.append(int(info["dfa_key"]))
            states.append(int(info["start_state"]))
            masks_b64.append(str(info["mask_b64"]))

        with torch.amp.autocast("cuda", enabled=use_amp, dtype=torch.bfloat16):
            logits, kv_state = model.forward_prefill_kv(prompts, pad_id=0)

        gen_seqs: list[list[int]] = [[] for _ in range(bsz)]
        done = [False] * bsz

        for step_t in range(max_new_tokens):
            active_indices = [i for i in range(bsz) if not done[i]]
            if not active_indices:
                break

            mask_bool = unpack_masks_b64_to_bool(masks_b64, vocab_size, device)
            masked_logits = logits.float().masked_fill(~mask_bool, -1e30)

            if step_t == 0:
                logp0 = F.log_softmax(masked_logits, dim=-1)
                p0 = logp0.exp()
                ent0 = -(p0 * torch.where(mask_bool, logp0, torch.zeros_like(logp0))).sum(dim=-1)
                step0_entropies.extend(float(v) for v in ent0.detach().cpu().tolist())

            chosen_ids = torch.argmax(masked_logits, dim=-1)  # [bsz]
            chosen_cpu = chosen_ids.detach().cpu().tolist()

            step_req: list[dict[str, int]] = []
            for i in active_indices:
                tid = int(chosen_cpu[i])
                if tid not in env.stop_token_ids:
                    gen_seqs[i].append(tid)
                step_req.append({"dfa_key": dfa_keys[i], "state": states[i], "token_id": tid})

            step_res = env.dfa_step_batch(step_req)
            for i, r_item in zip(active_indices, step_res, strict=True):
                states[i] = int(r_item["next_state"])
                if r_item["done"]:
                    done[i] = True
                    masks_b64[i] = ""
                else:
                    masks_b64[i] = str(r_item["mask_b64"])

            if all(done) or step_t + 1 >= max_new_tokens:
                break

            # Keep dummy valid token on finished sequences for lockstep KV advance
            next_inp = torch.tensor(
                [chosen_cpu[i] if not done[i] else 0 for i in range(bsz)],
                dtype=torch.long,
                device=device,
            )
            with torch.amp.autocast("cuda", enabled=use_amp, dtype=torch.bfloat16):
                logits, kv_state = model.forward_step_kv(next_inp, kv_state)

        for i in range(bsz):
            pred = decode_token_ids_to_text(tok, gen_seqs[i])
            sc = env.score_rollouts(targets[i], [pred], cand_lists[i])[0]
            if sc["exact_match"]:
                exact_hits += 1
            if sc["tool_name_match"]:
                name_hits += 1

    n = float(len(prepared))
    mean_h0 = float(np.mean(step0_entropies)) if step0_entropies else 0.0
    return exact_hits / n, name_hits / n, mean_h0


@dataclass
class RolloutTrajectory:
    prompt_ids: list[int]
    gen_ids: list[int]
    masks_b64: list[str]
    reward: float
    advantage: float


def compute_masked_sequence_token_logprobs(
    model: Gemma3Model,
    trajectories: list[RolloutTrajectory],
    vocab_size: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute `[N, T_max]` masked per-token log-probabilities $\\log \\pi(y_{i,t} \\mid s_{i,t}, M_{i,t})$
    and `[N, T_max]` valid-token float mask in `float32`."""
    n_seq = len(trajectories)
    t_max = max(len(tr.gen_ids) for tr in trajectories)
    full_lens = [len(tr.prompt_ids) + len(tr.gen_ids) - 1 for tr in trajectories]
    max_inp_len = ((max(full_lens) + 7) // 8) * 8

    inp_cpu = torch.zeros((n_seq, max_inp_len), dtype=torch.long)
    tgt_cpu = torch.zeros((n_seq, t_max), dtype=torch.long)
    val_cpu = torch.zeros((n_seq, t_max), dtype=torch.float32)
    logit_pos_cpu = torch.zeros((n_seq, t_max), dtype=torch.long)
    flat_masks_b64: list[str] = []

    for i, tr in enumerate(trajectories):
        full_seq = tr.prompt_ids + tr.gen_ids
        inp_seq = full_seq[:-1]
        inp_cpu[i, : len(inp_seq)] = torch.tensor(inp_seq, dtype=torch.long)
        p_len = len(tr.prompt_ids)
        g_len = len(tr.gen_ids)
        for t in range(t_max):
            if t < g_len:
                tgt_cpu[i, t] = tr.gen_ids[t]
                val_cpu[i, t] = 1.0
                logit_pos_cpu[i, t] = p_len - 1 + t
                flat_masks_b64.append(tr.masks_b64[t])
            else:
                tgt_cpu[i, t] = 0
                val_cpu[i, t] = 0.0
                logit_pos_cpu[i, t] = 0
                flat_masks_b64.append("")

    inp = inp_cpu.to(device=device, non_blocking=True)
    tgt = tgt_cpu.to(device=device, non_blocking=True)
    valid = val_cpu.to(device=device, non_blocking=True)
    logit_pos = logit_pos_cpu.to(device=device, non_blocking=True)

    step_masks = unpack_masks_b64_to_bool(flat_masks_b64, vocab_size, device).view(
        n_seq, t_max, vocab_size
    )
    # Ensure padded positions (`valid == 0`) have token 0 unmasked so `log_softmax` never sees all `-1e30`
    pad_step = (valid == 0.0).unsqueeze(-1)
    safe_token0 = torch.zeros_like(step_masks)
    safe_token0[..., 0] = True
    step_masks = torch.where(pad_step, safe_token0, step_masks)

    use_amp = device.type == "cuda"
    with torch.amp.autocast("cuda", enabled=use_amp, dtype=torch.bfloat16):
        all_logits = model(inp)  # [N, max_inp_len, V]

    gather_idx = logit_pos.unsqueeze(-1).expand(n_seq, t_max, vocab_size)
    comp_logits = all_logits.gather(dim=1, index=gather_idx).float()  # [N, T_max, V] float32!
    masked_logits = comp_logits.masked_fill(~step_masks, -1e30)
    log_probs = F.log_softmax(masked_logits, dim=-1)
    tok_logp = log_probs.gather(dim=-1, index=tgt.unsqueeze(-1)).squeeze(-1)
    return tok_logp * valid, valid


def run_grpo_training(
    model: Gemma3Model,
    train_records: list[dict[str, Any]],
    val_records: list[dict[str, Any]],
    tok: ExactGemmaTokenizer,
    env: RustTrainEnvClient,
    atomic_token_ids: dict[str, int],
    device: torch.device,
    *,
    grpo_steps: int = 250,
    prompts_per_step: int = 12,
    group_size: int = 8,
    max_new_tokens: int = 36,
    temperature: float = 1.0,
    lr: float = 2.0e-6,
    atomic_emb_lr: float = 6.0e-6,
    beta_kl: float = 0.10,
    clip_eps: float = 0.20,
    dr_grpo_norm_len: float = 8.0,
    eval_every: int = 50,
    seed: int = 20261129,
) -> tuple[float, dict[str, torch.Tensor]]:
    """Run on-policy `SchemaDfa`-masked Dr. GRPO against frozen SFT reference `ref_model`."""
    rng = random.Random(seed)
    vocab_size = len(tok.tokens)
    use_amp = device.type == "cuda"

    ref_model = copy.deepcopy(model).to(device).eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    # Freeze all 24,523 donor `FunctionGemma` token rows; update only the 53 structural atomic rows + backbone!
    grad_mask = torch.zeros((vocab_size, 1), device=device, dtype=torch.float32)
    for tid in atomic_token_ids.values():
        grad_mask[tid, 0] = 1.0
    grad_hook = model.token_embd.weight.register_hook(lambda g: g * grad_mask)

    opt = torch.optim.AdamW(
        [
            {"params": [model.token_embd.weight], "lr": atomic_emb_lr, "weight_decay": 0.0},
            {
                "params": list(model.layers.parameters()) + list(model.output_norm.parameters()),
                "lr": lr,
                "weight_decay": 0.01,
            },
        ],
        betas=(0.9, 0.95),
    )
    warmup = max(10, int(0.06 * grpo_steps))

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = float(step - warmup) / float(max(1, grpo_steps - warmup))
        return 0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    # Prioritize hard / multi-step / sibling / parameterized prompts 1.5x in GRPO prompt pool
    agent_pool: list[dict[str, Any]] = []
    for r in train_records:
        if r.get("kind") != "agent_step":
            continue
        agent_pool.append(r)
        if r.get("bucket") in (
            "for_each_iter",
            "conditional_react",
            "react_multistep",
            "sibling_contrast",
            "multiturn",
            "adversarial",
            "ext_linux",
            "toolace_react",
            "apigen_multicall",
        ):
            agent_pool.append(r)
    rng.shuffle(agent_pool)

    base_acc, base_name_acc, base_h0 = evaluate_constrained_agent_accuracy(
        model, val_records, tok, env, device, max_cases=360
    )
    print(
        f"[grpo] Initial SFT policy: constrained_val_acc={base_acc * 100:.2f}% "
        f"tool_name_acc={base_name_acc * 100:.2f}% step0_entropy={base_h0:.3f} nats",
        flush=True,
    )
    best_acc = base_acc
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    pool_ptr = 0
    recent_rewards: list[float] = []
    recent_kls: list[float] = []
    recent_active_frac: list[float] = []
    guided_injections = 0
    t0 = time.monotonic()

    try:
        for step in range(grpo_steps):
            batch_items: list[tuple[list[int], list[dict[str, Any]], str]] = []
            while len(batch_items) < prompts_per_step:
                if pool_ptr >= len(agent_pool):
                    rng.shuffle(agent_pool)
                    pool_ptr = 0
                rec = agent_pool[pool_ptr]
                pool_ptr += 1
                prep = prepare_agent_step_prompt(
                    rec, tok, env, shuffle_seed=seed + step * 997 + pool_ptr
                )
                if prep is not None:
                    batch_items.append(prep)

            bsz = len(batch_items)
            n_rollouts = bsz * group_size
            prompts = [b[0] for b in batch_items]
            cand_lists = [b[1] for b in batch_items]
            targets = [b[2] for b in batch_items]

            # 1. Compile session DFAs for the `B` prompts and expand `G` ways
            prompt_dfa_keys: list[int] = []
            prompt_start_states: list[int] = []
            prompt_start_masks: list[str] = []
            for cands in cand_lists:
                info = env.compile_session_dfa(cands, include_reply=True)
                prompt_dfa_keys.append(int(info["dfa_key"]))
                prompt_start_states.append(int(info["start_state"]))
                prompt_start_masks.append(str(info["mask_b64"]))

            seq_dfa_keys = [k for k in prompt_dfa_keys for _ in range(group_size)]
            seq_states = [s for s in prompt_start_states for _ in range(group_size)]
            cur_masks_b64 = [m for m in prompt_start_masks for _ in range(group_size)]

            # 2. Batched KV-cached rollout (`B` prefill -> `B*G` parallel decode steps)
            model.eval()
            with torch.no_grad():
                with torch.amp.autocast("cuda", enabled=use_amp, dtype=torch.bfloat16):
                    prefill_logits, kv_state = model.forward_prefill_kv(prompts, pad_id=0)
                logits = prefill_logits.repeat_interleave(group_size, dim=0)
                kv_state = kv_state.repeat_interleave(group_size)

                gen_ids: list[list[int]] = [[] for _ in range(n_rollouts)]
                gen_masks: list[list[str]] = [[] for _ in range(n_rollouts)]
                done = [False] * n_rollouts

                for step_t in range(max_new_tokens):
                    active_idx = [i for i in range(n_rollouts) if not done[i]]
                    if not active_idx:
                        break

                    mask_bool = unpack_masks_b64_to_bool(cur_masks_b64, vocab_size, device)
                    scaled = (logits.float() / max(0.05, temperature)).masked_fill(~mask_bool, -1e30)
                    # Safe row guard for finished sequences
                    for i in range(n_rollouts):
                        if done[i]:
                            scaled[i, 0] = 0.0
                    probs = F.softmax(scaled, dim=-1)
                    sampled = torch.multinomial(probs, num_samples=1).squeeze(-1)
                    sampled_cpu = sampled.detach().cpu().tolist()

                    step_req: list[dict[str, int]] = []
                    for i in active_idx:
                        tid = int(sampled_cpu[i])
                        gen_masks[i].append(cur_masks_b64[i])
                        if tid not in env.stop_token_ids:
                            gen_ids[i].append(tid)
                        step_req.append(
                            {"dfa_key": seq_dfa_keys[i], "state": seq_states[i], "token_id": tid}
                        )

                    step_res = env.dfa_step_batch(step_req)
                    for i, r_item in zip(active_idx, step_res, strict=True):
                        seq_states[i] = int(r_item["next_state"])
                        if r_item["done"]:
                            done[i] = True
                            cur_masks_b64[i] = ""
                        else:
                            cur_masks_b64[i] = str(r_item["mask_b64"])

                    if all(done) or step_t + 1 >= max_new_tokens:
                        break

                    next_inp = torch.tensor(
                        [sampled_cpu[i] if not done[i] else 0 for i in range(n_rollouts)],
                        dtype=torch.long,
                        device=device,
                    )
                    with torch.amp.autocast("cuda", enabled=use_amp, dtype=torch.bfloat16):
                        logits, kv_state = model.forward_step_kv(next_inp, kv_state)

            # 3. Verifiable outcome rewards + Guided-GRPO anchor + DAPO zero-variance filter
            active_trajs: list[RolloutTrajectory] = []
            for b in range(bsz):
                g_slice = slice(b * group_size, (b + 1) * group_size)
                group_gen = gen_ids[g_slice]
                group_masks = gen_masks[g_slice]
                completions = [decode_token_ids_to_text(tok, g_seq) for g_seq in group_gen]
                score_objs = env.score_rollouts(targets[b], completions, cand_lists[b])
                rewards = [float(s["reward"]) for s in score_objs]
                recent_rewards.extend(rewards)

                # Guided-GRPO anchor: if all G samples missed `+1.0`, inject `y^*` into worst slot
                if max(rewards) < 0.999:
                    y_star = encode_target_with_atomics(tok, atomic_token_ids, targets[b])
                    if y_star:
                        try:
                            star_masks = env.dfa_trace_sequence(
                                cand_lists[b], y_star, include_reply=True
                            )
                            if len(star_masks) == len(y_star):
                                worst_g = int(np.argmin(rewards))
                                group_gen[worst_g] = y_star
                                group_masks[worst_g] = star_masks
                                rewards[worst_g] = 1.0
                                guided_injections += 1
                        except Exception:
                            pass

                r_arr = np.asarray(rewards, dtype=np.float32)
                r_std = float(np.std(r_arr))
                if r_std < 1e-4:
                    # DAPO zero-variance skip (all 8 samples achieved identical reward!)
                    continue

                r_mean = float(np.mean(r_arr))
                advs = (r_arr - r_mean) / (r_std + 1e-4)
                for g in range(group_size):
                    if group_gen[g] and len(group_gen[g]) == len(group_masks[g]):
                        active_trajs.append(
                            RolloutTrajectory(
                                prompt_ids=prompts[b],
                                gen_ids=group_gen[g],
                                masks_b64=group_masks[g],
                                reward=float(r_arr[g]),
                                advantage=float(advs[g]),
                            )
                        )

            recent_active_frac.append(len(active_trajs) / float(n_rollouts))
            if not active_trajs:
                sched.step()
                continue

            # 4. Masked Dr. GRPO policy gradient + Schulman k3 KL penalty in mini-chunks of 32 sequences
            model.train()
            opt.zero_grad(set_to_none=True)
            total_denom = float(len(active_trajs)) * dr_grpo_norm_len
            step_kl_vals: list[float] = []

            sub_bsz = 32
            for s_start in range(0, len(active_trajs), sub_bsz):
                sub_tr = active_trajs[s_start : s_start + sub_bsz]
                with torch.no_grad():
                    ref_lp, _ = compute_masked_sequence_token_logprobs(
                        ref_model, sub_tr, vocab_size, device
                    )
                pol_lp, valid = compute_masked_sequence_token_logprobs(
                    model, sub_tr, vocab_size, device
                )
                old_lp = pol_lp.detach()

                adv_t = torch.tensor(
                    [tr.advantage for tr in sub_tr], dtype=torch.float32, device=device
                ).unsqueeze(1)
                ratio = torch.exp((pol_lp - old_lp).clamp(-10.0, 10.0))
                clipped = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps)
                pg_tok = -torch.minimum(ratio * adv_t, clipped * adv_t)

                # Quadratic k2 KL estimator (`0.5 * (log pi_theta - log pi_ref)^2`):
                # unbiased 2nd-order Fisher KL with bounded gradient on suppressed negative tails!
                log_diff = (pol_lp - ref_lp).clamp(-10.0, 10.0)
                kl_tok = 0.5 * log_diff.pow(2)

                sub_loss = ((pg_tok + beta_kl * kl_tok) * valid).sum() / total_denom
                sub_loss.backward()

                valid_cnt = float(valid.sum().item())
                if valid_cnt > 0:
                    step_kl_vals.append(float(((kl_tok * valid).sum().item()) / valid_cnt))

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            if step_kl_vals:
                recent_kls.append(float(np.mean(step_kl_vals)))

            if (step + 1) % 25 == 0 or (step + 1) == grpo_steps:
                mean_r = float(np.mean(recent_rewards[-64 * 25 :])) if recent_rewards else 0.0
                mean_kl = float(np.mean(recent_kls[-25:])) if recent_kls else 0.0
                act_pct = float(np.mean(recent_active_frac[-25:])) * 100.0
                print(
                    f"  [grpo] step={step + 1}/{grpo_steps} mean_R={mean_r:+.3f} "
                    f"kl={mean_kl:.4f} active_groups={act_pct:.1f}% guided={guided_injections} "
                    f"({time.monotonic() - t0:.1f}s)",
                    flush=True,
                )

            if (step + 1) % eval_every == 0 or (step + 1) == grpo_steps:
                v_acc, v_name, v_h0 = evaluate_constrained_agent_accuracy(
                    model, val_records, tok, env, device, max_cases=360
                )
                print(
                    f"  [grpo-eval] step={step + 1}/{grpo_steps} constrained_val_acc={v_acc * 100:.2f}% "
                    f"tool_name_acc={v_name * 100:.2f}% step0_entropy={v_h0:.3f} nats",
                    flush=True,
                )
                if v_acc >= best_acc:
                    best_acc = v_acc
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    finally:
        grad_hook.remove()
        del ref_model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    return best_acc, best_state

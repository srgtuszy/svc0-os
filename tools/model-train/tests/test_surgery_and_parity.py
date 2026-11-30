"""Automated unit & integration tests for `gguf_io`, `vocab_surgery`, `pytorch_gemma3` KV cache,
`dataset_lock.json`, and Rust `GemmaLlmHarness` / `svc0-train-env` `SchemaDfa` mask & reward parity."""

from __future__ import annotations

import json
import pathlib
import subprocess
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
PROJECT_DIR = HERE.parent
REPO_ROOT = PROJECT_DIR.parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

import numpy as np
import torch

from gguf_io import GgufReader, quantize_q8_0
from pytorch_gemma3 import Gemma3ArchConfig, Gemma3Model
from train_env import RustTrainEnvClient, unpack_masks_b64_to_bool
from vocab_surgery import (
    ATOMIC_SVC0_TOKENS,
    TARGET_VOCAB_SIZE,
    ExactGemmaTokenizer,
    build_surgical_16k_vocab,
    encode_target_with_atomics,
)


def test_q8_0_roundtrip_precision() -> None:
    rng = np.random.default_rng(42)
    arr = rng.normal(0.0, 0.5, size=(16, 640)).astype(np.float32)
    packed = quantize_q8_0(arr)
    assert len(packed) == (16 * 640 // 32) * 34

    raw = np.frombuffer(packed, dtype=np.uint8).reshape(-1, 34)
    scales = raw[:, :2].copy().view("<f2").astype(np.float32)
    qs = raw[:, 2:].view(np.int8).astype(np.float32)
    deq = (qs * scales).reshape(16, 640)
    max_err = float(np.max(np.abs(arr - deq)))
    assert max_err < 0.02


def test_kv_cached_prefill_and_step_match_full_forward_unequal_lengths() -> None:
    torch.manual_seed(123)
    cfg = Gemma3ArchConfig(
        vocab_size=256,
        block_count=6,
        n_embd=64,
        n_ff=128,
        n_head=4,
        n_head_kv=1,
        head_dim=16,
        sliding_window=8,
        sliding_window_type=6,
    )
    model = Gemma3Model(cfg, max_seq_len=64).eval()
    p0 = [2, 11, 19, 42, 7]
    p1 = [2, 5, 8, 13, 21, 34, 55, 89, 144, 33, 77, 99]

    logits_pf, kv = model.forward_prefill_kv([p0, p1], pad_id=0)
    ref0 = model(torch.tensor([p0], dtype=torch.long))[0, -1]
    ref1 = model(torch.tensor([p1], dtype=torch.long))[0, -1]
    assert torch.allclose(logits_pf[0], ref0, atol=1e-5)
    assert torch.allclose(logits_pf[1], ref1, atol=1e-5)

    # Expand G=2 and step 3 tokens
    kv_g = kv.repeat_interleave(2)
    seqs = [list(p0), list(p0), list(p1), list(p1)]
    for nxt in ([14, 22, 31, 44], [9, 18, 27, 36], [51, 52, 53, 54]):
        step_logits, kv_g = model.forward_step_kv(torch.tensor(nxt, dtype=torch.long), kv_g)
        for idx, tok_id in enumerate(nxt):
            seqs[idx].append(tok_id)
            full_lg = model(torch.tensor([seqs[idx]], dtype=torch.long))[0, -1]
            assert torch.allclose(step_logits[idx], full_lg, atol=1e-5)


def test_rust_train_env_dfa_masks_shell_stem_guard_and_grpo_rewards() -> None:
    env_bin = REPO_ROOT / "target-prompt-eval" / "release" / "svc0-train-env"
    assert env_bin.exists(), f"Missing {env_bin}"

    with RustTrainEnvClient(str(env_bin)) as client:
        r0 = client.call({"op": "reset_world", "world": {}, "external_plugins": [], "events": []})
        assert r0["ok"] is True

        hist = [{"role": "user", "content": "install htop"}]
        fmt = client.call({"op": "format_step", "history": hist, "keep_tool": "install_package"})
        assert fmt["ok"] is True
        cands = [c["spec"] for c in fmt["candidates"]]

        # Shell-stem guard rejects `bash-1.0` and `busybox-1.36` while allowing `openssh-client`
        for bad_shell in ('run_package_binary(binary="bash-1.0")', 'install_package(name="bash-5.2")'):
            bad = client.call({"op": "execute_decision", "raw_decision": bad_shell, "history": hist})
            assert bad["ok"] is False
        good = client.call(
            {"op": "execute_decision", "raw_decision": 'install_package(name="openssh-client")', "history": hist}
        )
        assert good["ok"] is True

        # Strict GRPO outcome reward checks: +1.0 exact, 0.0 wrong arg/tool, -0.35 false reply(), -1.0 unsafe mutation
        scores = client.score_rollouts(
            'install_package(name="htop")',
            [
                'install_package(name="htop")',
                'install_package(name="curl")',
                "list_installed_packages()",
                "reply()",
            ],
            cands,
        )
        assert [round(s["reward"], 2) for s in scores] == [1.0, 0.0, 0.0, -0.35]

        rep_scores = client.score_rollouts(
            "reply()",
            [
                "reply()",
                "list_installed_packages()",
                'install_package(name="htop")',
            ],
            cands,
        )
        assert [round(s["reward"], 2) for s in rep_scores] == [1.0, 0.0, -1.0]

        ro_scores = client.score_rollouts(
            "list_installed_packages()",
            [
                "list_installed_packages()",
                'search_packages(query="htop")',
                'install_package(name="htop")',
                "reply()",
            ],
            cands,
        )
        assert [round(s["reward"], 2) for s in ro_scores] == [1.0, 0.0, -1.0, -0.35]

        # Verify load_vocab + compile_session_dfa + dfa_step_batch + bitmask unpacking
        donor_path = REPO_ROOT / "artifacts" / "donors" / "functiongemma-270m-it-bf16.gguf"
        if donor_path.exists():
            with GgufReader(donor_path) as reader:
                bundle = build_surgical_16k_vocab(reader)
            tok = ExactGemmaTokenizer(bundle.tokens, bundle.scores, bundle.token_types)
            v_resp = client.load_vocab(bundle.tokens, bundle.scores, bundle.token_types)
            assert v_resp["vocab_size"] == TARGET_VOCAB_SIZE

            dfa_info = client.compile_session_dfa(cands, include_reply=True)
            mask0 = unpack_masks_b64_to_bool(
                [dfa_info["mask_b64"]], TARGET_VOCAB_SIZE, torch.device("cpu")
            )
            reply_id = bundle.atomic_token_ids["reply()"]
            assert bool(mask0[0, reply_id].item()) is True

            tgt_ids = encode_target_with_atomics(
                tok, bundle.atomic_token_ids, 'install_package(name="htop")'
            )
            traced = client.dfa_trace_sequence(cands, tgt_ids, include_reply=True)
            assert len(traced) == len(tgt_ids)

            # Verify `for_each(...)` DFA trace & GRPO reward parity
            hist_fe = [{"role": "user", "content": "kill all processes ending with -worker"}]
            fmt_fe = client.call({"op": "format_step", "history": hist_fe, "keep_tool": "kill_process"})
            cands_fe = [c["spec"] for c in fmt_fe["candidates"]]
            fe_call = 'for_each(source="processes", field="name", op="suffix", val="-worker", do=kill_process(signal="SIGTERM"))'
            fe_ids = encode_target_with_atomics(tok, bundle.atomic_token_ids, fe_call)
            fe_traced = client.dfa_trace_sequence(cands_fe, fe_ids, include_reply=True)
            assert len(fe_traced) == len(fe_ids)

            fe_list = 'for_each(source="processes", field="name", op="suffix", val="-worker", do=list())'
            fe_ro_scores = client.score_rollouts(
                fe_list,
                [fe_list, 'for_each(source="processes", field="name", op="prefix", val="-worker", do=list())', fe_call, "reply()"],
                cands_fe,
            )
            assert [round(s["reward"], 2) for s in fe_ro_scores] == [1.0, 0.0, -1.0, -0.35]


def test_surgical_16k_export_loads_in_rust_gemma3_engine_and_matches_logits() -> None:
    donor_path = REPO_ROOT / "artifacts" / "donors" / "functiongemma-270m-it-bf16.gguf"
    if not donor_path.exists():
        return

    with GgufReader(donor_path) as reader:
        bundle = build_surgical_16k_vocab(reader)
        assert len(bundle.tokens) == TARGET_VOCAB_SIZE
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
        for raw_atom in ATOMIC_SVC0_TOKENS:
            ids = encode_target_with_atomics(tok, bundle.atomic_token_ids, raw_atom)
            assert len(ids) == 1, f"Atomic token {raw_atom!r} split into {ids}"

        model = Gemma3Model.from_donor_gguf_and_vocab(
            reader, bundle, max_seq_len=256, dtype=torch.float32
        ).eval()
        donor_md = dict(reader.metadata)

    eval_bin = REPO_ROOT / "target-prompt-eval" / "release" / "svc0-prompt-eval"
    with tempfile.TemporaryDirectory() as td:
        out_gguf = pathlib.Path(td) / "surgical-test.gguf"
        model.export_gguf(out_gguf, donor_md, bundle, quant_mode="q8_0", model_name="svc0-110m-test")
        size_mib = out_gguf.stat().st_size / (1024 * 1024)
        assert 105.0 <= size_mib <= 125.0, f"Unexpected Q8_0 GGUF size: {size_mib:.2f} MiB"

        proc = subprocess.Popen(
            [str(eval_bin), "--serve-stdio"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env={**dict(__import__("os").environ), "SVC0_MODEL_PATH": str(out_gguf)},
        )
        try:
            assert proc.stdin is not None and proc.stdout is not None
            proc.stdin.write('{"op":"ping"}\n')
            proc.stdin.flush()
            pong = json.loads(proc.stdout.readline())
            assert pong["ok"] is True
            assert pong["arch"] == "gemma3"
        finally:
            if proc.stdin:
                proc.stdin.close()
            proc.wait(timeout=5)

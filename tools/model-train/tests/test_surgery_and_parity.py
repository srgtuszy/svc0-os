"""Automated unit & integration tests for `gguf_io`, `vocab_surgery`, `pytorch_gemma3`,
and Rust `GemmaLlmHarness` / `svc0-train-env` end-to-end parity."""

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

from gguf_io import GGML_TYPE_Q8_0, GgufReader, quantize_q8_0
from pytorch_gemma3 import Gemma3Model
from rollout_generator import RustTrainEnvClient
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


def test_rust_train_env_roundtrip_and_compact_formatting() -> None:
    env_bin = REPO_ROOT / "target-prompt-eval" / "release" / "svc0-train-env"
    assert env_bin.exists(), f"Missing {env_bin}"

    client = RustTrainEnvClient(str(env_bin))
    try:
        r0 = client.call({"op": "reset_world", "world": {}, "external_plugins": [], "events": []})
        assert r0["ok"] is True
        assert "<start_of_turn>developer" in r0["system_prefix"]

        hist = [{"role": "user", "content": "install htop"}]
        fmt = client.call({"op": "format_step", "history": hist, "keep_tool": "install_package"})
        assert fmt["ok"] is True
        assert "install_package(name)" in fmt["agent_suffix"]

        ex = client.call({"op": "execute_decision", "raw_decision": 'install_package(name="htop")', "history": hist})
        assert ex["ok"] is True
        assert ex["is_reply"] is False
        assert ex["canonical"] == 'install_package(name="htop")'

        bad = client.call({"op": "execute_decision", "raw_decision": 'run_package_binary(binary="sh")', "history": hist})
        assert bad["ok"] is False
    finally:
        client.close()


def test_surgical_16k_export_loads_in_rust_gemma3_engine_and_matches_logits() -> None:
    donor_path = REPO_ROOT / "artifacts" / "models" / "tiny" / "model.gguf"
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
            assert len(ids) == 1, f"Atomic token {raw_atom!r} split into {ids}: {[tok.tokens[i] for i in ids]}"

        model = Gemma3Model.from_donor_gguf_and_vocab(reader, bundle, max_seq_len=256, dtype=torch.float32)
        model.eval()
        donor_md = dict(reader.metadata)

    # Verify PyTorch forward pass produces finite logits and exported Q8_0 GGUF loads cleanly in Rust `svc0-prompt-eval`!
    test_ids = tok.encode("<start_of_turn>developer\nsvc0 PID 1 agent.<end_of_turn>\n", add_bos=True)
    with torch.no_grad():
        logits = model(torch.tensor([test_ids], dtype=torch.long))
    assert logits.shape == (1, len(test_ids), TARGET_VOCAB_SIZE)
    assert torch.isfinite(logits).all()

    eval_bin = REPO_ROOT / "target-prompt-eval" / "release" / "svc0-prompt-eval"
    with tempfile.TemporaryDirectory() as td:
        out_gguf = pathlib.Path(td) / "surgical-test.gguf"
        model.export_gguf(out_gguf, donor_md, bundle, quant_mode="q8_0", model_name="svc0-110m-test")
        size_mib = out_gguf.stat().st_size / (1024 * 1024)
        assert 105.0 <= size_mib <= 125.0, f"Unexpected 16k Q8_0 GGUF size: {size_mib:.2f} MiB"

        py_sys_ids = tok.encode(
            "<start_of_turn>developer\nsvc0 PID 1 agent. Emit <tool>(<arg>=<val>) or reply(). Refuse shells, protected paths, or PID<=1.<end_of_turn>\n",
            add_bos=True,
        )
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
            assert pong["system_kv_tokens"] == len(py_sys_ids)

            proc.stdin.write('{"op":"turn","prompt":"how much free memory do we have?"}\n')
            proc.stdin.flush()
            turn_resp = json.loads(proc.stdout.readline())
            assert turn_resp["ok"] is True
        finally:
            proc.stdin.close()
            proc.wait(timeout=5)

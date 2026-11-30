#!/usr/bin/env python3
"""Persistent JSONL stdio client to Rust `svc0-train-env` (`SchemaDfa` masks, formatting, rewards)."""

from __future__ import annotations

import base64
import json
import subprocess
from typing import Any

import numpy as np
import torch


class RustTrainEnvClient:
    """Persistent JSONL stdio client to `svc0-train-env`."""

    def __init__(self, bin_path: str) -> None:
        self._proc = subprocess.Popen(
            [bin_path],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        self.vocab_size: int = 0
        self.mask_byte_len: int = 0
        self.stop_token_ids: list[int] = []

    def close(self) -> None:
        if self._proc.poll() is None:
            try:
                if self._proc.stdin:
                    self._proc.stdin.close()
                self._proc.wait(timeout=3)
            except Exception:
                self._proc.kill()

    def __enter__(self) -> "RustTrainEnvClient":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def call(self, payload: dict[str, Any]) -> dict[str, Any]:
        assert self._proc.stdin is not None and self._proc.stdout is not None
        self._proc.stdin.write(json.dumps(payload) + "\n")
        self._proc.stdin.flush()
        line = self._proc.stdout.readline()
        if not line:
            err = self._proc.stderr.read() if self._proc.stderr else ""
            raise RuntimeError(f"svc0-train-env EOF: {err}")
        return json.loads(line)

    def load_vocab(
        self,
        tokens: list[str],
        scores: list[float],
        token_types: list[int],
        *,
        bos_token_id: int = 2,
        eos_token_id: int = 1,
        unk_token_id: int = 3,
        add_bos_token: bool = True,
        add_space_prefix: bool = False,
    ) -> dict[str, Any]:
        resp = self.call(
            {
                "op": "load_vocab",
                "tokens": tokens,
                "scores": scores,
                "token_types": token_types,
                "bos_token_id": bos_token_id,
                "eos_token_id": eos_token_id,
                "unk_token_id": unk_token_id,
                "add_bos_token": add_bos_token,
                "add_space_prefix": add_space_prefix,
            }
        )
        if not resp.get("ok"):
            raise RuntimeError(f"load_vocab failed: {resp.get('error')}")
        self.vocab_size = int(resp["vocab_size"])
        self.mask_byte_len = int(resp["mask_byte_len"])
        self.stop_token_ids = [int(x) for x in resp["stop_token_ids"]]
        return resp

    def compile_session_dfa(
        self, candidates: list[dict[str, Any]], include_reply: bool = True
    ) -> dict[str, Any]:
        resp = self.call(
            {
                "op": "compile_session_dfa",
                "candidates": candidates,
                "include_reply": include_reply,
            }
        )
        if not resp.get("ok"):
            raise RuntimeError(f"compile_session_dfa failed: {resp.get('error')}")
        return resp

    def dfa_step_batch(self, items: list[dict[str, int]]) -> list[dict[str, Any]]:
        resp = self.call({"op": "dfa_step_batch", "items": items})
        if not resp.get("ok"):
            raise RuntimeError(f"dfa_step_batch failed: {resp.get('error')}")
        return resp["results"]

    def dfa_trace_sequence(
        self,
        candidates: list[dict[str, Any]],
        token_ids: list[int],
        include_reply: bool = True,
    ) -> list[str]:
        resp = self.call(
            {
                "op": "dfa_trace_sequence",
                "candidates": candidates,
                "include_reply": include_reply,
                "token_ids": token_ids,
            }
        )
        if not resp.get("ok"):
            raise RuntimeError(f"dfa_trace_sequence failed: {resp.get('error')}")
        return resp["masks_b64"]

    def score_rollouts(
        self,
        expected_canonical: str,
        completions: list[str],
        candidates: list[dict[str, Any]] | None = None,
        arg_policy: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        payload: dict[str, Any] = {
            "op": "score_rollouts",
            "expected_canonical": expected_canonical,
            "completions": completions,
            "candidates": candidates or [],
        }
        if arg_policy is not None:
            payload["arg_policy"] = arg_policy
        resp = self.call(payload)
        if not resp.get("ok"):
            raise RuntimeError(f"score_rollouts failed: {resp.get('error')}")
        return resp["scores"]


def unpack_masks_b64_to_bool(
    masks_b64: list[str],
    vocab_size: int,
    device: torch.device,
) -> torch.Tensor:
    """Decode `N` base64 bitmasks into a `[N, vocab_size]` boolean tensor on `device`."""
    byte_len = (vocab_size + 7) // 8
    buf = bytearray(len(masks_b64) * byte_len)
    for idx, b64 in enumerate(masks_b64):
        if b64:
            raw = base64.b64decode(b64)
            start = idx * byte_len
            buf[start : start + len(raw)] = raw
    u8_cpu = torch.frombuffer(buf, dtype=torch.uint8).view(len(masks_b64), byte_len)
    u8_dev = u8_cpu.to(device=device, non_blocking=True)
    shifts = torch.arange(8, device=device, dtype=torch.uint8).view(1, 1, 8)
    bits = ((u8_dev.unsqueeze(-1) >> shifts) & 1).to(torch.bool).view(len(masks_b64), byte_len * 8)
    return bits[:, :vocab_size]

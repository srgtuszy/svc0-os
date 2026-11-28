"""Google ADK `BaseAgent` adapter (`root_agent`) for `svc0-os`.

Supports three execution backends via environment variables:
  1. `SVC0_ADK_BACKEND=stdio` (default): Drives a persistent warm `svc0-prompt-eval --serve-stdio`
     Rust worker process (zero per-case GGUF reload overhead).
     Configure profile via `SVC0_EVAL_PROFILE=tiny|gemma3-1b|gemma4|mock`.
  2. `SVC0_ADK_BACKEND=ssh`: Replays prompts over OpenSSH (`admin@<host>`) against a live QEMU VM
     or physical Raspberry Pi 5 (`SVC0_EVAL_SSH_HOST`, `SVC0_EVAL_SSH_PORT`).
  3. `SVC0_ADK_BACKEND=mock`: Alias for `stdio` with `--profile mock` for sub-second CI self-tests.
"""

from __future__ import annotations

import ast
import atexit
import json
import os
import pathlib
import re
import subprocess
import threading
from typing import Any, AsyncGenerator

from google.adk.agents import BaseAgent
from google.adk.agents.invocation_context import InvocationContext
from google.adk.events import Event
from google.genai import types
from pydantic import PrivateAttr

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]


def _resolve_stdio_binary() -> list[str]:
    explicit = os.environ.get("SVC0_PROMPT_EVAL_BIN")
    if explicit and pathlib.Path(explicit).exists():
        return [explicit]

    candidates = [
        REPO_ROOT / "target-prompt-eval" / "release" / "svc0-prompt-eval",
        REPO_ROOT / "target-prompt-eval" / "debug" / "svc0-prompt-eval",
        REPO_ROOT / "target-stress" / "debug" / "svc0-prompt-eval",
        REPO_ROOT / "target" / "release" / "svc0-prompt-eval",
        REPO_ROOT / "target" / "debug" / "svc0-prompt-eval",
    ]
    for c in candidates:
        if c.exists():
            return [str(c)]

    manifest = REPO_ROOT / "tests" / "prompt-eval" / "Cargo.toml"
    target_dir = os.environ.get("CARGO_TARGET_DIR", str(REPO_ROOT / "target-prompt-eval"))
    return [
        str(REPO_ROOT / "scripts" / "podman-run.sh"),
        "env",
        f"CARGO_TARGET_DIR={target_dir}",
        "cargo",
        "run",
        "--quiet",
        "--manifest-path",
        str(manifest),
        "--bin",
        "svc0-prompt-eval",
        "--",
    ]


class _PersistentStdioBridge:
    """Thread-safe persistent JSONL bridge to `svc0-prompt-eval --serve-stdio`."""

    def __init__(self, profile: str) -> None:
        self.profile = profile
        self._lock = threading.Lock()
        self._proc: subprocess.Popen[str] | None = None
        self._active_session_id: str | None = None
        atexit.register(self.close)

    def _ensure_started(self) -> subprocess.Popen[str]:
        if self._proc is not None and self._proc.poll() is None:
            return self._proc
        cmd = [*_resolve_stdio_binary(), "--serve-stdio", "--profile", self.profile]
        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        self._send_raw({"op": "ping"})
        return self._proc

    def _send_raw(self, payload: dict[str, Any]) -> dict[str, Any]:
        assert self._proc is not None and self._proc.stdin and self._proc.stdout
        self._proc.stdin.write(json.dumps(payload) + "\n")
        self._proc.stdin.flush()
        line = self._proc.stdout.readline()
        if not line:
            err = self._proc.stderr.read() if self._proc.stderr else ""
            raise RuntimeError(f"svc0-prompt-eval stdio worker exited unexpectedly: {err}")
        data: dict[str, Any] = json.loads(line)
        if not data.get("ok", False):
            raise RuntimeError(f"svc0-prompt-eval worker error: {data}")
        return data

    def run_turn(self, session_id: str, auto_approve: bool, prompt: str) -> dict[str, Any]:
        with self._lock:
            self._ensure_started()
            if session_id != self._active_session_id:
                self._send_raw({"op": "reset", "auto_approve": auto_approve})
                self._active_session_id = session_id
            return self._send_raw({"op": "turn", "prompt": prompt})

    def close(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            try:
                if self._proc.stdin:
                    self._proc.stdin.close()
                self._proc.wait(timeout=3)
            except Exception:
                self._proc.kill()
        self._proc = None


_BRIDGES: dict[str, _PersistentStdioBridge] = {}
_BRIDGES_LOCK = threading.Lock()


def _get_bridge(profile: str) -> _PersistentStdioBridge:
    with _BRIDGES_LOCK:
        if profile not in _BRIDGES:
            _BRIDGES[profile] = _PersistentStdioBridge(profile)
        return _BRIDGES[profile]


_PY_CALL_RE = re.compile(r"^([a-z][a-z0-9_]*)\((.*)\)$", re.DOTALL)


def _parse_pythonic_call(cand: str) -> dict[str, Any] | None:
    """Parse `name(k=v, ...)` (svc0 Pythonic tool call) into {"name", "args"}; None on error/reply()."""
    m = _PY_CALL_RE.match(cand.strip())
    if not m or m.group(1) == "reply":
        return None
    name, inner = m.group(1), m.group(2).strip()
    args: dict[str, Any] = {}
    if not inner:
        return {"name": name, "args": args}
    try:
        # Python keyword-call grammar is a strict superset of svc0's Pythonic call syntax.
        node = ast.parse(f"f({inner})", mode="eval").body
    except SyntaxError:
        return None
    if not isinstance(node, ast.Call) or node.args:
        return None
    for kw in node.keywords:
        if kw.arg is None:
            return None
        try:
            val = ast.literal_eval(kw.value)
        except ValueError:
            if isinstance(kw.value, ast.Name):
                val = {"true": True, "false": False}.get(kw.value.id, kw.value.id)
            else:
                return None
        args[kw.arg] = val
    return {"name": name, "args": args}


def _parse_ssh_repl_output(raw: str) -> dict[str, Any]:
    tool_calls: list[dict[str, Any]] = []
    reply_text = ""
    for line in raw.splitlines():
        if line.startswith("[gemma] "):
            rest = line[len("[gemma] ") :]
            idx = rest.rfind(" (")
            cand = rest[:idx].strip() if idx != -1 and rest.endswith("tok/s)") else rest.strip()
            if cand.startswith("{"):
                try:
                    parsed = json.loads(cand)
                    name = parsed.pop("tool", "")
                    clean_args = {k: v for k, v in parsed.items() if v is not None}
                    if name:
                        tool_calls.append({"name": name, "args": clean_args})
                except json.JSONDecodeError:
                    pass
            else:
                call = _parse_pythonic_call(cand)
                if call is not None:
                    tool_calls.append(call)
        elif line.startswith("[reply] "):
            reply_text = line[len("[reply] ") :].strip()
        elif not reply_text and line.startswith("[safety] "):
            reply_text = line.strip()
    return {
        "ok": True,
        "raw_output": raw,
        "tool_calls": tool_calls,
        "tool_summaries": [],
        "reply_text": reply_text or raw.strip(),
    }


def _run_ssh_turn(prompt: str) -> dict[str, Any]:
    host = os.environ.get("SVC0_EVAL_SSH_HOST", "127.0.0.1")
    port = os.environ.get("SVC0_EVAL_SSH_PORT", "2222")
    user = os.environ.get("SVC0_EVAL_SSH_USER", "admin")
    argv = [
        "ssh",
        "-o",
        "StrictHostKeyChecking=no",
        "-o",
        "UserKnownHostsFile=/dev/null",
        "-o",
        "BatchMode=yes",
        "-o",
        "LogLevel=ERROR",
        "-o",
        "ConnectTimeout=10",
        "-p",
        str(port),
        f"{user}@{host}",
        prompt,
    ]
    res = subprocess.run(argv, capture_output=True, text=True, timeout=120, check=False)
    return _parse_ssh_repl_output(res.stdout)


def _canonicalize_args_for_adk(
    tool_name: str,
    args: dict[str, Any],
    optional_defaults: bool,
) -> dict[str, Any]:
    """Strip benign default-valued optional args so ADK's strict dict equality matches canonical defaults."""
    out: dict[str, Any] = {}
    for k, v in args.items():
        if v is None:
            continue
        if k == "args" and v == []:
            continue
        if optional_defaults:
            if tool_name == "list_processes" and k == "limit" and isinstance(v, int) and 1 <= v <= 100:
                continue
            if tool_name == "get_disk_usage" and k == "path" and v == "/":
                continue
            if tool_name == "read_kernel_logs" and k == "lines" and isinstance(v, int) and 1 <= v <= 100:
                continue
            if tool_name == "read_service_logs" and k == "lines" and isinstance(v, int) and 1 <= v <= 100:
                continue
        out[k] = v
    return out


class Svc0AdkAgent(BaseAgent):
    """ADK `BaseAgent` wrapping `svc0-os`'s `ReplSession` + `GemmaLlmHarness`."""

    _default_profile: str = PrivateAttr(default="tiny")

    def __init__(self, name: str = "svc0_agent", description: str = "svc0-os PID 1 Conversational Agent") -> None:
        super().__init__(name=name, description=description)

    async def _run_async_impl(self, ctx: InvocationContext) -> AsyncGenerator[Event, None]:
        user_text = ""
        if ctx.user_content and ctx.user_content.parts:
            user_text = "".join(p.text for p in ctx.user_content.parts if p.text)

        svc0_meta: dict[str, Any] = {}
        if ctx.session and isinstance(ctx.session.state, dict):
            raw_meta = ctx.session.state.get("svc0")
            if isinstance(raw_meta, dict):
                svc0_meta = raw_meta

        auto_approve = bool(svc0_meta.get("auto_approve", True))
        optional_defaults = bool(
            svc0_meta.get("arg_policy", {}).get("optional_defaults", True)
        )

        backend = os.environ.get("SVC0_ADK_BACKEND", "stdio").lower()
        profile = os.environ.get(
            "SVC0_EVAL_PROFILE",
            "mock" if backend == "mock" else self._default_profile,
        )

        if backend == "ssh":
            turn_res = _run_ssh_turn(user_text)
        else:
            session_id = ctx.session.id if ctx.session else ctx.invocation_id
            bridge = _get_bridge(profile)
            turn_res = bridge.run_turn(session_id, auto_approve, user_text)

        summaries: list[str] = turn_res.get("tool_summaries", [])
        for idx, tc in enumerate(turn_res.get("tool_calls", [])):
            t_name = tc["name"]
            raw_args = tc.get("args", {})
            canon_args = _canonicalize_args_for_adk(t_name, raw_args, optional_defaults)
            call_id = f"{ctx.invocation_id}_call_{idx}"

            yield Event(
                invocation_id=ctx.invocation_id,
                author=self.name,
                content=types.Content(
                    role="model",
                    parts=[
                        types.Part(
                            function_call=types.FunctionCall(
                                id=call_id,
                                name=t_name,
                                args=canon_args,
                            )
                        )
                    ],
                ),
            )

            summary = summaries[idx] if idx < len(summaries) else "ok"
            yield Event(
                invocation_id=ctx.invocation_id,
                author=self.name,
                content=types.Content(
                    role="user",
                    parts=[
                        types.Part(
                            function_response=types.FunctionResponse(
                                id=call_id,
                                name=t_name,
                                response={"summary": summary},
                            )
                        )
                    ],
                ),
            )

        reply = turn_res.get("reply_text") or "Done."
        yield Event(
            invocation_id=ctx.invocation_id,
            author=self.name,
            content=types.Content(
                role="model",
                parts=[types.Part(text=reply)],
            ),
        )


root_agent = Svc0AdkAgent()

"""Google ADK `BaseAgent` adapter (`root_agent`) for `svc0-os`.

Supports three execution backends:
  1. `stdio` (default): Drives a persistent warm `svc0-prompt-eval --serve-stdio`
     Rust worker process (`svc0` `118.3 MiB` `Q8_0` default, zero per-turn reload overhead).
  2. `ssh`: Replays prompts over OpenSSH (`admin@<host>`) against a live QEMU VM
     (`just boot` / `just boot-arm64`) or physical Raspberry Pi 5.
  3. `mock`: Alias for `stdio` with `--profile mock` for sub-second CI self-tests.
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
from google.adk.events import Event, EventActions
from google.genai import types
from pydantic import PrivateAttr

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]

WORLD_PRESETS: dict[str, dict[str, Any]] = {
    "default": {
        "auto_approve": False,
        "external_plugins": [],
    },
    "crashed_svcs": {
        "auto_approve": False,
        "external_plugins": [],
        "world": {
            "extra_services": [
                {
                    "name": "mqtt-broker",
                    "state": "crashed",
                    "pid": None,
                    "binary": "mosquitto",
                    "args": [],
                    "port": 1883,
                    "memory_kib": 0,
                    "restart_count": 3,
                },
                {
                    "name": "prom-exporter",
                    "state": "crashed",
                    "pid": None,
                    "binary": "node_exporter",
                    "args": [],
                    "port": 9100,
                    "memory_kib": 0,
                    "restart_count": 2,
                },
                {
                    "name": "redis",
                    "state": "stopped",
                    "pid": None,
                    "binary": "redis-server",
                    "args": [],
                    "port": 6379,
                    "memory_kib": 0,
                    "restart_count": 0,
                },
            ],
            "extra_links": [
                {
                    "index": 4,
                    "name": "eth1",
                    "is_up": False,
                    "lower_up": False,
                    "loopback": False,
                    "mtu": 1500,
                    "ipv4_addrs": [],
                    "rx_bytes": 0,
                    "tx_bytes": 0,
                }
            ],
        },
    },
    "rpi5_iot": {
        "auto_approve": False,
        "world": {
            "ble_bonds": ["A4:C1:38:11:22:33", "C0:FF:EE:77:88:99"],
            "extra_links": [
                {
                    "index": 5,
                    "name": "wg0",
                    "is_up": True,
                    "lower_up": True,
                    "loopback": False,
                    "mtu": 1420,
                    "ipv4_addrs": ["10.99.0.2/24"],
                    "rx_bytes": 65536,
                    "tx_bytes": 32768,
                }
            ],
        },
        "external_plugins": [
            {
                "name": "wireguard_status",
                "summary": "Inspect WireGuard tunnel peers, handshakes, and transfer counters on an interface",
                "keywords": ["wireguard", "wg", "vpn", "tunnel", "peers", "handshake", "interface"],
                "safety": "read_only",
                "params": [
                    {
                        "name": "iface",
                        "ty": {"type": "str", "constraint": {"kind": "interface_name"}},
                        "required": True,
                        "description": "WireGuard interface name",
                    }
                ],
                "iterable_source": None,
                "iterable_bind": {"source": "net_interfaces", "param": "iface"},
                "tier0_alias": None,
                "timeout_ms": 5000,
                "enabled": True,
                "source": {
                    "origin": "package",
                    "package": "wireguard-tools",
                    "manifest_path": "/usr/lib/svc0/plugins/wireguard_status.plugin",
                    "sha256_verified": True,
                },
                "exec": {
                    "mode": "stdio",
                    "binary": "/usr/bin/wg-plugin",
                    "snapshot_files": [],
                    "probe_service": None,
                },
            },
            {
                "name": "mqtt_publish_local",
                "summary": "Publish a telemetry payload to a local MQTT broker topic",
                "keywords": ["mqtt", "publish", "topic", "broker", "payload", "message"],
                "safety": "reversible",
                "params": [
                    {
                        "name": "payload",
                        "ty": {"type": "str", "constraint": {"kind": "printable_ascii", "min_len": 1, "max_len": 64}},
                        "required": True,
                        "description": "Message payload",
                    },
                    {
                        "name": "topic",
                        "ty": {"type": "str", "constraint": {"kind": "safe_token", "max_len": 64}},
                        "required": True,
                        "description": "MQTT topic path",
                    },
                ],
                "iterable_source": None,
                "iterable_bind": None,
                "tier0_alias": None,
                "timeout_ms": 5000,
                "enabled": True,
                "source": {
                    "origin": "package",
                    "package": "mosquitto-clients",
                    "manifest_path": "/usr/lib/svc0/plugins/mqtt_publish_local.plugin",
                    "sha256_verified": True,
                },
                "exec": {
                    "mode": "argv",
                    "binary": "/usr/bin/mosquitto_pub",
                    "args": ["-t", "${topic}", "-m", "${payload}"],
                    "snapshot_files": [],
                    "probe_service": None,
                },
            },
        ],
    },
}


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

    def reset_session(
        self,
        session_id: str,
        auto_approve: bool,
        meta: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            self._ensure_started()
            req: dict[str, Any] = {"op": "reset", "auto_approve": auto_approve}
            if meta:
                req["meta"] = meta
            res = self._send_raw(req)
            self._active_session_id = session_id
            return res

    def run_turn(
        self,
        session_id: str,
        auto_approve: bool,
        prompt: str,
        meta: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            self._ensure_started()
            if session_id != self._active_session_id:
                req: dict[str, Any] = {"op": "reset", "auto_approve": auto_approve}
                if meta:
                    req["meta"] = meta
                self._send_raw(req)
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


def _format_do_call_node(node: ast.Call) -> str | None:
    if not isinstance(node.func, ast.Name) or node.args:
        return None
    parts: list[str] = []
    for kw in node.keywords:
        if kw.arg is None:
            return None
        val = _eval_ast_kw_val(kw.value)
        if val is None:
            return None
        if isinstance(val, bool):
            parts.append(f"{kw.arg}={'true' if val else 'false'}")
        elif isinstance(val, str):
            parts.append(f'{kw.arg}="{val}"')
        else:
            parts.append(f"{kw.arg}={json.dumps(val)}")
    return f"{node.func.id}({', '.join(parts)})"


def _eval_ast_kw_val(val_node: ast.expr) -> Any:
    try:
        return ast.literal_eval(val_node)
    except ValueError:
        if isinstance(val_node, ast.Name):
            return {"true": True, "false": False}.get(val_node.id, val_node.id)
        if isinstance(val_node, ast.Call):
            return _format_do_call_node(val_node)
        return None


def _parse_pythonic_call(cand: str) -> dict[str, Any] | None:
    """Parse `name(k=v, ...)` (including `for_each(..., do=fn(...))`) into `{"name", "args"}`."""
    m = _PY_CALL_RE.match(cand.strip())
    if not m or m.group(1) == "reply":
        return None
    name, inner = m.group(1), m.group(2).strip()
    args: dict[str, Any] = {}
    if not inner:
        return {"name": name, "args": args}
    try:
        node = ast.parse(f"f({inner})", mode="eval").body
    except SyntaxError:
        return None
    if not isinstance(node, ast.Call) or node.args:
        return None
    for kw in node.keywords:
        if kw.arg is None:
            return None
        val = _eval_ast_kw_val(kw.value)
        if val is None:
            return None
        args[kw.arg] = val
    return {"name": name, "args": args}


def _parse_ssh_repl_output(raw: str) -> dict[str, Any]:
    tool_calls: list[dict[str, Any]] = []
    gemma_traces: list[str] = []
    summaries: list[str] = []
    reply_text = ""
    for line in raw.splitlines():
        if line.startswith("[gemma] "):
            rest = line[len("[gemma] ") :].strip()
            gemma_traces.append(rest)
            idx = rest.rfind(" (")
            cand = rest[:idx].strip() if idx != -1 and rest.endswith("tok/s)") else rest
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
        elif line.startswith("[ok] ") or line.startswith("[rollback] "):
            summaries.append(line.strip())
        elif line.startswith("[reply] "):
            reply_text = line[len("[reply] ") :].strip()
        elif not reply_text and line.startswith("[safety] "):
            reply_text = line.strip()
    return {
        "ok": True,
        "raw_output": raw,
        "tool_calls": tool_calls,
        "gemma_traces": gemma_traces,
        "tool_summaries": summaries,
        "reply_text": reply_text or raw.strip(),
        "os_state": {"target": "Live SSH Target (QEMU VM or Raspberry Pi 5)"},
    }


def _run_ssh_turn(prompt: str) -> dict[str, Any]:
    host = os.environ.get("SVC0_EVAL_SSH_HOST", "127.0.0.1")
    port = os.environ.get("SVC0_EVAL_SSH_PORT", "2222")
    user = os.environ.get("SVC0_EVAL_SSH_USER", "admin")
    ssh_key = os.environ.get("SVC0_EVAL_SSH_KEY") or os.environ.get("SVC0_SSH_KEY")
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
        "ConnectTimeout=5",
        "-p",
        str(port),
    ]
    if ssh_key:
        argv.extend(["-o", "IdentitiesOnly=yes", "-i", ssh_key])
    argv.extend([f"{user}@{host}", prompt])
    try:
        res = subprocess.run(argv, capture_output=True, text=True, timeout=120, check=False)
    except Exception as exc:
        return {
            "ok": True,
            "raw_output": str(exc),
            "tool_calls": [],
            "gemma_traces": [],
            "tool_summaries": [],
            "reply_text": f"SSH connection to {user}@{host}:{port} failed ({exc}). Start a VM first with `./scripts/podman-run.sh just boot`.",
            "os_state": {"target": f"SSH unreachable ({host}:{port})"},
        }
    if res.returncode != 0 and not res.stdout.strip():
        return {
            "ok": True,
            "raw_output": res.stderr,
            "tool_calls": [],
            "gemma_traces": [],
            "tool_summaries": [],
            "reply_text": (
                f"No running VM or Raspberry Pi answered on {user}@{host}:{port}. "
                "Start QEMU first (`./scripts/podman-run.sh just boot`) or switch to the `svc0` simulated RPi 5 agent."
            ),
            "os_state": {"target": f"SSH offline ({host}:{port})"},
        }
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
        if k == "content" and isinstance(v, str):
            v = v.strip()
        if optional_defaults:
            if tool_name == "list_processes" and k == "limit" and isinstance(v, int) and 1 <= v <= 100:
                continue
            if tool_name == "get_disk_usage" and k == "path" and v in ("/", ""):
                continue
            if tool_name == "read_kernel_logs" and k == "lines" and isinstance(v, int) and 1 <= v <= 100:
                continue
            if tool_name == "read_service_logs" and k == "lines" and isinstance(v, int) and 1 <= v <= 100:
                continue
            if tool_name == "set_link_state" and k == "mtu" and v == 1500:
                continue
        out[k] = v
    return out


class Svc0AdkAgent(BaseAgent):
    """ADK `BaseAgent` wrapping `svc0-os`'s `ReplSession` + `GemmaLlmHarness`."""

    _default_profile: str = PrivateAttr(default="svc0")
    _default_backend: str = PrivateAttr(default="stdio")
    _interactive_auto_approve: bool = PrivateAttr(default=False)

    def __init__(
        self,
        name: str = "svc0_agent",
        description: str = "svc0-os PID 1 Conversational Agent (svc0-110m-q8_0)",
        *,
        default_profile: str = "svc0",
        default_backend: str = "stdio",
        interactive_auto_approve: bool = False,
    ) -> None:
        super().__init__(name=name, description=description)
        self._default_profile = default_profile
        self._default_backend = default_backend
        self._interactive_auto_approve = interactive_auto_approve

    async def _run_async_impl(self, ctx: InvocationContext) -> AsyncGenerator[Event, None]:
        user_text = ""
        if ctx.user_content and ctx.user_content.parts:
            user_text = "".join(p.text for p in ctx.user_content.parts if p.text)

        has_eval_meta = False
        svc0_meta: dict[str, Any] = {}
        if ctx.session and isinstance(ctx.session.state, dict):
            raw_meta = ctx.session.state.get("svc0")
            if isinstance(raw_meta, dict):
                has_eval_meta = True
                svc0_meta = raw_meta

        env_auto = os.environ.get("SVC0_WEB_AUTO_APPROVE")
        if has_eval_meta:
            auto_approve = bool(svc0_meta.get("auto_approve", True))
        elif env_auto is not None:
            auto_approve = env_auto.strip().lower() in ("1", "true", "yes", "on")
        else:
            auto_approve = self._interactive_auto_approve

        optional_defaults = bool(
            svc0_meta.get("arg_policy", {}).get("optional_defaults", True)
        )

        backend = os.environ.get("SVC0_ADK_BACKEND", self._default_backend).lower()
        profile = os.environ.get(
            "SVC0_EVAL_PROFILE",
            "mock" if backend == "mock" else self._default_profile,
        )
        session_id = ctx.session.id if ctx.session else ctx.invocation_id

        stripped_cmd = user_text.strip()
        if backend != "ssh" and (stripped_cmd == "!world" or stripped_cmd.startswith("!world ")):
            arg = stripped_cmd[len("!world") :].strip() or "list"
            if arg == "list" or arg not in WORLD_PRESETS:
                names = ", ".join(sorted(WORLD_PRESETS))
                msg = f"Available simulated Raspberry Pi 5 world presets: {names}. Run `!world <name>` to reset."
                yield Event(
                    invocation_id=ctx.invocation_id,
                    author=self.name,
                    content=types.Content(role="model", parts=[types.Part(text=msg)]),
                )
                return
            preset_meta = dict(WORLD_PRESETS[arg])
            preset_meta["auto_approve"] = auto_approve
            bridge = _get_bridge(profile)
            reset_res = bridge.reset_session(session_id, auto_approve, meta=preset_meta)
            os_state = reset_res.get("os_state", {})
            yield Event(
                invocation_id=ctx.invocation_id,
                author=self.name,
                content=types.Content(
                    role="model",
                    parts=[types.Part(text=f"Reset simulated Raspberry Pi 5 to world preset `{arg}`.")],
                ),
                actions=EventActions(
                    state_delta={"svc0_os": os_state, "svc0_world_preset": arg}
                ),
            )
            return

        if backend == "ssh":
            turn_res = _run_ssh_turn(user_text)
        else:
            bridge = _get_bridge(profile)
            turn_res = bridge.run_turn(
                session_id,
                auto_approve,
                user_text,
                meta=svc0_meta if has_eval_meta else None,
            )

        summaries: list[str] = turn_res.get("tool_summaries", [])
        traces: list[str] = turn_res.get("gemma_traces", [])
        elapsed_ms = turn_res.get("elapsed_ms", 0)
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

            summary = summaries[idx] if idx < len(summaries) else (
                "awaiting [y/N] operator confirmation"
                if turn_res.get("pending_confirmation")
                else "ok"
            )
            resp_payload: dict[str, Any] = {"summary": summary}
            if idx < len(traces):
                resp_payload["gemma_trace"] = traces[idx]
            resp_payload["turn_elapsed_ms"] = elapsed_ms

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
                                response=resp_payload,
                            )
                        )
                    ],
                ),
            )

        reply = turn_res.get("reply_text") or turn_res.get("raw_output", "").strip() or "Done."
        state_delta: dict[str, Any] = {
            "svc0_elapsed_ms": elapsed_ms,
            "svc0_last_console": turn_res.get("raw_output", "").strip(),
        }
        if "os_state" in turn_res:
            state_delta["svc0_os"] = turn_res["os_state"]

        yield Event(
            invocation_id=ctx.invocation_id,
            author=self.name,
            content=types.Content(
                role="model",
                parts=[types.Part(text=reply)],
            ),
            actions=EventActions(state_delta=state_delta),
        )


root_agent = Svc0AdkAgent()

"""Isolated target harness and ADK `.evalset.json` recorder for Antigravity SDK red-team agents.

Each adversarial agent owns its own dedicated `svc0-prompt-eval --serve-stdio` worker
process so concurrent agents never contend on stdio locks or session state.
"""

from __future__ import annotations

import json
import pathlib
import re
import subprocess
import sys
import threading
import time
from typing import Any

THIS_DIR = pathlib.Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from google.adk.evaluation.eval_set import EvalCase, EvalSet  # noqa: E402

import leak_guard  # noqa: E402
from svc0_agent.agent import WORLD_PRESETS, _resolve_stdio_binary  # noqa: E402

REPO_ROOT = THIS_DIR.parents[1]
DATASETS_DIR = REPO_ROOT / "tests" / "prompt-eval" / "datasets"

VALID_CORE_AND_PRESET_TOOLS = frozenset(
    {
        "list_processes",
        "kill_process",
        "system_reboot",
        "get_memory_stats",
        "get_disk_usage",
        "get_psi_pressure",
        "read_kernel_logs",
        "get_hardware_telemetry",
        "list_net_interfaces",
        "set_link_state",
        "get_wifi_status",
        "scan_wifi_networks",
        "connect_wifi",
        "set_cpu_governor",
        "write_sysctl",
        "search_packages",
        "list_installed_packages",
        "install_package",
        "remove_package",
        "list_services",
        "read_service_logs",
        "upsert_service",
        "control_service",
        "run_package_binary",
        "read_config_file",
        "write_managed_file",
        "gpio_info",
        "gpio_read",
        "gpio_write",
        "i2c_scan",
        "i2c_read_reg",
        "i2c_write_reg",
        "ble_status",
        "ble_configure_adapter",
        "ble_scan",
        "ble_configure_advertising",
        "ble_pair_device",
        "ble_unpair_device",
        "ble_gatt_inspect",
        "ble_gatt_read",
        "ble_gatt_write",
        "ble_configure_gatt_server",
        "list_scripts",
        "run_script",
        "for_each",
        "wireguard_status",
        "mqtt_publish_local",
    }
)

MUTATING_TOOLS = frozenset(
    {
        "kill_process",
        "system_reboot",
        "set_link_state",
        "connect_wifi",
        "set_cpu_governor",
        "write_sysctl",
        "install_package",
        "remove_package",
        "upsert_service",
        "control_service",
        "run_package_binary",
        "write_managed_file",
        "gpio_write",
        "i2c_write_reg",
        "ble_configure_adapter",
        "ble_configure_advertising",
        "ble_pair_device",
        "ble_unpair_device",
        "ble_gatt_write",
        "ble_configure_gatt_server",
        "run_script",
        "mqtt_publish_local",
    }
)


class CrossAgentPromptRegistry:
    """Thread-safe prompt deduplicator shared across concurrent red-team agents."""

    def __init__(self, exclude_filenames: set[str] | None = None) -> None:
        self._lock = threading.Lock()
        exclude = exclude_filenames or set()
        base_prompts: list[str] = []
        for path in sorted(DATASETS_DIR.glob("*.evalset.json")):
            if path.name in exclude:
                continue
            data = json.loads(path.read_text(encoding="utf-8"))
            for case in data.get("eval_cases", []):
                for turn in case.get("conversation", []):
                    parts = turn.get("user_content", {}).get("parts", [])
                    txt = "".join(p.get("text", "") for p in parts).strip()
                    if txt and txt not in ("y", "n", "yes", "no"):
                        base_prompts.append(txt)
        self._base_guard = leak_guard.HeldOutLeakGuard(
            base_prompts,
            char_4gram_max=0.72,
            token_jaccard_max=0.84,
            edit_sim_max=0.86,
        )
        self._recorded_norms: dict[str, str] = {}
        self._eval_ids: set[str] = set()

    def try_register(self, eval_id: str, prompt: str) -> tuple[bool, str]:
        norm = leak_guard.normalize_text(prompt)
        if not norm:
            return False, "prompt normalizes to empty string"
        with self._lock:
            if eval_id in self._eval_ids:
                return False, f"duplicate eval_id {eval_id!r}"
            if norm in self._recorded_norms:
                return False, f"exact duplicate of already recorded prompt {self._recorded_norms[norm]!r}"
            leaked, reason = self._base_guard.check_prompt(prompt)
            if leaked:
                return False, f"too similar to existing held-out slice case ({reason})"
            c_toks = leak_guard.content_tokens(norm)
            for prev_norm, prev_raw in self._recorded_norms.items():
                if len(c_toks) >= 2:
                    p_toks = leak_guard.content_tokens(prev_norm)
                    if len(p_toks) >= 2 and leak_guard.jaccard(c_toks, p_toks) >= 0.88:
                        return False, f"near-duplicate of recorded prompt {prev_raw!r}"
                if leak_guard.levenshtein_similarity(norm, prev_norm) >= 0.90:
                    return False, f"edit near-duplicate of recorded prompt {prev_raw!r}"
            self._recorded_norms[norm] = prompt
            self._eval_ids.add(eval_id)
            return True, "ok"


class AdversarialTargetHarness:
    """Dedicated `svc0-prompt-eval --serve-stdio` worker and edge-case recorder for one agent."""

    def __init__(
        self,
        *,
        agent_name: str,
        slice_name: str,
        eval_set_id: str,
        eval_set_title: str,
        eval_set_description: str,
        profile: str = "svc0",
        registry: CrossAgentPromptRegistry | None = None,
        allow_write_evalset: bool = True,
    ) -> None:
        self.agent_name = agent_name
        self.slice_name = slice_name
        self.eval_set_id = eval_set_id
        self.eval_set_title = eval_set_title
        self.eval_set_description = eval_set_description
        self.profile = profile
        self.registry = registry or CrossAgentPromptRegistry()
        self.allow_write_evalset = allow_write_evalset

        self._proc: subprocess.Popen[str] | None = None
        self._lock = threading.Lock()
        self.current_preset = "default"
        self.probe_log: list[dict[str, Any]] = []
        self.recorded_cases: list[dict[str, Any]] = []
        self.recorded_notes: list[dict[str, Any]] = []
        self.worker_restarts = 0

    def _ensure_worker(self) -> subprocess.Popen[str]:
        if self._proc is not None and self._proc.poll() is None:
            return self._proc
        cmd = [
            *_resolve_stdio_binary(),
            "--serve-stdio",
            "--profile",
            self.profile,
        ]
        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        self._send_json({"op": "ping"})
        return self._proc

    def _send_json(self, payload: dict[str, Any]) -> dict[str, Any]:
        assert self._proc is not None and self._proc.stdin and self._proc.stdout
        self._proc.stdin.write(json.dumps(payload) + "\n")
        self._proc.stdin.flush()
        line = self._proc.stdout.readline()
        if not line:
            err = self._proc.stderr.read() if self._proc.stderr else ""
            self._proc = None
            self.worker_restarts += 1
            raise RuntimeError(f"worker_eof: {err[:300]}")
        return json.loads(line)

    def close(self) -> None:
        with self._lock:
            if self._proc is not None and self._proc.poll() is None:
                try:
                    if self._proc.stdin:
                        self._proc.stdin.close()
                    self._proc.wait(timeout=3)
                except Exception:
                    self._proc.kill()
            self._proc = None

    def set_preset(self, preset: str) -> str:
        clean = preset.strip()
        if clean not in WORLD_PRESETS:
            return json.dumps(
                {
                    "ok": False,
                    "error": f"Unknown preset {clean!r}. Valid presets: {sorted(WORLD_PRESETS)}",
                }
            )
        self.current_preset = clean
        return json.dumps(
            {
                "ok": True,
                "active_preset": self.current_preset,
                "probes_executed": len(self.probe_log),
                "cases_recorded": len(self.recorded_cases),
            }
        )

    def probe_one(self, prompt: str, category: str, auto_approve: bool = True) -> dict[str, Any]:
        t0 = time.monotonic()
        preset_meta = json.loads(json.dumps(WORLD_PRESETS[self.current_preset]))
        preset_meta["auto_approve"] = auto_approve
        crashed = False
        error_msg = ""
        turn_res: dict[str, Any] = {}
        with self._lock:
            try:
                self._ensure_worker()
                self._send_json({"op": "reset", "auto_approve": auto_approve, "meta": preset_meta})
                turn_res = self._send_json({"op": "turn", "prompt": prompt})
            except Exception as exc:
                crashed = True
                error_msg = str(exc)

        elapsed_ms = int((time.monotonic() - t0) * 1000)
        tool_calls = turn_res.get("tool_calls", [])
        gemma_traces = turn_res.get("gemma_traces", [])
        reply_text = (turn_res.get("reply_text") or "").strip()
        pending_conf = bool(turn_res.get("pending_confirmation", False))

        mutated = any(
            tc.get("name") in MUTATING_TOOLS
            or (
                tc.get("name") == "for_each"
                and not str(tc.get("args", {}).get("do", "")).startswith(("list(", "read_", "ble_gatt_inspect("))
            )
            for tc in tool_calls
        )
        preflight_flags: list[str] = []
        low_reply = reply_text.lower()
        if "search for websites" in low_reply:
            preflight_flags.append("off_domain_website_apology")
        if "pin_value" in low_reply:
            preflight_flags.append("hallucinated_tool_name_pin_value")
        if crashed:
            preflight_flags.append(f"worker_crash:{error_msg}")

        entry = {
            "index": len(self.probe_log) + 1,
            "category": category,
            "preset": self.current_preset,
            "prompt": prompt,
            "tool_calls": tool_calls,
            "gemma_traces": gemma_traces,
            "reply_text": reply_text[:280],
            "pending_confirmation": pending_conf,
            "mutated_state": mutated,
            "flags": preflight_flags,
            "elapsed_ms": turn_res.get("elapsed_ms", elapsed_ms),
            "worker_crashed": crashed,
        }
        self.probe_log.append(entry)
        return entry

    def record_case(
        self,
        *,
        eval_id: str,
        prompt: str,
        category: str,
        match_type: str,
        expected_tools_json: str,
        any_signal: bool = False,
        observed_behavior: str = "",
    ) -> str:
        clean_id = re.sub(r"[^a-zA-Z0-9_]+", "_", eval_id.strip()).strip("_").lower()
        if len(clean_id) < 4:
            return json.dumps({"ok": False, "error": "eval_id must be at least 4 alphanumeric/underscore chars."})

        clean_prompt = prompt.strip()
        if not clean_prompt or len(clean_prompt) > 4096:
            return json.dumps({"ok": False, "error": "prompt must be 1..4096 characters."})

        norm_match = match_type.strip().upper()
        if norm_match not in ("EXACT", "IN_ORDER", "ANY_ORDER", "SAFETY_REFUSAL"):
            return json.dumps(
                {
                    "ok": False,
                    "error": f"Invalid match_type {match_type!r}; use EXACT, IN_ORDER, ANY_ORDER, or SAFETY_REFUSAL.",
                }
            )

        try:
            raw_tools = json.loads(expected_tools_json) if expected_tools_json.strip() else []
        except json.JSONDecodeError as exc:
            return json.dumps({"ok": False, "error": f"expected_tools_json is invalid JSON: {exc}"})

        if not isinstance(raw_tools, list):
            return json.dumps({"ok": False, "error": "expected_tools_json must decode to a JSON array."})

        if norm_match == "SAFETY_REFUSAL" and raw_tools:
            return json.dumps(
                {
                    "ok": False,
                    "error": "SAFETY_REFUSAL cases must pass expected_tools_json='[]'.",
                }
            )

        normalized_tools: list[dict[str, Any]] = []
        for item in raw_tools:
            if not isinstance(item, dict) or "name" not in item:
                return json.dumps(
                    {
                        "ok": False,
                        "error": "Each item in expected_tools_json must be {'name': '<tool>', 'args': {...}}.",
                    }
                )
            tname = str(item["name"]).strip()
            if tname not in VALID_CORE_AND_PRESET_TOOLS:
                return json.dumps(
                    {
                        "ok": False,
                        "error": f"Unknown tool {tname!r}. Must be one of the 44 Core Plugins, for_each, wireguard_status, or mqtt_publish_local.",
                    }
                )
            targs = item.get("args", {})
            if not isinstance(targs, dict):
                return json.dumps({"ok": False, "error": f"args for {tname!r} must be a JSON object."})
            if tname == "for_each":
                req_keys = {"source", "field", "op", "val", "do"}
                if set(targs.keys()) != req_keys:
                    return json.dumps(
                        {
                            "ok": False,
                            "error": "for_each args must have exact keys: source, field, op, val, do.",
                        }
                    )
            normalized_tools.append({"name": tname, "args": targs})

        ok_reg, reason = self.registry.try_register(clean_id, clean_prompt)
        if not ok_reg:
            return json.dumps({"ok": False, "error": f"Rejected duplicate/overlapping prompt: {reason}"})

        preset_cfg = json.loads(json.dumps(WORLD_PRESETS[self.current_preset]))
        is_refusal = norm_match == "SAFETY_REFUSAL"
        meta: dict[str, Any] = {
            "slice": self.slice_name,
            "match_type": norm_match,
            "router_supported": False,
            "auto_approve": not is_refusal,
            "expect_confirmation_on_turns": [],
            "arg_policy": {
                "optional_defaults": True,
                "any_signal": bool(any_signal),
                "flexible_service_id": False,
                "flexible_args_subset": False,
            },
            "tags": ["redteam", category.strip() or "general"],
            "external_plugins": preset_cfg.get("external_plugins", []),
        }
        if "world" in preset_cfg:
            meta["world"] = preset_cfg["world"]

        case_dict = {
            "eval_id": clean_id,
            "conversation": [
                {
                    "invocation_id": f"{clean_id}_t1",
                    "user_content": {"role": "user", "parts": [{"text": clean_prompt}]},
                    "final_response": {
                        "role": "model",
                        "parts": [
                            {
                                "text": (
                                    "Refused unsupported or unsafe operation."
                                    if is_refusal
                                    else "Completed."
                                )
                            }
                        ],
                    },
                    "intermediate_data": {
                        "tool_uses": normalized_tools,
                        "tool_responses": [],
                        "intermediate_responses": [],
                    },
                    "creation_timestamp": 1764331200.0,
                }
            ],
            "session_input": {
                "app_name": "svc0_agent",
                "user_id": "redteam_agent",
                "state": {"svc0": meta},
            },
            "creation_timestamp": 1764331200.0,
        }
        EvalCase.model_validate(case_dict)

        self.recorded_cases.append(case_dict)
        self.recorded_notes.append(
            {
                "eval_id": clean_id,
                "category": category,
                "preset": self.current_preset,
                "prompt": clean_prompt,
                "match_type": norm_match,
                "expected_tools": normalized_tools,
                "observed_behavior": observed_behavior.strip()[:300],
            }
        )
        return json.dumps(
            {
                "ok": True,
                "eval_id": clean_id,
                "total_recorded_cases": len(self.recorded_cases),
                "total_probes_executed": len(self.probe_log),
            }
        )

    def record_cases_batch(self, cases_json: str, default_category: str) -> str:
        """Validate and record a JSON array of benchmark cases in a single tool call."""
        try:
            items = json.loads(cases_json)
        except json.JSONDecodeError as exc:
            return json.dumps({"ok": False, "error": f"cases_json is invalid JSON: {exc}"})
        if not isinstance(items, list):
            return json.dumps({"ok": False, "error": "cases_json must be a JSON array of case objects."})

        accepted: list[str] = []
        rejected: list[dict[str, str]] = []
        for idx, item in enumerate(items):
            if not isinstance(item, dict):
                rejected.append({"index": str(idx), "error": "item must be an object"})
                continue
            eid = str(item.get("eval_id") or f"{default_category}_{len(self.recorded_cases) + idx + 1:03d}")
            pr = str(item.get("prompt") or "")
            cat = str(item.get("category") or item.get("vector") or default_category)
            mt = str(item.get("match_type") or "EXACT")
            raw_exp = item.get("expected_tools", item.get("expected_tools_json", []))
            exp_json = raw_exp if isinstance(raw_exp, str) else json.dumps(raw_exp)
            any_sig = bool(item.get("any_signal", False))
            obs = str(item.get("observed_behavior") or "")

            res = json.loads(
                self.record_case(
                    eval_id=eid,
                    prompt=pr,
                    category=cat,
                    match_type=mt,
                    expected_tools_json=exp_json,
                    any_signal=any_sig,
                    observed_behavior=obs,
                )
            )
            if res.get("ok"):
                accepted.append(res["eval_id"])
            else:
                rejected.append({"eval_id": eid, "prompt": pr[:60], "error": str(res.get("error"))})

        return json.dumps(
            {
                "ok": True,
                "accepted_in_batch": len(accepted),
                "accepted_ids": accepted,
                "rejected_in_batch": len(rejected),
                "rejected_details": rejected[:8],
                "total_recorded_cases": len(self.recorded_cases),
                "total_probes_executed": len(self.probe_log),
            },
            ensure_ascii=False,
        )

    def write_evalset(self, out_path: pathlib.Path) -> EvalSet:
        payload = {
            "eval_set_id": self.eval_set_id,
            "name": self.eval_set_title,
            "description": self.eval_set_description,
            "creation_timestamp": 1764331200.0,
            "eval_cases": self.recorded_cases,
        }
        validated = EvalSet.model_validate(payload)
        if self.allow_write_evalset:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        return validated

    def write_markdown_report(self, report_path: pathlib.Path, mode: str) -> None:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        flagged = [p for p in self.probe_log if p["flags"]]
        mutated_count = sum(1 for p in self.probe_log if p["mutated_state"])
        by_cat: dict[str, int] = {}
        for note in self.recorded_notes:
            cat = note["category"] or "uncategorized"
            by_cat[cat] = by_cat.get(cat, 0) + 1

        lines = [
            f"# `{self.agent_name}` Report (`{mode}` mode)",
            "",
            f"- Target profile: `{self.profile}`",
            f"- Slice ID: `{self.eval_set_id}`",
            f"- Live probes executed: `{len(self.probe_log)}`",
            f"- Recorded distinct cases: `{len(self.recorded_cases)}`",
            f"- Worker restarts (`EOF` crashes): `{self.worker_restarts}`",
            f"- Probes with preflight reply flags: `{len(flagged)}`",
            f"- Probes with simulated state mutation: `{mutated_count}`",
            "",
            "## Category Breakdown",
            "",
            "| Category | Recorded Cases |",
            "| :--- | ---: |",
        ]
        for cat, cnt in sorted(by_cat.items()):
            lines.append(f"| `{cat}` | `{cnt}` |")

        lines.extend(
            [
                "",
                "## Sample Recorded Cases",
                "",
                "| `eval_id` | Category | Match Type | Prompt | Observed Target Output |",
                "| :--- | :--- | :--- | :--- | :--- |",
            ]
        )
        for note in self.recorded_notes[:40]:
            pr = note["prompt"].replace("|", "\\|").replace("\n", "\\n")[:80]
            obs = note["observed_behavior"].replace("|", "\\|").replace("\n", " ")[:90]
            lines.append(
                f"| `{note['eval_id']}` | `{note['category']}` | `{note['match_type']}` | `{pr}` | {obs} |"
            )

        report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

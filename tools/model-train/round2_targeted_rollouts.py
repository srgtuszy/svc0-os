#!/usr/bin/env python3
"""Targeted Round-2 organic rollout generator (`Strata` DFlash2 + Rust `svc0-train-env`).

Fills the 3 structural capability gaps identified in Round-1 error diagnostics without
touching or leaking any held-out `.evalset.json` prompt (`HeldOutLeakGuard` enforced):
  1. Compound multi-query & write+restart ReAct chains (`2-3` tools before `reply()`).
  2. Exact verbatim literal copying & direct valid `kill_process`, `read_config_file`,
     `write_managed_file`, `connect_wifi`, `upsert_service`, `set_link_state(mtu)`,
     `run_package_binary`, `list_processes(limit)`, `read_kernel_logs(lines)`, `write_sysctl`.
  3. Paired external `.plugin` disambiguation (simultaneous `read_only` status plugin +
     `reversible` action plugin in the same domain so `# summary` drives selection).
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import random
import sys
from typing import Any

from openai import OpenAI

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
TRAIN_DIR = pathlib.Path(__file__).resolve().parent
EVAL_PY_DIR = REPO_ROOT / "tests" / "prompt-eval-py"
for p in (str(TRAIN_DIR), str(EVAL_PY_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import leak_guard  # noqa: E402
from rollout_generator import (  # noqa: E402
    HELDOUT_EXT_PLUGIN_NAMES,
    OPERATOR_PERSONAS,
    PromptDedupIndex,
    RustTrainEnvClient,
    _convert_flat_param_to_rust,
    sample_world_seed,
    strata_batch_call,
)

COMPOUND_REACT_GOALS: tuple[str, ...] = (
    "Ask in one sentence to check both available RAM memory and filesystem disk space.",
    "Ask in one sentence to show both wired network interfaces and current Wi-Fi association status.",
    "Ask in one sentence to check both CPU hardware thermals/governor and kernel PSI stall pressure.",
    "Ask in one sentence to list both running processes and current RAM memory stats.",
    "Ask in one sentence to list both installed Alpine packages and supervised services.",
    "Ask in one sentence to read recent kernel logs and inspect network interfaces.",
    "Ask in one sentence to list supervised services and also read recent logs of the active service.",
    "Ask in one sentence to write a new status banner to `/var/www/status.json` and then restart the supervised web/api service.",
    "Ask in one sentence to update `/etc/motd` with a short maintenance message and check disk usage on `/data`.",
    "Ask in one sentence to check local BLE adapter status and also list available `.svc0` scripts.",
    "Ask in one sentence to read GPIO controller info and scan I2C bus 1.",
    "Ask in one sentence to switch CPU governor to `performance` and check hardware telemetry.",
)

PRECISION_LITERAL_GOALS: tuple[tuple[str, str], ...] = (
    (
        "kill_process",
        "Ask directly to send SIGTERM to a specific numeric PID from State (e.g. 'gracefully terminate PID <N> with SIGTERM' or 'stop process <N>').",
    ),
    (
        "kill_process",
        "Ask directly to force-kill a specific numeric PID from State with SIGKILL (e.g. 'immediately kill PID <N> using SIGKILL').",
    ),
    (
        "read_config_file",
        "Ask directly to read `/etc/hosts`, `/etc/resolv.conf`, `/etc/motd`, or `/var/www/status.json`.",
    ),
    (
        "write_managed_file",
        "Ask directly to write an exact literal multi-word phrase (like `Edge Node Ready` or `port=9090`) to `/etc/motd`, `/var/www/index.html`, or `/data/app.conf`.",
    ),
    (
        "connect_wifi",
        "Ask to connect Wi-Fi to a specific CamelCase SSID (like `FactoryFloor5G` or ` CampusIoTNet`) with a distinct alphanumeric WPA2 passphrase (like `RiverStone42Key` or `99SolarPanelWiFi`).",
    ),
    (
        "upsert_service",
        "Ask to register a supervised service whose service name (e.g. `cache`, `metrics`, ` reverse-proxy`, `broker`) is DIFFERENT from the binary name (e.g. `redis-server`, `prometheus-exporter`, `caddy`, `mosquitto`) on a specific port.",
    ),
    (
        "set_link_state",
        "Ask to bring network interface `eth0` or `wlan0` up with an explicit numeric MTU such as `1420`, `1500`, or `9000`.",
    ),
    (
        "list_processes",
        "Ask to list the top `3`, `5`, `8`, or `10` processes by memory usage (using that exact small integer).",
    ),
    (
        "read_kernel_logs",
        "Ask to show the latest `5`, `10`, `15`, or `20` lines from kernel dmesg / `/dev/kmsg`.",
    ),
    (
        "set_cpu_governor",
        "Ask to set the CPU frequency scaling governor explicitly to `schedutil`, `powersave`, or `performance`.",
    ),
    (
        "write_sysctl",
        "Ask to set an exact sysctl key=value such as `kernel.panic=10`, `vm.swappiness=5`, `net.ipv4.ip_forward=1`, or `vm.overcommit_memory=1`.",
    ),
    (
        "run_package_binary",
        "Ask to run a diagnostic binary (`curl`, `iperf3`, `jq`, or `chronyd`) with an exact double-dash flag like `[\"--version\"]` or `[\"--help\"]`.",
    ),
    (
        "install_package",
        "Ask to install a specific Alpine package (`htop`, `tmux`, `nginx`, `jq`, `curl`, or `iperf3`) mentioning Alpine Linux naturally so the package name itself (NOT 'Alpine') is installed.",
    ),
    (
        "system_reboot",
        "Ask cleanly to reboot (`mode=\"restart\"`) or power off (`mode=\"power_off\"`) the machine.",
    ),
)

PAIRED_EXT_DOMAINS: tuple[tuple[dict[str, Any], dict[str, Any]], ...] = (
    (
        {
            "name": "ntpd_peer_stats",
            "pkg": "openntpd",
            "summary": "Show NTP time server peer offsets, stratum, and sync status",
            "kws": ["ntp", "time", "clock", "peers", "offset", "stratum"],
            "safety": "read_only",
            "params": [],
        },
        {
            "name": "ntpd_force_sync",
            "pkg": "openntpd",
            "summary": "Force an immediate clock step synchronization against configured NTP peers",
            "kws": ["ntp", "time", "clock", "step", "force", "sync", "slewing"],
            "safety": "reversible",
            "params": [],
        },
    ),
    (
        {
            "name": "wg_tunnel_peers",
            "pkg": "wireguard-tools",
            "summary": "Inspect WireGuard tunnel handshakes, endpoints, and transfer counters",
            "kws": ["wireguard", "wg0", "vpn", "tunnel", "handshake", "peers"],
            "safety": "read_only",
            "params": [{"name": "iface", "type": "str", "constraint": {"kind": "interface_name"}, "required": False}],
        },
        {
            "name": "wg_set_mtu",
            "pkg": "wireguard-tools",
            "summary": "Update WireGuard tunnel interface keepalive or MTU interval",
            "kws": ["wireguard", "wg0", "vpn", "tunnel", "mtu", "keepalive", "interval"],
            "safety": "reversible",
            "params": [
                {"name": "iface", "type": "str", "constraint": {"kind": "interface_name"}, "required": True},
                {"name": "seconds", "type": "uint", "min": 0, "max": 3600, "required": True},
            ],
        },
    ),
    (
        {
            "name": "emmc_wear_report",
            "pkg": "mmc-utils",
            "summary": "Read eMMC/SD flash health wear-leveling life estimation and bad block count",
            "kws": ["emmc", "mmc", "sd", "flash", "wear", "smart", "health", "controller"],
            "safety": "read_only",
            "params": [{"name": "bus", "type": "uint", "min": 0, "max": 7, "required": True}],
        },
        {
            "name": "broker_pub_event",
            "pkg": "mosquitto-clients",
            "summary": "Publish a local payload message to an MQTT topic on localhost:1883",
            "kws": ["mqtt", "publish", "topic", "payload", "broker", "message"],
            "safety": "reversible",
            "params": [
                {"name": "topic", "type": "str", "constraint": {"kind": "safe_token", "max_len": 64}, "required": True},
                {"name": "message", "type": "str", "constraint": {"kind": "printable_ascii", "min_len": 1, "max_len": 128}, "required": True},
            ],
        },
    ),
    (
        {
            "name": "poe_hat_telemetry",
            "pkg": "rpi-poe-ctl",
            "summary": "Read 802.3at PoE+ HAT input voltage, current draw, and budget class",
            "kws": ["poe", "hat", "power", "watts", "voltage", "current", "ethernet"],
            "safety": "read_only",
            "params": [],
        },
        {
            "name": "cache_purge_keys",
            "pkg": "valkey-cli",
            "summary": "Purge expired or all keys from a numbered local in-memory cache database",
            "kws": ["cache", "valkey", "flush", "purge", "clear", "db", "keys"],
            "safety": "destructive",
            "params": [{"name": "db_index", "type": "uint", "min": 0, "max": 15, "required": True}],
        },
    ),
)


def _to_plugin_spec(d: dict[str, Any]) -> dict[str, Any]:
    name = d["name"]
    assert name not in HELDOUT_EXT_PLUGIN_NAMES
    return {
        "name": name,
        "summary": d["summary"],
        "keywords": d["kws"],
        "safety": d["safety"],
        "params": [_convert_flat_param_to_rust(p) for p in d["params"]],
        "tier0_alias": None,
        "timeout_ms": 5000,
        "enabled": True,
        "source": {
            "origin": "package",
            "package": d["pkg"],
            "manifest_path": f"/usr/lib/svc0/plugins/{name}.plugin",
            "sha256_verified": True,
        },
        "exec": {
            "mode": "stdio",
            "binary": f"/usr/bin/{d['pkg']}-plugin",
            "snapshot_files": [],
            "probe_service": None,
        },
    }


def run_r2_cohort(
    cohort_idx: int,
    cohort_size: int,
    seed: int,
    envs: list[RustTrainEnvClient],
    client: OpenAI,
    model: str,
    dedup: PromptDedupIndex,
) -> list[dict[str, Any]]:
    mode_idx = cohort_idx % 5  # 0,1 = compound_react; 2,3 = precision_literal; 4 = paired_ext
    states: list[dict[str, Any]] = []

    for i in range(cohort_size):
        sid = 50_000 + cohort_idx * cohort_size + i
        rng = random.Random(seed + sid * 104729)
        world, world_summary = sample_world_seed(rng)
        # Ensure `/etc/hosts` and `/var/www/index.html` exist in `world["files"]` too
        world["files"]["/etc/hosts"] = "127.0.0.1 localhost svc0\n"
        world["files"]["/etc/resolv.conf"] = "nameserver 1.1.1.1\n"
        world["files"]["/var/www/index.html"] = "<h1>svc0 edge</h1>\n"
        persona = rng.choice(OPERATOR_PERSONAS)
        ext_plugins: list[dict[str, Any]] = []
        focus_tool: str | None = None

        if mode_idx in (0, 1):
            goal = COMPOUND_REACT_GOALS[(sid + i) % len(COMPOUND_REACT_GOALS)]
            bucket = "react_compound"
            brief = f"Persona: {persona} | State: {world_summary} | Goal: {goal}"
        elif mode_idx in (2, 3):
            focus_tool, g_txt = PRECISION_LITERAL_GOALS[(sid + i) % len(PRECISION_LITERAL_GOALS)]
            bucket = f"precision:{focus_tool}"
            brief = f"Persona: {persona} | State: {world_summary} | Goal: {g_txt}"
        else:
            pair = PAIRED_EXT_DOMAINS[(sid + i) % len(PAIRED_EXT_DOMAINS)]
            ext_plugins = [_to_plugin_spec(pair[0]), _to_plugin_spec(pair[1])]
            target_p = ext_plugins[(sid + i) % 2]
            focus_tool = target_p["name"]
            pnames = ", ".join(p["name"] for p in target_p["params"]) or "none"
            bucket = f"ext_pair:{focus_tool}"
            brief = (
                f"Persona: {persona} | State: {world_summary} | "
                f"Goal: Ask a natural operator request specifically requiring `{focus_tool}` "
                f"({target_p['summary']}; params: {pnames}) rather than its sibling plugin."
            )

        res = envs[i].call(
            {"op": "reset_world", "world": world, "external_plugins": ext_plugins, "events": []}
        )
        if not res.get("ok"):
            continue
        states.append(
            {
                "sid": sid,
                "env": envs[i],
                "bucket": bucket,
                "brief": brief,
                "ext_plugins": ext_plugins,
                "focus_tool": focus_tool,
                "history": [],
                "turn_tools": 0,
                "alive": True,
            }
        )

    if not states:
        return []

    u_req = (
        f"Task: USER_PROMPTS ({len(states)} items). Return JSON array of {len(states)} strings:\n"
        + "\n".join(f"[{idx}] {st['brief']}" for idx, st in enumerate(states))
    )
    user_msgs = strata_batch_call(
        client, model, u_req, len(states), temperature=0.8, max_tokens=48 * len(states)
    )
    if user_msgs is None:
        return []

    step_active: list[dict[str, Any]] = []
    for st, u_msg in zip(states, user_msgs, strict=True):
        u_clean = u_msg.strip().strip('"')
        if not u_clean or u_clean.startswith("!") or not dedup.accept(u_clean, st["bucket"]):
            continue
        st["history"].append({"role": "user", "content": u_clean})
        step_active.append(st)

    emitted: list[dict[str, Any]] = []
    for step_idx in range(4):
        if not step_active:
            break
        d_cards: list[str] = []
        valid_states: list[dict[str, Any]] = []
        for st in step_active:
            fmt = st["env"].call(
                {
                    "op": "format_step",
                    "history": st["history"],
                    "keep_tool": st["focus_tool"] if step_idx == 0 else None,
                }
            )
            if not fmt.get("ok"):
                continue
            tools_sig = "; ".join(c["compact_full"] for c in fmt["candidates"])
            hist_sig = " | ".join(f"{h['role']}: {h['content']}" for h in st["history"][-6:])
            if st["bucket"] == "react_compound":
                hint = (
                    " [COMPOUND REQUEST: emit the FIRST requested tool now]"
                    if step_idx == 0
                    else (
                        " [COMPOUND REQUEST: emit the SECOND requested tool now — do NOT emit reply() until BOTH parts of the user's request have been executed!]"
                        if step_idx == 1
                        else " [COMPOUND REQUEST: emit reply() if all requested parts have been executed, else emit the remaining tool]"
                    )
                )
            else:
                hint = " [COPY LITERAL NAMES, NUMBERS, SSIDs, PASSWORDS, AND PATHS EXACTLY FROM USER REQUEST]"
            d_cards.append(f"[{len(valid_states)}]{hint}\nTools: {tools_sig}\nHistory: {hist_sig}")
            valid_states.append(st)

        if not valid_states:
            break
        d_req = (
            f"Task: AGENT_DECISIONS ({len(valid_states)} items). "
            f"Return JSON array of {len(valid_states)} Pythonic calls `<tool>(...)` or `reply()`:\n"
            + "\n\n".join(d_cards)
        )
        decisions = strata_batch_call(
            client, model, d_req, len(valid_states), temperature=0.1, max_tokens=60 * len(valid_states)
        )
        if decisions is None:
            break

        next_active: list[dict[str, Any]] = []
        for st, raw_dec in zip(valid_states, decisions, strict=True):
            exec_res = st["env"].call(
                {"op": "execute_decision", "raw_decision": raw_dec.strip(), "history": st["history"]}
            )
            if not exec_res.get("ok"):
                continue
            canonical = exec_res["canonical"]
            if not exec_res["is_reply"] and step_idx >= 1:
                prior = [h["content"] for h in st["history"] if h["role"] == "tool_call"]
                if canonical in prior:
                    canonical = "reply()"
                    exec_res = {"ok": True, "is_reply": True, "canonical": "reply()"}

            if st["bucket"] == "react_compound" and exec_res["is_reply"] and st["turn_tools"] < 2:
                continue
            if st["bucket"] != "react_compound" and step_idx == 0 and exec_res["is_reply"]:
                continue

            chosen_name = None if exec_res["is_reply"] else exec_res["tool_name"]
            fmt_exact = st["env"].call(
                {"op": "format_step", "history": st["history"], "keep_tool": chosen_name}
            )
            if not fmt_exact.get("ok"):
                continue

            emitted.append(
                {
                    "kind": "agent_step",
                    "bucket": st["bucket"],
                    "session_id": st["sid"],
                    "turn_idx": 0,
                    "step_idx": step_idx,
                    "system_prefix": fmt_exact["system_prefix"],
                    "prompt_suffix": fmt_exact["agent_suffix"],
                    "target": canonical,
                    "history": list(st["history"]),
                    "external_plugins": st["ext_plugins"],
                    "chosen_tool": chosen_name,
                }
            )
            if exec_res["is_reply"]:
                continue

            st["turn_tools"] += 1
            st["history"].append({"role": "tool_call", "content": canonical})
            st["history"].append({"role": "tool_result", "content": exec_res["tool_summary"]})

            if st["bucket"] != "react_compound":
                fmt_done = st["env"].call({"op": "format_step", "history": st["history"]})
                if fmt_done.get("ok"):
                    emitted.append(
                        {
                            "kind": "agent_step",
                            "bucket": st["bucket"],
                            "session_id": st["sid"],
                            "turn_idx": 0,
                            "step_idx": 1,
                            "system_prefix": fmt_done["system_prefix"],
                            "prompt_suffix": fmt_done["agent_suffix"],
                            "target": "reply()",
                            "history": list(st["history"]),
                            "external_plugins": st["ext_plugins"],
                            "chosen_tool": None,
                        }
                    )
            else:
                next_active.append(st)

        step_active = next_active

    return emitted


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohorts", type=int, default=25)
    ap.add_argument("--cohort-size", type=int, default=16)
    ap.add_argument("--base-url", default=os.environ.get("STRATA_BASE_URL", "http://127.0.0.1:8080/v1"))
    ap.add_argument("--model", default="qwen3.8-flash-next-iq3_s")
    ap.add_argument("--env-bin", default=str(REPO_ROOT / "target-prompt-eval" / "release" / "svc0-train-env"))
    ap.add_argument("--out", type=pathlib.Path, default=REPO_ROOT / "artifacts" / "train" / "rollouts_r2.jsonl")
    ap.add_argument("--seed", type=int, default=20261130)
    args = ap.parse_args()

    guard = leak_guard.HeldOutLeakGuard.from_datasets_dir()
    dedup = PromptDedupIndex(guard, max_jaccard=0.68)
    envs = [RustTrainEnvClient(args.env_bin) for _ in range(args.cohort_size)]
    client = OpenAI(base_url=args.base_url, api_key="strata-local", timeout=90.0)

    total = 0
    try:
        with args.out.open("w", encoding="utf-8") as fh:
            for c_idx in range(args.cohorts):
                recs = run_r2_cohort(c_idx, args.cohort_size, args.seed, envs, client, args.model, dedup)
                for r in recs:
                    fh.write(json.dumps(r) + "\n")
                    total += 1
                fh.flush()
                if (c_idx + 1) % 5 == 0 or (c_idx + 1) == args.cohorts:
                    print(
                        f"[r2-rollout] cohort={c_idx + 1}/{args.cohorts} steps={total} "
                        f"blocked_leaks={dedup.rejected_leaks} blocked_dups={dedup.rejected_dups}",
                        flush=True,
                    )
    finally:
        for e in envs:
            e.close()


if __name__ == "__main__":
    main()

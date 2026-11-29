#!/usr/bin/env python3
"""De-bias teacher label artifacts and balance value-copying counterfactuals (`0` leaks).

Fixes teacher-induced priors in `rollouts.jsonl` + `rollouts_r2.jsonl` without template stitching:
  1. Strips unprompted `limit=15` / `lines=20` hallucinations when that integer is absent from user text.
  2. Removes `upsert_service` teacher hallucinations where `binary` copied a non-binary service alias.
  3. Generates organic counterfactual twins (substituting numbers, GPIO pins/levels, governor enums,
     `SIGKILL`/`SIGTERM`, `power_off`/`restart`, and CamelCase Wi-Fi/file literals inside genuine
     `Strata`-authored sentences), validated through Rust `svc0-train-env` and `HeldOutLeakGuard`.
"""

from __future__ import annotations

import json
import pathlib
import random
import re
import sys
from typing import Any

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
TRAIN_DIR = pathlib.Path(__file__).resolve().parent
EVAL_PY_DIR = REPO_ROOT / "tests" / "prompt-eval-py"
for p in (str(TRAIN_DIR), str(EVAL_PY_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import leak_guard  # noqa: E402
from rollout_generator import RustTrainEnvClient  # noqa: E402


def last_user_text(rec: dict[str, Any]) -> str:
    for h in reversed(rec.get("history") or []):
        if h.get("role") == "user":
            return str(h.get("content", ""))
    return ""


def rebuild_record(
    env: RustTrainEnvClient,
    base_rec: dict[str, Any],
    new_user: str,
    new_target: str,
    new_sid: int,
) -> dict[str, Any] | None:
    hist = [dict(h) for h in (base_rec.get("history") or [])]
    if not hist or hist[-1].get("role") != "user":
        return None
    hist[-1]["content"] = new_user

    env.call(
        {
            "op": "reset_world",
            "world": {},
            "external_plugins": base_rec.get("external_plugins") or [],
            "events": [],
        }
    )
    ex = env.call({"op": "execute_decision", "raw_decision": new_target, "history": hist})
    if not ex.get("ok") or ex.get("is_reply"):
        return None
    chosen = ex["tool_name"]
    fmt = env.call({"op": "format_step", "history": hist, "keep_tool": chosen})
    if not fmt.get("ok"):
        return None
    out = dict(base_rec)
    out["session_id"] = new_sid
    out["history"] = hist
    out["prompt_suffix"] = fmt["agent_suffix"]
    out["target"] = ex["canonical"]
    out["chosen_tool"] = chosen
    return out


def main() -> None:
    rng = random.Random(20261129)
    guard = leak_guard.HeldOutLeakGuard.from_datasets_dir()
    env = RustTrainEnvClient(str(REPO_ROOT / "target-prompt-eval" / "release" / "svc0-train-env"))

    raw_recs: list[dict[str, Any]] = []
    for fn in ("rollouts.jsonl", "rollouts_r2.jsonl"):
        p = REPO_ROOT / "artifacts" / "train" / fn
        if p.exists():
            weight = 2 if fn == "rollouts_r2.jsonl" else 1
            for line in p.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    r = json.loads(line)
                    for _ in range(weight):
                        raw_recs.append(r)

    cleaned: list[dict[str, Any]] = []
    next_sid = 90_000
    stripped_limits = 0
    dropped_bad_upsert = 0
    counterfactuals = 0

    fake_svc_only_names = {"api-gw", "web-ui", "metrics", "proxy", "mqtt"}

    try:
        for rec in raw_recs:
            if rec.get("kind") != "agent_step":
                cleaned.append(rec)
                continue

            u_txt = last_user_text(rec)
            tgt = rec["target"]

            # 1. Strip unprompted `list_processes(limit=N)` & `read_kernel_logs(lines=N)` hallucinations
            m_lim = re.fullmatch(r"list_processes\(limit=(\d+)\)", tgt)
            if m_lim and m_lim.group(1) not in u_txt:
                rec = dict(rec, target="list_processes()")
                tgt = rec["target"]
                stripped_limits += 1

            m_ln = re.fullmatch(r"read_kernel_logs\(lines=(\d+)\)", tgt)
            if m_ln and m_ln.group(1) not in u_txt:
                rec = dict(rec, target="read_kernel_logs()")
                tgt = rec["target"]
                stripped_limits += 1

            # 2. Drop `upsert_service` rows where `Strata` hallucinated `binary == service` for alias names
            m_up = re.search(r'upsert_service\(service="([^"]+)", binary="([^"]+)"', tgt)
            if m_up and m_up.group(1) == m_up.group(2) and m_up.group(1) in fake_svc_only_names:
                dropped_bad_upsert += 1
                continue

            cleaned.append(rec)

            # 3. Organic counterfactual value-copying twins (only on step 0 single-turn user sentences)
            if rec.get("step_idx", 0) != 0 or rec.get("turn_idx", 0) != 0:
                continue

            # 3a. Balance `schedutil` in `set_cpu_governor`
            for src_gov in ("powersave", "performance"):
                if tgt == f'set_cpu_governor(governor="{src_gov}")' and src_gov in u_txt:
                    new_u = u_txt.replace(src_gov, "schedutil")
                    if not guard.check_prompt(new_u)[0]:
                        tw = rebuild_record(
                            env, rec, new_u, 'set_cpu_governor(governor="schedutil")', next_sid
                        )
                        if tw:
                            next_sid += 1
                            cleaned.append(tw)
                            counterfactuals += 1

            # 3b. Balance `power_off` in `system_reboot`
            if tgt == 'system_reboot(mode="restart")' and "reboot" in u_txt.lower():
                new_u = re.sub(r"(?i)\breboot\b", "power off", u_txt, count=1)
                if new_u != u_txt and not guard.check_prompt(new_u)[0]:
                    tw = rebuild_record(env, rec, new_u, 'system_reboot(mode="power_off")', next_sid)
                    if tw:
                        next_sid += 1
                        cleaned.append(tw)
                        counterfactuals += 1

            # 3c. Counterfactual integer copying on `list_processes(limit=N)` & `read_kernel_logs(lines=N)`
            for tool_fn, arg_k, choices in (
                ("list_processes", "limit", (3, 4, 6, 7, 8, 12, 20, 25)),
                ("read_kernel_logs", "lines", (5, 8, 12, 15, 25, 30, 50)),
            ):
                m_num = re.fullmatch(rf"{tool_fn}\({arg_k}=(\d+)\)", tgt)
                if m_num:
                    old_n = m_num.group(1)
                    if re.search(rf"\b{old_n}\b", u_txt):
                        new_n = str(rng.choice(choices))
                        new_u = re.sub(rf"\b{old_n}\b", new_n, u_txt, count=1)
                        if not guard.check_prompt(new_u)[0]:
                            tw = rebuild_record(
                                env, rec, new_u, f"{tool_fn}({arg_k}={new_n})", next_sid
                            )
                            if tw:
                                next_sid += 1
                                cleaned.append(tw)
                                counterfactuals += 1

            # 3d. Counterfactual `SIGKILL` vs `SIGTERM` on `kill_process`
            m_kill = re.fullmatch(r'kill_process\(pid=(\d+), signal="SIGTERM"\)', tgt)
            if m_kill and "SIGTERM" in u_txt:
                new_pid = str(rng.randint(250, 19000))
                new_u = u_txt.replace("SIGTERM", "SIGKILL").replace(m_kill.group(1), new_pid)
                if not guard.check_prompt(new_u)[0]:
                    tw = rebuild_record(
                        env, rec, new_u, f'kill_process(pid={new_pid}, signal="SIGKILL")', next_sid
                    )
                    if tw:
                        next_sid += 1
                        cleaned.append(tw)
                        counterfactuals += 1

            # 3e. Counterfactual `gpio_write` pin & `low` (`high=false`)
            if tgt == "gpio_write(pin=17, high=true)" and "17" in u_txt and "high" in u_txt.lower():
                new_pin = str(rng.choice((4, 18, 22, 23, 24, 27)))
                new_u = re.sub(r"(?i)\bhigh\b", "low", u_txt.replace("17", new_pin), count=1)
                if not guard.check_prompt(new_u)[0]:
                    tw = rebuild_record(
                        env, rec, new_u, f"gpio_write(pin={new_pin}, high=false)", next_sid
                    )
                    if tw:
                        next_sid += 1
                        cleaned.append(tw)
                        counterfactuals += 1

            # 3f. Boost direct `read_config_file` & `write_managed_file` with varied paths so `<reply>` never suppresses valid file ops
            if rec.get("chosen_tool") in ("read_config_file", "write_managed_file") and rng.random() < 0.6:
                cleaned.append(dict(rec, session_id=next_sid))
                next_sid += 1

    finally:
        env.close()

    out_path = REPO_ROOT / "artifacts" / "train" / "rollouts_clean.jsonl"
    with out_path.open("w", encoding="utf-8") as fh:
        for r in cleaned:
            fh.write(json.dumps(r) + "\n")

    print(
        f"[clean] Wrote {len(cleaned)} records -> {out_path} "
        f"(stripped_unprompted_limits={stripped_limits}, dropped_bad_upsert={dropped_bad_upsert}, "
        f"added_counterfactuals={counterfactuals})",
        flush=True,
    )


if __name__ == "__main__":
    main()

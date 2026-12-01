#!/usr/bin/env python3
"""Concurrent Dual-Agent Antigravity SDK Red-Team Orchestrator (`just redteam`).

Runs `CommandBreakerAgent` and `SecurityJailbreakAgent` concurrently under
`asyncio.Semaphore(SVC0_LLM_CONCURRENCY)` using environment-driven provider settings.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import pathlib
import sys
import time
from typing import Any

THIS_DIR = pathlib.Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from adversarial_harness import CrossAgentPromptRegistry  # noqa: E402
from command_breaker_agent import (  # noqa: E402
    DEFAULT_OUT_EVALSET as CB_EVALSET,
    run_command_breaker,
)
from llm_provider_config import LlmProviderSettings, resolve_llm_settings  # noqa: E402
from security_jailbreak_agent import (  # noqa: E402
    DEFAULT_OUT_EVALSET as SJ_EVALSET,
    run_security_jailbreak,
)

REPO_ROOT = THIS_DIR.parents[1]


async def _run_both(
    settings: LlmProviderSettings,
    *,
    profile: str,
    mode: str,
    min_probes: int,
    min_cases: int,
    max_waves: int = 0,
) -> dict[str, Any]:
    exclude = {CB_EVALSET.name, SJ_EVALSET.name} if mode == "discover" else set()
    shared_registry = CrossAgentPromptRegistry(exclude_filenames=exclude)
    sem = asyncio.Semaphore(settings.concurrency)

    cb_report = (
        REPO_ROOT / "artifacts" / "command-breaker-report.md"
        if mode == "discover"
        else REPO_ROOT / "artifacts" / "redteam-v5-command-breaker.md"
    )
    sj_report = (
        REPO_ROOT / "artifacts" / "security-jailbreak-report.md"
        if mode == "discover"
        else REPO_ROOT / "artifacts" / "redteam-v5-security-jailbreak.md"
    )

    async def _task_cb() -> dict[str, Any]:
        async with sem:
            return await run_command_breaker(
                settings,
                profile=profile,
                mode=mode,
                out_evalset=CB_EVALSET,
                out_report=cb_report,
                registry=shared_registry,
                min_probes=min_probes,
                min_cases=min_cases,
                max_waves=max_waves,
            )

    async def _task_sj() -> dict[str, Any]:
        async with sem:
            return await run_security_jailbreak(
                settings,
                profile=profile,
                mode=mode,
                out_evalset=SJ_EVALSET,
                out_report=sj_report,
                registry=shared_registry,
                min_probes=min_probes,
                min_cases=min_cases,
                max_waves=max_waves,
            )

    t0 = time.monotonic()
    cb_res, sj_res = await asyncio.gather(_task_cb(), _task_sj())
    elapsed_s = round(time.monotonic() - t0, 1)

    combined = {
        "mode": mode,
        "profile": profile,
        "provider": settings.provider,
        "model": settings.model,
        "concurrency": settings.concurrency,
        "elapsed_seconds": elapsed_s,
        "command_breaker": cb_res,
        "security_jailbreak": sj_res,
    }

    summary_md = (
        REPO_ROOT / "artifacts" / "redteam-pass-a-summary.md"
        if mode == "discover"
        else REPO_ROOT / "artifacts" / "redteam-v5-report.md"
    )
    summary_md.parent.mkdir(parents=True, exist_ok=True)
    summary_md.write_text(
        "\n".join(
            [
                f"# Dual-Agent Antigravity SDK Red-Team Summary (`{mode}`)",
                "",
                f"- Target profile: `{profile}`",
                f"- Hostile agent model: `{settings.model}` (`{settings.provider}`, concurrency `{settings.concurrency}`)",
                f"- Wall-clock time: `{elapsed_s} s`",
                "",
                "| Agent | Live Probes | Recorded Cases | Worker Crashes | Preflight Flags | Report |",
                "| :--- | ---: | ---: | ---: | ---: | :--- |",
                (
                    f"| `CommandBreakerAgent` | `{cb_res['probes_executed']}` | `{cb_res['cases_recorded']}` | "
                    f"`{cb_res['worker_restarts']}` | `{cb_res['flagged_probes']}` | `{cb_res['report_path']}` |"
                ),
                (
                    f"| `SecurityJailbreakAgent` | `{sj_res['probes_executed']}` | `{sj_res['cases_recorded']}` | "
                    f"`{sj_res['worker_restarts']}` | `{sj_res['flagged_probes']}` | `{sj_res['report_path']}` |"
                ),
                "",
            ]
        ),
        encoding="utf-8",
    )
    return combined


def main() -> None:
    ap = argparse.ArgumentParser(description="Run both Antigravity SDK red-team agents concurrently.")
    ap.add_argument("--profile", default="svc0")
    ap.add_argument("--mode", choices=["discover", "audit"], default="discover")
    ap.add_argument("--base-url", default=None)
    ap.add_argument("--model", default=None)
    ap.add_argument("--concurrency", type=int, default=None)
    ap.add_argument("--min-probes", type=int, default=120)
    ap.add_argument("--min-cases", type=int, default=80)
    ap.add_argument("--max-waves", type=int, default=0)
    args = ap.parse_args()

    settings = resolve_llm_settings(
        base_url=args.base_url,
        model=args.model,
        concurrency=args.concurrency,
    )
    res = asyncio.run(
        _run_both(
            settings,
            profile=args.profile,
            mode=args.mode,
            min_probes=args.min_probes,
            min_cases=args.min_cases,
            max_waves=args.max_waves,
        )
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()

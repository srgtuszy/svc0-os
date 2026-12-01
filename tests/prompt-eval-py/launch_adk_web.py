#!/usr/bin/env python3
"""Stage and launch the Google ADK Browser Dev UI (`adk web`) for `svc0-os`.

Stages three clean selectable agents under `artifacts/adk-web/` so operators can
test model accuracy, inspect multi-step `FunctionCall` / `FunctionResponse` traces,
view live simulated Raspberry Pi 5 hardware state, and run all 10 `.evalset.json`
benchmark slices in a browser before flashing physical media:

  - `svc0`: Custom `svc0-110m-q8_0` (`118.3 MiB`) on Simulated Raspberry Pi 5 (`MockOs`)
  - `svc0_mixed`: Mixed `svc0-mixed` (`84.6 MiB` `Q8/Q4`) on Simulated Raspberry Pi 5 (`MockOs`)
  - `svc0_qemu_vm`: Live OpenSSH bridge (`127.0.0.1:2222`) to a booted QEMU VM or RPi 5
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import shutil
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
DATASETS_DIR = REPO_ROOT / "tests" / "prompt-eval" / "datasets"
DEFAULT_WORKSPACE = REPO_ROOT / "artifacts" / "adk-web"

AGENT_SPECS: list[dict[str, object]] = [
    {
        "app_name": "svc0",
        "description": "svc0-110m-q8_0 (118.3 MiB Q8_0) on Simulated Raspberry Pi 5 (BCM2712 + RP1)",
        "profile": "svc0",
        "backend": "stdio",
        "interactive_auto_approve": False,
        "all_slices": True,
    },
    {
        "app_name": "svc0_mixed",
        "description": "svc0-mixed (84.6 MiB Q8/Q4) on Simulated Raspberry Pi 5 (BCM2712 + RP1)",
        "profile": "svc0-mixed",
        "backend": "stdio",
        "interactive_auto_approve": False,
        "all_slices": True,
    },
    {
        "app_name": "svc0_qemu_vm",
        "description": "Live QEMU VM (`just boot` / `just boot-arm64`) or Raspberry Pi 5 over SSH",
        "profile": "svc0",
        "backend": "ssh",
        "interactive_auto_approve": False,
        "all_slices": False,
    },
]


def _write_agent_package(app_dir: pathlib.Path, spec: dict[str, object]) -> None:
    app_dir.mkdir(parents=True, exist_ok=True)
    (app_dir / "__init__.py").write_text("from . import agent\n\n__all__ = ['agent']\n", encoding="utf-8")
    agent_code = f"""from __future__ import annotations
import sys

PROMPT_EVAL_PY = {str(HERE)!r}
if PROMPT_EVAL_PY not in sys.path:
    sys.path.insert(0, PROMPT_EVAL_PY)

from svc0_agent.agent import Svc0AdkAgent

root_agent = Svc0AdkAgent(
    name={spec["app_name"]!r},
    description={spec["description"]!r},
    default_profile={spec["profile"]!r},
    default_backend={spec["backend"]!r},
    interactive_auto_approve={spec["interactive_auto_approve"]!r},
)
"""
    (app_dir / "agent.py").write_text(agent_code, encoding="utf-8")


def _stage_evalsets_for_app(
    app_dir: pathlib.Path,
    app_name: str,
    *,
    include_all_slices: bool,
    reset_playground: bool,
) -> int:
    count = 0
    for src_file in sorted(DATASETS_DIR.glob("*.evalset.json")):
        if not include_all_slices and "01_core_26_tools" not in src_file.name:
            continue
        data = json.loads(src_file.read_text(encoding="utf-8"))
        eval_set_id = data.get("eval_set_id") or src_file.name.removesuffix(".evalset.json")
        eval_set_id = "".join(ch if (ch.isalnum() or ch == "_") else "_" for ch in eval_set_id)
        data["eval_set_id"] = eval_set_id
        for case in data.get("eval_cases", []):
            si = case.get("session_input")
            if isinstance(si, dict):
                si["app_name"] = app_name
        dst = app_dir / f"{eval_set_id}.evalset.json"
        dst.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        count += 1

    playground_path = app_dir / "rpi5_playground.evalset.json"
    if reset_playground or not playground_path.exists():
        playground = {
            "eval_set_id": "rpi5_playground",
            "name": "Raspberry Pi 5 Interactive Playground",
            "description": "Save interactive browser test sessions here via 'Add current session to EvalSet'.",
            "creation_timestamp": 1764331200.0,
            "eval_cases": [],
        }
        playground_path.write_text(json.dumps(playground, indent=2) + "\n", encoding="utf-8")
    return count


def stage_adk_web_workspace(
    workspace_dir: pathlib.Path = DEFAULT_WORKSPACE,
    *,
    reset_playground: bool = False,
) -> pathlib.Path:
    workspace_dir.mkdir(parents=True, exist_ok=True)
    expected_apps = {str(s["app_name"]) for s in AGENT_SPECS}
    for child in workspace_dir.iterdir():
        if child.is_dir() and child.name not in expected_apps and not child.name.startswith("."):
            shutil.rmtree(child)

    for spec in AGENT_SPECS:
        app_name = str(spec["app_name"])
        app_dir = workspace_dir / app_name
        _write_agent_package(app_dir, spec)
        _stage_evalsets_for_app(
            app_dir,
            app_name,
            include_all_slices=bool(spec["all_slices"]),
            reset_playground=reset_playground,
        )
    return workspace_dir


def main() -> None:
    ap = argparse.ArgumentParser(description="Launch Google ADK Browser UI (`adk web`) for svc0-os.")
    ap.add_argument("--workspace", type=pathlib.Path, default=DEFAULT_WORKSPACE)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--reset", action="store_true", help="Reset rpi5_playground.evalset.json too")
    ap.add_argument("--stage-only", action="store_true", help="Stage workspace and exit without starting HTTP server")
    ap.add_argument(
        "--export-playground",
        type=pathlib.Path,
        default=None,
        help="Copy svc0/rpi5_playground.evalset.json to the given path and exit",
    )
    args = ap.parse_args()

    ws = stage_adk_web_workspace(args.workspace, reset_playground=args.reset)
    if args.export_playground is not None:
        src = ws / "svc0" / "rpi5_playground.evalset.json"
        args.export_playground.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, args.export_playground)
        print(f"[adk-web] Exported {src} -> {args.export_playground}")
        return

    print(f"[adk-web] Staged 3 agents (`svc0`, `svc0_mixed`, `svc0_qemu_vm`) + 10 golden slices in {ws}")
    if args.stage_only:
        return

    print(f"[adk-web] Open http://{args.host}:{args.port} in your browser (Chat, Trace, State, and Eval tabs).")
    print("[adk-web] Tip: Type `!world list`, `!world crashed_svcs`, `!world rpi5_iot`, or `!auto on` in Chat.")

    adk_bin = pathlib.Path(sys.executable).parent / "adk"
    cmd = [
        str(adk_bin) if adk_bin.exists() else "adk",
        "web",
        "--host",
        args.host,
        "--port",
        str(args.port),
        "--allow_origins",
        r"regex:https?://.*",
        str(ws),
    ]
    env = os.environ.copy()
    existing_py = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{HERE}:{existing_py}" if existing_py else str(HERE)
    devnull_fd = os.open(os.devnull, os.O_RDONLY)
    os.dup2(devnull_fd, 0)
    os.close(devnull_fd)
    os.execvpe(cmd[0], cmd, env)


if __name__ == "__main__":
    main()

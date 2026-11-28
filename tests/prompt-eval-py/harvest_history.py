#!/usr/bin/env python3
"""Convert `svc0# !history` UART/SSH transcripts from Raspberry Pi 5 into ADK `.evalset.json` cases.

Implements Google Genkit / ADK's production-to-golden-dataset feedback loop: when an operator
observes a misrouted prompt on Raspberry Pi 5, dumping `!history` into this script generates a
schema-valid ADK `EvalSet` regression test ready to append to `tests/prompt-eval/datasets/`.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import time
from typing import Any

from google.adk.evaluation.eval_set import EvalSet

LINE_RE = re.compile(r"^\s*\d+\.\s*\[(user|tool_call|tool_result|assistant)\]\s*(.*)$")


def parse_history_transcript(text: str, case_id: str = "harvested_rpi5_session") -> dict[str, Any]:
    entries: list[tuple[str, str]] = []
    for raw_line in text.splitlines():
        m = LINE_RE.match(raw_line)
        if m:
            entries.append((m.group(1), m.group(2).strip()))

    conversation: list[dict[str, Any]] = []
    cur_user: str | None = None
    cur_tools: list[dict[str, Any]] = []
    cur_reply: str = ""

    def flush_turn() -> None:
        nonlocal cur_user, cur_tools, cur_reply
        if cur_user is None:
            return
        idx = len(conversation) + 1
        conversation.append(
            {
                "invocation_id": f"{case_id}_t{idx}",
                "user_content": {"role": "user", "parts": [{"text": cur_user}]},
                "final_response": {"role": "model", "parts": [{"text": cur_reply or "Done."}]},
                "intermediate_data": {
                    "tool_uses": cur_tools,
                    "tool_responses": [],
                    "intermediate_responses": [],
                },
                "creation_timestamp": round(time.time(), 1),
            }
        )
        cur_user = None
        cur_tools = []
        cur_reply = ""

    for role, content in entries:
        if role == "user":
            flush_turn()
            cur_user = content
        elif role == "tool_call":
            try:
                parsed = json.loads(content)
                if parsed.get("action") == "tool" and isinstance(parsed.get("tool"), dict):
                    parsed = dict(parsed["tool"])
                t_name = parsed.pop("tool", "")
                clean_args = {k: v for k, v in parsed.items() if v is not None}
                if t_name:
                    cur_tools.append({"name": t_name, "args": clean_args})
            except json.JSONDecodeError:
                pass
        elif role == "assistant":
            cur_reply = content

    flush_turn()

    payload = {
        "eval_set_id": f"{case_id}_set",
        "name": f"Harvested svc0-os Session ({case_id})",
        "description": "Imported from live svc0# !history output.",
        "creation_timestamp": round(time.time(), 1),
        "eval_cases": [
            {
                "eval_id": case_id,
                "conversation": conversation,
                "session_input": {
                    "app_name": "svc0_agent",
                    "user_id": "rpi5_operator",
                    "state": {
                        "svc0": {
                            "slice": "harvested_production",
                            "match_type": "EXACT",
                            "router_supported": True,
                            "auto_approve": True,
                        }
                    },
                },
                "creation_timestamp": round(time.time(), 1),
            }
        ],
    }
    EvalSet.model_validate(payload)
    return payload


def main() -> None:
    ap = argparse.ArgumentParser(description="Convert svc0# !history output to ADK .evalset.json")
    ap.add_argument("input_file", type=pathlib.Path, help="Text file containing `!history` output")
    ap.add_argument("--case-id", default="harvested_rpi5_case")
    ap.add_argument("--out", type=pathlib.Path, default=None)
    args = ap.parse_args()

    raw = args.input_file.read_text(encoding="utf-8")
    evalset = parse_history_transcript(raw, args.case_id)
    rendered = json.dumps(evalset, indent=2) + "\n"
    if args.out:
        args.out.write_text(rendered, encoding="utf-8")
        print(f"Wrote validated ADK EvalSet ({len(evalset['eval_cases'][0]['conversation'])} turns) to {args.out}")
    else:
        print(rendered)


if __name__ == "__main__":
    main()

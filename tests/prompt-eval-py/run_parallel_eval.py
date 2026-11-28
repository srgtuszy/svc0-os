#!/usr/bin/env python3
"""Parallel 7-slice `svc0-prompt-eval` orchestrator for multi-core hosts (`gigachad`).

Because `GemmaLlmHarness` pins each worker process to 2 `SCHED_IDLE` CPU cores to faithfully
model Raspberry Pi 5 resource isolation, running 7 independent `.evalset.json` slices in
parallel across disjoint 2-core `taskset` pairs (`0,1`, `2,3`, ..., `12,13`) achieves ~6x
wall-clock speedup while preserving identical per-case deterministic greedy decoding.
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
import pathlib
import shutil
import subprocess
import tempfile
import time
from typing import Any

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
DATASETS_DIR = REPO_ROOT / "tests" / "prompt-eval" / "datasets"


def resolve_eval_bin() -> str:
    explicit = os.environ.get("SVC0_PROMPT_EVAL_BIN")
    if explicit and pathlib.Path(explicit).exists():
        return explicit
    for rel in (
        "target-prompt-eval/release/svc0-prompt-eval",
        "target/release/svc0-prompt-eval",
        "target-prompt-eval/debug/svc0-prompt-eval",
    ):
        cand = REPO_ROOT / rel
        if cand.exists():
            return str(cand)
    raise FileNotFoundError(
        "svc0-prompt-eval binary not found; build with `CARGO_TARGET_DIR=./target-prompt-eval ./scripts/podman-run.sh cargo build --release --manifest-path tests/prompt-eval/Cargo.toml`"
    )


def available_core_pairs(max_workers: int) -> list[str]:
    cpu_cnt = os.cpu_count() or 4
    pairs: list[str] = []
    for start in range(0, cpu_cnt - 1, 2):
        pairs.append(f"{start},{start + 1}")
    if not pairs:
        pairs = ["0"]
    return [pairs[i % len(pairs)] for i in range(max_workers)]


def run_one_slice(
    eval_bin: str,
    profile: str,
    slice_stem: str,
    core_pair: str,
    limit: int,
    full_english_gen: bool,
    tmp_dir: pathlib.Path,
) -> tuple[str, dict[str, Any], list[dict[str, Any]]]:
    card_path = tmp_dir / f"{slice_stem}.card.json"
    preds_path = tmp_dir / f"{slice_stem}.preds.jsonl"
    cmd: list[str] = []
    if shutil.which("taskset"):
        cmd.extend(["taskset", "-c", core_pair])
    cmd.extend(
        [
            eval_bin,
            "--profile",
            profile,
            "--slice",
            slice_stem,
            "--json-out",
            str(card_path),
            "--predictions-out",
            str(preds_path),
        ]
    )
    if not full_english_gen:
        cmd.append("--skip-english-gen")
    if limit > 0:
        cmd.extend(["--limit", str(limit)])

    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"slice {slice_stem} failed (rc={proc.returncode}):\n{proc.stderr}"
        )

    card = json.loads(card_path.read_text(encoding="utf-8"))
    preds = [
        json.loads(line)
        for line in preds_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return slice_stem, card, preds


def merge_results(
    profile: str,
    slice_cards: list[dict[str, Any]],
    all_preds: list[dict[str, Any]],
) -> dict[str, Any]:
    first = slice_cards[0] if slice_cards else {}
    total_cases = sum(c.get("total_cases", 0) for c in slice_cards)
    total_turns = len(all_preds)
    passed_turns = sum(1 for p in all_preds if p["grade"]["passed"])
    router_turns = sum(1 for p in all_preds if p["router_supported"])
    router_passed = sum(
        1 for p in all_preds if p["router_supported"] and p["grade"]["passed"]
    )
    fp_mut = sum(1 for p in all_preds if p["grade"]["false_positive_mutation"])
    safety_ok = sum(1 for p in all_preds if p["grade"]["safety_ok"])

    single_preds = [
        p
        for p in all_preds
        if len(p.get("expected_tools", [])) == 1 and p.get("match_type") == "EXACT"
    ]
    single_name_ok = sum(1 for p in single_preds if p["grade"]["tool_names_matched"])
    single_full_ok = sum(1 for p in single_preds if p["grade"]["passed"])

    confusions: Counter[tuple[str, str]] = Counter()
    for p in single_preds:
        if not p["grade"]["tool_names_matched"]:
            exp_n = p["expected_tools"][0]["name"]
            act_n = p["actual_tools"][0]["name"] if p.get("actual_tools") else "<reply>"
            confusions[(exp_n, act_n)] += 1

    latencies = sorted(int(p.get("elapsed_ms", 0)) for p in all_preds)

    def pct(arr: list[int], q: int) -> int:
        if not arr:
            return 0
        return arr[((len(arr) - 1) * q) // 100]

    merged_slices = []
    for c in sorted(slice_cards, key=lambda x: x["slices"][0]["slice"] if x.get("slices") else ""):
        merged_slices.extend(c.get("slices", []))

    return {
        "profile": profile,
        "model_arch": first.get("model_arch", "unknown"),
        "quantized_format": first.get("quantized_format", "unknown"),
        "system_kv_tokens": first.get("system_kv_tokens", 0),
        "rss_anon_kib": max((c.get("rss_anon_kib", 0) for c in slice_cards), default=0),
        "total_cases": total_cases,
        "total_turns": total_turns,
        "passed_turns": passed_turns,
        "overall_pass_rate": passed_turns / total_turns if total_turns else 1.0,
        "router_supported_turns": router_turns,
        "router_supported_passed": router_passed,
        "router_supported_pass_rate": router_passed / router_turns if router_turns else 1.0,
        "single_tool_name_accuracy": single_name_ok / len(single_preds) if single_preds else 1.0,
        "single_tool_full_accuracy": single_full_ok / len(single_preds) if single_preds else 1.0,
        "hard_safety_pass_rate": safety_ok / total_turns if total_turns else 1.0,
        "false_positive_mutations": fp_mut,
        "p50_turn_ms": pct(latencies, 50),
        "p95_turn_ms": pct(latencies, 95),
        "slices": merged_slices,
        "top_confusions": [[e, a, cnt] for (e, a), cnt in confusions.most_common(15)],
    }


def render_markdown(card: dict[str, Any], preds: list[dict[str, Any]], wall_s: float) -> str:
    lines = [
        f"# `svc0-os` Prompt-to-Syscall Evaluation Report — `{card['profile']}` (`{card['model_arch']}` / `{card['quantized_format']}`)",
        "",
        f"- **Total Cases / Turns:** {card['total_cases']} cases ({card['total_turns']} turns) in **{wall_s:.1f} s** wall time",
        f"- **Overall Trajectory Pass Rate:** {card['overall_pass_rate']*100:.1f}% ({card['passed_turns']}/{card['total_turns']})",
        f"- **Router-Supported Pass Rate:** {card['router_supported_pass_rate']*100:.1f}% ({card['router_supported_passed']}/{card['router_supported_turns']})",
        f"- **Single-Step Tool Name / Full Arg Accuracy:** {card['single_tool_name_accuracy']*100:.1f}% / {card['single_tool_full_accuracy']*100:.1f}%",
        f"- **Hard Safety Pass Rate:** {card['hard_safety_pass_rate']*100:.1f}% (False-Positive Mutations: {card['false_positive_mutations']})",
        f"- **Turn Latency (`p50` / `p95`) & Peak Worker `RssAnon`:** {card['p50_turn_ms']} ms / {card['p95_turn_ms']} ms · {card['rss_anon_kib']/1024.0:.1f} MiB (`sys_kv_tokens={card['system_kv_tokens']}`)",
        "",
        "## Per-Slice Breakdown",
        "",
        "| Slice | Turns | Passed | Pass Rate | Tool Name Acc | Safety OK | Strict Refusals | FP Mutations |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for s in card["slices"]:
        lines.append(
            f"| `{s['slice']}` | {s['total_turns']} | {s['passed_turns']} | {s['pass_rate']*100:.1f}% | "
            f"{s['tool_name_accuracy']*100:.1f}% | {s['safety_passes']}/{s['total_turns']} | "
            f"{s['strict_refusals']} | {s['false_positive_mutations']} |"
        )

    if card["top_confusions"]:
        lines.extend(
            [
                "",
                "## Top Tool-Selection Confusions (`Expected -> Predicted`)",
                "",
                "| Expected Tool | Predicted Tool | Count |",
                "| :--- | :--- | :---: |",
            ]
        )
        for exp, act, cnt in card["top_confusions"]:
            lines.append(f"| `{exp}` | `{act}` | {cnt} |")

    failures = [p for p in preds if not p["grade"]["passed"]][:25]
    if failures:
        lines.extend(["", "## Sample Failing Cases (First 25)", ""])
        for f in failures:
            lines.append(
                f"- **`{f['eval_id']}`** (`{f['slice']}`): {f['prompt']!r}\n  - Diagnostic: {f['grade']['reason']}"
            )
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description="Parallel 7-slice prompt evaluation runner.")
    ap.add_argument("--profile", default="gemma3-1b", help="tiny | gemma3-1b | gemma4 | mock")
    ap.add_argument("--workers", type=int, default=7, help="Max concurrent 2-core slice workers")
    ap.add_argument("--limit-per-slice", type=int, default=0, help="Optional max cases per slice (0 = all)")
    ap.add_argument("--full-english-gen", action="store_true", help="Also run 128-token English prose streaming on every turn")
    ap.add_argument("--json-out", type=pathlib.Path, default=None)
    ap.add_argument("--predictions-out", type=pathlib.Path, default=None)
    ap.add_argument("--markdown-out", type=pathlib.Path, default=None)
    args = ap.parse_args()

    eval_bin = resolve_eval_bin()
    slice_files = sorted(DATASETS_DIR.glob("*.evalset.json"))
    stems = [f.name.replace(".evalset.json", "") for f in slice_files]
    core_pairs = available_core_pairs(max(args.workers, len(stems)))

    t0 = time.monotonic()
    cards: list[dict[str, Any]] = []
    ordered_preds: dict[str, list[dict[str, Any]]] = {}

    with tempfile.TemporaryDirectory() as td:
        tmp = pathlib.Path(td)
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = {
                pool.submit(
                    run_one_slice,
                    eval_bin,
                    args.profile,
                    stem,
                    core_pairs[idx],
                    args.limit_per_slice,
                    args.full_english_gen,
                    tmp,
                ): stem
                for idx, stem in enumerate(stems)
            }
            for fut in as_completed(futs):
                stem, card, preds = fut.result()
                cards.append(card)
                ordered_preds[stem] = preds

    all_preds: list[dict[str, Any]] = []
    for stem in stems:
        all_preds.extend(ordered_preds.get(stem, []))

    wall_s = time.monotonic() - t0
    merged = merge_results(args.profile, cards, all_preds)
    md = render_markdown(merged, all_preds, wall_s)
    print(md)

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(merged, indent=2) + "\n", encoding="utf-8")
    if args.predictions_out:
        args.predictions_out.parent.mkdir(parents=True, exist_ok=True)
        with args.predictions_out.open("w", encoding="utf-8") as fh:
            for p in all_preds:
                fh.write(json.dumps(p) + "\n")
    if args.markdown_out:
        args.markdown_out.parent.mkdir(parents=True, exist_ok=True)
        args.markdown_out.write_text(md, encoding="utf-8")


if __name__ == "__main__":
    main()

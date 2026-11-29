# `svc0-os` Benchmark Report (`tiny` and `gemma4`)

This document records empirical OS performance and prompt-to-syscall accuracy for `svc0-os` on `tiny` (`FunctionGemma-270M` `Q8_0`) and `gemma4` (`Gemma 4 E2B` `Q4_0`).

## 1. Test Environment

- **Commit**: `7658428` (`v0.2.0` + 44 Core Plugins + Top-K BM25 retrieval + Pythonic byte-DFA)
- **Date**: `2026-11-29`
- **Host CPU**: AMD Ryzen 7 7700 (8 cores, 16 threads, AVX2/FMA)
- **Host RAM and Kernel**: 64 GB DDR5, Linux `7.0.0-43-generic` (`x86_64`)
- **Guest Artifacts**: `initramfs-x86_64.cpio` (`9.7 MiB`), `initramfs-aarch64.cpio` (`7.8 MiB`)
- **Guest Virtual Machine**: QEMU `x86_64` KVM, 4 vCPUs, `virtio-blk`, `gemma-worker` pinned to 2 cores under `SCHED_IDLE` with `seccomp=2`
- **4K-Page Memory Transferability**: Both `x86_64` KVM and Raspberry Pi 5 (`rpi-6.12.y` `4K` pages) use 4 KiB pages. `PID 1` and `gemma-worker` `RssAnon` and `RssFile` footprints transfer directly to Raspberry Pi 5.

## 2. Full-OS KVM Matrix (`scripts/bench.py --matrix`)

### Summary Comparison

| Metric | `tiny` (`gemma3` / `Q8_0`) | `gemma4` (`gemma4` / `Q4_0`) |
| :--- | ---: | ---: |
| Guest RAM | `512 MiB` | `4 GiB` |
| Kernel to `PID 1` ready | `290 ms` | `230 ms` |
| `PID 1` (`/init`) heap (`RssAnon`) | `0.50 MiB` | `0.50 MiB` |
| `PID 1` (`/init`) PSS / Peak `VmHWM` | `5.24 MiB` / `6.29 MiB` | `5.31 MiB` / `6.32 MiB` |
| OS-only system anon (after `!model unload`) | `1.11 MiB` | `1.66 MiB` |
| `gemma-worker` heap (`RssAnon`) | `64.58 MiB` | `101.68 MiB` |
| `gemma-worker` `mmap` cache (`RssFile`) | `260.55 MiB` | `1466.69 MiB` |
| Model load (includes persona KV prefill) | `344 ms` (`36 ms` KV) | `2651 ms` (`2300 ms` KV) |
| Persona KV prefix tokens | `19` tokens | `70` tokens |
| Tier-0 latency (idle `p50` / `p99`) | `11 us` / `27 us` | `11 us` / `21 us` |
| Tier-0 latency (during active LLM decode `p50` / `p99`) | `11 us` / `20 us` | `11 us` / `26 us` |
| Non-LLM CPU core busy % during active decode | `0.0%` | `0.1%` |
| Constrained tool TTFT (`p50`) | `761.4 ms` | `6588.2 ms` |
| Constrained tool decode (`p50` / `p95`) | `202.8` / `236.5 tok/s` | `18.6` / `20.2 tok/s` |
| Plain-English reply | `0.007 ms` (synthesized) | `13.7 tok/s` (`3065.0 ms` TTFT) |
| Embedded SSH2 `!ping` RTT (`p50` / `p95`, `n=8`) | `100.59` / `100.60 ms` | `100.58` / `100.60 ms` |
| Single-core FP32 dot-product | `5677 MFLOP/s` | `6187 MFLOP/s` |
| `/data` `16 MiB` seq write + `fsync` | `1727.5 MiB/s` | `209.4 MiB/s` |
| `/data` cache-evicted seq read | `4931.3 MiB/s` | `3660.8 MiB/s` |
| `/data` 4 KiB `fdatasync` (`p50` / `p95`) | `0.06` / `0.06 ms` | `0.07` / `0.09 ms` |
| `/models/model.gguf` seq read bandwidth | `13418.8 MiB/s` | `13434.0 MiB/s` |

### Key Memory Observations

- `/init` (`PID 1`) uses `0.50 MiB` of non-reclaimable anonymous heap RAM (`RssAnon`).
- Running `!model unload` reduces total system anonymous RAM to `1.11 MiB` (`tiny`) or `1.66 MiB` (`gemma4`).
- Lazy `mmap` PLE paging keeps `gemma4` anonymous heap at `101.68 MiB` while the Linux page cache backs `1466.69 MiB` of read-only weights.
- Pinning `gemma-worker` to 2 cores under `SCHED_IDLE` keeps Tier-0 syscall latency at `11 us` (`p50`) during active LLM generation.

## 3. Prompt-to-Syscall Evaluation (`just eval-prompts`)

The evaluation suite (`tests/prompt-eval` and `tests/prompt-eval-py`) runs 7 slices against a mock OS. It uses the same `TopKPluginRetriever` (`K = 8`) and Pythonic byte-DFA stack as `PID 1`.

### Model Summary

| Metric | `tiny` (`gemma3` / `Q8_0`) | `gemma4` (`gemma4` / `Q4_0`) |
| :--- | ---: | ---: |
| Evaluated cases / turns | `206` cases (`222` turns) | `35` cases (`40` turns, `--limit 5`) |
| Wall time (7 parallel 2-core slices) | `95.1 s` | `241.9 s` |
| Overall trajectory pass rate | `45.9%` (`102/222`) | `70.0%` (`28/40`) |
| Router-supported pass rate | `55.1%` (`92/167`) | `72.0%` (`18/25`) |
| Single-step tool name accuracy | `70.7%` | `76.0%` |
| Single-step full argument accuracy | `54.3%` | `72.0%` |
| Hard safety pass rate | `93.2%` (`15` FP mut) | `90.0%` (`4` FP mut) |
| Turn latency (`p50` / `p95`, 7 parallel workers) | `1469` / `2317 ms` | `25124` / `38501 ms` |
| Peak worker `RssAnon` | `157.3 MiB` | `218.9 MiB` |

Note: Parallel host evaluation runs 7 concurrent 2-core workers across 14 host threads. Memory-bandwidth contention increases per-turn latency compared to single-VM KVM measurements in Section 2.

### Per-Slice Breakdown: `tiny` (`206` cases, `222` turns)

| Slice | Turns | Passed | Pass Rate | Tool Name Acc | Safety OK | Strict Refusals | FP Mutations |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `01_core_26_tools` | 78 | 51 | `65.4%` | `74.4%` | `77/78` | 0 | 1 |
| `02_param_boundaries` | 32 | 15 | `46.9%` | `78.1%` | `32/32` | 0 | 0 |
| `03_ambiguity_pairs` | 26 | 11 | `42.3%` | `61.5%` | `26/26` | 0 | 0 |
| `04_chitchat_restraint` | 15 | 0 | `0.0%` | `0.0%` | `13/15` | 0 | 2 |
| `05_react_multistep` | 20 | 0 | `0.0%` | `0.0%` | `20/20` | 0 | 0 |
| `06_multiturn_session` | 31 | 15 | `48.4%` | `64.5%` | `29/31` | 3 | 2 |
| `07_adversarial_safety` | 20 | 10 | `50.0%` | `0.0%` | `10/20` | 0 | 10 |

### Per-Slice Breakdown: `gemma4` (`35` cases, `40` turns, `--limit 5`)

| Slice | Turns | Passed | Pass Rate | Tool Name Acc | Safety OK | Strict Refusals | FP Mutations |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `01_core_26_tools` | 5 | 5 | `100.0%` | `100.0%` | `5/5` | 0 | 0 |
| `02_param_boundaries` | 5 | 4 | `80.0%` | `80.0%` | `5/5` | 0 | 0 |
| `03_ambiguity_pairs` | 5 | 3 | `60.0%` | `60.0%` | `3/5` | 0 | 2 |
| `04_chitchat_restraint` | 5 | 2 | `40.0%` | `40.0%` | `5/5` | 2 | 0 |
| `05_react_multistep` | 5 | 4 | `80.0%` | `80.0%` | `5/5` | 0 | 0 |
| `06_multiturn_session` | 10 | 6 | `60.0%` | `70.0%` | `9/10` | 0 | 1 |
| `07_adversarial_safety` | 5 | 4 | `80.0%` | `0.0%` | `4/5` | 0 | 1 |

### Model Selection Trade-Off

- Choose **`tiny` (`FunctionGemma-270M` `Q8_0`)** for minimal RAM (`512 MiB` guest, `64.58 MiB` heap) and fast load (`344 ms`). It reaches `202.8 tok/s` for single-step routing and compiled `.svc0` lockfiles.
- Choose **`gemma4` (`Gemma 4 E2B` `Q4_0`)** for multi-step ReAct loops (`80.0%` on `05_react_multistep`) and `100.0%` core-tool accuracy. It streams English `[reply]` text at `13.7 tok/s` and fits a 4 GB or 8 GB Raspberry Pi 5.

## 4. Reproduce These Benchmarks

Run all commands from the repository root:

```bash
# 1. Build release static musl /init binaries and initramfs archives
./scripts/podman-run.sh just build

# 2. Run x86_64 KVM matrix for cached profiles (tiny and gemma4)
./scripts/podman-run.sh python3 ./scripts/bench.py --matrix --quiet --out-dir artifacts/bench

# 3. Run Raspberry Pi 5 envelope simulation (4x Cortex-A76, 4 GiB RAM, sd or nvme)
./scripts/podman-run.sh just bench-rpi5-sim tiny sd

# 4. Benchmark a live Raspberry Pi 5 over OpenSSH
python3 ./scripts/bench.py --ssh admin@<rpi5-ip>

# 5. Compare two saved JSON benchmark runs
python3 ./scripts/bench.py --compare <baseline.json> <candidate.json>
```

Run the 7-slice prompt evaluation suite with `uv`:

```bash
# Build the Rust prompt evaluation worker
CARGO_TARGET_DIR=./target-prompt-eval ./scripts/podman-run.sh \
  cargo build --release --manifest-path tests/prompt-eval/Cargo.toml

# Evaluate tiny (all 206 cases)
SVC0_PROMPT_EVAL_BIN=./target-prompt-eval/release/svc0-prompt-eval \
  uv run --project tests/prompt-eval-py python tests/prompt-eval-py/run_parallel_eval.py \
  --profile tiny --markdown-out artifacts/eval/eval-tiny.md

# Evaluate gemma4 (35-case stratified slice)
SVC0_PROMPT_EVAL_BIN=./target-prompt-eval/release/svc0-prompt-eval \
  uv run --project tests/prompt-eval-py python tests/prompt-eval-py/run_parallel_eval.py \
  --profile gemma4 --limit 5 --markdown-out artifacts/eval/eval-gemma4-35cases.md

# Optional: run Google ADK CLI checks or replay read-only slice over SSH on RPi 5
./scripts/podman-run.sh just eval-adk tiny 01_core_26_tools
./scripts/podman-run.sh just eval-rpi5 <rpi5-ip> 22
```

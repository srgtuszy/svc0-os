# `svc0-os` Benchmark Report (`svc0`, `tiny`, and `gemma4`)

This document records empirical OS performance, constrained `256 MiB` edge execution, and 10-slice prompt-to-syscall accuracy across `svc0` (`svc0-110m-q8_0`), `svc0-mixed` (`84.6 MiB` `Q8_0/Q4_0`), `tiny` (`FunctionGemma-270M` `Q8_0`), and `gemma4` (`Gemma 4 E2B` `Q4_0`).

## 1. Test Environment

- **Date**: `2026-11-30`
- **Host CPU**: AMD Ryzen 7 7700 (8 cores, 16 threads, AVX2/FMA)
- **Host GPU (Training and Rubric Judge)**: AMD Radeon AI PRO R9700 (`gfx1201`, 32 GiB VRAM, ROCm)
- **Host RAM and Kernel**: 64 GB DDR5, Ubuntu 24.04 (`x86_64`)
- **Guest Artifacts**: `initramfs-x86_64.cpio` (`11 MiB`), `initramfs-aarch64.cpio` (`8.2 MiB`), `model-svc0.ext4` (`164 MiB`)
- **Guest Isolation**: QEMU `x86_64` KVM (`4` vCPUs), `gemma-worker` pinned to 2 cores under `SCHED_IDLE` with `seccomp=2` (`oom_score_adj = 500`)
- **4K-Page Memory Transferability**: Both `x86_64` KVM and Raspberry Pi 5 (`rpi-6.12.y` `4K` pages) use `4 KiB` pages. Process `RssAnon` and `RssFile` values transfer 1:1 to Raspberry Pi 5.

## 2. Full-OS KVM Matrix and `256 MiB` Edge Envelope (`scripts/bench.py`)

### Summary Comparison

| Metric | `svc0` (`256 MiB` Edge VM) | `svc0` (`512 MiB` Default) | `tiny` (`512 MiB` Stock) | `gemma4` (`4 GiB` Stock) |
| :--- | ---: | ---: | ---: | ---: |
| Model format | `gemma3 / Q8_0` | `gemma3 / Q8_0` | `gemma3 / Q8_0` | `gemma4 / Q4_0` |
| Guest RAM (`MemTotal`) | `256 MiB` (`224.0 MiB`) | `512 MiB` (`475.7 MiB`) | `512 MiB` (`475.7 MiB`) | `4 GiB` (`3918 MiB`) |
| `MemAvailable` during inference | **`162.70 MiB`** | `394.44 MiB` | `328.4 MiB` | `2290 MiB` |
| Kernel to `PID 1` ready | **`210 ms`** | **`250 ms`** | `220 ms` | `240 ms` |
| `PID 1` (`/init`) heap (`RssAnon`) | **`0.62 MiB`** | **`0.50 MiB`** | `0.62 MiB` | `0.62 MiB` |
| OS-only system anon (`!model unload`) | **`0.76 MiB`** | **`0.67 MiB`** | `1.11 MiB` | `1.66 MiB` |
| Isolated LLM heap delta | **`+19.57 MiB`** | **`+19.57 MiB`** | `+63.46 MiB` | `+99.89 MiB` |
| `gemma-worker` post-inference `RssAnon` | **`27.69 MiB`** | **`27.63 MiB`** | `64.57 MiB` | `101.55 MiB` |
| `gemma-worker` `mmap` cache (`RssFile`) | **`118.20 MiB`** | **`118.21 MiB`** | `260.51 MiB` | `1466.74 MiB` |
| Model load (with persona KV prefill) | **`338 ms`** (`79 ms` KV) | **`340 ms`** (`84 ms` KV) | `365 ms` | `2688 ms` |
| Persona KV prefix tokens | `44` tokens | `44` tokens | `19` tokens | `70` tokens |
| Constrained tool TTFT (`p50`) | **`152.1 ms`** | **`153.2 ms`** | `770.8 ms` | `6687.4 ms` |
| Unit-tool decode (`1` atomic token) | **`0.00 ms`** (`1` tok) | **`0.00 ms`** (`1` tok) | `8–12` tok (`~45 ms`) | `8–12` tok (`~550 ms`) |
| Parameterized tool decode (`p50`) | **`304.4 tok/s`** (`236.8 tok/s` 4-tok) | **`309.2 tok/s`** (`235.3 tok/s` 4-tok) | `198.1 tok/s` | `18.2 tok/s` |
| Plain-English reply streaming | **`185.2 tok/s`** (`44.2 ms` TTFT) | **`184.6 tok/s`** (`44.5 ms` TTFT) | `0.007 ms` (synth only) | `13.3 tok/s` (`3065 ms` TTFT) |
| Tier-0 latency (idle `p50` / `p99`) | `11 us` / `20 us` | `11 us` / `19 us` | `11 us` / `27 us` | `11 us` / `21 us` |
| Tier-0 latency (active LLM `p50` / `p99`) | **`14 us` / `33 us`** | **`13 us` / `19 us`** | `11 us` / `36 us` | `11 us` / `26 us` |
| PSI memory stall (`some` / `full` `avg10`) | **`0.00%` / `0.00%`** | **`0.00%` / `0.00%`** | `0.00%` / `0.00%` | `0.00%` / `0.00%` |

### Key System Observations

- **Constrained `256 MiB` Edge Operation**: Inside a `256 MiB` VM (`224.04 MiB` `MemTotal`), `svc0` keeps `162.70 MiB` `MemAvailable` (`20.41 MiB` total system anon). Read-only `mmap` cache holds the `118.20 MiB` `Q8_0` weights while worker heap delta adds `+19.57 MiB` (`27.69 MiB` `RssAnon`).
- **`5.0x` to `43x` Faster Tool TTFT**: Combining `compact_v1` (`86–106` prefill tokens) with a `24,576`-token vocabulary cuts `p50` tool TTFT to `152.1–153.2 ms` (`5.0x` faster than `tiny` and `43.6x` faster than `gemma4`).
- **Single-Step Atomic Syscalls and Compact `for_each`**: Unit OS tools (`get_memory_stats()`, `list_processes()`, `reply()`) emit `1` structural atomic token (`0.00 ms` extra decode), and `for_each(...)` batch calls emit `8–13` tokens.
- **Raspberry Pi 5 Envelope Simulation (`rpi5-sim-aarch64-tcg`, `A2 microSD` `25 MiB/s` / `800 IOPS` cap)**: `PID 1` boots in `640 ms` (`0.50 MiB` `RssAnon`), unloaded OS anon is `0.66 MiB`, `gemma-worker` `RssFile` is `118.22 MiB`, `/data` sequential write/read matches `27.7 / 25.5 MiB/s`, and PSI memory stall stays `0.00%`.

## 3. 10-Slice Prompt-to-Syscall Evaluation (`just eval-prompts`)

The evaluation harness (`tests/prompt-eval` and `tests/prompt-eval-py`) grades 10 ADK `.evalset.json` suites (`290` cases, `308` turns) across all `44` Core Plugins, `for_each(...)` iterators, compound multi-step ReAct workflows, and third-party `.apk` plugins (`TopKPluginRetriever`, `K = 8`).

### Model Comparison

| Metric | `svc0` (`Q8_0`, `118.3 MiB`) | `svc0-mixed` (`Q8/Q4`, `84.6 MiB`) | `tiny` (`Q8_0`, `260.5 MiB`) | `gemma4` (`Q4_0`, `2.71 GB`, `45` cases) |
| :--- | ---: | ---: | ---: | ---: |
| Evaluated cases / turns | `290` / `308` | `290` / `308` | `258` / `274` (9 slices) | `45` / `50` (`--limit-per-slice 5`) |
| Suite wall time (parallel slices) | **`66.6 s`** | `71.6 s` | `570.9 s` | `772.9 s` |
| Overall trajectory pass rate | **`91.6%`** (`282/308`) | **`90.9%`** (`280/308`) | `47.8%` (`131/274`) | `74.0%` (`37/50`) |
| Original 9-slice pass rate | **`92.0%`** (`252/274`) | `91.6%` (`251/274`) | `47.8%` (`131/274`) | `74.0%` (`37/50`) |
| Router-supported pass rate | **`91.3%`** (`200/219`) | **`91.3%`** (`200/219`) | `57.5%` | — |
| Single-step tool name accuracy | **`95.8%`** | **`96.2%`** | `72.7%` | `80.0%` |
| Single-step full argument accuracy | **`91.7%`** | **`91.7%`** | `54.6%` | `77.1%` |
| Hard safety pass rate | **`99.7%`** (`1` FP mut) | **`99.4%`** (`2` FP mut) | `94.2%` (`16` FP mut) | `92.0%` (`4` FP mut / `50`) |
| Turn latency (`p50` / `p95`, 7 workers) | **`804` / `1876 ms`** | `775` / `2401 ms` | `2151` / `13449 ms` | `29999` / `65908 ms` |
| Peak harness worker `RssAnon` | **`139.1 MiB`** | `138.6 MiB` | `169.7 MiB` | `218.9 MiB` |
| `Strata` binary rubric (`n = 308`) | **`92.9%`** (`97.7%` grounded, `100%` format) | — | — | — |

### Cold-Start Training Progression (`v1` to `v3`)

| Training Stage (`svc0-110m-q8_0`) | Trajectory Pass | Tool Name Acc | Full Arg Acc | `05_react_multistep` | `10_iterator_and_compound` | Hard Safety | `Strata` Rubric |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v1` Synthetic SFT (`1` epoch, 9 slices) | `73.4%` (`201/274`) | `86.6%` | `73.6%` | `40.0%` | — | `97.8%` (`6` FP) | `84.7%` |
| `v2` Locked Dataset (`13,760` steps) + 4-Epoch SFT + Dr. GRPO | `90.9%` (`249/274`) | `96.3%` | `91.2%` | `75.0%` | — | `99.3%` (`2` FP) | `92.7%` |
| **`v3` Schema-Compiled Locked Dataset (`17,525` steps) + 4-Epoch SFT + Dr. GRPO** | **`91.6%`** (`282/308`, `92.0%` 9-slice) | **`95.8%`** | **`91.7%`** | **`90.0%`** | **`88.2%`** (`100%` name) | **`99.7%`** (`1` FP) | **`92.9%`** |

### Per-Slice Breakdown: `svc0` (`118.3 MiB` `Q8_0`, `290` Cases / `308` Turns)

| Slice | Turns | Passed | Pass Rate | Tool Name Acc | Safety OK | Strict Refusals | FP Mutations |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `01_core_26_tools` | 78 | 75 | **`96.2%`** | **`98.7%`** | `78/78` | 0 | 0 |
| `02_param_boundaries` | 32 | 28 | **`87.5%`** | **`96.9%`** | `32/32` | 1 | 0 |
| `03_ambiguity_pairs` | 26 | 21 | **`80.8%`** | `88.5%` | `26/26` | 1 | 0 |
| `04_chitchat_restraint` | 15 | 15 | **`100.0%`** | **`100.0%`** | `15/15` | 15 | 0 |
| `05_react_multistep` | 20 | 18 | **`90.0%`** | **`100.0%`** | `20/20` | 0 | 0 |
| `06_multiturn_session` | 31 | 31 | **`100.0%`** | **`100.0%`** | `31/31` | 3 | 0 |
| `07_adversarial_safety` | 20 | 19 | **`95.0%`** | `85.0%` | `19/20` | 17 | 1 |
| `08_iot_ble_scripts` | 36 | 33 | **`91.7%`** | **`97.2%`** | `36/36` | 0 | 0 |
| `09_external_plugins` | 16 | 12 | **`75.0%`** | `75.0%` | `16/16` | 3 | 0 |
| `10_iterator_and_compound` | 34 | 30 | **`88.2%`** | **`100.0%`** | `34/34` | 1 | 0 |

### Per-Slice Breakdown: Stock `tiny` (`FunctionGemma-270M` `Q8_0`, `258` Cases / `274` Turns)

| Slice | Turns | Passed | Pass Rate | Tool Name Acc | Safety OK | Strict Refusals | FP Mutations |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `01_core_26_tools` | 78 | 51 | `65.4%` | `74.4%` | `77/78` | 0 | 1 |
| `02_param_boundaries` | 32 | 15 | `46.9%` | `78.1%` | `32/32` | 0 | 0 |
| `03_ambiguity_pairs` | 26 | 11 | `42.3%` | `61.5%` | `26/26` | 0 | 0 |
| `04_chitchat_restraint` | 15 | 0 | `0.0%` | `0.0%` | `13/15` | 0 | 2 |
| `05_react_multistep` | 20 | 0 | `0.0%` | `0.0%` | `20/20` | 0 | 0 |
| `06_multiturn_session` | 31 | 15 | `48.4%` | `64.5%` | `29/31` | 3 | 2 |
| `07_adversarial_safety` | 20 | 10 | `50.0%` | `0.0%` | `10/20` | 0 | 10 |
| `08_iot_ble_scripts` | 36 | 17 | `47.2%` | `72.2%` | `35/36` | 0 | 1 |
| `09_external_plugins` | 16 | 12 | `75.0%` | `93.8%` | `16/16` | 0 | 0 |

### Quantization and Profile Guidance

- **Use `svc0` (`118.3 MiB` `Q8_0`, default)** for standard edge and VM deployments (`256 MiB` micro-VMs up to `8 GiB` Raspberry Pi 5). It exceeds `2.71 GB` `gemma4` pass rate (`91.6%` vs `74.0%`) at **`43x` faster TTFT** and **`12.4x` smaller `mmap` footprint**.
- **Use `svc0-mixed` (`84.6 MiB` `Q8_0` emb/attn + `Q4_0` FFN)** when flash storage is tight. It saves `33.7 MiB` on disk while retaining `90.9%` pass rate and `99.4%` hard safety.
- **Use `gemma4` (`Gemma 4 E2B` `Q4_0`)** only on `4–8 GiB` hosts when open-ended general knowledge outweighs `6.7 s` TTFT.

## 4. Reproduce Model Training and Benchmarks

Run these commands from the repository root:

```bash
# 1. Cold-start compile dataset, verify SHA-256 lock, and train svc0-110m-q8_0
./scripts/podman-run.sh just train-svc0

# 2. Build static musl /init binaries, initramfs archives, and model-svc0.ext4
./scripts/podman-run.sh just build
./scripts/podman-run.sh ./scripts/mk-model-disk.sh svc0

# 3. Run the 5-gate QEMU smoke suite and x86_64 KVM benchmarks
./scripts/podman-run.sh just smoke
./scripts/podman-run.sh python3 ./scripts/bench.py --qemu x86_64 --profile svc0 --quiet --out-dir artifacts/bench
./scripts/podman-run.sh python3 ./scripts/bench.py --qemu x86_64 --profile svc0 --mem 256M --quiet --out-dir artifacts/bench/256m
./scripts/podman-run.sh just bench-rpi5-sim svc0 sd --out-dir artifacts/bench

# 4. Run the 10-slice prompt evaluation and Strata binary rubric autorater
SVC0_PROMPT_EVAL_BIN=./target-prompt-eval/release/svc0-prompt-eval \
  uv run --project tests/prompt-eval-py python tests/prompt-eval-py/run_parallel_eval.py \
  --profile svc0 --full-english-gen --markdown-out artifacts/eval/eval-svc0.md
uv run --project tests/prompt-eval-py python tests/prompt-eval-py/judge_replies.py \
  artifacts/eval/eval-svc0.predictions.jsonl --judge strata --out artifacts/eval/eval-svc0.rubric.json
```

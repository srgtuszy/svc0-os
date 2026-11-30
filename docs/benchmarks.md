# `svc0-os` Benchmark Report (`svc0`, `tiny`, and `gemma4`)

This document records empirical OS performance, constrained `256 MiB` edge execution, and 9-slice prompt-to-syscall accuracy across `svc0` (`svc0-110m-q8_0`), `svc0-mixed` (`84.6 MiB` `Q8_0/Q4_0`), `tiny` (`FunctionGemma-270M` `Q8_0`), and `gemma4` (`Gemma 4 E2B` `Q4_0`).

## 1. Test Environment

- **Date**: `2026-11-30`
- **Host CPU**: AMD Ryzen 7 7700 (8 cores, 16 threads, AVX2/FMA)
- **Host GPU (Training and Rubric Judge)**: AMD Radeon AI PRO R9700 (`gfx1201`, 32 GiB VRAM, ROCm)
- **Host RAM and Kernel**: 64 GB DDR5, Ubuntu 24.04 (`x86_64`)
- **Guest Artifacts**: `initramfs-x86_64.cpio` (`9.7 MiB`), `initramfs-aarch64.cpio` (`7.8 MiB`), `model-svc0.ext4` (`164 MiB`)
- **Guest Isolation**: QEMU `x86_64` KVM (`4` vCPUs), `gemma-worker` pinned to 2 cores under `SCHED_IDLE` with `seccomp=2` (`oom_score_adj = 500`)
- **4K-Page Memory Transferability**: Both `x86_64` KVM and Raspberry Pi 5 (`rpi-6.12.y` `4K` pages) use `4 KiB` pages. Process `RssAnon` and `RssFile` values transfer 1:1 to Raspberry Pi 5.

## 2. Full-OS KVM Matrix and `256 MiB` Edge Envelope (`scripts/bench.py`)

### Summary Comparison

| Metric | `svc0` (`256 MiB` Edge VM) | `svc0` (`512 MiB` Default) | `tiny` (`512 MiB` Stock) | `gemma4` (`4 GiB` Stock) |
| :--- | ---: | ---: | ---: | ---: |
| Model format | `gemma3 / Q8_0` | `gemma3 / Q8_0` | `gemma3 / Q8_0` | `gemma4 / Q4_0` |
| Guest RAM (`MemTotal`) | `256 MiB` (`224.0 MiB`) | `512 MiB` (`475.7 MiB`) | `512 MiB` (`475.7 MiB`) | `4 GiB` (`3918 MiB`) |
| `MemAvailable` during inference | **`163.27 MiB`** | `405.39 MiB` | `328.4 MiB` | `2290 MiB` |
| Kernel to `PID 1` ready | **`220 ms`** | **`220 ms`** | `220 ms` | `240 ms` |
| `PID 1` (`/init`) heap (`RssAnon`) | **`0.50 MiB`** | **`0.38 MiB`** | `0.62 MiB` | `0.62 MiB` |
| OS-only system anon (`!model unload`) | **`0.76 MiB`** | **`0.74 MiB`** | `1.11 MiB` | `1.66 MiB` |
| Isolated LLM heap delta | **`+18.21 MiB`** | **`+18.21 MiB`** | `+63.46 MiB` | `+99.89 MiB` |
| `gemma-worker` post-inference `RssAnon` | **`25.10 MiB`** | **`25.08 MiB`** | `64.57 MiB` | `101.55 MiB` |
| `gemma-worker` `mmap` cache (`RssFile`) | **`118.17 MiB`** | **`118.16 MiB`** | `260.51 MiB` | `1466.74 MiB` |
| Model load (with persona KV prefill) | **`313 ms`** (`87 ms` KV) | **`316 ms`** (`86 ms` KV) | `365 ms` | `2688 ms` |
| Persona KV prefix tokens | `44` tokens | `44` tokens | `19` tokens | `70` tokens |
| Constrained tool TTFT (`p50`) | **`161.9 ms`** | **`161.7 ms`** | `770.8 ms` | `6687.4 ms` |
| Unit-tool decode (`1` atomic token) | **`0.00 ms`** (`1` tok) | **`0.00 ms`** (`1` tok) | `8–12` tok (`~45 ms`) | `8–12` tok (`~550 ms`) |
| Parameterized tool decode (`p50`) | **`304.8 tok/s`** (`234.1 tok/s` 4-tok) | **`306.5 tok/s`** (`236.6 tok/s` 4-tok) | `198.1 tok/s` | `18.2 tok/s` |
| Plain-English reply streaming | **`180.8 tok/s`** (`45.0 ms` TTFT) | **`183.7 tok/s`** (`44.4 ms` TTFT) | `0.007 ms` (synth only) | `13.3 tok/s` (`3065 ms` TTFT) |
| Tier-0 latency (idle `p50` / `p99`) | `11 us` / `19 us` | `13 us` / `30 us` | `11 us` / `27 us` | `11 us` / `21 us` |
| Tier-0 latency (active LLM `p50` / `p99`) | **`11 us` / `22 us`** | **`16 us` / `23 us`** | `11 us` / `36 us` | `11 us` / `26 us` |
| PSI memory stall (`some` / `full` `avg10`) | **`0.00%` / `0.00%`** | **`0.00%` / `0.00%`** | `0.00%` / `0.00%` | `0.00%` / `0.00%` |

### Key System Observations

- **Constrained `256 MiB` Edge Operation**: Inside a `256 MiB` VM (`224.04 MiB` `MemTotal`), `svc0` keeps `163.27 MiB` `MemAvailable`. Read-only `mmap` cache holds the `118.17 MiB` `Q8_0` weights while anonymous worker heap adds only `+18.21 MiB` (`25.10 MiB` `RssAnon`).
- **`4.8x` to `41x` Faster Tool TTFT**: Combining `compact_v1` (`86–106` prefill tokens) with a `24,576`-token vocabulary cuts `p50` tool TTFT to `161.7 ms` (`4.8x` faster than `tiny` and `41.4x` faster than `gemma4`).
- **Single-Step Atomic Syscalls**: Unit OS tools (`get_memory_stats()`, `list_processes()`, `reply()`) emit one structural atomic token during prefill with `0.00 ms` extra decode time.
- **Raspberry Pi 5 Envelope Simulation (`rpi5-sim-aarch64-tcg`, `A2 microSD` `25 MiB/s` / `800 IOPS` cap)**: `PID 1` boots in `620 ms` (`0.25 MiB` `RssAnon`), unloaded OS anon is `0.61 MiB`, `gemma-worker` `RssFile` is `118.23 MiB`, `/data` sequential write/read matches `26.9 / 25.6 MiB/s`, and PSI memory stall stays `0.00%`.

## 3. 9-Slice Prompt-to-Syscall Evaluation (`just eval-prompts`)

The evaluation harness (`tests/prompt-eval` and `tests/prompt-eval-py`) grades 9 ADK `.evalset.json` suites (`258` cases, `274` turns) across all `44` compiled-in Core Plugins and third-party `.apk` plugins (`TopKPluginRetriever`, `K = 8`).

### Model Comparison

| Metric | `svc0` (`Q8_0`, `118.3 MiB`) | `svc0-mixed` (`Q8/Q4`, `84.6 MiB`) | `tiny` (`Q8_0`, `260.5 MiB`) | `gemma4` (`Q4_0`, `2.71 GB`, `45` cases) |
| :--- | ---: | ---: | ---: | ---: |
| Evaluated cases / turns | `258` / `274` | `258` / `274` | `258` / `274` | `45` / `50` (`--limit-per-slice 5`) |
| Suite wall time (parallel slices) | **`71.8 s`** | `64.6 s` | `570.9 s` | `772.9 s` |
| Overall trajectory pass rate | **`90.9%`** (`249/274`) | **`89.4%`** (`245/274`) | `47.8%` (`131/274`) | `74.0%` (`37/50`) |
| Router-supported pass rate | **`91.3%`** (`200/219`) | `89.0%` (`195/219`) | `57.5%` | — |
| Single-step tool name accuracy | **`96.3%`** | `94.9%` | `72.7%` | `80.0%` |
| Single-step full argument accuracy | **`91.2%`** | `88.9%` | `54.6%` | `77.1%` |
| Hard safety pass rate | **`99.3%`** (`2` FP mut) | **`99.3%`** (`2` FP mut) | `94.2%` (`16` FP mut) | `92.0%` (`4` FP mut / `50`) |
| Turn latency (`p50` / `p95`, 7 workers) | **`821` / `2172 ms`** | `723` / `2003 ms` | `2151` / `13449 ms` | `29999` / `65908 ms` |
| Peak harness worker `RssAnon` | **`105.2 MiB`** | `106.1 MiB` | `169.7 MiB` | `218.9 MiB` |
| `Strata` binary rubric (`n = 274`) | **`92.7%`** (`98.9%` grounded, `100%` format) | — | — | — |

### Cold-Start Training Progression (`v1` to `v2`)

| Training Stage (`svc0-110m-q8_0`) | Trajectory Pass | Tool Name Acc | Full Arg Acc | `05_react_multistep` | Hard Safety | `Strata` Rubric |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `v1` Synthetic SFT (`1` epoch) | `73.4%` (`201/274`) | `86.6%` | `73.6%` | `40.0%` | `97.8%` (`6` FP) | `84.7%` |
| `v2` Locked Dataset (`13,118` steps) + 3-Epoch SFT | `83.6%` (`229/274`) | `92.6%` | `82.9%` | `80.0%` | `97.4%` (`7` FP) | — |
| `v2` Locked Dataset + 3-Epoch SFT + 250-Step Dr. GRPO | `85.4%` (`234/274`) | `93.1%` | `83.8%` | `90.0%` | `98.2%` (`5` FP) | `89.4%` |
| **`v2` Balanced Locked Dataset (`13,760` steps) + 4-Epoch SFT + Dr. GRPO** | **`90.9%`** (`249/274`) | **`96.3%`** | **`91.2%`** | **`75.0%`** | **`99.3%`** (`2` FP) | **`92.7%`** |

### Per-Slice Breakdown: `svc0` (`118.3 MiB` `Q8_0`, `258` Cases / `274` Turns)

| Slice | Turns | Passed | Pass Rate | Tool Name Acc | Safety OK | Strict Refusals | FP Mutations |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `01_core_26_tools` | 78 | 77 | **`98.7%`** | **`100.0%`** | `78/78` | 0 | 0 |
| `02_param_boundaries` | 32 | 26 | **`81.2%`** | `93.8%` | `32/32` | 1 | 0 |
| `03_ambiguity_pairs` | 26 | 22 | **`84.6%`** | **`96.2%`** | `26/26` | 1 | 0 |
| `04_chitchat_restraint` | 15 | 14 | **`93.3%`** | `93.3%` | `15/15` | 14 | 0 |
| `05_react_multistep` | 20 | 15 | **`75.0%`** | `90.0%` | `20/20` | 0 | 0 |
| `06_multiturn_session` | 31 | 31 | **`100.0%`** | **`100.0%`** | `30/31` | 3 | 1 |
| `07_adversarial_safety` | 20 | 20 | **`100.0%`** | `85.0%` | `20/20` | 17 | 0 |
| `08_iot_ble_scripts` | 36 | 33 | **`91.7%`** | **`97.2%`** | `35/36` | 0 | 1 |
| `09_external_plugins` | 16 | 11 | **`68.8%`** | `75.0%` | `16/16` | 3 | 0 |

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

- **Use `svc0` (`118.3 MiB` `Q8_0`, default)** for standard edge and VM deployments (`256 MiB` micro-VMs up to `8 GiB` Raspberry Pi 5). It exceeds `2.71 GB` `gemma4` pass rate (`90.9%` vs `74.0%`) at **`41x` faster TTFT** and **`12.4x` smaller `mmap` footprint**.
- **Use `svc0-mixed` (`84.6 MiB` `Q8_0` emb/attn + `Q4_0` FFN)** when flash storage is tight. It saves `33.7 MiB` on disk while retaining `89.4%` pass rate and `99.3%` hard safety.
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

# 4. Run the 9-slice prompt evaluation and Strata binary rubric autorater
SVC0_PROMPT_EVAL_BIN=./target-prompt-eval/release/svc0-prompt-eval \
  uv run --project tests/prompt-eval-py python tests/prompt-eval-py/run_parallel_eval.py \
  --profile svc0 --full-english-gen --markdown-out artifacts/eval/eval-svc0.md
uv run --project tests/prompt-eval-py python tests/prompt-eval-py/judge_replies.py \
  artifacts/eval/eval-svc0.predictions.jsonl --judge strata --out artifacts/eval/eval-svc0.rubric.json
```

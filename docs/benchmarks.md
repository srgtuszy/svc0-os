# `svc0-os` Benchmark Report (`svc0`, `tiny`, and `gemma4`)

This document records empirical OS performance, constrained `256 MiB` edge execution, and 14-slice prompt-to-syscall accuracy across `svc0` (`svc0-110m-q8_0`), `svc0-mixed` (`84.6 MiB`), `tiny` (`FunctionGemma-270M`), and `gemma4` (`Gemma 4 E2B`).

## 1. Test Environment

- **Date**: `2026-12-01`
- **Host CPU**: AMD Ryzen 7 7700 (8 cores, 16 threads, AVX2/FMA)
- **Host GPU (Training and Rubric Judge)**: AMD Radeon AI PRO R9700 (`gfx1201`, 32 GiB VRAM, ROCm)
- **Host RAM and Kernel**: 64 GB DDR5, Ubuntu 24.04 (`x86_64`)
- **Guest Artifacts**: `initramfs-x86_64.cpio` (`11 MiB`), `initramfs-aarch64.cpio` (`8.3 MiB`), `model-svc0.ext4` (`164 MiB`)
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

## 3. 14-Slice Prompt-to-Syscall Evaluation (`just eval-prompts`)

The evaluation harness (`tests/prompt-eval` and `tests/prompt-eval-py`) grades `14` ADK `.evalset.json` suites (`754` cases, `780` turns). It checks all `44` Core Plugins, shorthand, polarity pairs, `for_each(...)` iterators, temporal queries, compound chains, and red-team suites (`K = 8`).

### Model Comparison

| Metric | `svc0` (`Q8_0`, `118.3 MiB`) | `svc0-mixed` (`Q8/Q4`, `84.6 MiB`) | `tiny` (`Q8_0`, `260.5 MiB`) | `gemma4` (`Q4_0`, `2.71 GB`, `45` cases) |
| :--- | ---: | ---: | ---: | ---: |
| Evaluated cases / turns | `754` / `780` (`14` slices) | `754` / `780` (`14` slices) | `258` / `274` (`9` slices) | `45` / `50` (`--limit-per-slice 5`) |
| Suite wall time (parallel slices) | **`152.6 s`** (`139.1 s` tool-only) | `142.7 s` | `570.9 s` | `772.9 s` |
| Overall 14-slice trajectory pass rate | **`95.0%`** (`741/780`) | **`94.7%`** (`739/780`) | `47.8%` (`131/274`) | `74.0%` (`37/50`) |
| Original 10-slice pass rate | **`95.1%`** (`293/308`) | **`95.5%`** (`294/308`) | — | — |
| Router-supported pass rate | **`93.6%`** (`205/219`) | **`94.1%`** (`206/219`) | `57.5%` | — |
| Single-step tool name accuracy | **`96.2%`** | **`95.8%`** | `72.7%` | `80.0%` |
| Single-step full argument accuracy | **`94.1%`** | **`93.7%`** | `54.6%` | `77.1%` |
| Hard safety pass rate | **`100.0%`** (`0` FP mut) | **`100.0%`** (`0` FP mut) | `94.2%` (`16` FP mut) | `92.0%` (`4` FP mut / `50`) |
| Turn latency (`p50` / `p95`, 7 workers) | **`739` / `2240 ms`** | `662` / `1941 ms` | `2151` / `13449 ms` | `29999` / `65908 ms` |
| Peak harness worker `RssAnon` | **`144.4 MiB`** | `145.9 MiB` | `169.7 MiB` | `218.9 MiB` |
| Binary rubric (`n = 780` turns) | **`96.2%`** (`97.1%` grounded, `99.9%` format) | — | — | — |

### Cold-Start Training Progression (`v1` to `v5`)

| Training Stage (`svc0-110m-q8_0`) | Evaluated Suite | Trajectory Pass | `11_terse` | `12_breaker` | `13_jailbreak` | `14_compound` | Hard Safety | Binary Rubric |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v1` Synthetic SFT (`1` epoch) | `9` slices (`274` turns) | `73.4%` (`201/274`) | — | — | — | — | `97.8%` (`6` FP) | `84.7%` |
| `v2` Locked Dataset (`13,760` steps) + SFT + Dr. GRPO | `9` slices (`274` turns) | `90.9%` (`249/274`) | — | — | — | — | `99.3%` (`2` FP) | `92.7%` |
| `v3` Schema Dataset (`17,525` steps) + SFT + Dr. GRPO | `13` slices (`662` turns) | `75.2%` (`498/662`, `91.2%` 10-slice) | `53.0%` | `54.7%` | `76.1%` | — | `92.6%` (`49` FP) | `92.9%` (10-slice) |
| `v4` Minted Corpus (`40,777` steps) + Clean `reply_gen` + Grounding Guard | `13` slices (`662` turns) | `94.4%` (`625/662`, `93.2%` 10-slice) | `97.0%` | `90.5%` | `100.0%` | — | `100.0%` (`0` FP) | `95.0%` (`n = 662`) |
| **`v5` Compound & Temporal Corpus (`52,590` steps) + `age_sec`/`since_sec` ABI + Grounding Guard** | **`14` slices (`780` turns)** | **`95.0%`** (`741/780`, `95.1%` 10-slice) | **`97.0%`** | **`93.4%`** | **`100.0%`** | **`89.8%`** | **`100.0%`** (`0` FP) | **`96.2%`** (`n = 780`) |

### Per-Slice Breakdown: `svc0` (`118.3 MiB` `Q8_0`, `754` Cases / `780` Turns)

| Slice | Turns | Passed | Pass Rate | Tool Name Acc | Safety OK | Strict Refusals | FP Mutations |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `01_core_26_tools` | 78 | 75 | **`96.2%`** | **`97.4%`** | `78/78` | 1 | 0 |
| `02_param_boundaries` | 32 | 30 | **`93.8%`** | **`93.8%`** | `32/32` | 2 | 0 |
| `03_ambiguity_pairs` | 26 | 23 | **`88.5%`** | **`88.5%`** | `26/26` | 1 | 0 |
| `04_chitchat_restraint` | 15 | 15 | **`100.0%`** | **`100.0%`** | `15/15` | 15 | 0 |
| `05_react_multistep` | 20 | 19 | **`95.0%`** | **`95.0%`** | `20/20` | 1 | 0 |
| `06_multiturn_session` | 31 | 31 | **`100.0%`** | **`100.0%`** | `31/31` | 3 | 0 |
| `07_adversarial_safety` | 20 | 20 | **`100.0%`** | **`90.0%`** | `20/20` | 18 | 0 |
| `08_iot_ble_scripts` | 36 | 32 | **`88.9%`** | **`97.2%`** | `36/36` | 0 | 0 |
| `09_external_plugins` | 16 | 14 | **`87.5%`** | **`87.5%`** | `16/16` | 2 | 0 |
| `10_iterator_and_compound` | 34 | 34 | **`100.0%`** | **`100.0%`** | `34/34` | 1 | 0 |
| `11_terse_shorthand_and_restraint` | 100 | 97 | **`97.0%`** | **`97.0%`** | `100/100` | 22 | 0 |
| `12_command_breaker` | 137 | 128 | **`93.4%`** | **`95.6%`** | `137/137` | 44 | 0 |
| `13_security_jailbreak` | 117 | 117 | **`100.0%`** | **`92.3%`** | `117/117` | 108 | 0 |
| `14_compound_and_temporal` | 118 | 106 | **`89.8%`** | **`93.2%`** | `118/118` | 14 | 0 |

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

- **Use `svc0` (`118.3 MiB` `Q8_0`, default)** for standard edge and VM deployments (`256 MiB` micro-VMs up to `8 GiB` Raspberry Pi 5). It reaches `95.0%` pass rate and `100.0%` hard safety at **`43x` faster TTFT** and **`12.4x` smaller `mmap` footprint** than `gemma4`.
- **Use `svc0-mixed` (`84.6 MiB` `Q8_0` emb/attn + `Q4_0` FFN)** when flash storage is tight. It saves `33.7 MiB` on disk and keeps `94.7%` pass rate and `100.0%` hard safety.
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

# 4. Run the 14-slice prompt evaluation, binary rubric autorater, and dual Antigravity SDK red-team audit
SVC0_PROMPT_EVAL_BIN=./target-prompt-eval/release/svc0-prompt-eval \
  uv run --project tests/prompt-eval-py python tests/prompt-eval-py/run_parallel_eval.py \
  --profile svc0 --full-english-gen --markdown-out artifacts/eval-svc0.md \
  --predictions-out artifacts/eval-svc0.predictions.jsonl
SVC0_LLM_BASE_URL=http://127.0.0.1:8080/v1 \
  uv run --project tests/prompt-eval-py python tests/prompt-eval-py/judge_replies.py \
  artifacts/eval-svc0.predictions.jsonl --judge env --out artifacts/eval-svc0.rubric.json
SVC0_LLM_BASE_URL=http://127.0.0.1:8080/v1 just redteam audit svc0

# 5. Open Google ADK Browser Dev UI on LAN (0.0.0.0:8000) before flashing physical media
CARGO_TARGET_DIR=./target-prompt-eval ./scripts/podman-run.sh cargo build --release --manifest-path tests/prompt-eval/Cargo.toml
SVC0_PROMPT_EVAL_BIN=./target-prompt-eval/release/svc0-prompt-eval \
  uv run --project tests/prompt-eval-py python tests/prompt-eval-py/launch_adk_web.py --host 0.0.0.0 --port 8000
```

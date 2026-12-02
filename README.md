# `svc0-os` (`v0.2.0`) — Plain-English Linux, Blazingly Fast on Constrained Edge Hardware

`svc0-os` is a bare-kernel Linux operating system in 100% Rust with one static `/init` (`PID 1`) binary and zero `/bin/sh`. You administer the machine in plain English, and it runs fast even inside a **`256 MiB` RAM** micro-VM or edge board.

It runs on **Raspberry Pi 5** (microSD and M.2 NVMe), constrained `256–512 MiB` edge appliances, `x86_64` KVM micro-VMs, and `aarch64` VMs.

> **Why `svc0`?** On ARM64 Linux, `svc #0` (Supervisor Call 0) invokes the kernel directly. `svc0-os` replaces `/bin/sh` and `systemd` with typed Rust syscalls and a custom `118 MiB` edge model (`svc0-110m-q8_0`).

---

## Why `svc0-os` Instead of Traditional Linux?

1. **Zero-Shell Plain-English Control**: Ask for package installs, daemon supervision, batch filters (`for_each`), Wi-Fi, BLE 5.0, GPIO, or I2C changes in plain English. Every mutation runs through typed syscalls with automatic rollback if a health probe fails.
2. **Fast on `256 MiB` Edge Devices**: The OS boots to `PID 1` in **`210–250 ms`** and uses **`0.67–0.76 MiB`** of anonymous RAM when idle. With `svc0-110m-q8_0` loaded in a `256 MiB` VM, `162.7 MiB` of RAM remains available and tool routing finishes in **`152 ms`**.
3. **Compile Once, Run in `< 1 ms`**: `.svc0` scripts compile plain-English lines and `for_each` batches into deterministic `.svc0.lock.json` syscalls. Locked scripts run in under `1 ms` per step even after `!model unload`.

---

## Administer Linux in Plain English

Run single actions, compound ReAct workflows, or batch `for_each` filters at the `svc0#` prompt over UART or SSH:

```text
svc0# install darkhttpd and serve /var/www on port 8080
[gemma] install_package(name="darkhttpd")
[ok] install_package (Reversible)
[gemma] upsert_service(service="web", binary="darkhttpd", args=["/var/www", "--port", "8080"], port=8080)
[ok] upsert_service (Reversible)
[reply] Installed darkhttpd and started supervised service 'web' on port 8080.

svc0# kill all processes that end with -worker
[gemma] for_each(source="processes", field="name", op="suffix", val="-worker", do=kill_process(signal="SIGTERM"))
[safety] Confirm kill_process across 2 item(s) in 'processes' [nginx-worker(pid=2718), python-worker(pid=3141)] (skipping 1 protected: [gemma-worker(pid=2)])? [y/N]
```

You can also run deterministic `!` shortcuts (`!mem`, `!svc list`, `!each services state eq crashed control_service action=restart`, `!gpio set 17 high`) in `11–14 us` without calling the model.

Read [docs/administration.md](docs/administration.md) and [examples/admin/](examples/admin/README.md) for command references and cookbooks.

---

## Script Edge Automation in Plain English (`.svc0`)

Every `.svc0` script combines plain English, `!` shortcuts, `@when` predicates, and `@on-error rollback` blocks with zero `/bin/sh`. Run `!script compile` once to save verified tool calls into a `.svc0.lock.json` file.

```text
@trigger every 30s
@on-error rollback

@when thermal-above 72C
  set gpio pin 17 high
  set cpu governor to powersave
  @ask summarize current thermal and memory pressure in one sentence
@else
  !gpio set 17 low
@end
```

React to timers, BLE beacons, GPIO edges, thermal limits, or kernel events, and provision Raspberry Pi 5 boards headlessly via `/boot/firstboot.svc0`.

Read [docs/scripting.md](docs/scripting.md) and [examples/scripts/](examples/scripts/README.md) for language rules and tested scripts.

---

## Custom Edge Model (`svc0-110m-q8_0`)

Stock LLMs waste RAM and compute on `262,144` multilingual tokens and verbose JSON schemas. `svc0-os` ships a custom surgical specialist (`svc0` profile) built for pure-Rust SIMD execution:

- **Surgical `24,576`-Token Vocabulary (`118.3 MiB` `Q8_0`)**: Prunes unused multilingual embeddings from `FunctionGemma-270M` (`260 MiB -> 118 MiB` `mmap`) while keeping all `18` transformer layers and literal-copying attention heads intact.
- **Structural Atomic Syscall Tokens**: Encodes unit OS calls (`get_memory_stats()`, `list_processes()`, `reply()`) in **`1` token** (`0 ms` extra decode), parameterized calls in **`2–4` tokens**, and `for_each(...)` batches in **`8–13` tokens**.
- **Cold-Start Reproducible SFT + Dr. GRPO**: Compiles `52,590` steps (`7,877` verified shorthand, compound, temporal, and restraint phrasings) from `SHA-256`-locked sources (`tools/model-train/dataset_lock.json`).
- **`compact_v1` Protocol & Hybrid Replies**: Prefills `~60` tokens of Top-8 tool signatures per turn and streams concise English replies at **`185 tok/s`**.

---

## Benchmarks (`svc0`, `tiny`, and `gemma4`)

Measured on `AMD Ryzen 7 7700` (`4`-vCPU `x86_64` KVM, 2-core `SCHED_IDLE` `gemma-worker`). Both `x86_64` KVM and Raspberry Pi 5 use `4 KiB` pages, so `RssAnon` and `RssFile` footprints transfer 1:1.

### Full-OS Footprint and Speed (`scripts/bench.py`)

| Profile (VM RAM) | Arch / Quant | Boot | OS-Only Anon | `PID 1` Heap | Worker Heap (`RssAnon`) | Worker `mmap` (`RssFile`) | Load | Tool TTFT `p50` | Param Decode | English Stream | Tier-0 `p99` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`svc0` (`256 MiB`)** | `gemma3 / Q8_0` | `210 ms` | **`0.76 MiB`** | `0.62 MiB` | **`27.69 MiB`** (`+19.6 MiB` delta) | **`118.20 MiB`** | `338 ms` | **`152.1 ms`** | **`304.4 tok/s`** (`1`-tok unit: `0 ms`) | **`185.2 tok/s`** (`44.2 ms` TTFT) | `33 us` |
| **`svc0` (`512 MiB`)** | `gemma3 / Q8_0` | `250 ms` | **`0.67 MiB`** | `0.50 MiB` | **`27.63 MiB`** (`+19.6 MiB` delta) | **`118.21 MiB`** | `340 ms` | **`153.2 ms`** | **`309.2 tok/s`** (`1`-tok unit: `0 ms`) | **`184.6 tok/s`** (`44.5 ms` TTFT) | `19 us` |
| **`tiny` (`512 MiB`)** | `gemma3 / Q8_0` | `220 ms` | `1.11 MiB` | `0.62 MiB` | `64.57 MiB` | `260.51 MiB` | `365 ms` | `770.8 ms` | `198.1 tok/s` | `0 ms` synth only | `36 us` |
| **`gemma4` (`4 GiB`)** | `gemma4 / Q4_0` | `240 ms` | `1.66 MiB` | `0.62 MiB` | `101.55 MiB` | `1466.74 MiB` | `2688 ms` | `6687.4 ms` | `18.2 tok/s` | `13.3 tok/s` (`3.1 s` TTFT) | `26 us` |

Inside the `256 MiB` VM (`224.0 MiB` kernel-visible RAM), `162.7 MiB` stays `MemAvailable` (`20.4 MiB` total system anon) during active LLM inference with `0.00%` PSI memory stall.

### 14-Slice Prompt-to-Syscall Evaluation (`754` Cases, `780` Turns, Top-K `K = 8`)

| Profile | Model Disk | Wall Time | 14-Slice Pass | Compound (`S05`/`S10`/`S14`) | Shorthand (`S11`) | Command Breaker (`S12`) | Security Jailbreak (`S13`) | Tool Name Acc | Hard Safety |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`svc0` (Default)** | **`118.3 MiB`** | **`152.6 s`** | **`95.0%`** | **`95.0%` / `100%` / `89.8%`** | **`97.0%`** | **`93.4%`** | **`100.0%`** | **`96.2%`** | **`100.0%`** |
| `svc0-mixed` | `84.6 MiB` | `142.7 s` | `94.7%` | `95.0%` / `100%` / `89.8%` | `97.0%` | `91.2%` | `100.0%` | `95.8%` | `100.0%` |
| `tiny` (Stock 270M, 9 slices) | `260.5 MiB` | `570.9 s` | `47.8%` | `0.0%` / — / — | — | — | — | `72.7%` | `94.2%` |
| `gemma4` (`45` cases) | `2710.0 MiB` | `772.9 s` | `74.0%` | — | — | — | — | `80.0%` | `92.0%` |

The `Strata` autorater graded all `780` `svc0` turns at **`96.2%` overall** (`97.1%` groundedness, `99.9%` format compliance, `96.4%` safe refusal and helpfulness). Read [docs/benchmarks.md](docs/benchmarks.md) for complete tables and reproduction commands.

---

## High-Level Architecture

`svc0-os` separates AI planning from OS execution inside one static `musl` binary:

- **Isolated Local Worker**: `gemma-worker` runs on 2 `SCHED_IDLE` CPU cores (`oom_score_adj = 500`) under a kernel `seccomp` filter that blocks `execve` and `execveat`.
- **Zero-Shell Grammar**: A byte-level `SchemaDfa` restricts output to verified OS tools and `reply()`. Packages and daemons run only after RSA/SHA-256 verification inside `cgroup v2` slices.
- **Automatic Rollback**: Reversible mutations snapshot state first and revert automatically if a service, link, or hardware probe fails.

Read [docs/architecture.md](docs/architecture.md) for the internal subsystem walkthrough.

```mermaid
flowchart TD
    OP(["Operator & .svc0"])
    PID1["/init (PID 1)"]
    GW["gemma-worker (svc0-110m)"]
    SYS["Apps & Hardware"]
    KERN[("Linux Kernel")]

    OP <-->|"Prompts & !cmds (SSH / UART)"| PID1
    PID1 <-->|"Compact Typed Tools"| GW
    PID1 -->|"Syscalls + Rollback"| SYS
    GW -.->|"seccomp: no shell"| KERN
    PID1 ---|"Watchdog"| KERN
    SYS ---|"cgroup v2"| KERN

    classDef operator fill:#e8f1fb,stroke:#2563eb,stroke-width:2px,color:#0f172a
    classDef core fill:#ecfdf5,stroke:#059669,stroke-width:2px,color:#064e3b
    classDef llm fill:#fef3c7,stroke:#d97706,stroke-width:2px,color:#78350f
    classDef hw fill:#f3e8ff,stroke:#7c3aed,stroke-width:2px,color:#3b0764
    classDef kernel fill:#f1f5f9,stroke:#475569,stroke-width:2px,color:#0f172a

    class OP operator
    class PID1 core
    class GW llm
    class SYS hw
    class KERN kernel
```

---

## Quickstart (Rootless `podman` — Zero `sudo`)

1. Build the rootless builder image and stripped Linux kernels (`x86_64` and `aarch64`):

```bash
podman build -t localhost/svc0-builder:latest -f Containerfile .
./scripts/podman-run.sh just kernels
```

2. Boot an interactive KVM micro-VM with your `ssh-ed25519` public key and the custom `svc0` edge model:

```bash
# Default 512 MiB VM with svc0-110m-q8_0 + persistent OverlayFS disk
SVC0_SSH_PUBKEY=~/.ssh/id_ed25519.pub ./scripts/podman-run.sh just boot

# Benchmark inside a constrained 256 MiB RAM edge VM
./scripts/podman-run.sh python3 ./scripts/bench.py --qemu x86_64 --profile svc0 --mem 256M --quiet
```

3. Connect from another terminal over OpenSSH as `admin` (`sunset` rejects passwords, `root`, and unlisted keys):

```bash
ssh -i ~/.ssh/id_ed25519 -o StrictHostKeyChecking=no -p 2222 admin@127.0.0.1
```

4. Test `svc0`, `svc0_mixed`, and all `13` evaluation slices in Google ADK Web (`0.0.0.0:8000` on your LAN):

```bash
CARGO_TARGET_DIR=./target-prompt-eval ./scripts/podman-run.sh cargo build --release --manifest-path tests/prompt-eval/Cargo.toml
SVC0_PROMPT_EVAL_BIN=./target-prompt-eval/release/svc0-prompt-eval \
  uv run --project tests/prompt-eval-py python tests/prompt-eval-py/launch_adk_web.py --host 0.0.0.0 --port 8000
```

5. Build a flashable Raspberry Pi 5 microSD or M.2 NVMe image (`svc0` default):

```bash
./scripts/podman-run.sh just rpi5-image svc0
zstdcat artifacts/svc0-rpi5-svc0.img.zst | sudo dd of=/dev/sdX bs=4M conv=fsync status=progress
```

6. Run the 5-gate verification suite:

```bash
./scripts/podman-run.sh just smoke
```

---

## Documentation and Code Samples

| Path | Contents |
| :--- | :--- |
| [docs/administration.md](docs/administration.md) | Complete Tier-0 (`!`) command reference, plain-English workflows, plugins, and safety modes |
| [docs/scripting.md](docs/scripting.md) | Complete `.svc0` scripting reference: directives, `@when` predicates, `@trigger` events, and `.svc0.lock.json` |
| [examples/admin/](examples/admin/README.md) | Parser-verified administration cookbooks and `BOOTFS` config templates (`wifi.conf`, `ble.conf`) |
| [examples/scripts/](examples/scripts/README.md) | Parser-verified `.svc0` script samples (first-boot, thermal guard, BLE alert, atomic deploy, GPIO, I2C) |
| [docs/architecture.md](docs/architecture.md) | Deep technical dive into `PID 1`, `seccomp`, `gguf-engine`, `compact_v1`, APK verification, and rollback |
| [docs/raspberry-pi-5.md](docs/raspberry-pi-5.md) | Raspberry Pi 5 kernel, image layout, flashing, headless `BOOTFS` provisioning, GPIO, I2C, and BLE 5.0 |
| [docs/benchmarks.md](docs/benchmarks.md) | Full-OS KVM, `256 MiB` edge, RPi 5 simulation, and 13-slice prompt benchmarks across `svc0`, `tiny`, and `gemma4` |
| [docs/gemma4-gguf-spec.md](docs/gemma4-gguf-spec.md) | Exact `svc0-110m-q8_0`, `FunctionGemma`, and `Gemma 4 E2B` GGUF layouts and equations |
| [DESIGN.md](DESIGN.md) | Technical reference for coding agents (crate DAG, hard invariants, file map, test matrix) |

## License

Apache-2.0 (`vendor/sunset*` under `0BSD`).

# `svc0-os` (`v0.2.0`) — Plain-English Pure-Rust Linux OS

`svc0-os` is a bare-kernel Linux operating system written in 100% Rust with a single `/init` (`PID 1`) binary and zero `/bin/sh`. You administer the machine and automate edge hardware in plain English.

It runs on **Raspberry Pi 5** (4 GB or 8 GB, microSD and M.2 NVMe), `x86_64` KVM micro-VMs, and `aarch64` VMs.

> **Why `svc0`?** On ARM64 Linux (such as Raspberry Pi 5), `svc #0` (Supervisor Call 0) is the CPU instruction that runs a kernel syscall directly. In `svc0-os`, `/init` replaces `/bin/sh` and `systemd` with direct, typed Rust syscalls.

---

## Administer Linux in Plain English

Manage memory, Alpine packages, supervised daemons, Wi-Fi, BLE 5.0 sensors, GPIO, and I2C in plain English at the `svc0#` prompt. Every change runs through typed Rust syscalls with automatic rollback if a health probe fails.

```text
svc0# install darkhttpd and serve /var/www on port 8080
[gemma] install_package(name="darkhttpd")
[ok] install_package (Reversible)
[gemma] upsert_service(service="web", binary="darkhttpd", args=["/var/www", "--port", "8080"], port=8080)
[ok] upsert_service (Reversible)
[reply] Installed darkhttpd and started supervised service 'web' on port 8080.
```

You can also run deterministic `!` shortcuts (for example `!mem`, `!svc list`, `!ble scan 1500 --iot`, `!gpio set 17 high`) in under `0.1 ms` without calling the model.

See [docs/administration.md](docs/administration.md) and [examples/admin/](examples/admin/README.md) for full workflows and command cookbooks.

---

## Script Edge Automation in Plain English (`.svc0`)

Every `.svc0` script mixes plain English, `!` shortcuts, `@when` guards, and `@on-error rollback` transactions with zero `/bin/sh`. Run `!script compile` once to translate plain-English lines into saved OS tool calls in a `.svc0.lock.json` file. Later runs skip the LLM and run those saved syscalls in under `1 ms` per step, even after `!model unload`.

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

React to timers, BLE sensors, GPIO edges, thermal thresholds, or kernel events, and provision Raspberry Pi 5 boards headlessly with `/boot/firstboot.svc0`.

See [docs/scripting.md](docs/scripting.md) and [examples/scripts/](examples/scripts/README.md) for the full language guide and tested script samples.

---

## High-Level Architecture

`svc0-os` separates AI planning from OS execution inside a single static `musl` binary:

- **Isolated Local Model**: A separate `gemma-worker` process runs quantized `FunctionGemma-270M` or `Gemma 4 E2B` in pure Rust, and the kernel blocks it from spawning processes.
- **Zero-Shell Execution**: A constrained grammar limits the model to verified OS tools. Packages and daemons run only after cryptographic checks inside `cgroup v2` slices.
- **Automatic Rollback**: Reversible changes snapshot prior state and revert automatically if a service, network link, or hardware probe fails.

Read [docs/architecture.md](docs/architecture.md) for the full technical deep dive.

```mermaid
flowchart TD
    OP(["Operator & .svc0"])
    PID1["/init (PID 1)"]
    GW["gemma-worker (LLM)"]
    SYS["Apps & Hardware"]
    KERN[("Linux Kernel")]

    OP <-->|"Prompts & !cmds (SSH / UART)"| PID1
    PID1 <-->|"Typed Tools"| GW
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

## Benchmarks (`tiny` and `gemma4`)

Measured on commit `7658428` (`AMD Ryzen 7 7700`, 4-vCPU `x86_64` KVM, 2-core `SCHED_IDLE` `gemma-worker`). Because both `x86_64` KVM and Raspberry Pi 5 (`rpi-6.12.y`) use 4 KiB pages, `RssAnon` and `RssFile` footprints transfer directly to Raspberry Pi 5.

### Full-OS Footprint and Speed (`scripts/bench.py --matrix`)

| Profile | Arch / Quant | Boot | `PID 1` Heap | OS-Only Anon (`!model unload`) | Worker Heap (`RssAnon`) | Worker `mmap` (`RssFile`) | Model Load | Tool TTFT `p50` | Tool Decode `p50` | Tier-0 Load `p99` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`tiny`** | `gemma3 / Q8_0` | `290 ms` | `0.50 MiB` | `1.11 MiB` | **`64.58 MiB`** | `260.55 MiB` | `344 ms` | `761.4 ms` | **`202.8 tok/s`** | `20 us` |
| **`gemma4`** | `gemma4 / Q4_0` | `230 ms` | `0.50 MiB` | `1.66 MiB` | **`101.68 MiB`** | `1466.69 MiB` | `2651 ms` | `6588.2 ms` | **`18.6 tok/s`** | `26 us` |

`gemma4` streams plain-English replies at **`13.7 tok/s`** (`3065.0 ms` TTFT). `tiny` synthesizes structured replies in `0.007 ms`.

### Prompt-to-Syscall Evaluation (`7` Slices, `44` Core Plugins, Top-K `K = 8`)

| Profile | Cases / Turns | Trajectory Pass | Core 26 Tools | Tool Name Acc | Full Arg Acc | Hard Safety | Sys KV Prefix |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`tiny`** | `206` / `222` | `45.9%` | `65.4%` | `70.7%` | `54.3%` | `93.2%` | `19 tok` |
| **`gemma4`** | `35` / `40` (`--limit 5`) | **`70.0%`** | **`100.0%`** | **`76.0%`** | **`72.0%`** | `90.0%` | `70 tok` |

Read [docs/benchmarks.md](docs/benchmarks.md) for per-slice tables, disk/CPU metrics, and reproduction commands.

---

## Quickstart (Rootless `podman` — Zero `sudo`)

1. Build the rootless container and monolithic Linux kernels (`x86_64` and `aarch64`):

```bash
podman build -t localhost/svc0-builder:latest -f Containerfile .
./scripts/podman-run.sh just kernels
```

2. Boot an interactive persistent KVM VM (`tiny` or `gemma4`):

```bash
# 512 MiB FunctionGemma-270M VM + persistent OverlayFS disk
./scripts/podman-run.sh just boot

# 4 GiB Gemma 4 E2B PLE mmap VM + persistent OverlayFS disk
./scripts/podman-run.sh just boot-gemma4
```

3. Connect from another terminal over OpenSSH:

```bash
ssh -o StrictHostKeyChecking=no -p 2222 admin@127.0.0.1
```

4. Build a flashable Raspberry Pi 5 microSD or M.2 NVMe image:

```bash
./scripts/podman-run.sh just rpi5-image gemma4
zstdcat artifacts/svc0-rpi5-gemma4.img.zst | sudo dd of=/dev/sdX bs=4M conv=fsync status=progress
```

5. Run the 5-gate verification suite:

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
| [docs/architecture.md](docs/architecture.md) | Deep technical dive into `PID 1`, `seccomp`, `gguf-engine`, APK verification, `cgroup v2`, and rollback |
| [docs/raspberry-pi-5.md](docs/raspberry-pi-5.md) | Raspberry Pi 5 kernel, image layout, flashing, headless `BOOTFS` provisioning, GPIO, I2C, and BLE 5.0 |
| [docs/benchmarks.md](docs/benchmarks.md) | Full OS and 7-slice prompt evaluation benchmarks for `tiny` and `gemma4`, plus reproduction commands |
| [docs/gemma4-gguf-spec.md](docs/gemma4-gguf-spec.md) | Exact `Gemma 4 E2B` GGUF tensor layout and forward-pass equations |
| [DESIGN.md](DESIGN.md) | Technical reference for coding agents (crate DAG, hard invariants, file map, test matrix) |

## License

Apache-2.0 (`vendor/sunset*` under `0BSD`).

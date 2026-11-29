# `svc0-os` (`v0.2.0`) — Pure-Rust Conversational `PID 1` Linux OS

`svc0-os` is a bare-kernel Linux operating system written in 100% memory-safe Rust (`zero C/C++`, `zero glibc` in `/init`, `zero /bin/sh`). Its `initramfs.cpio` archive holds strictly one static `musl` ELF binary: `/init` (`PID 1`).

`svc0-os` targets **Raspberry Pi 5** (4 GB or 8 GB, microSD and M.2 NVMe), `x86_64` KVM micro-VMs, and `aarch64` VMs. You administer the host in plain English, deterministic Tier-0 (`!`) commands, or zero-shell `.svc0` scripts.

---

## High-Level Architecture

Six core subsystems keep LLM inference isolated from OS execution:

1. **Kernel BPF `seccomp` Isolation**: `PID 1` forks `gemma-worker` (`oom_score_adj = 500`, 2-core `SCHED_IDLE`, unloadable via `!model unload`) with a 7-instruction BPF filter that blocks `SYS_execve` and `SYS_execveat` with `EPERM`.
2. **Pure-Rust GGUF Inference and Byte-DFA**: `crates/gguf-engine` runs quantized `FunctionGemma-270M` (`Q8_0`) and `Gemma 4 E2B` (`Q4_0`, lazy `mmap` PLE) with zero C++. `TopKPluginRetriever` (`K = 8`, `< 0.05 ms`) and a Pythonic `<tool>(k=v)` byte-DFA block shells, protected paths, and `pid <= 1`.
3. **Pure-Rust Alpine APK Manager**: `crates/pkg-manager` (`#![forbid(unsafe_code)]`) checks Alpine `v3.21` RSA signatures and SHA-1/SHA-256 digests. It strips shell execute bits and commits atomically onto `/data` `OverlayFS`.
4. **Zero-Shell `cgroup v2` Supervisor**: `crates/svc-supervisor` spawns only `pkgdb`-verified ELF binaries through `execve_verified` inside per-service `cgroup v2` slices with 64 KiB log rings.
5. **Three-Tier Safety and Watchdog Rollback**: `crates/kernel-reflex` separates `ReadOnly`, `Reversible`, and `Destructive` calls. Reversible changes capture a `StateSnapshot`, probe service/link/hardware health, and roll back automatically before `/dev/watchdog` expires.
6. **Zero-Shell `.svc0` Scripting**: `crates/script-engine` (`#![forbid(unsafe_code)]`) runs plain-English and Tier-0 runbooks in-process with `.svc0.lock.json` compilation (`< 1 ms` replay), LIFO rollback, and reactive thermal/GPIO/BLE/kernel triggers.

Read [docs/architecture.md](docs/architecture.md) for the concrete technical deep dive.

```mermaid
flowchart LR
    subgraph Operator["Operator & Provisioning"]
        UART["UART (ttyS0 / RPi5 ttyAMA10)"]
        SSH["OpenSSH (sunset Ed25519)"]
        BOOT["BOOTFS (wifi.conf, ble.conf, firstboot.svc0)"]
    end

    subgraph Guest["Monolithic Linux Kernel (CONFIG_MODULES=n)"]
        subgraph PID1["/init (PID 1 — Static musl Pure-Rust ELF)"]
            CON["console-io (ReAct REPL + Tier-0 ! + SSH2)"]
            SCR["script-engine (.svc0 + .lock.json + Triggers)"]
            REF["kernel-reflex (epoll + 3-Tier Gate + Watchdog)"]
            PKG["pkg-manager (Alpine APK + RSA + OverlayFS)"]
            SUP["svc-supervisor (execve_verified + cgroup v2)"]
            SYS["syscall-tools (DHCP, netlink, BLE 5.0, GPIO, I2C)"]
        end
        GW["gemma-worker (seccomp execve=EPERM, 2-core SCHED_IDLE)<br/>FunctionGemma-270M (tiny) / Gemma 4 E2B (gemma4)"]
        SVC["Supervised Alpine Daemons (cgroup v2, MS_NOEXEC /tmp /var)"]
    end

    UART <--> CON
    SSH <--> CON
    BOOT --> SCR
    CON <--> GW
    CON <--> SCR
    SCR <--> GW
    CON & SCR --> REF
    REF -- "kmsg / uevent / PSI / BLE" --> SCR
    REF --> PKG & SUP & SYS
    SUP -- "fork + cgroup + execve_verified" --> SVC
```

---

## Benchmarks (`tiny` and `gemma4`)

Measured on commit `7658428` (`AMD Ryzen 7 7700`, 4-vCPU `x86_64` KVM, 2-core `SCHED_IDLE` `gemma-worker`). Because both `x86_64` KVM and Raspberry Pi 5 (`rpi-6.12.y`) use 4 KiB pages, `RssAnon` and `RssFile` memory footprints transfer directly to Raspberry Pi 5.

### Full-OS Footprint and Speed (`scripts/bench.py --matrix`)

| Profile | Arch / Quant | Boot | `PID 1` Heap | OS-Only Anon (`!model unload`) | Worker Heap (`RssAnon`) | Worker `mmap` (`RssFile`) | Model Load | Tool TTFT `p50` | Tool Decode `p50` | Tier-0 Load `p99` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`tiny`** | `gemma3 / Q8_0` | `290 ms` | `0.50 MiB` | `1.11 MiB` | **`64.58 MiB`** | `260.55 MiB` | `344 ms` | `761.4 ms` | **`202.8 tok/s`** | `20 us` |
| **`gemma4`** | `gemma4 / Q4_0` | `230 ms` | `0.50 MiB` | `1.66 MiB` | **`101.68 MiB`** | `1466.69 MiB` | `2651 ms` | `6588.2 ms` | **`18.6 tok/s`** | `26 us` |

`gemma4` also streams plain-English replies at **`13.7 tok/s`** (`3065.0 ms` TTFT); `tiny` synthesizes structured replies deterministically in `0.007 ms`.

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

Detailed guides and standalone code samples live outside this README:

| Path | Contents |
| :--- | :--- |
| [docs/architecture.md](docs/architecture.md) | Deep technical dive into `PID 1`, `seccomp`, `gguf-engine`, APK verification, `cgroup v2`, and rollback |
| [docs/administration.md](docs/administration.md) | Complete Tier-0 (`!`) command reference, plain-English workflows, plugins, and safety modes |
| [docs/scripting.md](docs/scripting.md) | Complete `.svc0` scripting reference: directives, `@when` predicates, `@trigger` events, and `.svc0.lock.json` |
| [docs/raspberry-pi-5.md](docs/raspberry-pi-5.md) | Raspberry Pi 5 kernel, image layout, flashing, headless `BOOTFS` provisioning, GPIO, I2C, and BLE 5.0 |
| [docs/benchmarks.md](docs/benchmarks.md) | Full OS and 7-slice prompt evaluation benchmarks for `tiny` and `gemma4`, plus reproduction commands |
| [docs/gemma4-gguf-spec.md](docs/gemma4-gguf-spec.md) | Exact `Gemma 4 E2B` GGUF tensor layout and forward-pass equations |
| [examples/scripts/](examples/scripts/README.md) | Parser-verified `.svc0` script samples (first-boot, thermal guard, BLE alert, atomic deploy, GPIO, I2C) |
| [examples/admin/](examples/admin/README.md) | Parser-verified administration cookbooks and `BOOTFS` config templates (`wifi.conf`, `ble.conf`) |
| [DESIGN.md](DESIGN.md) | Technical reference for coding agents (crate DAG, hard invariants, file map, test matrix) |

---

## Repository Layout

| Path | Purpose |
| :--- | :--- |
| [`crates/abi-contract`](crates/abi-contract) | `SysAdminTool`, `PluginSpec`, `PluginHost`, `ToolSafetyClass`, `StateSnapshot`, Pythonic call parser |
| [`crates/gguf-engine`](crates/gguf-engine) | Zero-C++ GGUF loader and SIMD `Q4_0`/`Q8_0`/`BF16` inference kernels (`Gemma 3` and `Gemma 4`) |
| [`crates/plugin-registry`](crates/plugin-registry) | `#![forbid(unsafe_code)]` 44 Core Plugins, `.plugin` manifest parser, `< 0.05 ms` BM25 `TopKPluginRetriever` |
| [`crates/llm-harness`](crates/llm-harness) | Lazy-`mmap` Gemma backends, embedded GGUF tokenizer, Pythonic `SchemaDfa`, 32-entry DFA cache |
| [`crates/pid1-init`](crates/pid1-init) | `/init` (`PID 1`): mounts, `gemma-worker` `seccomp` lock, `CompositeSyscallExecutor`, boot provisioners |
| [`crates/script-engine`](crates/script-engine) | `#![forbid(unsafe_code)]` `.svc0` parser, `.svc0.lock.json` compiler, LIFO rollback, reactive scheduler |
| [`crates/pkg-manager`](crates/pkg-manager) | `#![forbid(unsafe_code)]` Alpine APK v2 client, RSA/SHA-256 verification, `svc0-apk-pack` |
| [`crates/svc-supervisor`](crates/svc-supervisor) | Audited `execve_verified` boundary, `cgroup v2` isolation, 64 KiB log rings |
| [`crates/syscall-tools`](crates/syscall-tools) | Pure-Rust DHCPv4, `rtnetlink`, `procfs`, managed files, RPi 5 `gpio_v2`, `i2c-dev`, BLE 5.0, benchmarks |
| [`crates/console-io`](crates/console-io) | Streaming ReAct REPL, Tier-0 `!` CLI, UART (`ttyS0`/`ttyAMA10`), `sunset` Ed25519 SSH2 |
| [`crates/kernel-reflex`](crates/kernel-reflex) | Non-blocking `epoll` monitor (`/dev/kmsg`, uevent, PSI), `/dev/watchdog`, auto-rollback |
| [`contrib/plugins/`](contrib/plugins) | Reference Alpine `APKBUILD.example` and `.plugin` manifests |
| [`scripts/`](scripts) | Rootless `podman` builders, kernel/image scripts, QEMU smoke runner, and `bench.py` |
| [`tests/`](tests) | Stress suites, `audit-unsafe.py`, QEMU E2E tests, and Google ADK prompt evaluation harness |

## License

Apache-2.0 (`vendor/sunset*` under `0BSD`).

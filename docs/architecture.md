# `svc0-os` Architecture Deep Dive

This guide explains the internal design of `svc0-os` (`v0.2.0`). Read [README.md](../README.md) for the short high-level summary. Read [DESIGN.md](../DESIGN.md) for the exact source file map.

## 1. Domain Glossary

- **`/init` (`PID 1`)**: The single static `musl` ELF binary in `initramfs.cpio`. It boots the OS and owns all control loops.
- **`gemma-worker`**: The isolated child process that loads GGUF weights and runs LLM inference.
- **Tier-0 (`!`)**: Deterministic in-process commands that bypass the LLM and finish in less than 0.1 ms.
- **Tier-1**: Plain-English requests that pass through `gemma-worker` and the constrained Pythonic byte-DFA.
- **PLE (Per-Layer Embeddings)**: The 1.32 GB per-layer token embedding table in `Gemma 4 E2B`. `svc0-os` reads single rows lazily from read-only `mmap`.
- **`StateSnapshot`**: A pre-mutation capture of OS state (network link, sysctl, governor, packages, services, managed files, Wi-Fi, BLE, GPIO, or I2C) used for automatic rollback.

## 2. Boot Sequence and Filesystem Layout

The Linux kernel (`CONFIG_MODULES=n`) unpacks `initramfs.cpio` and starts `/init` as `PID 1`. `/init` runs these steps in order:

1. **Set thread limits**: While still single-threaded, `PID 1` sets `RAYON_NUM_THREADS=2` and `CANDLE_NUM_THREADS=2`.
2. **Mount virtual filesystems**: `crates/pid1-init/src/mounts.rs` mounts `/proc`, `/sys`, `/dev`, `/tmp` (`MS_NOEXEC`), `/run`, and `/sys/fs/cgroup`. It activates `cpu`, `memory`, `io`, and `pids` controllers in `cgroup.subtree_control`.
3. **Probe disk labels**: `PID 1` inspects `ext4` superblocks at byte offset 1024 (`s_magic == 0xEF53`) across `/dev/vda..c`, `/dev/mmcblk0p*`, `/dev/nvme0n1p*`, and `/dev/sda*`.
   - Label `svc0-models` mounts read-only at `/models` with `MS_NOEXEC`.
   - Label `svc0-data` mounts read-write at `/data`.
   - FAT32 Partition 1 (`BOOTFS`) mounts at `/boot` on Raspberry Pi 5.
4. **Mount persistent `OverlayFS`**: `PID 1` mounts `/mnt/sysroot` over `/data/overlay/{lower,upper,work}` and bind-mounts `/lib`, `/usr`, `/bin`, `/sbin`, `/etc`, and `/var` (`MS_NOEXEC`) into `/`.
5. **Fork `gemma-worker`**: While `PID 1` is still single-threaded, it forks `gemma-worker` (`crates/pid1-init/src/llm_lazy.rs`).
6. **Start core services**: `PID 1` starts the zombie reaper, DHCPv4 (`75 ms` typical), supervised daemons, and the `epoll` reflex monitor. It loads all 44 Core Plugins and verified `.apk` plugins. It then applies `/boot/wifi.conf`, `/boot/ble.conf`, `/boot/authorized_keys`, and `/boot/firstboot.svc0`, and opens UART and Ed25519 key-only SSH2 (`sunset`) consoles.

## 3. Scoped Kernel BPF `seccomp` Isolation

`gemma-worker` isolates model inference from OS process execution:

- **OOM protection**: `gemma-worker` sets `oom_score_adj = 500`. Under memory pressure, the kernel kills the worker before `PID 1`.
- **CPU scheduling**: `gemma-worker` pins itself to 2 cores under `SCHED_IDLE` so control plane I/O stays responsive during generation.
- **On-demand memory release**: Operators can run `!model unload` to stop `gemma-worker` and free all inference RAM. Locked `.svc0` scripts and Tier-0 commands continue to run. `!model load` (or the next plain-English prompt) forks a fresh worker.
- **7-instruction BPF filter (`crates/pid1-init/src/seccomp.rs`)**: `gemma-worker` calls `prctl(PR_SET_NO_NEW_PRIVS, 1)` and `seccomp(SECCOMP_SET_MODE_FILTER)`. The filter checks `seccomp_data.arch` (`AUDIT_ARCH_X86_64` or `AUDIT_ARCH_AARCH64`) and blocks `SYS_execve` and `SYS_execveat` with `SECCOMP_RET_ERRNO | EPERM`.

Run `!prove-noshell` at the prompt to verify that `/bin/sh` does not exist and that `execve("/bin/sh")` returns `EPERM` inside the worker.

## 4. Pure-Rust Inference and Constrained Byte-DFA

`svc0-os` runs local LLM inference with zero C or C++ code.

### Quantized Engine (`crates/gguf-engine`)

- Reads GGUF files directly from read-only `mmap` (`memmap2`, never `mlock`).
- Uses handwritten SIMD dot-product kernels for `Q4_0`, `Q8_0`, and `BF16`:
  - `x86_64`: AVX2 + FMA (`-C target-cpu=x86-64-v3`).
  - `aarch64`: NEON + `sdot` (`-C target-cpu=cortex-a76`).
- Supports the custom `svc0-110m-q8_0` specialist (`gemma3` architecture, `24,576`-token vocabulary, `svc0.agent_protocol = "compact_v1"`), stock `FunctionGemma-270M` (`Q8_0`), and `Gemma 4 E2B` (`gemma4` architecture, `Q4_0` with lazy `mmap` PLE row lookup).
- For `svc0-110m-q8_0`, embeds `53` structural atomic syscall tokens (`get_memory_stats()`, `install_package(name="`, `reply()`) and injects `~60`-token ultra-compact Top-8 signatures.
- For `Gemma 4 E2B`, reads only the single 5,040-byte `Q4_0` row per input token from `per_layer_token_embd.weight`. This keeps anonymous heap RAM low while page cache backs the 1.32 GB PLE table.
- Read [gemma4-gguf-spec.md](./gemma4-gguf-spec.md) for full tensor shapes and forward-pass equations.

### Top-K Plugin Retrieval and Pythonic Byte-DFA (`crates/plugin-registry`, `crates/llm-harness`)

1. **Persona KV prefix**: At load time, `gemma-worker` prefills a short OS persona prefix and caches its KV state.
2. **Top-K selection (`TopKPluginRetriever`)**: On each turn, a pure-Rust BM25 scorer selects the top `K = 8` plugins in under 0.05 ms.
3. **Compact tool injection**: `llm-harness` injects only the 8 selected plugin signatures into the prompt.
4. **Pythonic Call Byte-DFA (`crates/llm-harness/src/grammar.rs`)**: `SchemaDfa` compiles the active plugin schemas into a deterministic byte automaton backed by a 32-entry `SubsetDfaCache`.
   - Every valid output matches `<tool>(key=value, ...)` or `reply()`.
   - A KMP substring filter assigns `-inf` logit to forbidden tokens across every DFA state.
   - Blocked tokens include shell binaries (`/bin/sh`, `bash`, `busybox`), protected paths (`/boot/ble.conf`, `/boot/wifi.conf`, `/var/lib/svc0/ble/bonds.json`, `/etc/svc0/*`, `*.lock.json`), and `pid <= 1`.

## 5. Pure-Rust Alpine APK v2 Package Manager

`crates/pkg-manager` enforces `#![forbid(unsafe_code)]` and requires zero external tools (`openssl`, `apk`, or `tar`).

1. **Fetch**: Downloads Alpine Linux `v3.21` (`x86_64` or `aarch64`) `APKINDEX.tar.gz` and `.apk` streams over pure-Rust HTTP/1.1.
2. **Verify before write**:
   - Checks `.SIGN.RSA*` PKCS#1 v1.5 signatures against pinned Alpine release public keys in `crates/pkg-manager/keys/`.
   - Checks `C:Q1` SHA-1 control digests and `.PKGINFO` `datahash` SHA-256 checksums.
3. **Resolve dependencies**: Builds the `so:` and `cmd:` dependency DAG and rejects cyclic or missing dependencies.
4. **Strip shells**: Strips execute bits from every binary in `FORBIDDEN_SHELL_BINARIES` (`sh`, `ash`, `bash`, `busybox`, etc.).
5. **Commit atomically**: Writes verified files onto `/data` `OverlayFS`, records live SHA-256 digests in `/var/lib/svc0/pkgdb.json`, and captures a `StateSnapshot` so failed installs roll back cleanly.

## 6. Zero-Shell `cgroup v2` Process Supervisor

`crates/svc-supervisor` manages background daemons and one-shot package binaries through one audited boundary (`execve_verified`):

1. **Path canonicalization**: Resolves symlinks and rejects any path outside the active root.
2. **Shell ban**: Rejects every name in `FORBIDDEN_SHELL_BINARIES`.
3. **ELF header check**: Reads the first 4 bytes and requires `\x7fELF`. Rejects `#!` scripts unconditionally.
4. **Package digest check**: Confirms the binary belongs to `/var/lib/svc0/pkgdb.json` and matches its stored SHA-256 hash.
5. **Pre-`execve` hardening**: Closes inherited descriptors via `SYS_close_range`, moves the child into `/sys/fs/cgroup/svc0.slice/<service>` (`memory.max`, `pids.max`), sets `PR_SET_NO_NEW_PRIVS`, and calls `execve(path, argv, envp)`.
6. **Log capture**: Reader threads store up to 256 lines or 64 KiB of stdout/stderr per service in memory. One-shot commands cap stdout and stderr at 8 KiB each.

## 7. Three-Tier Safety Gate and Hardware Watchdog Rollback

`crates/kernel-reflex` monitors `/dev/kmsg`, kernel `uevent` sockets, and `cgroup v2` PSI stalls on a non-blocking `epoll` loop. Every tool call passes through a three-tier safety gate:

| Tier | Tools | Behavior |
| :--- | :--- | :--- |
| **`ReadOnly`** | Telemetry, `pkg search/list`, `svc list`, `logs`, `cat`, Wi-Fi/BLE/GPIO/I2C reads, `script list` | Runs immediately with no snapshot. |
| **`Reversible`** | `SetLinkState`, `SetCpuGovernor`, `WriteSysctl`, `InstallPackage`, `UpsertService`, `ControlService { start\|restart }`, `WriteManagedFile`, `ConnectWifi`, BLE config/pair/write/server, `GpioWrite`, `I2cWriteReg`, reversible plugins | Captures `StateSnapshot`, arms `/dev/watchdog`, applies mutation, runs health probe, and reverts on probe failure. |
| **`Destructive`** | `KillProcess`, `RemovePackage`, `ControlService { stop }`, `BleUnpairDevice`, mutating `RunPackageBinary`, `SystemReboot`, destructive plugins | Blocks `pid <= 1` unconditionally. Prompts `[y/N]` unless `!auto on` is set. |

Supported hardware watchdogs include `i6300esb` (QEMU `x86_64`), `sp805` (QEMU `aarch64`), and `bcm2835_wdt` (Raspberry Pi 5).

## 8. Zero-Shell `.svc0` Scripting Engine

`crates/script-engine` enforces `#![forbid(unsafe_code)]`. It parses and runs `.svc0` files in-process without spawning any shell:

- Rejects `$(...)` command substitution at parse time.
- Strips `\0`, `\r`, and `\n` from `${var}` values so parameters cannot inject extra lines.
- Translates plain-English lines once into saved `SysAdminTool` calls in a SHA-256-pinned `.svc0.lock.json` file. Later runs skip `gemma-worker` and run those saved syscalls in under 1 ms per step.
- Unwinds prior `Reversible` `StateSnapshot` objects in LIFO order when `@on-error rollback` triggers.
- Dispatches periodic (`@trigger every`) and reactive (`ble-sensor`, `ble-adv`, `ble-notify`, `ble-write`, `thermal`, `gpio`, `psi`, `uevent`, `kmsg`) scripts from the background scheduler.

Read [scripting.md](./scripting.md) for the complete `.svc0` syntax and [administration.md](./administration.md) for daily operator commands.

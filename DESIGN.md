# `svc0-os` Technical Design Reference for Agents

This document serves as the technical reference for coding agents that modify `svc0-os`. Read it before you edit any crate or test suite.

## 1. System Summary

`svc0-os` is a bare-kernel Linux operating system in 100% Rust (`edition = "2021"`, workspace version `0.2.0`). The `initramfs.cpio` archive holds strictly one static `musl` ELF binary: `/init` (`PID 1`).

The operating system targets three platforms:

- `x86_64` KVM micro-VMs (`x86_64-unknown-linux-musl`).
- `aarch64` QEMU VMs (`aarch64-unknown-linux-musl`).
- Raspberry Pi 5 (BCM2712 + RP1, 4 GB or 8 GB RAM, microSD or M.2 NVMe).

## 2. Hard Invariants

Every change must preserve these invariants:

1. **Zero C/C++ and zero `glibc` in `/init`**: Use pure-Rust crates (`gguf-engine`, `candle-core`, `sunset`, `flate2` with `rust_backend`, `rsa`, `rustix`).
2. **Zero `/bin/sh` execution**: Never call `std::process::Command`, `tokio::process::Command`, or `/bin/sh` in production code. Spawn installed binaries only through `svc_supervisor::exec::execve_verified`.
3. **Strict `unsafe` hygiene**:
   - Crates with `#![forbid(unsafe_code)]`: `pkg-manager`, `plugin-registry`, `script-engine` (plus `svc0-apk-pack` and `svc0-seed-apks`).
   - Every `unsafe` block, function, or `impl` in all other crates requires a `// SAFETY:` comment within 6 preceding lines. Run `python3 tests/audit-unsafe.py` to check compliance.
4. **Strict ABI serialization**: Keep `#[serde(deny_unknown_fields)]` on `SysAdminTool` and `AgentDecision` in `crates/abi-contract/src/lib.rs`.
5. **Bounded LLM context**: Keep hard output caps in `crates/abi-contract/src/lib.rs` (`MAX_PROCESS_ROWS = 15`, `MAX_KMSG_LINES = 25`, `MAX_PACKAGE_ROWS = 20`, `MAX_SERVICE_LOG_LINES = 40`, `MAX_BINARY_ARGS = 8`, `MAX_MANAGED_FILE_BYTES = 16 KiB`, `MAX_BLE_SCAN_ROWS = 20`).

## 3. Workspace Crate Graph

The workspace contains 11 crates. Dependencies flow upward toward `pid1-init`:

```mermaid
flowchart BT
    ABI["abi-contract"]
    GGUF["gguf-engine"]
    REG["plugin-registry (#![forbid(unsafe_code)])"]
    PKG["pkg-manager (#![forbid(unsafe_code)])"]
    SUP["svc-supervisor"]
    SYS["syscall-tools"]
    LLM["llm-harness"]
    REF["kernel-reflex"]
    SCR["script-engine (#![forbid(unsafe_code)])"]
    CON["console-io"]
    PID1["pid1-init (/init PID 1)"]

    ABI --> REG
    ABI --> PKG
    ABI --> SUP
    ABI --> SYS
    ABI --> LLM
    ABI --> REF
    ABI --> SCR
    ABI --> CON
    GGUF --> LLM
    REG --> LLM
    REG --> SCR
    REG --> CON
    SCR --> CON
    ABI & REG & PKG & SUP & SYS & LLM & REF & SCR & CON --> PID1
```

| Crate | Path | Responsibility | `unsafe` Policy |
| :--- | :--- | :--- | :--- |
| `abi-contract` | `crates/abi-contract` | `SysAdminTool`, `ForEachSpec`, `PluginSpec`, `PluginHost`, `ToolSafetyClass`, `StateSnapshot`, traits, Pythonic parser | Safe (no `unsafe`) |
| `gguf-engine` | `crates/gguf-engine` | Zero-allocation GGUF reader, SIMD `Q4_0`/`Q8_0`/`BF16` kernels (AVX2 + NEON `sdot`), Gemma 3 and Gemma 4 engines | Audited (`// SAFETY:`) |
| `plugin-registry` | `crates/plugin-registry` | 44 compiled-in Core Plugins, `.plugin` manifest parser, iterable bindings, `TopKPluginRetriever` (BM25 + continuity) | `#![forbid(unsafe_code)]` |
| `pkg-manager` | `crates/pkg-manager` | Pure-Rust Alpine APK v2 HTTP/1.1 client, RSA/SHA-1/SHA-256 verification, `pkgdb.json`, `svc0-apk-pack` | `#![forbid(unsafe_code)]` |
| `svc-supervisor` | `crates/svc-supervisor` | Single `execve_verified` boundary, `cgroup v2` isolation, 64 KiB log rings, one-shot `run_plugin_binary` | Audited (`// SAFETY:`) |
| `syscall-tools` | `crates/syscall-tools` | Pure-Rust DHCPv4, `rtnetlink`, `procfs`, `statvfs`, managed files, RPi 5 `gpio_v2`, `i2c-dev`, BLE 5.0, benchmarks | Audited (`// SAFETY:`) |
| `llm-harness` | `crates/llm-harness` | Lazy-`mmap` Gemma 3/Gemma 4 backends, embedded GGUF tokenizer, Pythonic `SchemaDfa` + 32-entry cache | Audited (`// SAFETY:`) |
| `kernel-reflex` | `crates/kernel-reflex` | `epoll` monitor (`/dev/kmsg`, uevent, PSI), `/dev/watchdog` driver, 3-tier safety gate, batch LIFO rollback | Audited (`// SAFETY:`) |
| `script-engine` | `crates/script-engine` | `.svc0` lexer/parser, `${var}` expander, `!each` runner, `.svc0.lock.json` compiler, LIFO rollback, `@trigger` scheduler | `#![forbid(unsafe_code)]` |
| `console-io` | `crates/console-io` | Streaming 6-step ReAct REPL, `[y/N]` continuation, Tier-0 `!` parser (`tier0.rs`), UART, `sunset` Ed25519 SSH2 | Audited (`// SAFETY:`) |
| `pid1-init` | `crates/pid1-init` | `/init` binary: VFS/ext4/OverlayFS mounts, `seccomp` worker fork, `CompositeSyscallExecutor`, boot provisioners | Audited (`// SAFETY:`) |

## 4. Subsystem File Map

Use this map to find the exact source file for each subsystem:

- **PID 1 Boot and Wiring**: `crates/pid1-init/src/main.rs`, `mounts.rs`, `signals.rs`, `executor.rs`, `ssh_auth.rs`, `chaos.rs`
- **Resource Iterator Combinator**: `crates/abi-contract/src/iterator.rs` (`ForEachSpec`, `FilterOp`, `IterableSourceSpec`, `IterableBindSpec`)
- **Kernel `seccomp` Filter**: `crates/pid1-init/src/seccomp.rs` (7-instruction BPF blocking `SYS_execve` and `SYS_execveat` with `EPERM`)
- **Lazy LLM Worker Process**: `crates/pid1-init/src/llm_lazy.rs` (`oom_score_adj = 500`, 2-core `SCHED_IDLE`, unload/reload IPC)
- **GGUF Inference Kernels**: `crates/gguf-engine/src/gemma3.rs`, `gemma4.rs`, `gguf.rs`, `simd.rs`, `ops.rs`, `pool.rs`
- **Grammar DFA and Masking**: `crates/llm-harness/src/grammar.rs`, `lib.rs`, `tokenizer.rs`
- **44 Core Plugins**: `crates/plugin-registry/src/core_plugins/{mod,process,telemetry,network,tuning,packages,services,files,iot,ble,scripts}.rs`
- **External `.plugin` Parser**: `crates/plugin-registry/src/manifest.rs`, `retriever.rs`
- **APK Manager and Packager**: `crates/pkg-manager/src/{lib,crypto,db,index,transport,repo_builder}.rs`, `src/bin/svc0-apk-pack.rs`
- **Process Supervisor**: `crates/svc-supervisor/src/{lib,exec,cgroup,config}.rs`
- **Tier-0 CLI Parser**: `crates/console-io/src/tier0.rs` and `crates/script-engine/src/tier0_exec.rs`
- **`.svc0` Scripting Engine**: `crates/script-engine/src/{ast,parser,interp,scheduler}.rs`
- **Wi-Fi and BLE Provisioning**: `crates/pid1-init/src/wifi.rs`, `crates/pid1-init/src/ble.rs`, `crates/syscall-tools/src/ble/`
- **Benchmark Harness**: `crates/syscall-tools/src/bench.rs`, `scripts/bench.py`
- **Prompt Evaluation Harness**: `tests/prompt-eval/` (`svc0-prompt-eval`, `svc0-train-env`) and `tests/prompt-eval-py/` (`14`-slice ADK suite, `llm_provider_config.py`, `command_breaker_agent.py`, `security_jailbreak_agent.py`, `leak_guard.py`)
- **Custom Edge Model Pipeline**: `tools/model-train/` (`vocab_surgery.py`, `author_svc0_seeds.py`, `mint_corpus.py`, `build_dataset.py`, `dataset_lock.json`, `train_pipeline.py`, `grpo_trainer.py`)

## 5. Security Boundaries and Protected Paths

When you add a tool, plugin parameter, or file operation, enforce all four boundaries:

1. **Forbidden Shell Binaries (`FORBIDDEN_SHELL_BINARIES`)**: Reject `sh`, `ash`, `bash`, `dash`, `zsh`, `ksh`, `csh`, `tcsh`, `fish`, and `busybox` in `abi-contract`, `pkg-manager`, `svc-supervisor`, `plugin-registry`, and `llm-harness`.
2. **Managed File Allowlist (`ALLOWED_MANAGED_FILE_PREFIXES`)**: Allow `ReadConfigFile` and `WriteManagedFile` only under `/etc/`, `/var/www/`, and `/data/`.
3. **Protected Files (`PROTECTED_FILE_PATHS` and `is_protected_svc0_control_path`)**: Deny read and write access to:
   - `/etc/shadow`, `/etc/gshadow`, `/etc/passwd`, `/etc/group`
   - `/etc/ssh/ssh_host_ed25519_key`, `/data/etc/ssh/ssh_host_ed25519_key`, `/data/overlay/{lower,upper}/etc/ssh/ssh_host_ed25519_key`
   - `/etc/ssh/authorized_keys`, `/data/etc/ssh/authorized_keys`, `/data/overlay/{lower,upper}/etc/ssh/authorized_keys`, `/boot/authorized_keys`
   - `/var/lib/svc0/ssh/boot_authorized_keys.sha256` (and `/data` or `/data/overlay/upper` paths)
   - `/etc/wpa_supplicant/wpa_supplicant.conf`, `/data/etc/wpa_supplicant/wpa_supplicant.conf`, `/etc/wpa_supplicant.conf`, `/data/etc/wpa_supplicant.conf`
   - `/etc/svc0/plugins-state.json`, `/data/etc/svc0/plugins-state.json`, `/etc/svc0/packages.lock.json`, `/data/etc/svc0/packages.lock.json`
   - `/etc/svc0/plugins/*`, `/etc/svc0/services/*`, and all `*.lock.json` files
   - `/var/lib/svc0/ble/bonds.json` (and `/data` or `/data/overlay/upper` paths)
   - `/boot/wifi.conf`, `/boot/ble.conf`
4. **Three-Tier Safety Gate (`ToolSafetyClass`)**:
   - `ReadOnly`: Run immediately.
   - `Reversible`: Capture `StateSnapshot` (including `StateSnapshot::Batch` for `for_each`), run mutation, run health probe, and roll back in LIFO order on failure.
   - `Destructive`: Block `pid <= 1` unconditionally. Skip protected targets (`/init`, `gemma-worker`, `lo` down) during `for_each`, short-circuit `0`-match batches without prompting, and require `[y/N]` confirmation unless `!auto on` is active.

## 6. Keeping Tools, Plugins, DFA, and CLI in Sync

When you add or change a core tool, update these five places together:

1. Add or update the variant in `SysAdminTool` (`crates/abi-contract/src/lib.rs`) and its `safety_class()` match arm.
2. Add or update the `PluginSpec` entry in `crates/plugin-registry/src/core_plugins/` and `CORE_PLUGIN_NAMES`.
3. Update the Pythonic DFA constraints in `crates/llm-harness/src/grammar.rs` if the tool needs custom field bounds.
4. Wire execution and rollback in `crates/pid1-init/src/executor.rs` and `crates/syscall-tools/`.
5. Add Tier-0 parsing in `crates/console-io/src/tier0.rs` (or `crates/script-engine/src/tier0_exec.rs`) and add the tool to `tests/prompt-eval/src/mock_os.rs`.

## 7. Build, Test, and Verification Matrix

Run all Rust and QEMU tasks through `./scripts/podman-run.sh` (zero `sudo`).

| Goal | Command |
| :--- | :--- |
| Type-check both `musl` targets | `./scripts/podman-run.sh just check` |
| Run workspace unit tests | `./scripts/podman-run.sh cargo test --workspace --lib` |
| Audit `unsafe` and forbidden shell calls | `python3 tests/audit-unsafe.py` |
| Build static `/init` and `initramfs.cpio` | `./scripts/podman-run.sh just build` |
| Run full 5-gate QEMU smoke test | `./scripts/podman-run.sh just smoke` |
| Run stress test crates | `./scripts/podman-run.sh cargo test --manifest-path tests/<suite>/Cargo.toml` |
| Run KVM OS benchmark (`svc0`, `tiny`, `gemma4`) | `./scripts/podman-run.sh python3 ./scripts/bench.py --matrix --quiet` |
| Run constrained `256 MiB` edge benchmark | `./scripts/podman-run.sh python3 ./scripts/bench.py --qemu x86_64 --profile svc0 --mem 256M --quiet` |
| Run RPi 5 envelope benchmark | `./scripts/podman-run.sh just bench-rpi5-sim svc0 sd` |
| Run 14-slice prompt evaluation | `./scripts/podman-run.sh just eval-prompts svc0` |
| Run dual Antigravity red-team agents | `SVC0_LLM_BASE_URL=... just redteam audit svc0` |
| Mint verified operator phrasings | `SVC0_LLM_BASE_URL=... just mint-corpus` |
| Train `svc0` from cold-start lock | `./scripts/podman-run.sh just train-svc0` |

Available stress suites under `tests/`: `console-stress`, `llm-stress`, `reflex-stress`, `syscall-stress`, `v02-e2e`, and `prompt-eval`.

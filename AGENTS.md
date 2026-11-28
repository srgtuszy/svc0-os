# Project: Bare-Kernel Pure-Rust PID 1 Syscall Agent OS (`svc0-os`)

## 1. Core Architecture & Invariants
We are building a single-binary, zero-shell, zero-C/C++, 100% offline AI-native operating system userland in **100% pure memory-safe Rust** that boots directly on top of a stripped `CONFIG_MODULES=n` mainline Linux kernel as `/init` (`PID 1`).
- **Dual Target Triples (100% Static `musl`, Zero `glibc`, Zero C/C++ FFI):**
  - `x86_64-unknown-linux-musl` — Hardware KVM + Zen 4 AVX-512 fast path on `gigachad` (`qemu-system-x86_64 -enable-kvm -cpu host`).
  - `aarch64-unknown-linux-musl` — First-class ARM64 parity verified under `qemu-system-aarch64` (`-M virt -cpu cortex-a76`) for Apple Silicon HVF and Stage-2 custom ARM64 SBC hardware.
- **Zero-Shell & Scoped `seccomp` `execve`-Lock Invariant (`v0.2.0`):**
  - `initramfs.cpio` contains **strictly one file: `/init`** (zero `.ko` modules, zero `/bin/sh`, zero BusyBox, zero `systemd`, zero `sshd`, zero shared `.so` libraries).
  - The forked `gemma-worker` LLM child installs a kernel BPF `seccomp` filter permanently returning `EPERM` on `SYS_execve` and `SYS_execveat` (`Seccomp: 2`). NEVER invoke `/bin/sh`, `bash`, or `std::process::Command` anywhere in the workspace.
  - `PID 1` supervises cryptographically verified Alpine `musl` packages unpacked onto persistent `/data` `overlayfs` exclusively via `svc-supervisor`'s single audited `execve_verified` `argv` boundary inside `cgroup v2` slices, while `/tmp`, `/var`, and `/models` remain mounted `MS_NOEXEC`.
- **Zero-C/C++ Dependency Invariant:**
  - Do NOT introduce `llama-cpp-2`, `cc`, `cmake`, `ring`, `aws-lc-rs`, `russh` (which requires `ring`/`aws-lc-rs`), `openssl-sys`, `onig_sys`, or `esaxx-rs` C++ features. All crypto (`rustcrypto`), embedded SSH2 (`sunset` / `sunset-async`), networking (`rtnetlink`), syscalls (`rustix`), and quantized ML inference (`candle-core`, `candle-transformers`) MUST compile in 100% pure Rust.
- **100% Rootless `podman` Host Execution:**
  - Never require `sudo` on the host. Kernel builds, filesystem image creation (`mke2fs -d`), `initramfs.cpio` packing, and QEMU runs (`--device /dev/kvm --group-add keep-groups`) execute inside `localhost/svc0-builder:latest` via `scripts/podman-run.sh` / `Justfile`.
- **Target Hardware:**
  - **Stage 1 (QEMU Bare-Kernel Reference):** Stripped ~5 MB `CONFIG_MODULES=n` Linux `virt` kernel (`vmlinuz-x86_64` + `Image-aarch64` with built-in `virtio_blk`, `virtio_net`, `ext4`, `cgroup2`, `CONFIG_PSI=y`, `seccomp`, and `i6300esb`/`sp805` `/dev/watchdog`) + single-file `initramfs.cpio` + read-only `virtio-blk` drive holding Gemma GGUF weights.
  - **Stage 2 (Custom SBC Co-Design, `--features stage2-hw`):** Stripped ARM64 PCB (RK3588/RK3576 LGA core, QSPI NOR U-Boot Falcon boot, M.2 PCIe Gen3 NVMe weight vault, USB-C UART0 console, I2C `INA3221` rail telemetry, `TPS3851` hardware watchdog, physical flash/PHY air-gap switches).

---

## 2. Parallel Swarm Topology, Model Routing & File Ownership
This repository uses cross-model multi-agent orchestration (`/swarm`, `/teamwork`, and isolated Git worktrees). Every role MUST adhere to its assigned model tier, reasoning effort, and exclusive file write scope:

| Role / Agent | Required Model & Effort | Exclusive Write Scope | Forbidden Paths (Read-Only) |
| :--- | :--- | :--- | :--- |
| **`coordinator`** | **`gemini-4-carbon`** (`effort: high` / `gemini-4-carbon-high`) | Root `Cargo.toml`, `Cargo.lock`, `.cargo/**`, `crates/abi-contract/**`, `.agents/**`, `Containerfile`, `kernel/**`, `Justfile`, `scripts/{podman-run,build-kernels,fetch-models,mk-model-disk,pack-initramfs}.sh`, `README.md` | Worker implementation internals during active sprints |
| **`verifier`** | **`claude-opus-5-5-high`** (`Claude Opus 5.5` at `effort: high`) | `tests/**`, `scripts/qemu-smoke.sh` (Zero-userland/Zero-C++/Unsafe audit, static ELF check, dual-target QEMU boot gate) | All production `crates/**` and root `Cargo.toml` |
| **`worker-init`** | `gemini-4-hydrogen-high` (or default worker model) | `crates/pid1-init/**` (VFS mounts, `seccomp` `execve` lock, signal handlers, zombie reaper, `!chaos` fork fault injector, `reboot(2)`, main wiring) | All other `crates/*` and root `Cargo.toml` |
| **`worker-syscalls`** | `gemini-4-hydrogen-high` (or default worker model) | `crates/syscall-tools/**` (`rustix`, `procfs`, `statvfs`, `rtnetlink`, plus `stage2-hw`-gated I2C/GPIO `ioctl` stubs) | All other `crates/*` and root `Cargo.toml` |
| **`worker-llm`** | `gemini-4-hydrogen-high` (or default worker model) | `crates/llm-harness/**` (Pure-Rust `candle` `quantized_gemma3` + custom `quantized_gemma4` PLE `mmap` GGUF loader, JSON Schema -> DFA logit masker, KV prefix cache, 2-core `SCHED_IDLE` decode) | All other `crates/*` and root `Cargo.toml` |
| **`worker-console`** | `gemini-4-hydrogen-high` (or default worker model) | `crates/console-io/**` (Auto-detected `/dev/ttyS0` / `/dev/ttyAMA0` / `/dev/console` raw UART REPL, Tier-0 `!` parser, embedded pure-Rust `sunset` Ed25519 SSH2 server) | All other `crates/*` and root `Cargo.toml` |
| **`worker-reflex`** | `gemini-4-hydrogen-high` (or default worker model) | `crates/kernel-reflex/**` (`epoll` loop over `/dev/kmsg`, `NETLINK_KOBJECT_UEVENT`, cgroup v2 PSI, 3-tier safety gate, state snapshot + `/dev/watchdog` auto-rollback) | All other `crates/*` and root `Cargo.toml` |

### Model & Swarm Enforcement Rules
1. **Coordinator Model Lock:** Primary orchestration MUST run on `gemini-4-carbon` with `high` reasoning effort (`agy --model gemini-4-carbon --effort high`). Do NOT downgrade coordinator reasoning effort or use fixed-effort `Orchestrator` mode when managing `/swarm` merges and ABI contracts.
2. **Adversarial Cross-Model Verification:** `@verifier` MUST be pinned to `claude-opus-5-5-high` (defined in `.agents/agents/verifier.md`). Never allow the same model family that wrote a crate diff to self-certify a merge gate, and never weaken or delete test assertions to make a check pass.
3. **Phase-0 Gate:** Parallel workers MUST NOT start until `coordinator` commits the workspace skeleton, builds the rootless `podman` toolchain + stripped `x86_64`/`aarch64` kernels, proves dual-target static `PID 1` boot, and freezes `crates/abi-contract` (`SysAdminTool`, `ToolSafetyClass`, `ToolResult`, `KernelEvent`, `StateSnapshot`, and shared traits) on `main`.
4. **Interface Change Protocol:** If a worker needs a new variant in `SysAdminTool` or a new crate dependency in `Cargo.toml`, do NOT edit shared files directly. Post an `@coordinator` request on the swarm board specifying the exact signature or dependency, wait for the `main` commit, and rebase.
5. **Zero Shared Mutable Host State:**
   - Never share `CARGO_TARGET_DIR` across concurrent agents (prevents `.cargo-lock` stalls). Each Git worktree uses its own local `./target` or worker-scoped `/tmp/target-<worker-name>`.
   - When invoking `qemu-system-x86_64` or `qemu-system-aarch64`, ALWAYS mount shared disk/GGUF images with `readonly=on` or `snapshot=on` and bind host test ports dynamically (`hostfwd=tcp::0-:22`) or via worktree-local Unix sockets (`./qemu-serial.sock`) so parallel QEMU runs never collide.

---

## 3. Mandatory Git Workflow & Commit Discipline
Every agent MUST use Git continuously as a fine-grained safety checkpoint system:

1. **Branch & Worktree Isolation:**
   - Never commit directly to `main` during parallel execution.
   - Every worker operates in an isolated Git worktree on branch `feat/<crate-name>/<short-task>` (e.g., `feat/syscall-tools/procfs-health`).
   - Run `git status` and `git branch --show-current` before editing any file to verify worktree isolation.
2. **Micro-Commit Cadence (Commit Early, Commit Often):**
   - Create an atomic commit after **every** completed function, syscall handler, or passing unit test—never accumulate more than ~150 lines or >15 minutes of uncommitted work.
   - **Pre-Commit Gate:** Every commit MUST compile cleanly for BOTH static `musl` targets on its owned crate first:
     `cargo check --target x86_64-unknown-linux-musl -p <owned-crate> && cargo check --target aarch64-unknown-linux-musl -p <owned-crate>` (plus `cargo test -p <owned-crate> --lib` on host-testable logic).
3. **Conventional Commit Format:**
   - Use `<type>(<crate>): <imperative summary>` (`feat`, `fix`, `refactor`, `test`, `chore`, `docs`).
   - Example: `feat(kernel-reflex): add non-blocking /dev/kmsg epoll reader`
4. **Banned Destructive Git Commands:**
   - NEVER run `git reset --hard`, `git checkout -- .`, `git restore .`, `git clean -fd`, or `git push --force`. If an approach fails, stash or create a clean revert/branch so work remains inspectable.
   - NEVER enable `extensions.worktreeConfig` in `.git/config`.
5. **Sequential Integration & Opus 5.5 Merge Gate:**
   - `coordinator` (`gemini-4-carbon` High) rebases completed worker branches onto `main` **one branch at a time** and hands the candidate diff to `@verifier` (`claude-opus-5-5-high`) BEFORE fast-forwarding `main`.
   - `@verifier` executes four mandatory checks on every candidate branch:
     1. **Zero-Userland, Zero-C/C++ & Unsafe Audit:** Grep/Cargo.lock/AST audit confirming zero `std::process::Command`, zero `/bin/sh` invocations, zero C/C++ build dependencies (`cc`/`cmake`/`*-sys` C wrappers), and documented safety invariants on every `unsafe` block (`seccomp`, `sched_setscheduler`, `fork`, `mmap`).
     2. **Dual-Target Full Static Release Build:** `cargo build --release --target x86_64-unknown-linux-musl && cargo build --release --target aarch64-unknown-linux-musl`.
     3. **ELF Linkage & Single-File `initramfs` Verification:** `readelf -d` / `file` confirming static PIE/ELF with zero `NEEDED` shared libraries, and `cpio -t` confirming `initramfs.cpio` contains strictly `/init`.
     4. **Headless QEMU Smoke Test (`x86_64` KVM + `aarch64` TCG):** Boot `initramfs.cpio` under both `qemu-system-x86_64 -enable-kvm` (`< 400 ms` boot) and `qemu-system-aarch64` (`panic=-1`, `readonly=on`) verifying `PID 1` mounts VFS, locks `seccomp` `execve`, and reaches the ready prompt cleanly.
   - Only after `@verifier` posts `APPROVED` on the swarm board may `coordinator` fast-forward `main` and tag green milestones (`git tag -a v0.1.0-m1 -m "..."`).

---

## 4. Subsystem Technical Requirements

### A. PID 1 Lifecycle & Hardening (`crates/pid1-init`)
- Mount `/proc` (`proc`), `/sys` (`sysfs`), `/sys/fs/cgroup` (`cgroup2`), `/dev` (`devtmpfs`), `/tmp` (`tmpfs`), and `/models` (`ext4`, `MS_RDONLY` if `/dev/vda` present) via `rustix::fs::mount` on startup.
- Install BPF `seccomp` filter (`PR_SET_NO_NEW_PRIVS` + `SECCOMP_SET_MODE_FILTER`) returning `SECCOMP_RET_ERRNO | EPERM` on `SYS_execve` and `SYS_execveat` while permitting all other syscalls (including `clone`/`fork` for in-binary `!chaos` fault children).
- Register explicit handlers for `SIGTERM`, `SIGINT`, and `SIGCHLD`; run a non-blocking zombie reaper (`waitpid(-1, WNOHANG)`).
- Provide `!prove-noshell` (attempts `execve("/bin/sh")` in a forked child to demonstrate live `EPERM`) and `!chaos {memhog|netdrop|stop}` fault-injection triggers for live self-healing verification.
- Execute clean shutdown/restart via `rustix::fs::sync()` + `reboot(2)`.

### B. Syscall-Native Tooling (`crates/syscall-tools`)
- Implement every `SysAdminTool` variant purely in-process (`rustix`, `procfs`, `statvfs`, `rtnetlink`). Gate Stage-2 SBC hardware `I2C`/`GPIO` `ioctl` handlers behind `--features stage2-hw`.
- Pre-filter, sort, and cap outputs in Rust (e.g., max 15 processes sorted by RSS) so raw tables never bloat LLM KV-cache prefill.

### C. Pure-Rust Constrained Gemma Inference (`crates/llm-harness`)
- **Two-Tier Google Gemma Model Profiles:**
  1. **Default (`FunctionGemma-270M`, 278 MB `Q8_0`):** `ggml-org/functiongemma-270m-it-GGUF` (`gemma3` arch) via `candle_transformers::models::quantized_gemma3`, fitting inside a 512 MB RAM VM.
  2. **Edge Profile (`Gemma 4 E2B`, 2.71 GB `Q4_0`):** `ggml-org/gemma-4-E2B-it-GGUF` (`gemma4` arch) via a custom pure-Rust **`quantized_gemma4`** GGUF loader in `crates/llm-harness` porting `candle_transformers::models::gemma4::text` geometry + Per-Layer Embeddings (PLE) onto `gguf_file` / `QMatMul`.
- Map GGUF weights read-only via `memmap2` (`mmap(2)` **without `mlock`**) so inactive PLE rows and weights remain lazily paged by the Linux page cache over `virtio-blk`.
- Compile `SysAdminTool`'s `schemars::JsonSchema` into a **deterministic pure-Rust DFA/FSM token logit masker** so invalid JSON or hallucinated tools have `-inf` logit (`0.0` probability).
- Evaluate the ~120-token system prompt once at boot and cache its KV-cache prefix across turns.
- Pin token generation threads to **2 CPU cores** under `SCHED_IDLE` (`sched_setaffinity` + `sched_setscheduler`) so remaining cores stay stutter-free.

### D. Console, 3-Tier Safety & Kernel Reflexes (`crates/console-io`, `crates/kernel-reflex`)
- **Tier-0 Fast Path (`< 0.1 ms`):** Prefix `!` commands (`!ps`, `!df`, `!mem`, `!net`, `!gov`, `!kill`, `!prove-noshell`, `!chaos`, `!auto`, `!reboot`) bypass LLM inference and execute `syscall-tools` directly.
- **Tier-1 Agent Path:** Plain-English input over raw UART (`/dev/ttyS0`, `/dev/ttyAMA0`, or `/dev/console`) or embedded pure-Rust `sunset` (`sunset-async` Ed25519 SSH2) routes through the DFA-constrained Gemma inference loop.
- **3-Tier Syscall Safety & Watchdog Rollback:**
  - `ReadOnly`: Executes immediately.
  - `Reversible` (`rtnetlink` link/addr/MTU, `sysctl`, CPU governor): Captures pre-mutation `StateSnapshot`, arms `/dev/watchdog` + health check probe, and **auto-rolls back** within seconds if connectivity/health fails before `/dev/watchdog` expires.
  - `Destructive` (`kill`, `reboot`; `pid <= 1` hard-rejected): Prompts `[y/N]` displaying target PID/comm unless `!auto on` is toggled.
- **Kernel Reflexes (`epoll`):** Watch `/dev/kmsg`, `NETLINK_KOBJECT_UEVENT`, and `/proc/pressure/{memory,cpu,io}` via non-blocking `epoll`, surfacing asynchronous `[reflex]` alerts directly to active UART/SSH sessions.

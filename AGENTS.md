# Project: Bare-Kernel ARM64 PID 1 Syscall Agent OS

## 1. Core Architecture & Invariants
We are building a single-binary, zero-shell, 100% offline AI-native operating system userland in Rust that boots directly on top of a mainline ARM64 Linux kernel as `/init` (`PID 1`).
- **Target Triple:** `aarch64-unknown-linux-musl` (100% static binary; zero `glibc`, zero dynamic `.so` dependencies).
- **Zero-Userland Invariant:** NEVER invoke `/bin/sh`, `bash`, `std::process::Command`, BusyBox, `systemd`, `udev`, or GNU coreutils. None of these binaries exist in the target `initramfs`.
- **Target Hardware:**
  - **Stage 1 (QEMU Reference):** `qemu-system-aarch64` (`-M virt -cpu cortex-a76 -smp 4 -m 4G`) booting an ARM64 Linux `Image` + single-binary `initramfs.cpio` + virtio block drive holding GGUF weights.
  - **Stage 2 (Custom SBC Co-Design):** Stripped ARM64 PCB (RK3588/RK3576 LGA core, QSPI NOR U-Boot Falcon boot, M.2 PCIe Gen3 NVMe weight vault, USB-C UART0 console, I2C `INA3221` rail telemetry, `TPS3851` hardware watchdog, physical flash/PHY air-gap switches).

---

## 2. Parallel Swarm Topology, Model Routing & File Ownership
This repository uses cross-model multi-agent orchestration (`/swarm`, `/teamwork`, and isolated Git worktrees). Every role MUST adhere to its assigned model tier, reasoning effort, and exclusive file write scope:

| Role / Agent | Required Model & Effort | Exclusive Write Scope | Forbidden Paths (Read-Only) |
| :--- | :--- | :--- | :--- |
| **`coordinator`** | **`gemini-4-carbon`** (`effort: high` / `gemini-4-carbon-high`) | Root `Cargo.toml`, `Cargo.lock`, `crates/abi-contract/**`, `.agents/**`, `Justfile` | Worker implementation internals during active sprints |
| **`verifier`** | **`claude-opus-5-5-high`** (`Claude Opus 5.5` at `effort: high`) | `tests/**`, `scripts/qemu-smoke.sh` (Audit, static ELF check, QEMU boot gate) | All production `crates/**` and root `Cargo.toml` |
| **`worker-init`** | `gemini-4-hydrogen-high` (or default worker model) | `crates/pid1-init/**` (VFS mounts, signal handlers, zombie reaper, `reboot(2)`, main wiring) | All other `crates/*` and root `Cargo.toml` |
| **`worker-syscalls`** | `gemini-4-hydrogen-high` (or default worker model) | `crates/syscall-tools/**` (`rustix`, `procfs`, `statvfs`, `rtnetlink`, I2C/GPIO `ioctl` handlers) | All other `crates/*` and root `Cargo.toml` |
| **`worker-llm`** | `gemini-4-hydrogen-high` (or default worker model) | `crates/llm-harness/**` (`llama-cpp-2`, JSON Schema -> GBNF compiler, KV pinning, 2-core `SCHED_IDLE` decode) | All other `crates/*` and root `Cargo.toml` |
| **`worker-console`** | `gemini-4-hydrogen-high` (or default worker model) | `crates/console-io/**` (`/dev/ttyAMA0` raw UART REPL, Tier-0 `!` parser, embedded `russh` Ed25519 server) | All other `crates/*` and root `Cargo.toml` |
| **`worker-reflex`** | `gemini-4-hydrogen-high` (or default worker model) | `crates/kernel-reflex/**` (`epoll` loop over `/dev/kmsg`, `NETLINK_KOBJECT_UEVENT`, cgroup v2 PSI, `/dev/watchdog` rollback) | All other `crates/*` and root `Cargo.toml` |

### Model & Swarm Enforcement Rules
1. **Coordinator Model Lock:** Primary orchestration MUST run on `gemini-4-carbon` with `high` reasoning effort (`agy --model gemini-4-carbon --effort high`). Do NOT downgrade coordinator reasoning effort or use fixed-effort `Orchestrator` mode when managing `/swarm` merges and ABI contracts.
2. **Adversarial Cross-Model Verification:** `@verifier` MUST be pinned to `claude-opus-5-5-high` (defined in `.agents/agents/verifier.md`). Never allow the same model family that wrote a crate diff to self-certify a merge gate, and never weaken or delete test assertions to make a check pass.
3. **Phase-0 Gate:** Parallel workers MUST NOT start until `coordinator` commits the workspace skeleton and freezes `crates/abi-contract` (`SysAdminTool`, `ToolResult`, `KernelEvent`, and shared traits) on `main`.
4. **Interface Change Protocol:** If a worker needs a new variant in `SysAdminTool` or a new crate dependency in `Cargo.toml`, do NOT edit shared files directly. Post an `@coordinator` request on the swarm board specifying the exact signature or dependency, wait for the `main` commit, and rebase.
5. **Zero Shared Mutable Host State:**
   - Never share `CARGO_TARGET_DIR` across concurrent agents (prevents `.cargo-lock` stalls). Each Git worktree uses its own local `./target` or worker-scoped `/tmp/target-<worker-name>`.
   - When invoking `qemu-system-aarch64`, ALWAYS mount shared disk/GGUF images with `readonly=on` or `snapshot=on` and bind host test ports dynamically (`hostfwd=tcp::0-:22`) or via worktree-local Unix sockets (`./qemu-serial.sock`) so parallel QEMU runs never collide.

---

## 3. Mandatory Git Workflow & Commit Discipline
Every agent MUST use Git continuously as a fine-grained safety checkpoint system:

1. **Branch & Worktree Isolation:**
   - Never commit directly to `main` during parallel execution.
   - Every worker operates in an isolated Git worktree on branch `feat/<crate-name>/<short-task>` (e.g., `feat/syscall-tools/procfs-health`).
   - Run `git status` and `git branch --show-current` before editing any file to verify worktree isolation.
2. **Micro-Commit Cadence (Commit Early, Commit Often):**
   - Create an atomic commit after **every** completed function, syscall handler, or passing unit test—never accumulate more than ~150 lines or >15 minutes of uncommitted work.
   - **Pre-Commit Gate:** Every commit MUST compile cleanly for its owned crate first:
     `cargo check --target aarch64-unknown-linux-musl -p <owned-crate>` (plus `cargo test -p <owned-crate> --lib` on host-testable logic).
3. **Conventional Commit Format:**
   - Use `<type>(<crate>): <imperative summary>` (`feat`, `fix`, `refactor`, `test`, `chore`, `docs`).
   - Example: `feat(kernel-reflex): add non-blocking /dev/kmsg epoll reader`
4. **Banned Destructive Git Commands:**
   - NEVER run `git reset --hard`, `git checkout -- .`, `git restore .`, `git clean -fd`, or `git push --force`. If an approach fails, stash or create a clean revert/branch so work remains inspectable.
   - NEVER enable `extensions.worktreeConfig` in `.git/config`.
5. **Sequential Integration & Opus 5.5 Merge Gate:**
   - `coordinator` (`gemini-4-carbon` High) rebases completed worker branches onto `main` **one branch at a time** and hands the candidate diff to `@verifier` (`claude-opus-5-5-high`) BEFORE fast-forwarding `main`.
   - `@verifier` executes four mandatory checks on every candidate branch:
     1. **Zero-Userland & Unsafe Audit:** Grep/AST audit confirming zero `std::process::Command`, `/bin/sh` invocations, unguarded `unsafe` blocks, or PID 1 signal hazards.
     2. **Full Static Build:** `cargo zigbuild --release --target aarch64-unknown-linux-musl`
     3. **ELF Linkage Verification:** `readelf -d` / `file` confirming a static ELF with zero `NEEDED` shared libraries.
     4. **Headless QEMU Smoke Test:** Boot `initramfs.cpio` under `qemu-system-aarch64` (`panic=-1`, `snapshot=on`) verifying `PID 1` reaches the ready prompt cleanly.
   - Only after `@verifier` posts `APPROVED` on the swarm board may `coordinator` fast-forward `main` and tag green milestones (`git tag -a v0.1.0-m1 -m "..."`).

---

## 4. Subsystem Technical Requirements

### A. PID 1 Lifecycle (`crates/pid1-init`)
- Mount `/proc` (`proc`), `/sys` (`sysfs`), `/dev` (`devtmpfs`), and `/tmp` (`tmpfs`) via `rustix::fs::mount` on startup.
- Register explicit handlers for `SIGTERM`, `SIGINT`, and `SIGCHLD`; run a non-blocking zombie reaper (`waitpid(-1, WNOHANG)`).
- Execute clean shutdown/restart via `rustix::fs::sync()` + `reboot(2)`.

### B. Syscall-Native Tooling (`crates/syscall-tools`)
- Implement every `SysAdminTool` variant purely in-process (`rustix`, `procfs`, `statvfs`, `rtnetlink`).
- Pre-filter, sort, and cap outputs in Rust (e.g., max 15 processes by RSS) so raw tables never bloat LLM KV-cache prefill.

### C. Constrained Local Inference (`crates/llm-harness`)
- Target 1B–3B GGUF weights (`Qwen2.5-Coder-1.5B-Instruct`, `Hammer2.1-1.5B`, `FunctionGemma-270M`).
- Compile `SysAdminTool`'s `schemars::JsonSchema` into a **GBNF grammar** enforced inside `llama-cpp-2`'s sampler so invalid JSON or shell hallucinations have zero probability.
- Map GGUF weights read-only via `mmap(2)` **without `mlock`** so the Linux page cache remains elastic under workload memory pressure.
- Evaluate the ~120-token system prompt once at boot and keep its KV-cache sequence pinned across turns.
- Pin token generation (`tg`) to **2 CPU cores** under `SCHED_IDLE` (`sched_setaffinity` + `sched_setscheduler`) to avoid memory-bus contention and leave remaining cores stutter-free.

### D. Console & Kernel Reflexes (`crates/console-io`, `crates/kernel-reflex`)
- **Tier-0 Fast Path (0.1 ms):** Prefix `!` commands (`!ps`, `!df`, `!mem`, `!gov`, `!kill`, `!reboot`) bypass `llama.cpp` and execute `syscall-tools` directly.
- **Tier-1 Agent Path:** Plain-English input routes through the GBNF-locked inference loop over `/dev/ttyAMA0` or embedded `russh`.
- **Reflexes & Watchdog:** Watch `/dev/kmsg`, `NETLINK_KOBJECT_UEVENT`, and cgroup v2 PSI via `epoll`. Snapshot network/mount state before mutating syscalls and roll back automatically if health checks fail before `/dev/watchdog` expires.

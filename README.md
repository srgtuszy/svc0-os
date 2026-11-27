# `svc0-os` — Bare-Kernel Pure-Rust `PID 1` Syscall Agent OS

`svc0-os` is an experimental bare-kernel Linux userland written in **100% memory-safe Rust** (`zero C/C++`, `zero glibc`, `zero /bin/sh`) where `initramfs.cpio` contains **strictly one static ELF binary: `/init` (`PID 1`)**.

On boot, `/init` mounts VFS, installs a classic BPF `seccomp` filter permanently returning `EPERM` on `execve(2)` and `execveat(2)` across the entire machine, brings up networking via `rtnetlink`, starts an embedded pure-Rust Ed25519 SSH2 server (`sunset`), and runs Google's **`FunctionGemma-270M`** and **`Gemma 4 E2B`** 100% offline off a read-only `mmap`'d `virtio-blk` drive—constrained by a deterministic 531-state JSON-Schema DFA logit masker and guarded by a dead-man's-switch `/dev/watchdog` rollback loop.

---

## Measured Benchmarks (`v0.1.0`)

Measured inside rootless Podman QEMU micro-VMs on an 8C/16T AMD Ryzen 7 7700 (`x86_64` KVM + ARM64 `cortex-a76` TCG software emulation):

| Metric | `x86_64` KVM · 512 MB · `FunctionGemma-270M` (`Q8_0`, `-smp 2`) | `aarch64` TCG · 512 MB · `FunctionGemma-270M` (`Q8_0`, `-smp 2`) | `x86_64` KVM · 4 GB · `Gemma 4 E2B` (`Q4_0`, `-smp 4`) |
| :--- | :--- | :--- | :--- |
| **Stripped static `/init` (`= entire initramfs.cpio`)** | **`6.27 MiB`** (`init` only, `0 NEEDED` libs) | **`5.38 MiB`** (`init` only, `0 NEEDED` libs) | **`6.27 MiB`** (`init` only, `0 NEEDED` libs) |
| **Stripped `CONFIG_MODULES=n` Linux 6.12.8 kernel** | `7.80 MiB` (`vmlinuz-x86_64`) | `21.47 MiB` (`Image-aarch64`) | `7.80 MiB` (`vmlinuz-x86_64`) |
| **Cold boot → `SVC0_READY` (`PID 1` + SSH2 + `seccomp`)** | **`190 ms`** | **`560 ms`** (emulated) | **`200 ms`** |
| **Tier-0 `!mem` deterministic syscall latency** | **`35 µs`** | `736 µs` | **`72 µs`** |
| **Embedded pure-Rust `sunset` SSH2 `exec` (`!ping </dev/null`)** | **`91 ms`** (`rc=0`) | **`81 ms`** (`rc=0`) | **`90 ms`** (`rc=0`) |
| **Guest `AnonRSS` / `PageCache` (`VmLck = 0`)** | **`251.3 MiB`** / `129.0 MiB` | `317.9 MiB` / `88.5 MiB` | **`1.14 GiB`** / **`1.06 GiB`** *(1.32 GB PLE lazy-paged)* |
| **2-core `SCHED_IDLE` constrained decode (warm / cold VM)** | **`24–30 tok/s`** (`~840 ms` cold VM) | `0.4 tok/s` (TCG) | **`3.3–3.6 tok/s`** (`2.5 s` warm) |
| **Active C/C++ build dependencies (`cc`, `cmake`, `ring`, `llama.cpp`)** | **`0`** | **`0`** | **`0`** |

---

## Why Put a Constrained Model Inside `PID 1`—and How Is It Kept Safe?

Most "AI sysadmin" tools wrap an LLM around `bash` inside a 1 GB container—giving probabilistic text generation full `execve("/bin/sh", "-c", ...)` authority. `svc0-os` inverts every layer of that design behind **five orthogonal hardware/kernel walls**:

1. **Zero-Userland VFS + Kernel BPF `seccomp` `execve` Lock:**
   `initramfs.cpio` contains literally one file (`init`). At boot, `PID 1` loads a 7-instruction BPF `seccomp` program (`PR_SET_NO_NEW_PRIVS` + `SECCOMP_SET_MODE_FILTER`) returning `EPERM` on `SYS_execve` and `SYS_execveat`. Even if an attacker wrote an ELF binary into `/tmp` (`tmpfs`), the Linux kernel refuses to execute it (`!prove-noshell`).
2. **OOM-Isolated Forked `gemma-worker` (`oom_score_adj = 500`, `SCHED_IDLE` 2-Core Pinning):**
   Because Linux panics if `PID 1` runs out of memory, `/init` forks an in-binary `gemma-worker` child *before* spawning threads (inheriting the `execve=EPERM` `seccomp` lock, with `PR_SET_PDEATHSIG=SIGKILL` and `oom_score_adj=500`) that communicates with `PID 1` over length-prefixed pipes. All ML threads (`gemma-infer` + `candle-bp-*`) are pinned to at most **2 CPU cores under `SCHED_IDLE`**, leaving remaining cores stutter-free for UART, SSH2, and `epoll` reflexes.
3. **531-State JSON-Schema Byte DFA + Sparse `mmap` `lm_head`:**
   `crates/llm-harness` compiles [`SysAdminTool`](crates/abi-contract/src/lib.rs)'s schema into an ASCII byte DFA + cached vocabulary trie over Gemma's 262,144-token SentencePiece vocabulary. Disallowed tokens receive `-inf` logit (`0.0` probability), and `LazyMmapTable::matvec_subset` evaluates `BlockQ8_0`/`BlockQ4_0` dot products *only* for DFA-valid token IDs at each decode step—cutting 262k-vocab `lm_head` compute and `RssFile` page faults by >200× with 0-ULP bit-identical logits.
4. **3-Tier Syscall Safety & `/dev/watchdog` Dead-Man's-Switch Rollback:**
   - **`ReadOnly`** (`ps`, `mem`, `df`, `net`, `psi`, `kmsg`, `hw`): Executes immediately in-process (`rustix`, `procfs`, `statvfs`), pre-sorted and capped (max 15 processes by RSS) so raw tables never bloat KV cache.
   - **`Reversible`** (`SetLinkState`, `SetCpuGovernor`, `WriteSysctl`): Captures a pre-mutation `StateSnapshot`, pauses background watchdog keepalives (`ProbePetPauseGuard`), mutates kernel state, and runs `health_probe`. If connectivity/link carrier drops (e.g., bringing `eth0` or `lo` down over SSH), `kernel-reflex` **automatically restores the snapshot and default route within 250 ms** before hardware `/dev/watchdog` (`i6300esb` / `sp805`) resets the VM.
   - **`Destructive`** (`KillProcess`, `SystemReboot`): Hard-rejects `pid <= 1`, own `Tgid`, and non-leader thread IDs (`fail-closed` via `/proc/<pid>/status` `Tgid`), and prompts per-session `[y/N]` displaying target PID/comm/RSS unless `!auto on` is toggled for that session.
5. **Asynchronous `epoll` Kernel Reflexes:**
   A non-blocking `epoll` reactor watches `/dev/kmsg` (8 KiB records), `NETLINK_KOBJECT_UEVENT`, and cgroup v2 PSI (`/proc/pressure/{memory,cpu,io}`), streaming live `[reflex]` alerts to active UART and SSH sessions and feeding recent kernel events into Tier-1 inference context.

```mermaid
flowchart LR
    subgraph Host["Host (Rootless Podman + /dev/kvm)"]
        UART["Raw UART Console"]
        SSH["OpenSSH Client (127.0.0.1:2222)"]
        BLK["Read-Only virtio-blk (Gemma GGUF ext4)"]
    end

    subgraph Guest["Stripped CONFIG_MODULES=n Linux 6.12.8 Kernel"]
        subgraph PID1["/init (PID 1 — Static musl Pure-Rust ELF, seccomp execve=EPERM)"]
            CON["console-io (Tier-0 ! + ReplSession + sunset SSH2)"]
            REF["kernel-reflex (epoll kmsg/PSI/uevent + /dev/watchdog Rollback)"]
            SYS["syscall-tools (rustix, procfs, statvfs, rtnetlink)"]
            CHAOS["!chaos (fork-only memhog / netdrop)"]
        end
        GW["gemma-worker (forked child, oom_score_adj=500, 2-core SCHED_IDLE)<br/>LazyGemma3Model & quantized_gemma4 + 531-state JSON DFA"]
    end

    UART <--> CON
    SSH <--> CON
    BLK -- "mmap(PROT_READ), VmLck=0" --> GW
    CON -- "Tier-0 !cmd (35 µs)" --> REF
    CON -- "Tier-1 English (pipe)" --> GW
    GW -- "Schema-valid SysAdminTool" --> REF
    REF -- "Snapshot -> Execute / Auto-Rollback" --> SYS
    CHAOS -. "PSI / kmsg spike" .-> REF
```

---

## Pure-Rust Gemma 3 & Gemma 4 Engineering Notes

- **Zero-`mlock` Lazy `mmap` Embeddings (`Gemma 4 E2B` & `FunctionGemma-270M`):**
  Upstream `candle-transformers` `quantized_gemma3::ModelWeights::from_gguf` eagerly dequantizes `token_embd.weight` (`262,144 × 640 × 4 B = 640 MiB` F32) onto the heap, which OOM-panics a 512 MB micro-VM, and has no quantized `gemma4` GGUF loader. `crates/llm-harness` implements custom pure-Rust **`LazyGemma3Model`** and **`quantized_gemma4`** loaders backed by `LazyMmapTable`, dequantizing only single `Q4_0`/`Q8_0` rows per input token directly from the `memmap2` mapping. For `Gemma 4 E2B` (`2.71 GB` `Q4_0`), the **1.32 GB Per-Layer Embeddings (`per_layer_token_embd.weight`)** table stays 100% lazily paged by the Linux kernel page cache over `virtio-blk` (`AnonRSS = 1.14 GiB`), alongside full `shared_kv_layers` donor reuse (`15 - (is_swa ? 2 : 1)`), `rope_freqs.weight` proportional RoPE, unweighted `V` RMS norm, and zero-copy `n_head_kv == 1` GQA decoding.
- **Upstream Bugs Caught During Adversarial Verification:**
  1. `candle-transformers 0.11.1` (`quantized_gemma3.rs:60`) applies `silu` (SwiGLU) instead of Gemma 3's `gelu_pytorch_tanh` (GeGLU) in quantized MLP layers; fixing this to GeGLU plus SentencePiece negative-rank BPE merging took `FunctionGemma-270M` to `10/10` multi-intent routing parity against a clean-room dense GeGLU reference.
  2. `sunset 0.6.0` echoed `SSH_MSG_CHANNEL_EOF` immediately on client stdin EOF (`ssh host cmd </dev/null`) and lacked server `exit-status` emission; a minimal 0BSD pure-Rust patch in `vendor/sunset*` (`#![forbid(unsafe_code)]`) delivers clean half-duplex `exec` output and exact POSIX exit codes (`20/20` consecutive OpenSSH runs).

---

## Quickstart (100% Rootless `podman` — Zero `sudo`)

Prerequisites: Linux host with rootless `podman`, `rustup` (`x86_64-unknown-linux-musl` and `aarch64-unknown-linux-musl` targets), and `/dev/kvm` access for KVM acceleration.

```bash
# 1. Build the rootless Podman toolchain image & stripped CONFIG_MODULES=n kernels (x86_64 + aarch64)
podman build -t localhost/svc0-builder:latest -f Containerfile .
./scripts/podman-run.sh just kernels

# 2. Boot the 512 MB FunctionGemma-270M Show HN demo under x86_64 KVM (auto-attaches TTY and publishes SSH on 127.0.0.1:2222, or next free port)
./scripts/podman-run.sh just demo

# 3. Or boot the 4 GB Gemma 4 E2B PLE mmap showcase under x86_64 KVM
./scripts/podman-run.sh just demo-gemma4

# 4. Or boot the ARM64 static binary under qemu-system-aarch64 (cortex-a76)
./scripts/podman-run.sh just demo-arm64
```

### Try the 45-Second Self-Healing Walkthrough Inside `just demo`

```text
svc0# !prove-noshell
[noshell] sh_exists=false, execve("/bin/sh") -> EPERM (blocked by kernel BPF seccomp)

svc0# !mem
[ok] get_memory_stats (ReadOnly, 35 us)

svc0# !chaos memhog 64
[chaos] spawned chaos-memhog child pid=42 (64 MiB)
[reflex] PSI Memory pressure spike: some_avg10=...

svc0# what processes are using the most memory?
[gemma] {"tool": "list_processes", "limit": 15} (...)

svc0# !kill 42 SIGKILL
Confirm destructive kill_process on pid=42 ("chaos-memhog", ...)? [y/N] y

svc0# !link lo down
[rollback] set_link_state auto-reverted (interface lo lost UP state / carrier) -> restored lo (up=true, mtu=65536)
```

`./scripts/podman-run.sh just demo` automatically attaches an interactive TTY and publishes the VM's SSH port directly on host `127.0.0.1:2222` (or the next free localhost port printed in the boot banner if `2222` is already in use; override with `SVC0_SSH_PORT`). While the VM is running, connect from another host terminal directly into `PID 1`'s embedded pure-Rust SSH2 server (zero `sshd`, zero `/bin/sh`):

```bash
ssh -o StrictHostKeyChecking=no -p 2222 admin@127.0.0.1 '!ping'
ssh -o StrictHostKeyChecking=no -p 2222 admin@127.0.0.1
```

### Run the Full 4-Gate Audit & Dual-Architecture QEMU Verification Suite

```bash
./scripts/podman-run.sh just smoke
```

Executes `tests/audit-unsafe.py` (`99/99` `unsafe` sites documented, `0` subprocesses, `0` C/C++ crates), workspace unit tests + 4 adversarial stress suites (`reflex-stress`, `syscall-stress`, `llm-stress`, `console-stress` — `124` tests total), ELF `NEEDED` / single-file `cpio` verification, and headless QEMU functional gates across `x86_64` KVM and `aarch64` TCG.

---

## Repository Layout

| Path | Description |
| :--- | :--- |
| [`crates/abi-contract`](crates/abi-contract) | Frozen `SysAdminTool` JSON-Schema enum, 3-tier `ToolSafetyClass`, `StateSnapshot`, `KernelEvent`, and traits |
| [`crates/pid1-init`](crates/pid1-init) | `/init` (`PID 1`): VFS mounts, BPF `seccomp` `execve` lock, zombie reaper, `!chaos` injectors, forked `gemma-worker` |
| [`crates/syscall-tools`](crates/syscall-tools) | Pure-Rust `procfs`, `statvfs`, `rtnetlink`, boot networking, `Tgid`-guarded `kill`, and Stage-2 `INA3221` stubs (`stage2-hw`) |
| [`crates/llm-harness`](crates/llm-harness) | Pure-Rust GGUF BPE tokenizer, `LazyGemma3Model`, custom `quantized_gemma4` PLE `mmap` loader, 531-state JSON DFA, `SCHED_IDLE` |
| [`crates/console-io`](crates/console-io) | `< 0.1 ms` Tier-0 `!` parser, bounded `ReplSession`, raw UART console, and embedded `sunset` Ed25519 SSH2 server |
| [`crates/kernel-reflex`](crates/kernel-reflex) | Non-blocking `epoll` monitor (`/dev/kmsg`, uevent, PSI), `/dev/watchdog` driver, and dead-man's-switch auto-rollback |
| [`tests/`](tests) | Adversarial stress suites (`reflex-stress`, `syscall-stress`, `llm-stress`, `console-stress`), `audit-unsafe.py`, `qemu_functional.py` |

## License

Apache-2.0 (`vendor/sunset*` under `0BSD`).

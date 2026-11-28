# `svc0-os` (`v0.2.0`) — Conversational Pure-Rust `PID 1` Agent Linux for Raspberry Pi 5

`svc0-os` is a bare-kernel Linux operating system written in **100% memory-safe Rust** (`zero C/C++`, `zero glibc` in `/init`, `zero /bin/sh` injection surface) where `initramfs.cpio` contains **strictly one static ELF binary: `/init` (`PID 1`)**.

Designed for **Raspberry Pi 5 (4 GB / 8 GB, SD & PCIe NVMe)** as well as `x86_64` KVM and `aarch64` micro-VMs, `svc0-os` lets you administer a real, persistent Linux machine in **plain conversational English**—installing official **Alpine Linux `musl` packages**, configuring files, supervising daemons in `cgroup v2` slices, and automatically rolling back broken mutations via hardware `/dev/watchdog`—without memorizing CLI flags or exposing `/bin/sh` to an LLM.

---

## Core `v0.2.0` Architecture & Five Kernel Security Walls

1. **Scoped Kernel BPF `seccomp` (`gemma-worker` `execve = EPERM`):**
   `/init` forks an OOM-isolated `gemma-worker` child (`oom_score_adj = 500`, `SCHED_IDLE` 2-core pinning) that installs a 7-instruction BPF `seccomp` program (`PR_SET_NO_NEW_PRIVS` + `SECCOMP_SET_MODE_FILTER`) permanently returning `EPERM` on `SYS_execve` and `SYS_execveat`. Even if inference were compromised, the Linux kernel forbids the LLM process from spawning processes (`!prove-noshell`).
2. **Pure-Rust Alpine `APK` v2 Package Manager (`crates/pkg-manager`, `#![forbid(unsafe_code)]`):**
   Pulls official Alpine Linux `v3.21` (`x86_64` & `aarch64`) packages over pure-Rust HTTP/1.1, verifies `.SIGN.RSA*` PKCS#1 v1.5 signatures against pinned Alpine release keys + `C:Q1` SHA-1 control digests + `.PKGINFO` `datahash` SHA-256 checksums before touching disk, resolves `so:`/`cmd:` dependency DAGs, strips execute bits from any shell binary (`sh`/`ash`/`bash`/`busybox`), and commits atomically onto persistent `/data` `OverlayFS` with full `StateSnapshot` rollback.
3. **Zero-Shell `cgroup v2` Process & Daemon Supervisor (`crates/svc-supervisor`):**
   Executes installed binaries exclusively via a single audited `execve_verified(path, argv, envp)` boundary (never `/bin/sh -c`, rejecting `#!` scripts and any binary whose live SHA-256 differs from `/var/lib/svc0/pkgdb.json`), isolates each service in `/sys/fs/cgroup/svc0.slice/<service>` (`memory.max`, `pids.max`, `PR_SET_NO_NEW_PRIVS`), captures 64 KiB ring-buffered stdout/stderr logs, and mounts `/tmp`, `/var`, and `/models` with `MS_NOEXEC`.
4. **Multi-Turn Conversational ReAct Loop + Byte DFA (`crates/llm-harness`, `crates/console-io`):**
   Tool-selection steps are mathematically constrained by a KMP-filtered JSON-Schema byte DFA (`AgentDecision`: `{"action":"tool","tool":{...}}` | `{"action":"reply"}` over 26 typed OS tools, where `/bin/sh`, `/etc/wpa_supplicant/wpa_supplicant.conf`, and `pid <= 1` have `-inf` logit across every state), followed by live token-by-token plain-English reply streaming over SSH2 and UART with rolling session memory.
5. **3-Tier Safety & Hardware `/dev/watchdog` Auto-Rollback (`crates/kernel-reflex`):**
   - **`ReadOnly`** (`ps`, `mem`, `df`, `net`, `psi`, `kmsg`, `hw`, `pkg search/list`, `svc list`, `logs`, `cat`, `wifi status/scan`, diagnostic `--version`/`curl`): Executes immediately.
   - **`Reversible`** (`SetLinkState`, `SetCpuGovernor`, `WriteSysctl`, `InstallPackage`, `UpsertService`, `ControlService { start|restart }`, `WriteManagedFile`, `ConnectWifi`): Snapshots state, applies the mutation, runs liveness/TCP/carrier/Wi-Fi association health probes, and **automatically reverts** if a daemon crashes, fails to bind its port, drops link carrier, or fails WPA2/WPA3 association before `/dev/watchdog` (`i6300esb` / `sp805` / `bcm2835_wdt`) expires.
   - **`Destructive`** (`KillProcess`, `RemovePackage`, `ControlService { stop }`, mutating `RunPackageBinary`, `SystemReboot`): Prompts per-session `[y/N]` confirmation unless `!auto on` is toggled.

```mermaid
flowchart LR
    subgraph Operator["Operator (Plain English or ! Fast-Path)"]
        UART["UART (ttyS0 / RPi5 ttyAMA10)"]
        SSH["OpenSSH Client (sunset Ed25519)"]
    end

    subgraph Guest["Monolithic CONFIG_MODULES=n Linux Kernel (x86_64 / QEMU virt / RPi 5 rpi-6.12.y 4K)"]
        subgraph PID1["/init (PID 1 — Static musl Pure-Rust ELF)"]
            CON["console-io (8-Turn History + Streaming ReAct + SSH2)"]
            REF["kernel-reflex (epoll + 3-Tier Gate + Watchdog Rollback)"]
            PKG["pkg-manager (Pure-Rust Alpine APK + RSA Verify + OverlayFS)"]
            SUP["svc-supervisor (Verified-ELF execve + cgroup v2 + Log Rings)"]
            SYS["syscall-tools (Pure-Rust DHCPv4, DNS, rtnetlink, Managed Files)"]
        end
        GW["gemma-worker (seccomp execve=EPERM, oom_score_adj=500, 2-core SCHED_IDLE)<br/>Gemma 3 1B / Gemma 4 E2B / FunctionGemma-270M"]
        SVC["Supervised Alpine Daemons (cgroup v2, /var & /tmp MS_NOEXEC)"]
    end

    UART <--> CON
    SSH <--> CON
    CON <--> GW
    CON --> REF
    REF --> PKG
    REF --> SUP
    REF --> SYS
    SUP -- "fork + cgroup + argv execve" --> SVC
```

---

## Quickstart (100% Rootless `podman` — Zero `sudo`)

### 1. Build Toolchain & Monolithic `OverlayFS` Kernels (`x86_64` + `aarch64`)

```bash
podman build -t localhost/svc0-builder:latest -f Containerfile .
./scripts/podman-run.sh just kernels
```

### 2. Boot Interactive Persistent QEMU VM (`x86_64` KVM or `aarch64`)

```bash
# Fast 512 MB FunctionGemma-270M VM + persistent 1 GiB svc0-data OverlayFS disk
./scripts/podman-run.sh just boot

# Conversational Gemma 3 1B-IT (Q8_0, 2 GB RAM) + persistent OverlayFS disk
./scripts/podman-run.sh just boot-gemma3

# High-reasoning Gemma 4 E2B-IT PLE mmap profile (Q4_0, 4 GB RAM) + persistent OverlayFS disk
./scripts/podman-run.sh just boot-gemma4

# ARM64 Cortex-A76 VM
./scripts/podman-run.sh just boot-arm64
```

Connect from another terminal via standard OpenSSH (host key persists on `/data/overlay/upper/etc/ssh`):

```bash
ssh -o StrictHostKeyChecking=no -p 2222 admin@127.0.0.1
```

### 3. Build a Flashable Raspberry Pi 5 SD / M.2 NVMe Image (Gigabit Ethernet + Onboard Wi-Fi)

`just rpi5-image` builds `rpi-6.12.y` (`4K` pages, `CONFIG_MODULES=n`, built-in RP1 Gigabit Ethernet + CYW43455 SDIO Wi-Fi firmware + `overlays/`), pre-seeds RSA-verified Alpine `aarch64` `wpa_supplicant`, `iw`, and `wireless-regdb` onto `svc0-data`, and supports headless first-boot Wi-Fi via `SVC0_WIFI_SSID` / `SVC0_WIFI_PSK` (or editing `wifi.conf` directly on the FAT32 `BOOTFS` partition from any laptop):

```bash
# Build with optional headless first-boot Wi-Fi credentials baked into BOOTFS/wifi.conf:
SVC0_WIFI_SSID="MyHomeWiFi" SVC0_WIFI_PSK="MyPassphrase123" \
    ./scripts/podman-run.sh just rpi5-image gemma3-1b

# Or with Gemma 4 E2B (recommended for 4 GB / 8 GB Raspberry Pi 5):
./scripts/podman-run.sh just rpi5-image gemma4

# Flash to microSD or M.2 NVMe:
zstdcat artifacts/svc0-rpi5-gemma3-1b.img.zst | sudo dd of=/dev/sdX bs=4M conv=fsync status=progress
```

Once booted, manage Wi-Fi in plain English (*"scan for wifi networks"*, *"connect to wifi GuestNet with password ..."*) or via `!wifi [status|scan|connect <ssid> [psk]]` — guarded by automatic rollback to your previous working Wi-Fi network if association fails.

---

## Conversational & Tier-0 `!` Walkthrough

```text
svc0# how much free memory and disk space do I have?
[gemma] {"tool":"get_memory_stats"} (...)
[ok] get_memory_stats (ReadOnly, 38 us)
...
[reply] You have 1.42 GiB of RAM available out of 2.00 GiB total, and 968 MiB free on /data.

svc0# install darkhttpd and serve /var/www on port 8080
[gemma] {"tool":"install_package","name":"darkhttpd"} (...)
[ok] install_package (Reversible, ...)
  installed 2 package(s) [musl-1.2.5-r8, darkhttpd-1.16-r0] (8 verified files)
[gemma] {"tool":"upsert_service","service":"web","binary":"darkhttpd","args":["/var/www","--port","8080"],"port":8080} (...)
[ok] upsert_service (Reversible, ...)
  service 'web' running (pid=84, port=8080)
[reply] Installed darkhttpd from Alpine and started supervised service 'web' serving /var/www on TCP port 8080.

svc0# !pkg list
svc0# !svc list
svc0# !logs web 20
svc0# !prove-noshell
[noshell] sh_exists=false, execve("/bin/sh") -> EPERM (blocked by kernel BPF seccomp)
```

---

## Run the Full 5-Gate Audit & Dual-Architecture QEMU Verification Suite

```bash
./scripts/podman-run.sh just smoke
```

---

## Repository Layout

| Path | Description |
| :--- | :--- |
| [`crates/abi-contract`](crates/abi-contract) | `v0.2.0` `SysAdminTool` (26 tools), `AgentDecision`, `ToolSafetyClass`, `StateSnapshot`, `ConversationTurn`, and traits |
| [`crates/pid1-init`](crates/pid1-init) | `/init` (`PID 1`): VFS + ext4 label + `OverlayFS` mounts, scoped `gemma-worker` `seccomp`, streaming IPC, `CompositeSyscallExecutor` |
| [`crates/pkg-manager`](crates/pkg-manager) | `#![forbid(unsafe_code)]` pure-Rust Alpine `APK` v2 client, RSA-SHA1/SHA256 verifier, dependency solver, transactional rollback |
| [`crates/svc-supervisor`](crates/svc-supervisor) | Audited `execve_verified` (`ELF`-only + `pkgdb` SHA-256 verified), `cgroup v2` slices, 64 KiB log rings, TCP health probes |
| [`crates/syscall-tools`](crates/syscall-tools) | Pure-Rust 75 ms DHCPv4 client + background carrier watcher, `/etc` bootstrap, `procfs`/`statvfs`/`rtnetlink`, managed files |
| [`crates/llm-harness`](crates/llm-harness) | `Gemma 3` (`270M` / `1B`) & `Gemma 4 E2B` lazy-`mmap` loaders, KMP-filtered 2,180-state byte DFA, live English streaming |
| [`crates/console-io`](crates/console-io) | Multi-step ReAct REPL, rolling history, Tier-0 `!` shortcuts, RPi 5 `/dev/ttyAMA10` UART, persistent `sunset` Ed25519 SSH2 |
| [`crates/kernel-reflex`](crates/kernel-reflex) | Non-blocking `epoll` monitor (`/dev/kmsg`, uevent, PSI), `/dev/watchdog` driver, and dead-man's-switch auto-rollback |
| [`scripts/`](scripts) | Rootless Podman builders: `build-kernels.sh`, `build-kernel-rpi5.sh`, `mk-rpi5-image.sh`, `mk-data-disk.sh`, `qemu-smoke.sh` |
| [`tests/`](tests) | Adversarial stress suites (`reflex-stress`, `syscall-stress`, `llm-stress`, `console-stress`), `audit-unsafe.py`, `qemu_functional.py` |

## License

Apache-2.0 (`vendor/sunset*` under `0BSD`).

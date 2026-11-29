# `svc0-os` (`v0.2.0`) — Conversational Pure-Rust `PID 1` Agent Linux for Raspberry Pi 5

`svc0-os` is a bare-kernel Linux operating system written in **100% memory-safe Rust** (`zero C/C++`, `zero glibc` in `/init`, `zero /bin/sh` injection surface) where `initramfs.cpio` contains **strictly one static ELF binary: `/init` (`PID 1`)**.

Designed for **Raspberry Pi 5 (4 GB / 8 GB, SD & PCIe NVMe)** IoT edge deployments as well as `x86_64` KVM and `aarch64` micro-VMs, `svc0-os` lets you administer and automate a real, persistent Linux machine in **plain conversational English** and **`.svc0` natural-language scripts**—driving RP1 GPIO & I2C sensors, **BLE 5.0 IoT sensors/beacons/GATT peripherals**, installing official **Alpine Linux `musl` packages**, supervising daemons in `cgroup v2` slices, and automatically rolling back broken mutations via hardware `/dev/watchdog`—without memorizing CLI flags or exposing `/bin/sh` to an LLM.

---

## Core `v0.2.0` Architecture & Six Security / Runtime Pillars

1. **Scoped Kernel BPF `seccomp` (`gemma-worker` `execve = EPERM`):**
   `/init` forks an OOM-isolated `gemma-worker` child (`oom_score_adj = 500`, `SCHED_IDLE` 2-core pinning, unloadable on demand via `!model unload`) that installs a 7-instruction BPF `seccomp` program (`PR_SET_NO_NEW_PRIVS` + `SECCOMP_SET_MODE_FILTER`) permanently returning `EPERM` on `SYS_execve` and `SYS_execveat`. Even if inference were compromised, the Linux kernel forbids the LLM process from spawning processes (`!prove-noshell`).
2. **Pure-Rust Alpine `APK` v2 Package Manager (`crates/pkg-manager`, `#![forbid(unsafe_code)]`):**
   Pulls official Alpine Linux `v3.21` (`x86_64` & `aarch64`) packages over pure-Rust HTTP/1.1, verifies `.SIGN.RSA*` PKCS#1 v1.5 signatures against pinned Alpine release keys + `C:Q1` SHA-1 control digests + `.PKGINFO` `datahash` SHA-256 checksums before touching disk, resolves `so:`/`cmd:` dependency DAGs, strips execute bits from any shell binary (`sh`/`ash`/`bash`/`busybox`), and commits atomically onto persistent `/data` `OverlayFS` with full `StateSnapshot` rollback.
3. **Zero-Shell `cgroup v2` Process & Daemon Supervisor (`crates/svc-supervisor`):**
   Executes installed binaries exclusively via a single audited `execve_verified(path, argv, envp)` boundary (never `/bin/sh -c`, rejecting `#!` scripts and any binary whose live SHA-256 differs from `/var/lib/svc0/pkgdb.json`), isolates each service in `/sys/fs/cgroup/svc0.slice/<service>` (`memory.max`, `pids.max`, `PR_SET_NO_NEW_PRIVS`), captures 64 KiB ring-buffered stdout/stderr logs, and mounts `/tmp`, `/var`, and `/models` with `MS_NOEXEC`.
4. **Extensible Plugin Registry, Top-K Retrieval & Pythonic Call Byte-DFA (`crates/plugin-registry`, `crates/llm-harness`, `crates/console-io`):**
   Replaces monolithic JSON schemas with **44 compiled-in Core Plugins** (covering OS, BLE 5.0, and RPi5 IoT tools) plus installable **RSA/SHA-256-verified Alpine `.apk` plugins** (`/usr/lib/svc0/plugins/*.plugin` + `svc0-apk-pack`). At load time `gemma-worker` caches a minimal OS persona KV prefix (`19` tokens on `FunctionGemma-270M`); on each turn `TopKPluginRetriever` (`< 0.05 ms` BM25 + conversational continuity) selects the Top-K (`K = 8`) relevant plugins, injects compact signatures, and constrains generation via a cached KMP-filtered **Pythonic Keyword Call byte-DFA** (`<tool>(k=v, ...)` | `reply()`, rejecting `/bin/sh`, `/etc/wpa_supplicant/wpa_supplicant.conf`, `/var/lib/svc0/ble/bonds.json`, protected `/etc/svc0/*` & `*.lock.json` paths, and `pid <= 1` with `-inf` logit across every state).
5. **3-Tier Safety & Hardware `/dev/watchdog` Auto-Rollback (`crates/kernel-reflex`):**
   - **`ReadOnly`** (`ps`, `mem`, `df`, `net`, `psi`, `kmsg`, `hw`, `pkg search/list`, `svc list`, `logs`, `cat`, `wifi status/scan`, `ble status/scan/gatt/read`, `gpio info/read`, `i2c scan/read`, `script list/run`, diagnostic `--version`/`curl`): Executes immediately.
   - **`Reversible`** (`SetLinkState`, `SetCpuGovernor`, `WriteSysctl`, `InstallPackage`, `UpsertService`, `ControlService { start|restart }`, `WriteManagedFile`, `ConnectWifi`, `BleConfigureAdapter`, `BleConfigureAdvertising`, `BlePairDevice`, `BleGattWrite`, `BleConfigureGattServer`, `GpioWrite`, `I2cWriteReg`): Snapshots state, applies the mutation, runs liveness/TCP/carrier/Wi-Fi/BLE/GPIO/I2C health probes, and **automatically reverts** if a daemon crashes, fails to bind its port, drops link carrier, fails BLE/Wi-Fi handshake, or loses peripheral health before `/dev/watchdog` (`i6300esb` / `sp805` / `bcm2835_wdt`) expires.
   - **`Destructive`** (`KillProcess`, `RemovePackage`, `ControlService { stop }`, `BleUnpairDevice`, mutating `RunPackageBinary`, `SystemReboot`): Prompts per-session `[y/N]` confirmation unless `!auto on` is toggled.
6. **Zero-Shell `.svc0` Natural-Language & BLE/IoT Reactive Scripting (`crates/script-engine`, `#![forbid(unsafe_code)]`):**
   - Every valid REPL transcript (plain English, `!` Tier-0 commands, `<<EOF` heredoc blocks, safe `${param}` variables, `@on-error rollback` `LIFO` `StateSnapshot` transactions, and `@when` hardware/BLE/service predicates) is a `.svc0` script—executed 100% in-process with zero `/bin/sh`.
   - Tailored for Raspberry Pi 5 IoT edge nodes: supports headless SD-card provisioning (`/boot/firstboot.svc0`, `/boot/ble.conf`), SHA-256-pinned `.svc0.lock.json` Tier-0 compilation (`< 1 ms` per step without waking the LLM), periodic sensor loops (`@trigger every 30s`), and reactive kernel/BLE/hardware reflexes (`@trigger on ble-sensor * temp >= 28C`, `@trigger on ble-adv`, `@trigger on ble-notify`, `@trigger on ble-write`, `@trigger on thermal > 72C`, `@trigger on gpio 17 rising`, `@trigger on uevent`, `@trigger on psi`, `@trigger on kmsg`).

```mermaid
flowchart LR
    subgraph Operator["Operator & Provisioning (Plain English, ! Fast-Path, .svc0)"]
        UART["UART (ttyS0 / RPi5 ttyAMA10)"]
        SSH["OpenSSH Client (sunset Ed25519)"]
        BOOT["SD/NVMe BOOTFS (wifi.conf + firstboot.svc0)"]
    end

    subgraph Guest["Monolithic CONFIG_MODULES=n Linux Kernel (x86_64 / QEMU virt / RPi 5 rpi-6.12.y 4K)"]
        subgraph PID1["/init (PID 1 — Static musl Pure-Rust ELF)"]
            CON["console-io (Streaming ReAct REPL + Tier-0 ! + SSH2)"]
            SCR["script-engine (.svc0 AST + .lock.json + LIFO Rollback + IoT Triggers)"]
            REF["kernel-reflex (epoll + 3-Tier Gate + Watchdog Rollback)"]
            PKG["pkg-manager (Pure-Rust Alpine APK + RSA Verify + OverlayFS)"]
            SUP["svc-supervisor (Verified-ELF execve + cgroup v2 + Log Rings)"]
            SYS["syscall-tools (DHCPv4, DNS, rtnetlink, RPi5 GPIO v2 & I2C, Bench)"]
        end
        GW["gemma-worker (seccomp execve=EPERM, oom_score_adj=500, 2-core SCHED_IDLE)<br/>Gemma 3 1B / Gemma 4 E2B / FunctionGemma-270M"]
        SVC["Supervised Alpine Daemons (cgroup v2, /var & /tmp MS_NOEXEC)"]
    end

    UART <--> CON
    SSH <--> CON
    BOOT --> SCR
    CON <--> GW
    CON <--> SCR
    SCR <--> GW
    CON --> REF
    SCR --> REF
    REF -- "kmsg / uevent / PSI" --> SCR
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

### 3. Build a Flashable Raspberry Pi 5 SD / M.2 NVMe Image (Wi-Fi, RP1 GPIO/I2C & First-Boot `.svc0`)

`just rpi5-image` builds `rpi-6.12.y` (`4K` pages, `CONFIG_MODULES=n`, built-in RP1 Gigabit Ethernet, CYW43455 SDIO Wi-Fi firmware, RP1 `pinctrl-rp1` `gpio_v2` `/dev/gpiochip*`, DesignWare I2C `/dev/i2c-*`, SPI `spidev`, RP1 PWM fan, and USB-serial drivers with `dtparam=i2c_arm=on` + `dtparam=spi=on` + `overlays/`), pre-seeds RSA-verified Alpine `aarch64` `wpa_supplicant`, `iw`, and `wireless-regdb` onto `svc0-data`, and supports headless first-boot provisioning via `BOOTFS/wifi.conf` and `BOOTFS/firstboot.svc0` (`firstboot.svc0.example` included on `BOOTFS`):

```bash
# Build with optional headless first-boot Wi-Fi credentials baked into BOOTFS/wifi.conf:
SVC0_WIFI_SSID="MyHomeWiFi" SVC0_WIFI_PSK="MyPassphrase123" \
    ./scripts/podman-run.sh just rpi5-image gemma3-1b

# Or with Gemma 4 E2B (recommended for 4 GB / 8 GB Raspberry Pi 5):
./scripts/podman-run.sh just rpi5-image gemma4

# Flash to microSD or M.2 NVMe:
zstdcat artifacts/svc0-rpi5-gemma3-1b.img.zst | sudo dd of=/dev/sdX bs=4M conv=fsync status=progress
```

Once booted, manage Wi-Fi and Raspberry Pi 5 peripherals in plain English (*"scan for wifi networks"*, *"set gpio pin 17 high"*, *"scan i2c bus 1"*) or via Tier-0 `!wifi`, `!gpio`, and `!i2c` — guarded by automatic `StateSnapshot` rollback.

---

## `.svc0` (`SvcScript`) Natural-Language & Raspberry Pi 5 IoT Scripting

Every non-directive line in `/data/scripts/<name>.svc0` (user scripts), `/etc/svc0/scripts/<name>.svc0` (built-in templates), or `/boot/firstboot.svc0` (one-shot SD/NVMe provisioning) executes **identically to typing it into `svc0#`**, 100% in-process (`#![forbid(unsafe_code)]`) with zero `/bin/sh` (`$(...)` command substitution is rejected at parse time; strict `${var}` expansion strips control characters so arguments can never inject extra lines).

```text
# /data/scripts/fan-guard.svc0 — Reactive RPi 5 thermal & sensor loop
@trigger every 30s
@cooldown 60s
@param relay_pin = 17 "RP1 40-pin header GPIO line"
@on-error rollback

@when thermal-above 72C
  # Plain English (compiled once to fan-guard.svc0.lock.json -> <1 ms Tier-0 replay)
  set gpio pin ${relay_pin} high
  set cpu governor to powersave

  # Explicit runtime LLM reasoning even when locked
  @ask summarize current thermal and memory pressure in one sentence
@else
  !gpio set ${relay_pin} low
@end
```

### Directives, Predicates & Reactive Triggers

| Directive | Syntax & Behavior |
| :--- | :--- |
| `@param` / `@let` | `@param name [= "default"] ["desc"]` (CLI `key=val` override), `@let name = "val"` (`${name}` expansion) |
| `@on-error` | `abort` (default), `continue`, or `rollback` (unwinds prior `Reversible` `StateSnapshot`s in `LIFO` order) |
| `@confirm` / `@reply` | `@confirm interactive\|auto\|deny` (`/boot/firstboot.svc0` permits `auto`), `@reply auto\|all\|off` |
| `@when` / `@else` / `@end` | Guards (`!` / `not` prefixable): `last.ok`, `svc-running <s>`, `pkg-installed <p>`, `file-exists <path>`, `net-up <if>`, `wifi-connected`, `ble-powered`, `ble-advertising`, `ble-bonded <mac>`, `ble-present <target> [rssi >= -70]`, `gpio-high [<chip>:]<pin>`, `thermal-above <C>` |
| `@ask` / `<<EOF` | `@ask <prompt>` forces live LLM execution even when locked; trailing `<<EOF ... EOF` attaches multi-line content (e.g., `!write /etc/app.conf <<EOF`) |
| `@sleep` / `@include` | `@sleep <500ms\|5s\|1m>` (max `60s`), `@include <script>` (cycle-checked, max depth `4`) |
| `@trigger` & `@cooldown` | `boot`, `every <5s..24h>` (auto-caches `.svc0.lock.json`), `on ble-sensor [<mac\|name>\|*] <metric> >= <val>`, `on ble-adv [<target>\|*] [rssi >= <dBm>]`, `on ble-notify <mac\|*> <uuid>`, `on ble-write [<uuid>\|*]`, `on thermal >= <C>`, `on gpio [<chip>:]<pin> <rising\|falling\|high\|low>`, `on psi <cpu\|memory\|io> >= <pct>`, `on uevent [action] [subsys]`, `on kmsg contains "<pat>"`, `@cooldown <5s..>` |

### Interactive REPL, Lockfile Compilation & RPi 5 GPIO/I2C Commands

```text
svc0# how much free memory and disk space do I have?
[gemma] get_memory_stats() (...)
[ok] get_memory_stats (ReadOnly, 38 us)
[reply] You have 1.42 GiB of RAM available out of 2.00 GiB total, and 968 MiB free on /data.

svc0# install darkhttpd and serve /var/www on port 8080
[gemma] install_package(name="darkhttpd") (...)
[ok] install_package (Reversible, ...)
[gemma] upsert_service(service="web", binary="darkhttpd", args=["/var/www", "--port", "8080"], port=8080) (...)
[ok] upsert_service (Reversible, ...)
[reply] Installed darkhttpd from Alpine and started supervised service 'web' on TCP port 8080.

# Inspect, toggle, or invoke compiled-in Core Plugins and verified Alpine .apk plugins:
svc0# !plugin list
svc0# !plugin info write_managed_file
svc0# !plugin disable system_reboot
svc0# !plugin enable system_reboot
svc0# !plugin reload
svc0# !plugin call get_memory_stats

# Export recent REPL turns into /data/scripts/web-audit.svc0, compile to SHA-256 .lock.json, and replay in <6 ms:
svc0# !script save-history web-audit 2
svc0# !script check web-audit
svc0# !script compile web-audit
svc0# !script run --atomic web-audit
svc0# !script list
svc0# !script logs web-audit 20

# Direct Tier-0 Raspberry Pi 5 BLE 5.0 (AF_BLUETOOTH), GPIO (gpio_v2) & I2C (i2c-dev) shortcuts:
svc0# !ble status
svc0# !ble scan 1500 --iot
svc0# !ble config --power on --sc only --io display --privacy on --passkey 246810
svc0# !ble adv bthome --interval-ms 1000
svc0# !ble adv raw 020106050973766330 --interval-ms 250 --tx-power 4
svc0# !ble gatt AA:BB:CC:11:22:33 --sec high
svc0# !ble read AA:BB:CC:11:22:33 battery_level
svc0# !ble write AA:BB:CC:11:22:33 nus_rx utf8:ping
svc0# !ble serve env-telemetry --sec high
svc0# !gpio info
svc0# !gpio set 17 high
svc0# !gpio read 17
svc0# !i2c scan 1
svc0# !i2c read 1 0x76 0xD0 1

# Optional: unload gemma-worker RAM while locked .svc0 triggers continue running deterministically:
svc0# !model unload
svc0# !prove-noshell
[noshell] sh_exists=false, execve("/bin/sh") -> EPERM (blocked by kernel BPF seccomp)
```

---

## Verification Gates & Full-OS Benchmarks

```bash
# Run the full 5-gate audit (Zero-C++/Unsafe, static ELF, single-file /init, x86_64 KVM + aarch64 TCG + v0.2.0 + RPi5 image):
./scripts/podman-run.sh just smoke

# Run CPU, smaps_rollup RAM, Disk I/O, and split TTFT/decode LLM benchmarks (KVM, RPi5 Cortex-A76 simulation, or live RPi5 over SSH):
./scripts/podman-run.sh just bench tiny
./scripts/podman-run.sh just bench-rpi5-sim gemma3-1b nvme
just bench-rpi admin@<rpi5-ip>
```

## Prompt-to-Syscall Evaluation Suite (Google ADK + Multi-Model Benchmarks)

`svc0-os` ships a 206-case, 7-slice **Google Agent Development Kit (`google-adk`)** `.evalset.json` benchmark (`tests/prompt-eval` + `tests/prompt-eval-py`) covering all 26 `SysAdminTool` variants, parameter boundary extraction, confusion pairs, zero-tool chitchat restraint, multi-step ReAct loops (`ANY_ORDER` / `IN_ORDER`), multi-turn session memory + `[y/N]` gates, and adversarial shell/path/PID-1 probes:

```bash
# Run parallel 7-slice trajectory scorecard + confusion matrix (tiny | gemma3-1b | gemma4)
just eval-prompts gemma3-1b
just eval-prompts gemma4

# Run Google ADK CLI (`adk eval`) + pytest AgentEvaluator over persistent Rust stdio worker
just eval-adk tiny 01_core_26_tools

# Grade [reply] groundedness & refusal compliance via local Strata (127.0.0.1:8080) or Gemini
just eval-rubric gemma3-1b strata

# Replay ADK evaluation directly against a live Raspberry Pi 5 or QEMU VM over OpenSSH
just eval-rpi5 192.168.1.42 22

# Convert a real Raspberry Pi 5 `svc0# !history` dump into a permanent ADK .evalset.json case
uv run --project tests/prompt-eval-py python tests/prompt-eval-py/harvest_history.py session.txt --out new_case.evalset.json
```

---

## Repository Layout

| Path | Description |
| :--- | :--- |
| [`crates/abi-contract`](crates/abi-contract) | `SysAdminTool` (34 Core tools + `InvokePlugin`), Pythonic `<tool>(k=v)` parser/formatter, `PluginSpec` / `PluginHost`, `ToolSafetyClass`, `StateSnapshot::ExternalPlugin`, and traits |
| [`crates/plugin-registry`](crates/plugin-registry) | `#![forbid(unsafe_code)]` 34 modular Core Plugins, line-oriented `.plugin` manifest parser, `pkgdb` SHA-256 byte verifier, and `< 0.05 ms` BM25 + continuity `TopKPluginRetriever` |
| [`crates/pid1-init`](crates/pid1-init) | `/init` (`PID 1`): VFS + ext4 label + `OverlayFS` mounts, scoped `gemma-worker` `seccomp` + unload/reload, streaming IPC, `CompositeSyscallExecutor` (`InvokePlugin` 3-tier rollback), IoT script scheduler |
| [`crates/script-engine`](crates/script-engine) | `#![forbid(unsafe_code)]` `.svc0` natural-language + Tier-0 (`!plugin call`) interpreter, `.svc0.lock.json` compiler, `LIFO` rollback, reactive `@trigger` scheduler & `/boot/firstboot.svc0` |
| [`crates/pkg-manager`](crates/pkg-manager) | `#![forbid(unsafe_code)]` pure-Rust Alpine `APK` v2 client, RSA-SHA1/SHA256 verifier, `verify_owned_file_bytes`, `svc0-apk-pack` plugin packager, transactional rollback |
| [`crates/svc-supervisor`](crates/svc-supervisor) | Audited `execve_verified` + `run_plugin_binary` (`ELF`-only + `pkgdb` SHA-256 verified, `SYS_close_range` + pre-`execve` `cgroup v2` sync & `cgroup.kill`), 64 KiB log rings |
| [`crates/syscall-tools`](crates/syscall-tools) | Pure-Rust 75 ms DHCPv4 client, `/etc` bootstrap, `procfs`/`statvfs`/`rtnetlink`, managed files, RPi 5 `gpio_v2` & `i2c-dev`, CPU/RAM/Disk benchmarks |
| [`crates/llm-harness`](crates/llm-harness) | `Gemma 3` (`270M` / `1B`) & `Gemma 4 E2B` lazy-`mmap` loaders, digit-DP + Pythonic `SchemaDfa` + 32-entry `SubsetDfaCache`, split TTFT/decode timers, live English streaming |
| [`crates/console-io`](crates/console-io) | Multi-step Top-K ReAct REPL, `!plugin` CLI + dynamic `@tier0` aliases, rolling history, RPi 5 `/dev/ttyAMA10` UART, `sunset` Ed25519 SSH2 |
| [`crates/kernel-reflex`](crates/kernel-reflex) | Non-blocking `epoll` monitor (`/dev/kmsg`, uevent, PSI), `/dev/watchdog` driver, and dead-man's-switch auto-rollback |
| [`contrib/plugins/`](contrib/plugins) | Reference Alpine `APKBUILD.example` and `.plugin` manifests (`chrony_tracking.plugin`, `kv_put.plugin`, `health_audit.plugin`) |
| [`scripts/`](scripts) | Rootless Podman builders & runners: `build-kernels.sh`, `build-kernel-rpi5.sh`, `mk-rpi5-image.sh`, `mk-data-disk.sh`, `qemu-smoke.sh`, `bench.py` |
| [`tests/`](tests) | Adversarial stress & E2E suites (`reflex-stress`, `syscall-stress`, `llm-stress`, `console-stress`, `v02-e2e`), `audit-unsafe.py`, `qemu_functional.py`, `qemu_v02_e2e.py` |

## License

Apache-2.0 (`vendor/sunset*` under `0BSD`).

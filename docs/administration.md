# `svc0-os` Administration Guide

This guide covers daily system administration for `svc0-os`. For copy-ready command sessions and boot configs, see [examples/admin/](../examples/admin/README.md).

## 1. Connect to the Console

`svc0-os` exposes the same REPL over serial UART and OpenSSH:

- **QEMU serial console**: Appears directly in your terminal after `boot` starts.
- **Raspberry Pi 5 UART**: Connect at `115200 8N1` on `/dev/ttyAMA10` (debug header) or `/dev/ttyAMA0`.
- **OpenSSH (`sunset` Ed25519)**: Host keys persist on `/data/overlay/upper/etc/ssh`. `sunset` permits user `admin` only and requires a predefined `ssh-ed25519` key from `/etc/ssh/authorized_keys`, `/boot/authorized_keys`, or `svc0.ssh_key`. It rejects `"none"` auth, passwords, `root`, and empty keyrings. Connect with your authorized key:

```bash
ssh -i ~/.ssh/id_ed25519 -o StrictHostKeyChecking=no -p 2222 admin@127.0.0.1
```

On a Raspberry Pi 5 on your local network, replace `127.0.0.1` and `-p 2222` with the board IP address and port `22`.

## 2. Two Execution Paths

Type either a deterministic Tier-0 command or plain English at the `svc0#` prompt:

1. **Tier-0 (`!` prefix)**: Parses in-process in under 0.1 ms. Never calls `gemma-worker`. Works even after `!model unload`.
2. **Tier-1 (plain English)**: Uses `TopKPluginRetriever` (`K = 8`) and the constrained Pythonic byte-DFA inside `gemma-worker`. Runs multi-step ReAct loops and streams a grounded `[reply]`.

## 3. Tier-0 Command Reference

### System Telemetry (`ReadOnly`)

| Command | Action |
| :--- | :--- |
| `!help` or `!?` | Show the built-in command reference |
| `!ping` | Check `PID 1` liveness and uptime |
| `!ps [limit]` | List top processes by RSS (max 15) |
| `!mem` | Show `/proc/meminfo` memory statistics |
| `!df [path]` | Show filesystem usage (`statvfs`) |
| `!net` | List network interfaces, IPs, MTU, and packet counters |
| `!psi` | Show `cgroup v2` PSI CPU, memory, and I/O stall metrics |
| `!kmsg [lines]` | Read recent kernel ring-buffer logs (max 25) |
| `!hw` | Show CPU governor, online cores, and thermal sensors |
| `!events [limit]` | Show recent `epoll` kernel reflex events (default 10) |

### System Tuning and Process Control

| Command | Safety Tier | Action |
| :--- | :--- | :--- |
| `!gov <performance\|schedutil\|powersave>` | `Reversible` | Change CPU frequency scaling governor |
| `!link <iface> <up\|down> [mtu]` | `Reversible` | Set network link state or MTU via `rtnetlink` |
| `!sysctl <key>=<value>` | `Reversible` | Write an allowlisted `/proc/sys` parameter |
| `!kill <pid> [SIGTERM\|SIGKILL]` | `Destructive` | Send a POSIX signal to a process (`pid <= 1` blocked) |
| `!reboot` / `!poweroff` | `Destructive` | Sync filesystems and restart or power off |

### Packages, Services, and Managed Files

| Command | Safety Tier | Action |
| :--- | :--- | :--- |
| `!pkg search <query>` | `ReadOnly` | Search Alpine `v3.21` packages (max 20 results) |
| `!pkg list` | `ReadOnly` | List installed Alpine packages |
| `!pkg install <pkg>` | `Reversible` | Verify RSA/SHA-256 digests and install package onto `OverlayFS` |
| `!pkg remove <pkg>` | `Destructive` | Remove an installed package |
| `!svc list` | `ReadOnly` | List supervised `cgroup v2` services and status |
| `!svc add <name> <bin> [--port <p>] [-- <args...>]` | `Reversible` | Create or update a supervised service and probe liveness |
| `!svc start <name>` / `!svc restart <name>` | `Reversible` | Start or restart a supervised service with health probe |
| `!svc stop <name>` | `Destructive` | Stop a supervised service via `cgroup.kill` |
| `!logs <service> [lines]` | `ReadOnly` | Read ring-buffered stdout/stderr logs (max 40 lines) |
| `!run <binary> [args...]` | `ReadOnly` or `Destructive` | Run a verified ELF package binary via direct `argv` |
| `!cat <file_path>` | `ReadOnly` | Read a file under `/etc/`, `/var/www/`, or `/data/` |
| `!write <file_path> <content>` | `Reversible` | Write a managed file atomically (max 16 KiB) |

Managed file reads and writes reject protected paths (`/etc/shadow`, SSH host keys, `authorized_keys`, `wpa_supplicant.conf`, `/boot/wifi.conf`, `/boot/ble.conf`, `/boot/authorized_keys`, BLE bond vault, `/etc/svc0/plugins/*`, `/etc/svc0/services/*`, and `*.lock.json`).

### Wi-Fi, BLE 5.0, GPIO, and I2C

| Command | Safety Tier | Action |
| :--- | :--- | :--- |
| `!wifi status` | `ReadOnly` | Show `wlan0` link state, SSID, and RSSI |
| `!wifi scan` | `ReadOnly` | Scan nearby Wi-Fi networks |
| `!wifi connect <ssid> [psk]` | `Reversible` | Connect `wlan0` and roll back if association fails |
| `!ble status` | `ReadOnly` | Show BLE adapter state, security flags, and active instances |
| `!ble scan [ms] [--iot]` | `ReadOnly` | Scan BLE advertisements (optionally decoding IoT sensor payloads) |
| `!ble config [--power on\|off] [--name <n>] [--sc off\|on\|only] [--io <cap>] [--privacy on\|off] [--passkey <6d>]` | `Reversible` | Configure BLE 5.0 adapter and Secure Connections policy |
| `!ble adv <bthome\|raw <hex>\|off> [--interval-ms <ms>] [--tx-power <dBm>]` | `Reversible` | Start or stop BLE advertising |
| `!ble pair <mac> [--sec low\|medium\|high\|fips]` | `Reversible` | Pair and bond a BLE peripheral |
| `!ble unpair <mac>` | `Destructive` | Remove a stored BLE bond |
| `!ble gatt <mac> [--sec <level>]` | `ReadOnly` | Inspect GATT services and characteristics |
| `!ble read <mac> <uuid_or_alias>` | `ReadOnly` | Read a GATT characteristic |
| `!ble write <mac> <uuid_or_alias> <hex\|utf8:text>` | `Reversible` | Write a GATT characteristic |
| `!ble serve <profile\|off> [--sec <level>]` | `Reversible` | Start or stop the local GATT peripheral server |
| `!gpio info` | `ReadOnly` | List `gpio_v2` chips and lines |
| `!gpio read [<chip>:]<pin>` | `ReadOnly` | Read a GPIO line level |
| `!gpio set [<chip>:]<pin> <high\|low>` | `Reversible` | Drive a GPIO output line |
| `!i2c scan <bus>` | `ReadOnly` | Probe active 7-bit addresses on `/dev/i2c-<bus>` |
| `!i2c read <bus> <addr> <reg> [len]` | `ReadOnly` | Read bytes from an I2C device register |
| `!i2c write <bus> <addr> <reg> <val>` | `Reversible` | Write a byte to an I2C device register |

### Batch Resource Iteration (`!each` and `for_each`)

Filter or mutate items across OS collections without `/bin/sh` pipes:

```text
!each <source> <field> <op> <val> <list | plugin> [key=value ...]
```

- **Built-in sources**: `processes`, `services`, `packages`, `net_interfaces`, `ble_bonds`, and `scripts`.
- **String operators**: `eq`, `neq`, `prefix`, `suffix`, and `contains`.
- **Numeric operators**: `eq`, `neq`, `gt`, `gte`, `lt`, and `lte` (for `pid`, `rss_kib`, `port`, `mtu`, or `installed_bytes`).
- **Boolean operator**: `eq` (`true` or `false` on `up` or `enabled`).
- **Actions**: Pass `list` for a `ReadOnly` filter, or pass any bound plugin (`kill_process`, `control_service`, `read_service_logs`, `remove_package`, `set_link_state`, `ble_unpair_device`, `ble_gatt_inspect`, `run_script`).

Examples:

```text
svc0# !each processes name suffix -worker list
svc0# !each processes name suffix -worker kill_process signal=SIGTERM
svc0# !each services state eq crashed control_service action=restart
```

In plain English, `gemma-worker` emits `for_each(source=..., field=..., op=..., val=..., do=...)` directly under `SchemaDfa` constraints.

### Plugins, Scripts, Model Lifecycle, and Diagnostics

| Command | Action |
| :--- | :--- |
| `!plugin list [--core\|--pkg]` | List all 44 Core Plugins or installed `.apk` plugins |
| `!plugin info <name>` | Show summary, safety tier, parameters, and source for one plugin |
| `!plugin enable <name>` / `!plugin disable <name>` | Persist plugin enablement in `/etc/svc0/plugins-state.json` |
| `!plugin reload` | Re-scan `/usr/lib/svc0/plugins` and `/etc/svc0/plugins` with `pkgdb` SHA-256 checks |
| `!plugin call <name> [key=value ...]` | Call any enabled plugin directly without the LLM |
| `!script <list\|show\|check\|run\|compile\|save-history\|enable\|disable\|logs>` | Manage `.svc0` automation scripts (see [scripting.md](./scripting.md)) |
| `!model [status\|unload\|load]` | Check, unload, or reload `gemma-worker` |
| `!auto [on\|off]` | Toggle session auto-approval for `Destructive` tools |
| `!history` / `!clear` | Show or clear REPL conversation turns |
| `!prove-noshell` | Prove `/bin/sh` is absent and `execve` returns `EPERM` in `gemma-worker` |
| `!chaos <memhog [mb]\|netdrop\|stop>` | Inject or stop synthetic faults to test rollback and reflexes |
| `!bench [all\|cpu\|mem\|disk\|llm] [--json] [--quick] [--with-unload]` | Run the in-OS benchmark suite |

## 4. Safety Approvals and Automatic Rollback

- **`ReadOnly` calls** finish immediately.
- **`Reversible` calls** snapshot state before applying changes. If the health probe fails (for example, a daemon crashes, fails to bind its port, or drops carrier), `PID 1` restores the snapshot automatically. `Reversible` `for_each` batches restore `StateSnapshot::Batch` in LIFO order.
- **`Destructive` calls** prompt `[y/N]` in interactive sessions. Type `!auto on` to approve destructive calls automatically for the current session. Type `!auto off` to restore interactive prompts.
- **Batch safety guards**: Mutating `for_each` calls skip `pid <= 1`, `/init`, `gemma-worker`, and `lo` (`up=false`). If zero actionable items match, `PID 1` returns immediately without prompting `[y/N]`. If `1..N` items match, `PID 1` shows one consolidated `[y/N]` prompt and resumes the ReAct loop after `y`.

## 5. Managing and Authoring Plugins

`svc0-os` ships with 44 compiled-in Core Plugins and supports external plugins packaged as signed Alpine `.apk` files.

### External `.plugin` Manifest Format

Place `.plugin` manifests in `/usr/lib/svc0/plugins/` inside an Alpine package. `PluginRegistry` verifies the file bytes against `/var/lib/svc0/pkgdb.json` before loading.

Supported directives:

- `@plugin <name>`: Unique snake_case plugin name (cannot shadow Core Plugins).
- `@summary <text>`: Short description for BM25 retrieval and prompt injection.
- `@keywords <words>`: Space- or comma-separated retrieval keywords.
- `@tier0 !<alias>`: Optional Tier-0 shortcut (cannot shadow built-in `!` commands).
- `@safety <read_only|reversible|destructive>`: Safety tier enforced by `kernel-reflex`.
- `@timeout_ms <500..15000>`: Execution timeout in milliseconds.
- `@param <name>[?]: <type> "<description>"`: Typed parameter constraint for the Pythonic byte-DFA.
- `@iterable_source <source_id> id=<field> fields=<f:str|int|bool,...>`: Declares a `read_only` `stdio` plugin as a `for_each` source.
- `@iterable_bind <source_id> -> <param>`: Binds each matched item ID into `<param>` during `for_each`.
- `@snapshot_file <path>`: Managed file path to snapshot before a `reversible` call (up to 8 per plugin).
- `@probe_service <service>`: Supervised service to probe after a `reversible` call.
- `@exec argv <binary> [args...]`: Run a verified ELF binary directly via `execve_verified`.
- `@exec stdio <binary>`: Run a verified static ELF binary that speaks `StdioPluginRequest` / `StdioPluginResponse` JSON on stdin/stdout.
- `@exec script <path>`: Run a `.svc0` script under `/etc/svc0/scripts/`.

See reference manifests in [contrib/plugins/](../contrib/plugins/) (`chrony_tracking.plugin`, `kv_put.plugin`, `health_audit.plugin`, and `APKBUILD.example`).

### Packing a Plugin into a Signed `.apk` Repository

Build a rootless signed Alpine `.apk` repository on your host with `svc0-apk-pack`:

```bash
./scripts/podman-run.sh cargo run -p pkg-manager --bin svc0-apk-pack -- \
  --staging ./pkgroot \
  --out-repo ./repo \
  --name svc0-plugin-chrony \
  --version 0.2.0-r0
```

## 6. Further Reading

- Copy-ready admin sessions: [examples/admin/README.md](../examples/admin/README.md)
- `.svc0` scripting reference: [scripting.md](./scripting.md)
- Raspberry Pi 5 hardware guide: [raspberry-pi-5.md](./raspberry-pi-5.md)
- Deep architecture internals: [architecture.md](./architecture.md)

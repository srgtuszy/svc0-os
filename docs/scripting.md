# `.svc0` Scripting Reference

`svc0-os` runs `.svc0` scripts 100% in-process inside `crates/script-engine` (`#![forbid(unsafe_code)]`). It never invokes `/bin/sh`. For copy-ready scripts, see [examples/scripts/](../examples/scripts/README.md).

## 1. How `.svc0` Scripts Work

Every non-directive line in a `.svc0` file runs exactly as if you typed it at the `svc0#` prompt:

- Lines starting with `#` are comments.
- Lines starting with `@` are script directives.
- Lines starting with `!` run immediately on the Tier-0 fast path (`< 0.1 ms`, zero LLM).
- Plain-English lines run through `gemma-worker` (or replay from `.svc0.lock.json` at Tier-0 speed).
- Trailing `\` joins a statement across multiple lines.
- Maximum script size is 16 KiB (`16,384` bytes). NUL bytes are forbidden.

### Script Locations

| Directory | Purpose |
| :--- | :--- |
| `/data/scripts/<name>.svc0` | Persistent user scripts created by `!script save-history` or `!write` |
| `/etc/svc0/scripts/<name>.svc0` | Built-in templates and package-installed script plugins |
| `/boot/firstboot.svc0` | One-shot provisioning script on Raspberry Pi 5 `BOOTFS` |

### Zero-Shell Variable Expansion

Use `${name}` to insert `@param` or `@let` values:

- Identifier names allow ASCII letters, digits, and `_` (1 to 32 characters, starting with a letter or `_`).
- The parser rejects `$(...)` command substitution at parse time.
- Expansion strips `\0`, `\r`, and `\n` from variable values so arguments cannot inject extra lines.

### Batch Resource Iteration (`!each` and `for_each`)

Scripts support deterministic `!each` lines and plain-English batch steps without `/bin/sh` loops:

```text
@on-error rollback
!each services state eq crashed control_service action=restart
!each processes name prefix ${worker_prefix} list
```

- `!script compile` locks plain-English batch lines (`restart all crashed supervised services`) as typed `for_each` entries in `.svc0.lock.json`.
- Under `@on-error rollback`, reversible `for_each` steps record `StateSnapshot::Batch` and unwind in LIFO order on failure.
- Protected OS targets (`pid <= 1`, `/init`, `gemma-worker`, and `lo` down) stay excluded in every script mode.

## 2. Directives Reference

### Top-Level Directives

Place these directives at the top level of a script (outside `@when` blocks):

| Directive | Syntax | Behavior |
| :--- | :--- | :--- |
| `@param` | `@param name [= "default"] ["description"]` | Declares an input parameter. Pass overrides with `key=value` on `!script run`. |
| `@on-error` | `@on-error abort\|continue\|rollback` | Sets failure policy. Default is `abort`. `rollback` unwinds prior `Reversible` `StateSnapshot` objects in LIFO order. |
| `@confirm` | `@confirm interactive\|auto\|deny` | Sets approval policy for `Destructive` tools. `/boot/firstboot.svc0` permits `auto`. |
| `@reply` | `@reply auto\|all\|off` | Controls whether plain-English steps generate natural-language `[reply]` text. |
| `@trigger` | `@trigger boot\|every <dur>\|on <event>` | Schedules the script automatically. Only one `@trigger` is allowed per script. |
| `@cooldown` | `@cooldown <duration>` | Sets minimum wait time between reactive trigger runs (`>= 5s`). |

Duration suffixes: `ms`, `s`, `m`, and `h` (for example `500ms`, `30s`, `5m`, `1h`).

### Statement Directives

Use these directives at top level or inside `@when` blocks:

| Directive | Syntax | Behavior |
| :--- | :--- | :--- |
| `@let` | `@let name = "value"` | Binds a local variable for later `${name}` expansion. |
| `@when` / `@else` / `@end` | `@when [not\|!] <predicate>` | Runs conditional branches. Supports nesting up to depth 4. |
| `@ask` | `@ask <prompt>` | Forces live `gemma-worker` reasoning even when a `.svc0.lock.json` lockfile exists. |
| `<<EOF` | `<line> <<EOF ... EOF` | Attaches a multi-line body to a Tier-0 command, plain-English prompt, or `@ask` line (for example `!write /var/www/index.html <<EOF`). |
| `@sleep` | `@sleep <10ms..60s>` | Pauses script execution without blocking other `PID 1` tasks. |
| `@include` | `@include <script_name>` | Runs another `.svc0` script inline. Checked for cycles (max depth 4). |

## 3. `@when` Predicates

Prefix any predicate with `!` or `not ` to negate it:

| Predicate | True When |
| :--- | :--- |
| `last.ok` (or `last-ok`) | The previous step succeeded |
| `svc-running <service>` | Supervised service `<service>` is running |
| `pkg-installed <pkg>` | Alpine package `<pkg>` exists in `pkgdb.json` |
| `file-exists <path>` | File `<path>` exists on disk |
| `net-up <iface>` | Network interface `<iface>` is up |
| `wifi-connected` | `wlan0` holds an active Wi-Fi association |
| `gpio-high [<chip>:]<pin>` | GPIO line reads high (`1`) |
| `thermal-above <temp>` | SoC temperature exceeds `<temp>` (for example `72C`, `72000mC`, or `72`) |
| `ble-powered` | BLE adapter is powered on |
| `ble-advertising` | At least one BLE advertising instance is active |
| `ble-bonded <mac>` | Device `<mac>` (or `${var}`) is present in the BLE bond vault |
| `ble-present <target> [rssi >= -70]` | Device matching MAC or name `<target>` appears in recent BLE scans above optional RSSI |

## 4. `@trigger` Event Types

Enable a triggered script with `!script enable <name>`. Disable it with `!script disable <name>`.

| Trigger | Syntax | Behavior |
| :--- | :--- | :--- |
| Boot | `@trigger boot` | Runs once after `PID 1` finishes startup |
| Periodic | `@trigger every <5s..24h>` | Runs on a fixed interval; auto-caches `.svc0.lock.json` |
| Kernel PSI | `@trigger on psi <cpu\|memory\|io> >= <pct>` | Fires when PSI `avg10` reaches threshold (`0.1..=100.0`) |
| Kernel uevent | `@trigger on uevent [action\|*] [subsystem\|*]` | Fires on matching kernel device events (for example `add usb`) |
| Kernel log | `@trigger on kmsg contains "<pattern>"` | Fires when `/dev/kmsg` emits a line containing `<pattern>` |
| Thermal | `@trigger on thermal >= <temp>` | Fires when SoC temperature reaches `<temp>` (for example `72C`) |
| GPIO edge | `@trigger on gpio [<chip>:]<pin> <rising\|falling\|high\|low>` | Fires on GPIO line edge or level |
| BLE advertisement | `@trigger on ble-adv [<target>\|*] [rssi >= <dBm>]` | Fires on matching BLE advertisement packets |
| BLE sensor | `@trigger on ble-sensor [<target>\|*] <metric> <op> <val>` | Fires on decoded BTHome/sensor metrics (`temp`, `humidity`, `pressure`, `battery`, `voltage`, `lux`, `motion`, `contact`) with `>=`, `<=`, `>`, `<`, or `==` |
| BLE notify | `@trigger on ble-notify <mac\|*> <uuid_or_alias>` | Fires on incoming GATT notifications |
| BLE write | `@trigger on ble-write [<uuid_or_alias>\|*]` | Fires when a remote central writes to the local GATT server |

## 5. Lockfile Compilation (`.svc0.lock.json`)

Plain-English lines are easy to write, while edge loops need low latency and zero LLM overhead. A `.svc0.lock.json` file saves the exact OS tool calls translated from your plain-English lines:

1. Run `!script compile <name> [key=val ...]`.
2. `script-engine` asks `gemma-worker` to translate each plain-English line once without changing the OS.
3. `script-engine` saves the SHA-256 hash of the `.svc0` file and each line's typed `SysAdminTool` calls into `/data/scripts/<name>.svc0.lock.json`.
4. On later runs, `script-engine` checks the SHA-256 hash and skips the LLM. It runs the saved syscalls directly in under 1 ms per step, even after `!model unload`.
5. If you edit the `.svc0` file, the hash changes and `script-engine` ignores the stale lockfile until you compile again.
6. Lines that start with `@ask` never lock; they always run live through `gemma-worker`.

Example lockfile generated from plain-English lines (`set gpio pin 17 high` and `set cpu governor to powersave`):

```json
{
  "version": 1,
  "script_name": "fan-guard-thermal",
  "source_sha256": "a3f9...",
  "resolved_params": {
    "relay_pin": "17"
  },
  "line_tools": {
    "9": [{ "tool": "gpio_write", "pin": 17, "high": true }],
    "10": [{ "tool": "set_cpu_governor", "governor": "powersave" }]
  }
}
```

## 6. `!script` CLI Lifecycle

```text
# Capture your last 3 REPL prompts into /data/scripts/web-setup.svc0:
svc0# !script save-history web-setup 3

# Inspect and validate syntax without executing:
svc0# !script show web-setup
svc0# !script check web-setup

# Compile plain-English steps to a SHA-256-pinned lockfile:
svc0# !script compile web-setup

# Run with optional overrides, dry-run, or atomic LIFO rollback:
svc0# !script run --dry-run web-setup port=8080
svc0# !script run --atomic web-setup port=8080

# Manage scheduled scripts and inspect recent execution logs:
svc0# !script list
svc0# !script enable fan-guard-thermal
svc0# !script logs fan-guard-thermal 20
svc0# !script disable fan-guard-thermal
```

## 7. Headless First-Boot Provisioning (`/boot/firstboot.svc0`)

On Raspberry Pi 5, place a `firstboot.svc0` file on the FAT32 `BOOTFS` partition (see [raspberry-pi-5.md](./raspberry-pi-5.md)). On first boot, `PID 1` runs `/boot/firstboot.svc0` and writes a SHA-256 marker under `/data`. Later reboots skip the script unless you edit the file.

See complete, parser-verified script samples in [examples/scripts/README.md](../examples/scripts/README.md).

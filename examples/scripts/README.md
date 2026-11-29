# `.svc0` Script Code Samples

This folder holds ready-to-use `.svc0` automation scripts for `svc0-os`. Every script runs 100% in-process inside `crates/script-engine` with zero `/bin/sh`.

Read [docs/scripting.md](../../docs/scripting.md) for the full syntax reference.

## Available Samples

| Script | Pattern Shown | Target Use |
| :--- | :--- | :--- |
| [firstboot-rpi5.svc0](./firstboot-rpi5.svc0) | `@on-error rollback`, `@confirm auto`, `<<EOF` | Headless Raspberry Pi 5 first-boot provisioning (`/boot/firstboot.svc0`) |
| [fan-guard-thermal.svc0](./fan-guard-thermal.svc0) | `@trigger every 30s`, `@when thermal-above`, `@param`, `@ask` | Periodic thermal cooling loop with GPIO relay and live LLM summary |
| [ble-sensor-alert.svc0](./ble-sensor-alert.svc0) | `@trigger on ble-sensor`, `@cooldown`, `@when ble-powered` | Reactive BLE 5.0 temperature alert and GPIO indicator |
| [web-service-deploy.svc0](./web-service-deploy.svc0) | `@param`, `@on-error rollback`, `@when !pkg-installed`, `<<EOF` | Atomic Alpine package install, static page write, and supervised HTTP service |
| [system-health-audit.svc0](./system-health-audit.svc0) | `@reply off`, Tier-0 telemetry checks | Fast read-only system audit for memory, disk, PSI, services, and logs |
| [gpio-button-reflex.svc0](./gpio-button-reflex.svc0) | `@trigger on gpio`, `@cooldown`, `@let` | Reactive RP1 GPIO rising-edge handler |
| [i2c-sensor-poll.svc0](./i2c-sensor-poll.svc0) | `@trigger every 60s`, `@param`, `!i2c` | Periodic I2C bus scan and sensor register read |

## How to Install and Run a Sample

1. Copy a script onto `/data/scripts/<name>.svc0` (or bake [firstboot-rpi5.svc0](./firstboot-rpi5.svc0) onto `BOOTFS/firstboot.svc0` with `SVC0_FIRSTBOOT_SCRIPT`).
2. Check syntax at the `svc0#` prompt:

```text
svc0# !script check fan-guard-thermal
```

3. Compile plain-English steps into a SHA-256-pinned `.svc0.lock.json` file for `< 1 ms` Tier-0 replay:

```text
svc0# !script compile fan-guard-thermal
```

4. Run a script manually with optional parameter overrides or atomic rollback:

```text
svc0# !script run --atomic web-service-deploy port=8080
```

5. Enable a triggered script and read its logs:

```text
svc0# !script enable fan-guard-thermal
svc0# !script logs fan-guard-thermal 20
```

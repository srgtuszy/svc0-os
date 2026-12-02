# Administration Code Samples

This folder holds practical administration sessions and boot configuration samples for `svc0-os`. Each sample pairs deterministic Tier-0 (`!`) commands with plain-English Tier-1 prompts.

Read [docs/administration.md](../../docs/administration.md) for the full operator reference.

## Available Cookbooks

| Sample | Focus |
| :--- | :--- |
| [day-one-inspection.md](./day-one-inspection.md) | First login checks, memory/disk/PSI inspection, and `!prove-noshell` audit |
| [packages-and-services.md](./packages-and-services.md) | Alpine package installation, managed file writes, `cgroup v2` services, and auto-rollback |
| [networking-wifi-ble.md](./networking-wifi-ble.md) | Link and `sysctl` tuning, Wi-Fi onboarding, and BLE 5.0 IoT commands |
| [rpi5-gpio-i2c.md](./rpi5-gpio-i2c.md) | Raspberry Pi 5 RP1 GPIO control and I2C sensor reads and writes |
| [plugins-and-model-lifecycle.md](./plugins-and-model-lifecycle.md) | Managing plugins, packing a signed `.plugin` APK, and unloading `gemma-worker` |
| [boot-configs/wifi.conf.example](./boot-configs/wifi.conf.example) | Headless `BOOTFS/wifi.conf` template for Raspberry Pi 5 |
| [boot-configs/ble.conf.example](./boot-configs/ble.conf.example) | Headless `BOOTFS/ble.conf` template for Raspberry Pi 5 |
| [boot-configs/authorized_keys.example](./boot-configs/authorized_keys.example) | Headless `BOOTFS/authorized_keys` template (`ssh-ed25519`) for user `admin` |

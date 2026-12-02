# Raspberry Pi 5 Deployment Guide

This guide explains how to build, flash, and provision `svc0-os` on a Raspberry Pi 5. It supports 4 GB and 8 GB boards with microSD or M.2 NVMe storage.

## 1. Hardware Support

`scripts/build-kernel-rpi5.sh` builds a monolithic `rpi-6.12.y` kernel (`4K` pages, `CONFIG_MODULES=n`) with these built-in drivers:

- BCM2712 SoC and RP1 southbridge.
- RP1 Gigabit Ethernet (`macb`).
- Onboard CYW43455 SDIO Wi-Fi and Bluetooth 5.0 (`AF_BLUETOOTH`).
- RP1 `pinctrl-rp1` GPIO (`gpio_v2`, `/dev/gpiochip*`).
- DesignWare I2C (`/dev/i2c-*`, enabled via `dtparam=i2c_arm=on`).
- SPI (`spidev`, enabled via `dtparam=spi=on`).
- PCIe Gen 2/3 (`dtparam=pciex1=on`) for M.2 NVMe HATs.
- Hardware watchdog (`bcm2835_wdt`, enabled via `dtparam=watchdog=on`).
- Serial UART console (`ttyAMA10` on the 3-pin JST debug header and `ttyAMA0`, `115200 8N1`).

## 2. Image Partition Layout

`scripts/mk-rpi5-image.sh` builds a 3-partition DOS/MBR image with zero `sudo` and zero `losetup`:

| Partition | Label | Filesystem | Size | Contents |
| :--- | :--- | :--- | :--- | :--- |
| `p1` | `BOOTFS` | FAT32 | 128 MiB | `config.txt`, `cmdline.txt`, `Image-rpi5`, `initramfs-aarch64.cpio`, DTBs, `overlays/`, optional `authorized_keys`, `wifi.conf`, `ble.conf`, `firstboot.svc0` |
| `p2` | `svc0-models` | `ext4` (RO) | Model size (4 MiB aligned) | Read-only GGUF model weights (`svc0` default, `tiny`, or `gemma4`) |
| `p3` | `svc0-data` | `ext4` (RW) | 512 MiB default (`SVC0_RPI5_DATA_MIB`) | Persistent `OverlayFS`, pre-seeded RSA-verified Alpine `aarch64` `wpa_supplicant`, `iw`, and `wireless-regdb` |

## 3. Build and Flash the Image

Run these commands from the repository root using rootless `podman`:

```bash
# 1. Build the rootless builder image (first time only)
podman build -t localhost/svc0-builder:latest -f Containerfile .

# 2. Build the Raspberry Pi 5 image with the custom svc0-110m-q8_0 edge model (default, 118 MiB)
./scripts/podman-run.sh just rpi5-image svc0

# Or build with Gemma 4 E2B (4 GB / 8 GB RPi 5) or stock FunctionGemma-270M (tiny)
./scripts/podman-run.sh just rpi5-image gemma4
./scripts/podman-run.sh just rpi5-image tiny
```

Write the compressed image to a microSD card or M.2 NVMe drive (replace `/dev/sdX` with your target block device):

```bash
zstdcat artifacts/svc0-rpi5-svc0.img.zst | sudo dd of=/dev/sdX bs=4M conv=fsync status=progress
```

## 4. Headless First-Boot Provisioning

You can bake SSH keys, Wi-Fi, BLE 5.0, and first-boot script settings at build time or edit files on `BOOTFS` before booting.

### Option A: Set Environment Variables at Build Time

```bash
SVC0_SSH_PUBKEY="$HOME/.ssh/id_ed25519.pub" \
SVC0_WIFI_SSID="MyHomeWiFi" \
SVC0_WIFI_PSK="MyPassphrase123" \
SVC0_BLE_NAME="svc0-rpi5" \
SVC0_FIRSTBOOT_SCRIPT="./examples/scripts/firstboot-rpi5.svc0" \
  ./scripts/podman-run.sh just rpi5-image svc0
```

### Option B: Edit `BOOTFS` Files After Flashing

Mount Partition 1 (`BOOTFS`) on any host and rename the example files:

1. **SSH Keys (`BOOTFS/authorized_keys`)**: `PID 1` imports `ssh-ed25519` public keys into `/etc/ssh/authorized_keys` (`0600`) for user `admin`. Without a valid key, `sunset` rejects all SSH logins. See [examples/admin/boot-configs/authorized_keys.example](../examples/admin/boot-configs/authorized_keys.example).
2. **Wi-Fi (`BOOTFS/wifi.conf`)**: `PID 1` imports credentials into `/etc/wpa_supplicant/wpa_supplicant.conf` (`0600`) and connects `wlan0`. See [examples/admin/boot-configs/wifi.conf.example](../examples/admin/boot-configs/wifi.conf.example).
3. **BLE 5.0 (`BOOTFS/ble.conf`)**: `PID 1` applies adapter power, Secure Connections mode, passkey, GATT profile, and beacon settings once per file SHA-256 hash. See [examples/admin/boot-configs/ble.conf.example](../examples/admin/boot-configs/ble.conf.example).
4. **First-Boot Runbook (`BOOTFS/firstboot.svc0`)**: `PID 1` runs this `.svc0` script once on first boot. See [examples/scripts/firstboot-rpi5.svc0](../examples/scripts/firstboot-rpi5.svc0).

For security, `ReadConfigFile` and `WriteManagedFile` block all LLM and operator reads or writes to `/boot/authorized_keys`, `/etc/ssh/authorized_keys`, `/boot/wifi.conf`, and `/boot/ble.conf`.

## 5. Connect and Administer

Connect over the debug UART (`115200 8N1`) or over SSH as `admin` with your authorized `ssh-ed25519` key:

```bash
ssh -i ~/.ssh/id_ed25519 -o StrictHostKeyChecking=no admin@<rpi5-ip>
```

Test Raspberry Pi 5 hardware immediately with Tier-0 commands or plain English:

```text
svc0# !hw
svc0# !gpio info
svc0# !i2c scan 1
svc0# !ble status
svc0# !wifi status
```

See [examples/admin/rpi5-gpio-i2c.md](../examples/admin/rpi5-gpio-i2c.md) and [examples/admin/networking-wifi-ble.md](../examples/admin/networking-wifi-ble.md) for full hardware walkthroughs.

## 6. Benchmark a Live Raspberry Pi 5

Run the full-OS benchmark or read-only ADK prompt evaluation from your host over SSH:

```bash
# Full-OS hardware benchmark (CPU, RAM, Disk, LLM TTFT/decode)
python3 ./scripts/bench.py --ssh admin@<rpi5-ip>

# Live read-only ADK prompt evaluation over SSH
./scripts/podman-run.sh just eval-rpi5 <rpi5-ip> 22
```

Read [benchmarks.md](./benchmarks.md) for local Raspberry Pi 5 envelope simulation results and methodology.

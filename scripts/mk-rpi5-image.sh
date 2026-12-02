#!/usr/bin/env bash
# Assemble a 100% rootless (zero sudo, zero losetup) 3-partition flashable SD / M.2 NVMe
# image for Raspberry Pi 5 (4 GB / 8 GB) with Gigabit Ethernet + onboard CYW43455 Wi-Fi:
#   p1: bootfs      (128 MiB FAT32 LBA, 0x0c) — config.txt, cmdline.txt, DTBs, overlays/, Image-rpi5, initramfs, wifi.conf(.example)
#   p2: svc0-models (read-only ext4, 0x83)    — GGUF weights (gemma3-1b, gemma4, or tiny)
#   p3: svc0-data   (writable ext4, 0x83)     — OverlayFS pre-seeded with Alpine wpa_supplicant + iw + wireless-regdb
set -euo pipefail

PROFILE="${1:-svc0}"
MODE="${2:-hw}" # "hw" (requires rpi5 Image+DTBs + seeds Wi-Fi APKs) or "--synthetic-boot-check"

REPO_ROOT="$(git -C "$(dirname "${BASH_SOURCE[0]}")/.." rev-parse --show-toplevel)"
ARTIFACTS_DIR="$REPO_ROOT/artifacts"
RPI_DIR="$ARTIFACTS_DIR/rpi5"
INITRAMFS="$ARTIFACTS_DIR/initramfs-aarch64.cpio"
MODEL_IMG="$ARTIFACTS_DIR/model-${PROFILE}.ext4"
OUT_RAW="$ARTIFACTS_DIR/svc0-rpi5-${PROFILE}.img"
OUT_ZST="${OUT_RAW}.zst"

if [[ ! -s "$INITRAMFS" ]]; then
    echo "[rpi5-image] Missing $INITRAMFS — run 'just build' first." >&2
    exit 1
fi
if [[ ! -s "$MODEL_IMG" ]]; then
    echo "[rpi5-image] Missing $MODEL_IMG — run './scripts/fetch-models.sh $PROFILE && ./scripts/mk-model-disk.sh $PROFILE' first." >&2
    exit 1
fi

KERNEL_SRC="$RPI_DIR/Image-rpi5"
if [[ "$MODE" == "--synthetic-boot-check" && ! -f "$KERNEL_SRC" ]]; then
    KERNEL_SRC="$ARTIFACTS_DIR/Image-aarch64"
fi
if [[ ! -s "$KERNEL_SRC" ]]; then
    echo "[rpi5-image] Missing Raspberry Pi 5 kernel $KERNEL_SRC — run 'just rpi5-kernel' first." >&2
    exit 1
fi

WORK="$(mktemp -d "/tmp/svc0-rpi5-img.XXXXXX")"
trap 'rm -rf "$WORK"' EXIT

BOOT_MIB=128
DATA_MIB="${SVC0_RPI5_DATA_MIB:-512}"
MODEL_BYTES="$(stat -c '%s' "$MODEL_IMG")"
MODEL_MIB=$(( (MODEL_BYTES + 4194303) / 4194304 * 4 ))

# 1. Build Partition 1: FAT32 bootfs via mkfs.vfat + mtools (zero root)
BOOT_IMG="$WORK/bootfs.vfat"
truncate -s "${BOOT_MIB}M" "$BOOT_IMG"
mkfs.vfat -F 32 -n BOOTFS "$BOOT_IMG" >/dev/null
mmd -i "$BOOT_IMG" ::/overlays

cat > "$WORK/config.txt" <<'EOF'
# svc0-os v0.2.0 — Raspberry Pi 5 (BCM2712 + RP1 + CYW43455 Wi-Fi) Boot Configuration
arm_64bit=1
kernel=Image-rpi5
initramfs initramfs-aarch64.cpio followkernel
enable_uart=1
dtparam=uart0_console=on
dtparam=i2c_arm=on
dtparam=spi=on
dtparam=pciex1=on
dtparam=watchdog=on
disable_overscan=1
EOF

echo "console=ttyAMA10,115200 console=ttyAMA0,115200 console=tty1 quiet panic=-1 init=/init rootwait" > "$WORK/cmdline.txt"

mcopy -i "$BOOT_IMG" "$WORK/config.txt" ::/config.txt
mcopy -i "$BOOT_IMG" "$WORK/cmdline.txt" ::/cmdline.txt
mcopy -i "$BOOT_IMG" "$KERNEL_SRC" ::/Image-rpi5
mcopy -i "$BOOT_IMG" "$INITRAMFS" ::/initramfs-aarch64.cpio

# Optional headless first-boot Wi-Fi provisioning on FAT32 bootfs (`/boot/wifi.conf`)
if [[ -n "${SVC0_WIFI_SSID:-}" ]]; then
    {
        echo "# Auto-imported into /etc/wpa_supplicant/wpa_supplicant.conf (0600) on first boot"
        echo "ssid=\"${SVC0_WIFI_SSID}\""
        if [[ -n "${SVC0_WIFI_PSK:-}" ]]; then
            echo "psk=\"${SVC0_WIFI_PSK}\""
        fi
    } > "$WORK/wifi.conf"
    mcopy -i "$BOOT_IMG" "$WORK/wifi.conf" ::/wifi.conf
else
    cat > "$WORK/wifi.conf.example" <<'EOF'
# Rename this file to `wifi.conf` on the BOOTFS partition for headless first-boot Wi-Fi:
ssid="YourNetworkName"
psk="YourWifiPassword"
EOF
    mcopy -i "$BOOT_IMG" "$WORK/wifi.conf.example" ::/wifi.conf.example
fi

# Optional headless first-boot BLE provisioning on FAT32 bootfs (`/boot/ble.conf`)
if [[ -n "${SVC0_BLE_NAME:-}" || -n "${SVC0_BLE_PASSKEY:-}" || -n "${SVC0_BLE_BEACON:-}" ]]; then
    {
        echo "# Auto-applied by PID 1 BleBootConfig on first boot"
        echo "powered=true"
        [[ -n "${SVC0_BLE_NAME:-}" ]] && echo "name=\"${SVC0_BLE_NAME}\""
        [[ -n "${SVC0_BLE_PASSKEY:-}" ]] && echo "passkey=\"${SVC0_BLE_PASSKEY}\""
        [[ -n "${SVC0_BLE_BEACON:-}" ]] && echo "beacon=\"${SVC0_BLE_BEACON}\""
    } > "$WORK/ble.conf"
    mcopy -i "$BOOT_IMG" "$WORK/ble.conf" ::/ble.conf
else
    cat > "$WORK/ble.conf.example" <<'EOF'
# Rename to `ble.conf` on BOOTFS for headless first-boot BLE 5.0 provisioning:
powered=true
name="svc0-rpi5"
sc_mode="only"
io_cap="display_only"
privacy=true
# Optional 6-digit static SMP passkey (000000..999999) and BTHome v2 telemetry beacon:
# passkey="123456"
# beacon="bthome_telemetry"
# gatt_profile="env_telemetry"
EOF
    mcopy -i "$BOOT_IMG" "$WORK/ble.conf.example" ::/ble.conf.example
fi

# Optional headless first-boot SSH public-key provisioning on FAT32 bootfs (`/boot/authorized_keys`)
if [[ -n "${SVC0_SSH_PUBKEY:-}" ]]; then
    if [[ ! -f "${SVC0_SSH_PUBKEY}" ]]; then
        echo "[rpi5-image] ERROR: SVC0_SSH_PUBKEY file not found: ${SVC0_SSH_PUBKEY}" >&2
        exit 1
    fi
    mcopy -i "$BOOT_IMG" "${SVC0_SSH_PUBKEY}" ::/authorized_keys
elif [[ -n "${SVC0_AUTHORIZED_KEYS:-}" ]]; then
    printf '%s\n' "${SVC0_AUTHORIZED_KEYS}" > "$WORK/authorized_keys"
    mcopy -i "$BOOT_IMG" "$WORK/authorized_keys" ::/authorized_keys
else
    cat > "$WORK/authorized_keys.example" <<'EOF'
# Rename to `authorized_keys` on BOOTFS and add one or more `ssh-ed25519` public keys
# to enable SSH login for user `admin` (without keys, all SSH logins are rejected):
# ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAI... operator@workstation
EOF
    mcopy -i "$BOOT_IMG" "$WORK/authorized_keys.example" ::/authorized_keys.example
fi

# Optional headless first-boot .svc0 IoT provisioning script on FAT32 bootfs (`/boot/firstboot.svc0`)
if [[ -n "${SVC0_FIRSTBOOT_SCRIPT:-}" && -f "${SVC0_FIRSTBOOT_SCRIPT}" ]]; then
    mcopy -i "$BOOT_IMG" "${SVC0_FIRSTBOOT_SCRIPT}" ::/firstboot.svc0
else
    cat > "$WORK/firstboot.svc0.example" <<'EOF'
# Rename to `firstboot.svc0` on BOOTFS to provision your Raspberry Pi 5 headlessly on first boot:
@on-error rollback
@confirm auto

# Mix plain English and deterministic ! commands:
!gpio info
!i2c scan 1
Write a welcome status page to /var/www/index.html showing the active CPU governor.
EOF
    mcopy -i "$BOOT_IMG" "$WORK/firstboot.svc0.example" ::/firstboot.svc0.example
fi

for dtb in "$RPI_DIR"/*.dtb; do
    [[ -f "$dtb" ]] || continue
    mcopy -i "$BOOT_IMG" "$dtb" "::/$(basename "$dtb")"
done
if [[ -d "$RPI_DIR/overlays" ]]; then
    shopt -s nullglob
    ov_files=("$RPI_DIR/overlays"/*.dtb*)
    shopt -u nullglob
    if [[ ${#ov_files[@]} -gt 0 ]]; then
        mcopy -i "$BOOT_IMG" "${ov_files[@]}" ::/overlays/
    fi
fi

if [[ "$MODE" == "--synthetic-boot-check" ]]; then
    if [[ ! -f "$RPI_DIR/bcm2712-rpi-5-b.dtb" ]]; then
        printf 'SVC0_SYNTHETIC_DTB' > "$WORK/bcm2712-rpi-5-b.dtb"
        mcopy -i "$BOOT_IMG" "$WORK/bcm2712-rpi-5-b.dtb" ::/bcm2712-rpi-5-b.dtb
    fi
    if [[ ! -f "$RPI_DIR/overlays/overlay_map.dtb" ]]; then
        printf 'SVC0_SYNTHETIC_OVERLAY_MAP' > "$WORK/overlay_map.dtb"
        mcopy -i "$BOOT_IMG" "$WORK/overlay_map.dtb" ::/overlays/overlay_map.dtb
    fi
fi

# 2. Ensure labeled read-only model ext4 partition (`svc0-models`)
MODEL_PART="$WORK/models.ext4"
cp --sparse=always "$MODEL_IMG" "$MODEL_PART"
tune2fs -L svc0-models "$MODEL_PART" >/dev/null 2>&1 || true

# 3. Build Partition 3: Writable `svc0-data` ext4 (pre-seeding Alpine aarch64 Wi-Fi APKs in hw mode)
DATA_IMG="$WORK/data.ext4"
SEED_LIST=""
if [[ "$MODE" != "--synthetic-boot-check" && "${SVC0_SKIP_WIFI_APK_SEED:-0}" != "1" ]]; then
    SEED_LIST="wpa_supplicant iw wireless-regdb"
fi
SVC0_SEED_APKS="$SEED_LIST" SVC0_SEED_ARCH="aarch64" SVC0_DATA_SIZE_MIB="$DATA_MIB" SVC0_RESET_DATA_DISK=1 \
    "$REPO_ROOT/scripts/mk-data-disk.sh" "$DATA_IMG" >/dev/null

# 4. Assemble MBR/DOS partitioned disk image (4 MiB aligned partitions)
P1_START_MIB=4
P2_START_MIB=$(( P1_START_MIB + BOOT_MIB ))
P3_START_MIB=$(( P2_START_MIB + MODEL_MIB ))
TOTAL_MIB=$(( P3_START_MIB + DATA_MIB + 4 ))

rm -f "$OUT_RAW" "$OUT_ZST"
truncate -s "${TOTAL_MIB}M" "$OUT_RAW"

sfdisk --quiet "$OUT_RAW" <<EOF
label: dos
unit: sectors
sector-size: 512

start=$(( P1_START_MIB * 2048 )), size=$(( BOOT_MIB * 2048 )), type=c, bootable
start=$(( P2_START_MIB * 2048 )), size=$(( MODEL_MIB * 2048 )), type=83
start=$(( P3_START_MIB * 2048 )), size=$(( DATA_MIB * 2048 )), type=83
EOF

dd if="$BOOT_IMG" of="$OUT_RAW" bs=1M seek="$P1_START_MIB" conv=notrunc,sparse status=none
dd if="$MODEL_PART" of="$OUT_RAW" bs=1M seek="$P2_START_MIB" conv=notrunc,sparse status=none
dd if="$DATA_IMG" of="$OUT_RAW" bs=1M seek="$P3_START_MIB" conv=notrunc,sparse status=none

echo "[rpi5-image] Compressing $OUT_RAW -> $OUT_ZST..."
zstd -q -T0 -3 -f "$OUT_RAW" -o "$OUT_ZST"
ls -lh "$OUT_RAW" "$OUT_ZST"
echo "[rpi5-image] Ready! Flash to SD or M.2 NVMe with:"
echo "  zstdcat $OUT_ZST | sudo dd of=/dev/sdX bs=4M conv=fsync status=progress"

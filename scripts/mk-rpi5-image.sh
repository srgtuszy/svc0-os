#!/usr/bin/env bash
# Assemble a 100% rootless (zero sudo, zero losetup) 3-partition flashable SD / M.2 NVMe
# image for Raspberry Pi 5 (4 GB / 8 GB):
#   p1: bootfs      (128 MiB FAT32 LBA, 0x0c) — config.txt, cmdline.txt, DTBs, Image-rpi5, initramfs
#   p2: svc0-models (read-only ext4, 0x83)    — GGUF weights (gemma3-1b, gemma4, or tiny)
#   p3: svc0-data   (writable ext4, 0x83)     — OverlayFS persistent packages, /etc, services, SSH keys
set -euo pipefail

PROFILE="${1:-gemma3-1b}"
MODE="${2:-hw}" # "hw" (requires rpi5 Image+DTBs) or "--synthetic-boot-check" (uses Image-aarch64 for fast CI layout smoke)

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
# Round model partition up to 4 MiB boundary
MODEL_MIB=$(( (MODEL_BYTES + 4194303) / 4194304 * 4 ))

# 1. Build Partition 1: FAT32 bootfs via mkfs.vfat + mtools (zero root)
BOOT_IMG="$WORK/bootfs.vfat"
truncate -s "${BOOT_MIB}M" "$BOOT_IMG"
mkfs.vfat -F 32 -n BOOTFS "$BOOT_IMG" >/dev/null

cat > "$WORK/config.txt" <<'EOF'
# svc0-os v0.2.0 — Raspberry Pi 5 (BCM2712 + RP1) Bare-Kernel Boot Configuration
arm_64bit=1
kernel=Image-rpi5
initramfs initramfs-aarch64.cpio followkernel
enable_uart=1
dtparam=uart0_console=on
dtparam=pciex1=on
dtparam=watchdog=on
disable_overscan=1
EOF

# Direct kernel cmdline: RP1 debug UART (ttyAMA10) + PL011 (ttyAMA0), panic=-1 watchdog safety
echo "console=ttyAMA10,115200 console=ttyAMA0,115200 console=tty1 quiet panic=-1 init=/init rootwait" > "$WORK/cmdline.txt"

mcopy -i "$BOOT_IMG" "$WORK/config.txt" ::/config.txt
mcopy -i "$BOOT_IMG" "$WORK/cmdline.txt" ::/cmdline.txt
mcopy -i "$BOOT_IMG" "$KERNEL_SRC" ::/Image-rpi5
mcopy -i "$BOOT_IMG" "$INITRAMFS" ::/initramfs-aarch64.cpio

for dtb in "$RPI_DIR"/*.dtb; do
    [[ -f "$dtb" ]] || continue
    mcopy -i "$BOOT_IMG" "$dtb" "::/$(basename "$dtb")"
done
if [[ "$MODE" == "--synthetic-boot-check" && ! -f "$RPI_DIR/bcm2712-rpi-5-b.dtb" ]]; then
    # Placeholder marker DTB in CI layout verification mode when rpi-6.12.y was not downloaded
    printf 'SVC0_SYNTHETIC_DTB' > "$WORK/bcm2712-rpi-5-b.dtb"
    mcopy -i "$BOOT_IMG" "$WORK/bcm2712-rpi-5-b.dtb" ::/bcm2712-rpi-5-b.dtb
fi

# Ensure labeled read-only model ext4 partition (`svc0-models`)
MODEL_PART="$WORK/models.ext4"
cp --sparse=always "$MODEL_IMG" "$MODEL_PART"
tune2fs -L svc0-models "$MODEL_PART" >/dev/null 2>&1 || true

# 2. Build Partition 3: Writable `svc0-data` ext4 via mk-data-disk.sh
DATA_IMG="$WORK/data.ext4"
SVC0_DATA_SIZE_MIB="$DATA_MIB" SVC0_RESET_DATA_DISK=1 "$REPO_ROOT/scripts/mk-data-disk.sh" "$DATA_IMG" >/dev/null

# 3. Assemble MBR/DOS partitioned disk image (4 MiB aligned partitions)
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

#!/usr/bin/env bash
# Compile stripped CONFIG_MODULES=n, CONFIG_ARM64_4K_PAGES=y Linux kernel + DTBs
# for Raspberry Pi 5 (BCM2712 + RP1 southbridge Gigabit Ethernet, SDHCI, PCIe NVMe,
# /dev/ttyAMA10 debug UART, BCM2835 hardware watchdog, OverlayFS).
set -euo pipefail

RPI_BRANCH="${SVC0_RPI_KERNEL_BRANCH:-rpi-6.12.y}"
RPI_TARBALL_URL="https://github.com/raspberrypi/linux/archive/refs/heads/${RPI_BRANCH}.tar.gz"
REPO_ROOT="$(git -C "$(dirname "${BASH_SOURCE[0]}")/.." rev-parse --show-toplevel)"
ARTIFACTS_DIR="$REPO_ROOT/artifacts"
RPI_OUT_DIR="$ARTIFACTS_DIR/rpi5"
CACHE_DIR="$ARTIFACTS_DIR/cache"
WORK_BASE="/tmp/svc0-kbuild-rpi5-${USER:-builder}"
TARBALL="$CACHE_DIR/raspberrypi-linux-${RPI_BRANCH}.tar.gz"
SRC_DIR="$WORK_BASE/linux-${RPI_BRANCH}"

mkdir -p "$RPI_OUT_DIR" "$CACHE_DIR" "$WORK_BASE"

if [[ -f "$RPI_OUT_DIR/Image-rpi5" && -f "$RPI_OUT_DIR/bcm2712-rpi-5-b.dtb" && "${SVC0_FORCE_KERNEL_REBUILD:-0}" != "1" ]]; then
    echo "[rpi5-kernel] Found cached $RPI_OUT_DIR/Image-rpi5 and DTBs"
    exit 0
fi

if [[ ! -s "$TARBALL" ]]; then
    echo "[rpi5-kernel] Downloading raspberrypi/linux (${RPI_BRANCH})..."
    curl -fSL --retry 3 -o "${TARBALL}.part" "$RPI_TARBALL_URL"
    mv "${TARBALL}.part" "$TARBALL"
fi

if [[ ! -d "$SRC_DIR" ]]; then
    echo "[rpi5-kernel] Extracting ${TARBALL} -> $WORK_BASE..."
    tar -xzf "$TARBALL" -C "$WORK_BASE"
fi

BDIR="$WORK_BASE/build-bcm2712"
mkdir -p "$BDIR"

echo "[rpi5-kernel] Configuring bcm2712_defconfig (4K pages, CONFIG_MODULES=n, RP1 + NVMe + OverlayFS)..."
make -C "$SRC_DIR" O="$BDIR" ARCH=arm64 LLVM=1 bcm2712_defconfig

# Enforce 4 KiB page size for 100% Alpine aarch64 ELF mmap compatibility, monolithic
# CONFIG_MODULES=n security, and built-in RP1 Ethernet/NVMe/SD/Watchdog/OverlayFS drivers.
"$SRC_DIR/scripts/config" --file "$BDIR/.config" \
    --disable ARM64_16K_PAGES \
    --disable ARM64_64K_PAGES \
    --enable ARM64_4K_PAGES \
    --disable MODULES \
    --disable DEBUG_INFO \
    --disable DEBUG_INFO_BTF \
    --disable SOUND \
    --disable DRM \
    --disable BLUETOOTH \
    --disable WIRELESS \
    --disable WLAN \
    --disable MEDIA_SUPPORT \
    --disable NFS_FS \
    --disable BTRFS_FS \
    --disable XFS_FS \
    --enable BLK_DEV_INITRD \
    --enable RD_GZIP \
    --enable RD_ZSTD \
    --enable DEVTMPFS \
    --enable DEVTMPFS_MOUNT \
    --enable TMPFS \
    --enable PROC_FS \
    --enable PROC_SYSCTL \
    --enable SYSFS \
    --enable EXT4_FS \
    --enable VFAT_FS \
    --enable NLS_CODEPAGE_437 \
    --enable NLS_ISO8859_1 \
    --enable OVERLAY_FS \
    --enable SQUASHFS \
    --enable SQUASHFS_ZSTD \
    --enable CGROUPS \
    --enable MEMCG \
    --enable CGROUP_SCHED \
    --enable CGROUP_PIDS \
    --enable PSI \
    --disable PSI_DEFAULT_DISABLED \
    --enable SECCOMP \
    --enable SECCOMP_FILTER \
    --enable BPF \
    --enable MULTIUSER \
    --enable TTY \
    --enable UNIX98_PTYS \
    --enable SERIAL_AMBA_PL011 \
    --enable SERIAL_AMBA_PL011_CONSOLE \
    --enable PCI \
    --enable PCIE_BRCMSTB \
    --enable MFD_RP1 \
    --enable NET \
    --enable INET \
    --enable IPV6 \
    --enable PACKET \
    --enable UNIX \
    --enable NETDEVICES \
    --enable ETHERNET \
    --enable NET_VENDOR_CADENCE \
    --enable MACB \
    --enable MMC \
    --enable MMC_SDHCI \
    --enable MMC_SDHCI_PLTFM \
    --enable MMC_SDHCI_BRCMSTB \
    --enable BLK_DEV_NVME \
    --enable WATCHDOG \
    --enable WATCHDOG_CORE \
    --disable WATCHDOG_NOWAYOUT \
    --enable BCM2835_WDT \
    --enable CPU_FREQ \
    --enable CPU_FREQ_GOV_PERFORMANCE \
    --enable CPU_FREQ_GOV_POWERSAVE \
    --enable CPU_FREQ_GOV_SCHEDUTIL \
    --enable ARM_RASPBERRYPI_CPUFREQ \
    --enable HWMON \
    --enable SENSORS_RASPBERRYPI_HWMON \
    --enable HW_RANDOM \
    --enable HW_RANDOM_BCM2835 \
    --enable HW_RANDOM_IPROC_RNG200

make -C "$SRC_DIR" O="$BDIR" ARCH=arm64 LLVM=1 olddefconfig

echo "[rpi5-kernel] Compiling Image + Broadcom BCM2712 DTBs with $(nproc) threads..."
make -C "$SRC_DIR" O="$BDIR" ARCH=arm64 LLVM=1 -j"$(nproc)" Image dtbs

cp -f "$BDIR/arch/arm64/boot/Image" "$RPI_OUT_DIR/Image-rpi5"
for dtb in bcm2712-rpi-5-b.dtb bcm2712d0-rpi-5-b.dtb bcm2712-rpi-cm5-cm5io.dtb; do
    if [[ -f "$BDIR/arch/arm64/boot/dts/broadcom/$dtb" ]]; then
        cp -f "$BDIR/arch/arm64/boot/dts/broadcom/$dtb" "$RPI_OUT_DIR/$dtb"
    fi
done

ls -lh "$RPI_OUT_DIR"
echo "[rpi5-kernel] Raspberry Pi 5 4K-page monolithic kernel & DTBs ready in $RPI_OUT_DIR"

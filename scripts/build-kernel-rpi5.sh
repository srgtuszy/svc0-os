#!/usr/bin/env bash
# Compile stripped CONFIG_MODULES=n, CONFIG_ARM64_4K_PAGES=y Linux kernel + DTBs + Overlays
# for Raspberry Pi 5 (BCM2712 + RP1 Gigabit Ethernet + CYW43455 Wi-Fi with built-in firmware,
# SDHCI, PCIe NVMe, /dev/ttyAMA10 debug UART, BCM2835 hardware watchdog, OverlayFS).
set -euo pipefail

RPI_BRANCH="${SVC0_RPI_KERNEL_BRANCH:-rpi-6.12.y}"
RPI_TARBALL_URL="https://github.com/raspberrypi/linux/archive/refs/heads/${RPI_BRANCH}.tar.gz"
REPO_ROOT="$(git -C "$(dirname "${BASH_SOURCE[0]}")/.." rev-parse --show-toplevel)"
ARTIFACTS_DIR="$REPO_ROOT/artifacts"
RPI_OUT_DIR="$ARTIFACTS_DIR/rpi5"
CACHE_DIR="$ARTIFACTS_DIR/cache"
WORK_BASE="/tmp/svc0-kbuild-rpi5-${USER:-builder}"
FW_DIR="$WORK_BASE/builtin-fw"
FW_STAGE="$WORK_BASE/fw-apk-stage"
TARBALL="$CACHE_DIR/raspberrypi-linux-${RPI_BRANCH}.tar.gz"
SRC_DIR="$WORK_BASE/linux-${RPI_BRANCH}"

mkdir -p "$RPI_OUT_DIR/overlays" "$CACHE_DIR" "$WORK_BASE"

if [[ -f "$RPI_OUT_DIR/Image-rpi5" && -f "$RPI_OUT_DIR/bcm2712-rpi-5-b.dtb" && -f "$RPI_OUT_DIR/overlays/overlay_map.dtb" && "${SVC0_FORCE_KERNEL_REBUILD:-0}" != "1" ]]; then
    echo "[rpi5-kernel] Found cached $RPI_OUT_DIR/Image-rpi5, DTBs, and overlays"
    exit 0
fi

# 1. Fetch & RSA-verify official Alpine CYW43455 Wi-Fi firmware + regulatory.db via pure-Rust pkg-manager
if [[ ! -f "$FW_DIR/brcm/brcmfmac43455-sdio.raspberrypi,5-model-b.bin" ]]; then
    echo "[rpi5-kernel] Fetching RSA-verified CYW43455 SDIO Wi-Fi firmware & regulatory.db..."
    rm -rf "$FW_STAGE" "$FW_DIR"
    mkdir -p "$FW_STAGE" "$FW_DIR/brcm"
    cargo run --release -p pkg-manager --bin svc0-seed-apks -- \
        "$FW_STAGE" aarch64 linux-firmware-brcm linux-firmware-cypress wireless-regdb

    zstd -d -q -f "$FW_STAGE/lib/firmware/cypress/cyfmac43455-sdio-standard.bin.zst" \
        -o "$FW_DIR/brcm/brcmfmac43455-sdio.raspberrypi,5-model-b.bin"
    cp -f "$FW_DIR/brcm/brcmfmac43455-sdio.raspberrypi,5-model-b.bin" \
        "$FW_DIR/brcm/brcmfmac43455-sdio.bin"

    zstd -d -q -f "$FW_STAGE/lib/firmware/cypress/cyfmac43455-sdio.rpiltd.clm_blob.zst" \
        -o "$FW_DIR/brcm/brcmfmac43455-sdio.raspberrypi,5-model-b.clm_blob"
    cp -f "$FW_DIR/brcm/brcmfmac43455-sdio.raspberrypi,5-model-b.clm_blob" \
        "$FW_DIR/brcm/brcmfmac43455-sdio.clm_blob"

    zstd -d -q -f "$FW_STAGE/lib/firmware/brcm/brcmfmac43455-sdio.txt.zst" \
        -o "$FW_DIR/brcm/brcmfmac43455-sdio.raspberrypi,5-model-b.txt"
    cp -f "$FW_DIR/brcm/brcmfmac43455-sdio.raspberrypi,5-model-b.txt" \
        "$FW_DIR/brcm/brcmfmac43455-sdio.txt"

    if [[ -f "$FW_STAGE/lib/firmware/brcm/BCM4345C0.hcd.zst" ]]; then
        zstd -d -q -f "$FW_STAGE/lib/firmware/brcm/BCM4345C0.hcd.zst" \
            -o "$FW_DIR/brcm/BCM4345C0.hcd"
    elif [[ -f "$FW_STAGE/lib/firmware/brcm/BCM4345C0.hcd" ]]; then
        cp -f "$FW_STAGE/lib/firmware/brcm/BCM4345C0.hcd" "$FW_DIR/brcm/BCM4345C0.hcd"
    fi
    if [[ -f "$FW_DIR/brcm/BCM4345C0.hcd" ]]; then
        cp -f "$FW_DIR/brcm/BCM4345C0.hcd" \
            "$FW_DIR/brcm/BCM4345C0.raspberrypi,5-model-b.hcd"
    fi

    cp -f "$FW_STAGE/lib/firmware/regulatory.db" "$FW_DIR/regulatory.db"
    cp -f "$FW_STAGE/lib/firmware/regulatory.db.p7s" "$FW_DIR/regulatory.db.p7s"
    rm -rf "$FW_STAGE"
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

EXTRA_FW_LIST="brcm/brcmfmac43455-sdio.raspberrypi,5-model-b.bin brcm/brcmfmac43455-sdio.raspberrypi,5-model-b.clm_blob brcm/brcmfmac43455-sdio.raspberrypi,5-model-b.txt brcm/brcmfmac43455-sdio.bin brcm/brcmfmac43455-sdio.clm_blob brcm/brcmfmac43455-sdio.txt regulatory.db regulatory.db.p7s"
if [[ -f "$FW_DIR/brcm/BCM4345C0.hcd" ]]; then
    EXTRA_FW_LIST="$EXTRA_FW_LIST brcm/BCM4345C0.hcd brcm/BCM4345C0.raspberrypi,5-model-b.hcd"
fi

echo "[rpi5-kernel] Configuring bcm2712_defconfig (4K pages, CONFIG_MODULES=n, RP1 Eth + CYW43455 Wi-Fi/BLE + NVMe + OverlayFS)..."
make -C "$SRC_DIR" O="$BDIR" ARCH=arm64 LLVM=1 bcm2712_defconfig

"$SRC_DIR/scripts/config" --file "$BDIR/.config" \
    --disable ARM64_16K_PAGES \
    --disable ARM64_64K_PAGES \
    --enable ARM64_4K_PAGES \
    --disable MODULES \
    --disable DEBUG_INFO \
    --disable DEBUG_INFO_BTF \
    --disable SOUND \
    --disable DRM \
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
    --enable WIRELESS \
    --enable WLAN \
    --enable CFG80211 \
    --enable CFG80211_WEXT \
    --enable WLAN_VENDOR_BROADCOM \
    --enable BRCMUTIL \
    --enable BRCMFMAC \
    --enable BRCMFMAC_SDIO \
    --enable RFKILL \
    --enable CRYPTO \
    --enable CRYPTO_AES \
    --enable CRYPTO_CCM \
    --enable CRYPTO_CMAC \
    --enable CRYPTO_ECDH \
    --enable CRYPTO_SHA256 \
    --enable SERIAL_DEV_BUS \
    --enable SERIAL_DEV_CTRL_TTYPORT \
    --enable BT \
    --enable BT_BREDR \
    --enable BT_LE \
    --enable BT_BCM \
    --enable BT_HCIUART \
    --enable BT_HCIUART_SERDEV \
    --enable BT_HCIUART_H4 \
    --enable BT_HCIUART_BCM \
    --enable BT_HCIBTUSB \
    --enable BT_HCIVHCI \
    --enable FW_LOADER \
    --enable FW_LOADER_COMPRESS \
    --enable FW_LOADER_COMPRESS_ZSTD \
    --set-str EXTRA_FIRMWARE "$EXTRA_FW_LIST" \
    --set-str EXTRA_FIRMWARE_DIR "$FW_DIR" \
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
    --enable HW_RANDOM_IPROC_RNG200 \
    --enable GPIOLIB \
    --enable GPIO_CDEV \
    --enable PINCTRL_RP1 \
    --enable I2C \
    --enable I2C_CHARDEV \
    --enable I2C_DESIGNWARE_CORE \
    --enable I2C_DESIGNWARE_PLATFORM \
    --enable I2C_BRCMSTB \
    --enable SPI \
    --enable SPI_SPIDEV \
    --enable SPI_DW_DMA \
    --enable SPI_DW_MMIO \
    --enable PWM \
    --enable PWM_RP1 \
    --enable SENSORS_PWM_FAN \
    --enable USB_ACM \
    --enable USB_SERIAL \
    --enable USB_SERIAL_CP210X \
    --enable USB_SERIAL_CH341 \
    --enable USB_SERIAL_FTDI_SIO

make -C "$SRC_DIR" O="$BDIR" ARCH=arm64 LLVM=1 olddefconfig

echo "[rpi5-kernel] Compiling Image + Broadcom BCM2712 DTBs & Overlays with $(nproc) threads..."
make -C "$SRC_DIR" O="$BDIR" ARCH=arm64 LLVM=1 -j"$(nproc)" Image dtbs

cp -f "$BDIR/arch/arm64/boot/Image" "$RPI_OUT_DIR/Image-rpi5"
for dtb in bcm2712-rpi-5-b.dtb bcm2712d0-rpi-5-b.dtb bcm2712-rpi-cm5-cm5io.dtb; do
    if [[ -f "$BDIR/arch/arm64/boot/dts/broadcom/$dtb" ]]; then
        cp -f "$BDIR/arch/arm64/boot/dts/broadcom/$dtb" "$RPI_OUT_DIR/$dtb"
    fi
done

if [[ -d "$BDIR/arch/arm64/boot/dts/overlays" ]]; then
    cp -f "$BDIR/arch/arm64/boot/dts/overlays"/*.dtb* "$RPI_OUT_DIR/overlays/" 2>/dev/null || true
fi

ls -lh "$RPI_OUT_DIR"
echo "[rpi5-kernel] Raspberry Pi 5 4K-page monolithic kernel (RP1 Eth + CYW43455 Wi-Fi) & overlays ready in $RPI_OUT_DIR"

#!/usr/bin/env bash
set -euo pipefail

KERNEL_VER="${SVC0_KERNEL_VERSION:-6.12.8}"
KERNEL_URL="https://cdn.kernel.org/pub/linux/kernel/v6.x/linux-${KERNEL_VER}.tar.xz"
REPO_ROOT="$(git -C "$(dirname "${BASH_SOURCE[0]}")/.." rev-parse --show-toplevel)"
ARTIFACTS_DIR="$REPO_ROOT/artifacts"
CACHE_DIR="$ARTIFACTS_DIR/cache"
WORK_BASE="/tmp/svc0-kbuild-${USER:-builder}"
SRC_DIR="$WORK_BASE/linux-${KERNEL_VER}"

mkdir -p "$ARTIFACTS_DIR" "$CACHE_DIR" "$WORK_BASE"

if [[ ! -f "$CACHE_DIR/linux-${KERNEL_VER}.tar.xz" ]]; then
    echo "[kernel] Downloading Linux ${KERNEL_VER}..."
    curl -fSL --retry 3 -o "$CACHE_DIR/linux-${KERNEL_VER}.tar.xz.part" "$KERNEL_URL"
    mv "$CACHE_DIR/linux-${KERNEL_VER}.tar.xz.part" "$CACHE_DIR/linux-${KERNEL_VER}.tar.xz"
fi

if [[ ! -d "$SRC_DIR" ]]; then
    echo "[kernel] Extracting Linux ${KERNEL_VER} to $WORK_BASE..."
    tar -xJf "$CACHE_DIR/linux-${KERNEL_VER}.tar.xz" -C "$WORK_BASE"
fi

apply_common_strip_and_enable() {
    local cfg="$1"
    "$SRC_DIR/scripts/config" --file "$cfg" \
        --disable MODULES \
        --disable DEBUG_INFO \
        --disable DEBUG_INFO_DWARF_TOOLCHAIN_DEFAULT \
        --disable DEBUG_INFO_BTF \
        --disable DRM \
        --disable FB \
        --disable SOUND \
        --disable USB_SUPPORT \
        --disable WLAN \
        --disable WIRELESS \
        --disable RFKILL \
        --disable ETHERNET \
        --disable ATA \
        --disable MD \
        --disable SCSI_LOWLEVEL \
        --disable INPUT_KEYBOARD \
        --disable INPUT_MOUSE \
        --disable HID_SUPPORT \
        --disable MEDIA_SUPPORT \
        --disable NFS_FS \
        --disable NETWORK_FILESYSTEMS \
        --disable XFS_FS \
        --disable BTRFS_FS \
        --disable F2FS_FS \
        --disable AUTOFS_FS \
        --disable ISO9660_FS \
        --disable VFAT_FS \
        --disable MSDOS_FS \
        --disable SECURITY_SELINUX \
        --disable SECURITY_APPARMOR \
        --disable AUDIT \
        --disable HIBERNATION \
        --disable SUSPEND \
        --disable PCCARD \
        --disable IIO \
        --disable ACCESSIBILITY \
        --disable STAGING \
        --disable RUNTIME_TESTING_MENU \
        --enable PRINTK \
        --enable PRINTK_TIME \
        --enable BLK_DEV_INITRD \
        --enable RD_GZIP \
        --enable RD_ZSTD \
        --enable DEVTMPFS \
        --enable DEVTMPFS_MOUNT \
        --enable TMPFS \
        --enable TMPFS_POSIX_ACL \
        --enable PROC_FS \
        --enable PROC_SYSCTL \
        --enable SYSFS \
        --enable EXT4_FS \
        --enable OVERLAY_FS \
        --enable SQUASHFS \
        --enable SQUASHFS_ZSTD \
        --enable CGROUPS \
        --enable MEMCG \
        --enable CGROUP_SCHED \
        --enable CGROUP_PIDS \
        --enable CGROUP_CPUACCT \
        --enable PSI \
        --disable PSI_DEFAULT_DISABLED \
        --enable SECCOMP \
        --enable SECCOMP_FILTER \
        --enable BPF \
        --enable FUTEX \
        --enable EPOLL \
        --enable SIGNALFD \
        --enable TIMERFD \
        --enable EVENTFD \
        --enable HIGH_RES_TIMERS \
        --enable MULTIUSER \
        --enable TTY \
        --enable UNIX98_PTYS \
        --disable VT \
        --enable PCI \
        --enable VIRTIO \
        --enable VIRTIO_PCI \
        --enable VIRTIO_MMIO \
        --enable VIRTIO_MMIO_CMDLINE_DEVICES \
        --enable VIRTIO_BLK \
        --enable VIRTIO_CONSOLE \
        --enable HW_RANDOM \
        --enable HW_RANDOM_VIRTIO \
        --enable NET \
        --enable PACKET \
        --enable UNIX \
        --enable INET \
        --enable IPV6 \
        --enable NETDEVICES \
        --enable NET_CORE \
        --enable VIRTIO_NET \
        --enable CRYPTO \
        --enable CRYPTO_AES \
        --enable CRYPTO_CCM \
        --enable CRYPTO_CMAC \
        --enable CRYPTO_ECDH \
        --enable CRYPTO_SHA256 \
        --enable BT \
        --enable BT_BREDR \
        --enable BT_LE \
        --enable BT_HCIVHCI \
        --enable BT_VIRTIO \
        --enable WATCHDOG \
        --enable WATCHDOG_CORE \
        --disable WATCHDOG_NOWAYOUT \
        --enable I6300ESB_WDT \
        --enable SOFT_WATCHDOG
}

build_x86_64() {
    if [[ -f "$ARTIFACTS_DIR/vmlinuz-x86_64" && "${SVC0_FORCE_KERNEL_REBUILD:-0}" != "1" ]]; then
        echo "[kernel] Found cached $ARTIFACTS_DIR/vmlinuz-x86_64"
        return 0
    fi
    local bdir="$WORK_BASE/build-x86_64"
    mkdir -p "$bdir"
    echo "[kernel] Configuring stripped monolithic x86_64 kernel..."
    make -C "$SRC_DIR" O="$bdir" ARCH=x86_64 LLVM=1 x86_64_defconfig
    apply_common_strip_and_enable "$bdir/.config"
    "$SRC_DIR/scripts/config" --file "$bdir/.config" \
        --enable HYPERVISOR_GUEST \
        --enable PARAVIRT \
        --enable KVM_GUEST \
        --enable SERIAL_8250 \
        --enable SERIAL_8250_CONSOLE \
        --enable ACPI \
        --enable CPU_FREQ \
        --enable CPU_FREQ_GOV_PERFORMANCE \
        --enable CPU_FREQ_GOV_POWERSAVE \
        --enable CPU_FREQ_GOV_SCHEDUTIL
    make -C "$SRC_DIR" O="$bdir" ARCH=x86_64 LLVM=1 olddefconfig
    echo "[kernel] Compiling x86_64 bzImage with $(nproc) threads..."
    make -C "$SRC_DIR" O="$bdir" ARCH=x86_64 LLVM=1 -j"$(nproc)" bzImage
    cp -f "$bdir/arch/x86/boot/bzImage" "$ARTIFACTS_DIR/vmlinuz-x86_64"
    ls -lh "$ARTIFACTS_DIR/vmlinuz-x86_64"
}

build_aarch64() {
    if [[ -f "$ARTIFACTS_DIR/Image-aarch64" && "${SVC0_FORCE_KERNEL_REBUILD:-0}" != "1" ]]; then
        echo "[kernel] Found cached $ARTIFACTS_DIR/Image-aarch64"
        return 0
    fi
    local bdir="$WORK_BASE/build-aarch64"
    mkdir -p "$bdir"
    echo "[kernel] Configuring stripped monolithic arm64 virt kernel..."
    make -C "$SRC_DIR" O="$bdir" ARCH=arm64 LLVM=1 defconfig
    # Disable vendor SoC families from arm64 defconfig so only QEMU virt/ACPI/PCIe/PSCI remains
    for sym in $(grep -oE '^CONFIG_ARCH_[A-Z0-9_]+=' "$bdir/.config" | sed 's/^CONFIG_//;s/=$//'); do
        case "$sym" in
            ARCH_SUPPORTS_*|ARCH_HAS_*|ARCH_WANT_*|ARCH_USE_*|ARCH_MMAP_*|ARCH_SPARSEMEM_*|ARCH_ENABLE_*|ARCH_HIBERNATION_*|ARCH_SUSPEND_*|ARCH_DMA_*|ARCH_KEEP_*|ARCH_STACKWALK|ARCH_RANDOM|ARCH_BINFMT_ELF_*|ARCH_FORCE_MAX_ORDER)
                ;;
            *)
                "$SRC_DIR/scripts/config" --file "$bdir/.config" --disable "$sym" || true
                ;;
        esac
    done
    apply_common_strip_and_enable "$bdir/.config"
    "$SRC_DIR/scripts/config" --file "$bdir/.config" \
        --enable ARM_PSCI_FW \
        --enable ARM_ARCH_TIMER \
        --enable ARM_GIC \
        --enable ARM_GIC_V2M \
        --enable ARM_GIC_V3 \
        --enable ARM_GIC_V3_ITS \
        --enable ARM_AMBA \
        --enable SERIAL_AMBA_PL011 \
        --enable SERIAL_AMBA_PL011_CONSOLE \
        --enable PCI_HOST_GENERIC \
        --enable ARM_SP805_WATCHDOG \
        --enable RTC_CLASS \
        --enable RTC_DRV_PL031 \
        --enable POWER_RESET \
        --enable POWER_RESET_SYSCON \
        --enable CPU_FREQ \
        --enable CPU_FREQ_GOV_PERFORMANCE \
        --enable CPU_FREQ_GOV_POWERSAVE \
        --enable CPU_FREQ_GOV_SCHEDUTIL
    make -C "$SRC_DIR" O="$bdir" ARCH=arm64 LLVM=1 olddefconfig
    echo "[kernel] Compiling arm64 Image.gz / Image with $(nproc) threads..."
    make -C "$SRC_DIR" O="$bdir" ARCH=arm64 LLVM=1 -j"$(nproc)" Image
    cp -f "$bdir/arch/arm64/boot/Image" "$ARTIFACTS_DIR/Image-aarch64"
    ls -lh "$ARTIFACTS_DIR/Image-aarch64"
}

build_x86_64
build_aarch64
echo "[kernel] Both stripped CONFIG_MODULES=n kernels are ready in $ARTIFACTS_DIR"

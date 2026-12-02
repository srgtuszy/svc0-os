#!/usr/bin/env bash
set -euo pipefail

ARCH="${1:-x86_64}"
PROFILE="${2:-svc0}"
REPO_ROOT="$(git -C "$(dirname "${BASH_SOURCE[0]}")/.." rev-parse --show-toplevel)"
ARTIFACTS_DIR="$REPO_ROOT/artifacts"
SSH_PORT="${SVC0_SSH_PORT:-2222}"
DEFAULT_BIND="127.0.0.1"
if [[ -f /run/.containerenv ]]; then
    DEFAULT_BIND="0.0.0.0"
fi
HOSTFWD_IP="${SVC0_QEMU_HOSTFWD_IP:-$DEFAULT_BIND}"

DRIVE_ARGS=()
if [[ -f "$ARTIFACTS_DIR/model-${PROFILE}.ext4" ]]; then
    DRIVE_ARGS+=(-drive "file=$ARTIFACTS_DIR/model-${PROFILE}.ext4,format=raw,readonly=on,if=virtio")
fi

if [[ "${SVC0_EPHEMERAL:-0}" != "1" ]]; then
    DATA_DISK="${SVC0_DATA_DISK:-$ARTIFACTS_DIR/data.ext4}"
    if [[ ! -f "$DATA_DISK" ]]; then
        "$REPO_ROOT/scripts/mk-data-disk.sh" "$DATA_DISK"
    fi
    DRIVE_ARGS+=(-drive "file=$DATA_DISK,format=raw,readonly=off,if=virtio")
fi

MEM="512M"
if [[ "$PROFILE" == "gemma4" ]]; then
    MEM="4G"
elif [[ "$PROFILE" == "gemma3-1b" ]]; then
    MEM="2G"
elif [[ "$ARCH" == "aarch64" ]]; then
    MEM="1G"
fi

SSH_CMDLINE_ARGS=""
if [[ -n "${SVC0_SSH_PUBKEY:-}" ]]; then
    if [[ ! -f "${SVC0_SSH_PUBKEY}" ]]; then
        echo "[svc0] ERROR: SVC0_SSH_PUBKEY file not found: ${SVC0_SSH_PUBKEY}" >&2
        exit 1
    fi
    while IFS= read -r line || [[ -n "$line" ]]; do
        trimmed="${line#"${line%%[![:space:]]*}"}"
        [[ -z "$trimmed" || "$trimmed" == \#* ]] && continue
        read -r ktype kblob _ <<< "$trimmed"
        if [[ "$ktype" == "ssh-ed25519" && -n "${kblob:-}" ]]; then
            SSH_CMDLINE_ARGS+=" svc0.ssh_key=${kblob}"
        fi
    done < "${SVC0_SSH_PUBKEY}"
elif [[ -n "${SVC0_AUTHORIZED_KEYS:-}" ]]; then
    while IFS= read -r line || [[ -n "$line" ]]; do
        trimmed="${line#"${line%%[![:space:]]*}"}"
        [[ -z "$trimmed" || "$trimmed" == \#* ]] && continue
        read -r ktype kblob _ <<< "$trimmed"
        if [[ "$ktype" == "ssh-ed25519" && -n "${kblob:-}" ]]; then
            SSH_CMDLINE_ARGS+=" svc0.ssh_key=${kblob}"
        fi
    done <<< "${SVC0_AUTHORIZED_KEYS}"
else
    echo "[svc0] Note: set SVC0_SSH_PUBKEY=~/.ssh/id_ed25519.pub to authorize SSH login for 'admin' (unless already in data.ext4)."
fi

echo "[svc0] Booting $ARCH ($PROFILE, RAM=$MEM, SSH forwarded on 127.0.0.1:$SSH_PORT)..."
echo "[svc0] Press Ctrl-A then X to exit QEMU."

case "$ARCH" in
    x86_64)
        exec qemu-system-x86_64 \
            -enable-kvm \
            -cpu host \
            -smp 4 \
            -m "$MEM" \
            -no-reboot \
            -nographic \
            -kernel "$ARTIFACTS_DIR/vmlinuz-x86_64" \
            -initrd "$ARTIFACTS_DIR/initramfs-x86_64.cpio" \
            -append "console=ttyS0 quiet panic=-1 init=/init${SSH_CMDLINE_ARGS}" \
            -device virtio-rng-pci \
            -device i6300esb \
            -watchdog-action reset \
            -netdev "user,id=net0,hostfwd=tcp:${HOSTFWD_IP}:${SSH_PORT}-:22" \
            -device virtio-net-pci,netdev=net0,romfile= \
            "${DRIVE_ARGS[@]}"
        ;;
    aarch64)
        exec qemu-system-aarch64 \
            -M virt \
            -cpu cortex-a76 \
            -smp 4 \
            -m "$MEM" \
            -no-reboot \
            -nographic \
            -kernel "$ARTIFACTS_DIR/Image-aarch64" \
            -initrd "$ARTIFACTS_DIR/initramfs-aarch64.cpio" \
            -append "console=ttyAMA0 quiet panic=-1 init=/init${SSH_CMDLINE_ARGS}" \
            -device virtio-rng-pci \
            -device i6300esb \
            -watchdog-action reset \
            -netdev "user,id=net0,hostfwd=tcp:${HOSTFWD_IP}:${SSH_PORT}-:22" \
            -device virtio-net-pci,netdev=net0,romfile= \
            "${DRIVE_ARGS[@]}"
        ;;
    *)
        echo "Unsupported arch: $ARCH" >&2
        exit 1
        ;;
esac

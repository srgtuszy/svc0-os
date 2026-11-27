#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(git -C "$(dirname "${BASH_SOURCE[0]}")/.." rev-parse --show-toplevel)"
ARTIFACTS_DIR="$REPO_ROOT/artifacts"
TARGET_BASE="${CARGO_TARGET_DIR:-$REPO_ROOT/target}"

echo "=== [1/4] Zero-Userland & Zero-C/C++ Audit ==="
if grep -rnE 'std::process::Command|tokio::process::Command|Command::new\(' "$REPO_ROOT/crates"; then
    echo "FAIL: Forbidden subprocess execution found in crates/" >&2
    exit 1
fi
for target in x86_64-unknown-linux-musl aarch64-unknown-linux-musl; do
    for forbidden in cc cmake llama-cpp-sys-2 ring aws-lc-rs aws-lc-sys openssl-sys onig_sys; do
        out="$(cargo tree --target "$target" -i "$forbidden" 2>&1 || true)"
        if echo "$out" | grep -qE "^${forbidden} v"; then
            echo "FAIL: Forbidden C/C++ build dependency '$forbidden' active on $target:" >&2
            echo "$out" >&2
            exit 1
        fi
    done
done
echo "PASS: Zero subprocess calls and zero active C/C++ dependencies on x86_64/aarch64 musl."

echo "=== [2/4] Static ELF & Single-File initramfs Check ==="
for pair in "x86_64-unknown-linux-musl:x86_64" "aarch64-unknown-linux-musl:aarch64"; do
    target="${pair%%:*}"
    arch="${pair##*:}"
    bin="$TARGET_BASE/$target/release/pid1-init"
    cpio_file="$ARTIFACTS_DIR/initramfs-${arch}.cpio"

    file_out="$(file "$bin")"
    echo "  $arch ELF: $file_out"
    if readelf -d "$bin" 2>/dev/null | grep -q 'NEEDED'; then
        echo "FAIL: Dynamic NEEDED library found in $bin" >&2
        readelf -d "$bin" >&2
        exit 1
    fi
    entries="$(cpio -it < "$cpio_file" 2>/dev/null)"
    if [[ "$entries" != "init" ]]; then
        echo "FAIL: initramfs-${arch}.cpio must contain strictly 'init', got: $entries" >&2
        exit 1
    fi
done
echo "PASS: Both x86_64 and aarch64 ELFs have 0 NEEDED libraries and single-file initramfs."

run_boot_smoke() {
    local arch="$1"
    shift

    echo "=== Booting $arch headless smoke VM ==="
    python3 - "$arch" "$@" <<'PY'
import subprocess, sys, time

arch = sys.argv[1]
cmd = sys.argv[2:]
proc = subprocess.Popen(
    cmd,
    stdin=subprocess.PIPE,
    stdout=subprocess.PIPE,
    stderr=subprocess.STDOUT,
    text=True,
    bufsize=1,
)

lines = []
sent = False
deadline = time.monotonic() + 25.0

try:
    while time.monotonic() < deadline:
        line = proc.stdout.readline()
        if not line:
            if proc.poll() is not None:
                break
            time.sleep(0.02)
            continue
        sys.stdout.write(line)
        sys.stdout.flush()
        lines.append(line)
        if not sent and "SVC0_READY" in line:
            proc.stdin.write("!prove-noshell\n!ping\n!poweroff\n")
            proc.stdin.flush()
            sent = True
    proc.wait(timeout=5.0)
except Exception as exc:
    proc.kill()
    print(f"FAIL ({arch}): timeout/exception waiting for VM shutdown: {exc}", file=sys.stderr)
    sys.exit(1)

full = "".join(lines)
for needle, desc in [
    ("SVC0_READY", "SVC0_READY banner"),
    ("EPERM (blocked by kernel BPF seccomp)", "seccomp execve=EPERM lock"),
    ("PONG pid=1", "PID 1 PONG reply"),
]:
    if needle not in full:
        print(f"FAIL ({arch}): missing {desc}", file=sys.stderr)
        sys.exit(1)

print(f"PASS ({arch}): Reached PID 1 ready prompt, verified seccomp execve=EPERM, and powered off cleanly.")
PY
}

DRIVE_X86=()
if [[ -f "$ARTIFACTS_DIR/model-tiny.ext4" ]]; then
    DRIVE_X86=(-drive "file=$ARTIFACTS_DIR/model-tiny.ext4,format=raw,readonly=on,if=virtio")
fi

echo "=== [3/4] QEMU x86_64 KVM Boot Smoke ==="
run_boot_smoke "x86_64" \
    qemu-system-x86_64 \
    -enable-kvm \
    -cpu host \
    -smp 2 \
    -m 512M \
    -nic none \
    -no-reboot \
    -nographic \
    -kernel "$ARTIFACTS_DIR/vmlinuz-x86_64" \
    -initrd "$ARTIFACTS_DIR/initramfs-x86_64.cpio" \
    -append "console=ttyS0 quiet panic=-1 init=/init" \
    -device virtio-rng-pci \
    -device i6300esb \
    -watchdog-action reset \
    "${DRIVE_X86[@]}"

echo "=== [4/4] QEMU aarch64 TCG Boot Smoke ==="
run_boot_smoke "aarch64" \
    qemu-system-aarch64 \
    -M virt \
    -cpu cortex-a76 \
    -smp 2 \
    -m 512M \
    -nic none \
    -no-reboot \
    -nographic \
    -kernel "$ARTIFACTS_DIR/Image-aarch64" \
    -initrd "$ARTIFACTS_DIR/initramfs-aarch64.cpio" \
    -append "console=ttyAMA0 quiet panic=-1 init=/init" \
    -device virtio-rng-pci \
    -device i6300esb \
    -watchdog-action reset \
    "${DRIVE_X86[@]}"

echo "ALL 4 VERIFICATION GATES PASSED."

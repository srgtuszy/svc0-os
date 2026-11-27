#!/usr/bin/env bash
# svc0-os verifier merge gate (owned by @verifier).
#
# Environment knobs:
#   CARGO_TARGET_DIR      target dir holding <triple>/release/pid1-init (default: ./target)
#   SVC0_INITRAMFS_DIR    where initramfs-<arch>.cpio are read from (default: ./artifacts)
#   SVC0_SMOKE_REPACK=1   repack single-file initramfs from CARGO_TARGET_DIR binaries into
#                         SVC0_INITRAMFS_DIR first (lets parallel verifiers avoid the shared
#                         ./artifacts cpio files)
#   SVC0_MAX_BOOT_MS      x86_64 KVM boot budget, kernel start -> PID 1 banner (default: 400)
#   SVC0_SKIP_STRESS=1    skip tests/*/ standalone verifier stress suites
set -euo pipefail

REPO_ROOT="$(git -C "$(dirname "${BASH_SOURCE[0]}")/.." rev-parse --show-toplevel)"
ARTIFACTS_DIR="$REPO_ROOT/artifacts"
TARGET_BASE="${CARGO_TARGET_DIR:-$REPO_ROOT/target}"
INITRAMFS_DIR="${SVC0_INITRAMFS_DIR:-$ARTIFACTS_DIR}"
MAX_BOOT_MS="${SVC0_MAX_BOOT_MS:-400}"
mkdir -p "$INITRAMFS_DIR"

echo "=== [1/4] Zero-Userland, Zero-C/C++ & Unsafe Audit ==="
if grep -rnE 'std::process::Command|tokio::process::Command|Command::new\(' "$REPO_ROOT/crates" --include='*.rs'; then
    echo "FAIL: Forbidden subprocess execution found in crates/" >&2
    exit 1
fi
python3 "$REPO_ROOT/tests/audit-unsafe.py"
for target in x86_64-unknown-linux-musl aarch64-unknown-linux-musl; do
    # esaxx-rs is tolerated ONLY without its C++ `cpp` feature (pulled by candle-core -> tokenizers).
    if cargo tree --target "$target" -i esaxx-rs -e features 2>/dev/null | grep -q 'esaxx-rs feature "cpp"'; then
        echo "FAIL: esaxx-rs C++ 'cpp' feature active on $target" >&2
        exit 1
    fi
    for forbidden in cc cmake llama-cpp-sys-2 llama-cpp-2 ring aws-lc-rs aws-lc-sys openssl-sys openssl onig_sys; do
        out="$(cargo tree --target "$target" -i "$forbidden" 2>&1 || true)"
        if echo "$out" | grep -qE "^${forbidden} v"; then
            echo "FAIL: Forbidden C/C++ build dependency '$forbidden' active on $target:" >&2
            echo "$out" >&2
            exit 1
        fi
    done
done
echo "PASS: Zero subprocess calls, documented unsafe, zero active C/C++ dependencies on x86_64/aarch64 musl."

if [[ "${SVC0_SKIP_STRESS:-0}" != "1" ]]; then
    for manifest in "$REPO_ROOT"/tests/*/Cargo.toml; do
        [[ -f "$manifest" ]] || continue
        echo "--- verifier stress suite: ${manifest#"$REPO_ROOT"/} ---"
        CARGO_TARGET_DIR="$REPO_ROOT/target-verifier-stress" \
            cargo test --offline --manifest-path "$manifest" 2>&1 | grep -E '^test |^test result|panicked|error' 
        if [[ "${PIPESTATUS[0]}" -ne 0 ]]; then
            echo "FAIL: verifier stress suite $manifest" >&2
            exit 1
        fi
    done
fi

if [[ "${SVC0_SMOKE_REPACK:-0}" == "1" ]]; then
    for pair in "x86_64-unknown-linux-musl:x86_64" "aarch64-unknown-linux-musl:aarch64"; do
        target="${pair%%:*}"
        arch="${pair##*:}"
        stage="$(mktemp -d)"
        install -m 0755 "$TARGET_BASE/$target/release/pid1-init" "$stage/init"
        (cd "$stage" && printf 'init\n' | cpio -o -H newc --quiet > "$INITRAMFS_DIR/initramfs-${arch}.cpio")
        rm -rf "$stage"
        echo "  repacked $INITRAMFS_DIR/initramfs-${arch}.cpio"
    done
fi

echo "=== [2/4] Static ELF & Single-File initramfs Check ==="
for pair in "x86_64-unknown-linux-musl:x86_64:X86-64" "aarch64-unknown-linux-musl:aarch64:AArch64"; do
    IFS=: read -r target arch machine <<< "$pair"
    bin="$TARGET_BASE/$target/release/pid1-init"
    cpio_file="$INITRAMFS_DIR/initramfs-${arch}.cpio"

    file_out="$(file "$bin")"
    echo "  $arch ELF: $file_out"
    if ! readelf -h "$bin" | grep -q "Machine:.*${machine}"; then
        echo "FAIL: $bin is not a ${machine} ELF" >&2
        exit 1
    fi
    if readelf -d "$bin" 2>/dev/null | grep -q 'NEEDED'; then
        echo "FAIL: Dynamic NEEDED library found in $bin" >&2
        readelf -d "$bin" >&2
        exit 1
    fi
    if readelf -l "$bin" 2>/dev/null | grep -q 'Requesting program interpreter'; then
        echo "FAIL: $bin requests a dynamic program interpreter" >&2
        exit 1
    fi
    entries="$(cpio -it < "$cpio_file" 2>/dev/null)"
    if [[ "$entries" != "init" ]]; then
        echo "FAIL: initramfs-${arch}.cpio must contain strictly 'init', got: $entries" >&2
        exit 1
    fi
    # The packed /init must be byte-identical to the audited release binary.
    packed_sum="$(cd "$(mktemp -d)" && cpio -i --quiet < "$cpio_file" && sha256sum init | cut -d' ' -f1)"
    bin_sum="$(sha256sum "$bin" | cut -d' ' -f1)"
    if [[ "$packed_sum" != "$bin_sum" ]]; then
        echo "FAIL: initramfs-${arch}.cpio /init ($packed_sum) != $bin ($bin_sum); repack (SVC0_SMOKE_REPACK=1)" >&2
        exit 1
    fi
done
echo "PASS: Both x86_64 and aarch64 ELFs have 0 NEEDED libraries, no interpreter, single-file initramfs matching the audited binary."

run_boot_smoke() {
    local arch="$1"
    local max_boot_ms="$2"
    shift 2

    echo "=== Booting $arch headless smoke VM ==="
    python3 - "$arch" "$max_boot_ms" "$@" <<'PY'
import os, re, select, subprocess, sys, time

arch = sys.argv[1]
max_boot_ms = int(sys.argv[2])
cmd = sys.argv[3:]
proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)

buf = b""
sent = False
deadline = time.monotonic() + 60.0
fd = proc.stdout.fileno()

def fail(msg):
    try:
        proc.kill()
    except Exception:
        pass
    print(f"FAIL ({arch}): {msg}", file=sys.stderr)
    sys.exit(1)

# Non-blocking read loop: a hung VM can never wedge the gate (readline() would block forever).
while True:
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        sys.stdout.write(buf.decode(errors="replace")[-4000:])
        fail("timed out waiting for VM to power off")
    ready, _, _ = select.select([fd], [], [], min(remaining, 0.5))
    if ready:
        chunk = os.read(fd, 65536)
        if not chunk:
            break
        sys.stdout.write(chunk.decode(errors="replace"))
        sys.stdout.flush()
        buf += chunk
        if not sent and b"SVC0_READY" in buf:
            proc.stdin.write(b"!prove-noshell\n!ping\n!poweroff\n")
            proc.stdin.flush()
            sent = True
    elif proc.poll() is not None:
        break

try:
    rc = proc.wait(timeout=10.0)
except subprocess.TimeoutExpired:
    fail("QEMU did not exit after !poweroff")

full = buf.decode(errors="replace")
for needle in ("Kernel panic", "panicked at", "Attempted to kill init", "RUST_BACKTRACE", "Oops:"):
    if needle in full:
        fail(f"fatal marker {needle!r} in console output")

for needle, desc in [
    ("SVC0_READY", "SVC0_READY banner"),
    ("seccomp=LOCKED", "seccomp LOCKED status in banner"),
    ("EPERM (blocked by kernel BPF seccomp)", "seccomp execve=EPERM lock"),
    ("PONG pid=1", "PID 1 PONG reply"),
]:
    if needle not in full:
        fail(f"missing {desc}")

m = re.search(r"vfs=\[([^\]]*)\]", full)
if not m:
    fail("missing vfs=[...] mount list in banner")
mounted = set(re.findall(r'"([^"]+)"', m.group(1)))
for mp in ("/proc", "/sys", "/sys/fs/cgroup", "/dev", "/tmp"):
    if mp not in mounted:
        fail(f"VFS mount {mp} missing from banner {sorted(mounted)}")

m = re.search(r"boot_uptime=(\d+)ms", full)
if not m:
    fail("missing boot_uptime=<n>ms in banner")
boot_ms = int(m.group(1))
if max_boot_ms > 0 and boot_ms >= max_boot_ms:
    fail(f"boot_uptime={boot_ms}ms exceeds {max_boot_ms}ms budget")

if rc != 0:
    fail(f"QEMU exited with status {rc} (expected clean poweroff 0; watchdog reset/crash?)")

budget = f"< {max_boot_ms} ms" if max_boot_ms > 0 else "no budget"
print(f"PASS ({arch}): PID 1 ready in {boot_ms} ms ({budget}), VFS {sorted(mounted)}, seccomp execve=EPERM, PONG, clean poweroff rc=0.")
PY
}

DRIVE_MODEL=()
if [[ -f "$ARTIFACTS_DIR/model-tiny.ext4" ]]; then
    DRIVE_MODEL=(-drive "file=$ARTIFACTS_DIR/model-tiny.ext4,format=raw,readonly=on,if=virtio")
fi

echo "=== [3/4] QEMU x86_64 KVM Boot Smoke ==="
run_boot_smoke "x86_64" "$MAX_BOOT_MS" \
    qemu-system-x86_64 \
    -enable-kvm \
    -cpu host \
    -smp 2 \
    -m 512M \
    -nic none \
    -no-reboot \
    -nographic \
    -kernel "$ARTIFACTS_DIR/vmlinuz-x86_64" \
    -initrd "$INITRAMFS_DIR/initramfs-x86_64.cpio" \
    -append "console=ttyS0 quiet panic=-1 init=/init" \
    -device virtio-rng-pci \
    -device i6300esb \
    -watchdog-action reset \
    "${DRIVE_MODEL[@]}"

echo "=== [4/4] QEMU aarch64 TCG Boot Smoke ==="
run_boot_smoke "aarch64" 0 \
    qemu-system-aarch64 \
    -M virt \
    -cpu cortex-a76 \
    -smp 2 \
    -m 512M \
    -nic none \
    -no-reboot \
    -nographic \
    -kernel "$ARTIFACTS_DIR/Image-aarch64" \
    -initrd "$INITRAMFS_DIR/initramfs-aarch64.cpio" \
    -append "console=ttyAMA0 quiet panic=-1 init=/init" \
    -device virtio-rng-pci \
    -device i6300esb \
    -watchdog-action reset \
    "${DRIVE_MODEL[@]}"

echo "ALL 4 VERIFICATION GATES PASSED."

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

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ARTIFACTS_DIR="$REPO_ROOT/artifacts"
TARGET_BASE="${CARGO_TARGET_DIR:-$REPO_ROOT/target}"
STRESS_TARGET_DIR="${SVC0_STRESS_TARGET_DIR:-${TARGET_BASE}-stress}"
INITRAMFS_DIR="${SVC0_INITRAMFS_DIR:-$ARTIFACTS_DIR}"
MAX_BOOT_MS="${SVC0_MAX_BOOT_MS:-400}"
mkdir -p "$INITRAMFS_DIR"

echo "=== [1/5] Zero-Userland, Zero-C/C++ & Unsafe Audit ==="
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
        CARGO_TARGET_DIR="$STRESS_TARGET_DIR" \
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

echo "=== [2/5] Static ELF & Single-File initramfs Check ==="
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
    python3 "$REPO_ROOT/tests/qemu_functional.py" "$arch" "$max_boot_ms" "$@"
}

DRIVE_MODEL=()
if [[ -f "$ARTIFACTS_DIR/model-svc0.ext4" ]]; then
    DRIVE_MODEL=(-drive "file=$ARTIFACTS_DIR/model-svc0.ext4,format=raw,readonly=on,if=virtio")
elif [[ -f "$ARTIFACTS_DIR/model-tiny.ext4" ]]; then
    DRIVE_MODEL=(-drive "file=$ARTIFACTS_DIR/model-tiny.ext4,format=raw,readonly=on,if=virtio")
fi

echo "=== [3/5] QEMU x86_64 KVM Boot Smoke ==="
X86_EXPECT_ARCH=""
[[ ${#DRIVE_MODEL[@]} -gt 0 ]] && X86_EXPECT_ARCH="gemma3"
SVC0_SMOKE_EXPECT_ARCH="$X86_EXPECT_ARCH" run_boot_smoke "x86_64" "$MAX_BOOT_MS" \
    qemu-system-x86_64 \
    -enable-kvm \
    -cpu host \
    -smp 2 \
    -m 512M \
    -nic "user,model=virtio-net-pci,hostfwd=tcp:127.0.0.1:__SSH_PORT__-:22" \
    -no-reboot \
    -nographic \
    -kernel "$ARTIFACTS_DIR/vmlinuz-x86_64" \
    -initrd "$INITRAMFS_DIR/initramfs-x86_64.cpio" \
    -append "console=ttyS0 quiet panic=-1 init=/init" \
    -device virtio-rng-pci \
    -device i6300esb \
    -watchdog-action reset \
    "${DRIVE_MODEL[@]}"

echo "=== [4/5] QEMU aarch64 TCG Boot Smoke ==="
run_boot_smoke "aarch64" 0 \
    qemu-system-aarch64 \
    -M virt \
    -cpu cortex-a76 \
    -smp 2 \
    -m 512M \
    -nic "user,model=virtio-net-pci,hostfwd=tcp:127.0.0.1:__SSH_PORT__-:22" \
    -no-reboot \
    -nographic \
    -kernel "$ARTIFACTS_DIR/Image-aarch64" \
    -initrd "$INITRAMFS_DIR/initramfs-aarch64.cpio" \
    -append "console=ttyAMA0 quiet panic=-1 init=/init" \
    -device virtio-rng-pci \
    -device i6300esb \
    -watchdog-action reset \
    "${DRIVE_MODEL[@]}"

if [[ "${SVC0_SKIP_V02_E2E:-0}" != "1" ]]; then
    echo "=== [5/5] QEMU x86_64 KVM v0.2.0 Persistent OverlayFS + APK + Supervisor + Rollback + Conversational Repl + RPi5 Image ==="
    CARGO_TARGET_DIR="$TARGET_BASE" \
    SVC0_STRESS_TARGET_DIR="$STRESS_TARGET_DIR" \
    SVC0_INITRAMFS_DIR="$INITRAMFS_DIR" \
        python3 "$REPO_ROOT/tests/qemu_v02_e2e.py"
fi

# Optional Gemma 4 E2B edge profile (4 GB VM, lazy-mmap PLE): SVC0_SMOKE_GEMMA4=1.
if [[ "${SVC0_SMOKE_GEMMA4:-0}" == "1" ]]; then
    if [[ ! -f "$ARTIFACTS_DIR/model-gemma4.ext4" ]]; then
        echo "FAIL: SVC0_SMOKE_GEMMA4=1 but $ARTIFACTS_DIR/model-gemma4.ext4 is missing (just models gemma4)" >&2
        exit 1
    fi
    echo "=== [extra] QEMU x86_64 KVM Gemma 4 E2B (4 GB) Smoke ==="
    # AnonPages must stay < 2 GiB: the 1.32 GB PLE table must remain page-cache mmap-backed.
    SVC0_SMOKE_EXPECT_ARCH=gemma4 SVC0_SMOKE_TIER1_TIMEOUT="${SVC0_SMOKE_GEMMA4_TIMEOUT:-900}" \
    SVC0_SMOKE_MAX_ANON_KIB=2097152 run_boot_smoke "x86_64" "$MAX_BOOT_MS" \
        qemu-system-x86_64 \
        -enable-kvm \
        -cpu host \
        -smp 4 \
        -m 4G \
        -nic "user,model=virtio-net-pci,hostfwd=tcp:127.0.0.1:__SSH_PORT__-:22" \
        -no-reboot \
        -nographic \
        -kernel "$ARTIFACTS_DIR/vmlinuz-x86_64" \
        -initrd "$INITRAMFS_DIR/initramfs-x86_64.cpio" \
        -append "console=ttyS0 quiet panic=-1 init=/init" \
        -device virtio-rng-pci \
        -device i6300esb \
        -watchdog-action reset \
        -drive "file=$ARTIFACTS_DIR/model-gemma4.ext4,format=raw,readonly=on,if=virtio"
fi

echo "ALL 5 VERIFICATION GATES PASSED."

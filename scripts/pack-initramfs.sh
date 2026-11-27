#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(git -C "$(dirname "${BASH_SOURCE[0]}")/.." rev-parse --show-toplevel)"
TARGET_BASE="${CARGO_TARGET_DIR:-$REPO_ROOT/target}"
ARTIFACTS_DIR="$REPO_ROOT/artifacts"
mkdir -p "$ARTIFACTS_DIR"

pack_one() {
    local rust_target="$1"
    local short_arch="$2"
    local bin="$TARGET_BASE/$rust_target/release/pid1-init"
    if [[ ! -f "$bin" ]]; then
        echo "[initramfs] Missing binary: $bin" >&2
        exit 1
    fi
    local stage
    stage="$(mktemp -d "/tmp/svc0-cpio-${short_arch}.XXXXXX")"
    cp "$bin" "$stage/init"
    chmod 0755 "$stage/init"
    (
        cd "$stage"
        printf "init\n" | cpio -o -H newc --quiet > "$ARTIFACTS_DIR/initramfs-${short_arch}.cpio"
    )
    rm -rf "$stage"
    echo "[initramfs] Packed single-file $ARTIFACTS_DIR/initramfs-${short_arch}.cpio ($(du -h "$ARTIFACTS_DIR/initramfs-${short_arch}.cpio" | cut -f1))"
}

pack_one "x86_64-unknown-linux-musl" "x86_64"
pack_one "aarch64-unknown-linux-musl" "aarch64"

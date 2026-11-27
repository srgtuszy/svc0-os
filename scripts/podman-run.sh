#!/usr/bin/env bash
set -euo pipefail

# Transparent pass-through when already executing inside svc0-builder container
if [[ -f /run/.containerenv ]]; then
    exec "$@"
fi

IMAGE="${SVC0_BUILDER_IMAGE:-localhost/svc0-builder:latest}"
REPO_ROOT="$(git -C "$(dirname "${BASH_SOURCE[0]}")/.." rev-parse --show-toplevel)"
WORK_DIR="$(pwd)"

mkdir -p "$HOME/.cargo/registry" "$HOME/.cargo/git" "$REPO_ROOT/artifacts"

KVM_ARGS=()
if [[ -e /dev/kvm ]]; then
    KVM_ARGS+=(--device /dev/kvm --group-add keep-groups)
fi

TTY_ARGS=()
if [[ -t 0 && -t 1 && "${SVC0_INTERACTIVE:-0}" == "1" ]]; then
    TTY_ARGS+=(-it)
fi

RUST_SYSROOT="$(rustc --print sysroot 2>/dev/null || echo "$HOME/.rustup/toolchains/stable-x86_64-unknown-linux-gnu")"
RUST_LLD_DIR="$RUST_SYSROOT/lib/rustlib/x86_64-unknown-linux-gnu/bin"

exec podman run --rm \
    --userns=keep-id \
    "${KVM_ARGS[@]}" \
    "${TTY_ARGS[@]}" \
    -e HOME="$HOME" \
    -e PATH="$HOME/.cargo/bin:$RUST_LLD_DIR:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin" \
    -e CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$WORK_DIR/target}" \
    -v "$HOME/.rustup:$HOME/.rustup:ro" \
    -v "$HOME/.cargo/bin:$HOME/.cargo/bin:ro" \
    -v "$HOME/.cargo/registry:$HOME/.cargo/registry" \
    -v "$HOME/.cargo/git:$HOME/.cargo/git" \
    -v "$REPO_ROOT:$REPO_ROOT" \
    -w "$WORK_DIR" \
    "$IMAGE" \
    "$@"

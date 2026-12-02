#!/usr/bin/env bash
set -euo pipefail

# Transparent pass-through when already executing inside svc0-builder container
if [[ -f /run/.containerenv ]]; then
    exec "$@"
fi

IMAGE="${SVC0_BUILDER_IMAGE:-localhost/svc0-builder:latest}"
REPO_ROOT="$(git -C "$(dirname "${BASH_SOURCE[0]}")/.." rev-parse --show-toplevel)"
COMMON_GIT_DIR="$(git -C "$REPO_ROOT" rev-parse --path-format=absolute --git-common-dir 2>/dev/null || true)"
WORK_DIR="$(pwd)"

mkdir -p "$HOME/.cargo/registry" "$HOME/.cargo/git" "$HOME/.cache" "$HOME/.local" "$REPO_ROOT/artifacts"

EXTRA_MOUNTS=()
if [[ -n "$COMMON_GIT_DIR" ]]; then
    MAIN_REPO_ROOT="$(cd "$COMMON_GIT_DIR/.." && pwd)"
    if [[ "$MAIN_REPO_ROOT" != "$REPO_ROOT" && -d "$MAIN_REPO_ROOT" ]]; then
        EXTRA_MOUNTS+=(-v "$MAIN_REPO_ROOT:$MAIN_REPO_ROOT")
    elif [[ "$COMMON_GIT_DIR" != "$REPO_ROOT/.git" && -d "$COMMON_GIT_DIR" ]]; then
        EXTRA_MOUNTS+=(-v "$COMMON_GIT_DIR:$COMMON_GIT_DIR")
    fi
fi

KVM_ARGS=()
HAS_DEV_GROUPS=0
if [[ -e /dev/kvm ]]; then
    KVM_ARGS+=(--device /dev/kvm)
    HAS_DEV_GROUPS=1
fi
if [[ -e /dev/kfd && -e /dev/dri ]]; then
    KVM_ARGS+=(--device /dev/kfd --device /dev/dri)
    HAS_DEV_GROUPS=1
fi
if [[ "$HAS_DEV_GROUPS" == "1" ]]; then
    KVM_ARGS+=(--group-add keep-groups)
fi

IS_INTERACTIVE=0
CMD_STR="$*"
if [[ "${SVC0_INTERACTIVE:-0}" == "1" ]] \
    || [[ "$CMD_STR" =~ (^|[[:space:]])just[[:space:]]+boot(-[a-zA-Z0-9_-]+)?([[:space:]]|$) ]] \
    || [[ "$CMD_STR" =~ boot-interactive\.sh ]]; then
    IS_INTERACTIVE=1
fi

TTY_ARGS=()
PORT_ARGS=()
if [[ "$IS_INTERACTIVE" == "1" ]]; then
    if [[ -t 0 && -t 1 ]]; then
        TTY_ARGS+=(-it)
    elif [[ "${SVC0_INTERACTIVE:-0}" == "1" ]]; then
        TTY_ARGS+=(-i)
    fi

    if [[ -n "${SVC0_SSH_PORT:-}" ]]; then
        SSH_PORT="$SVC0_SSH_PORT"
    else
        SSH_PORT="$(python3 -c '
import socket
for p in range(2222, 2322):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.bind(("127.0.0.1", p))
            print(p)
            break
        except OSError:
            continue
else:
    print(2222)
')"
    fi
    # Avoid rootless 10.0.2.0/24 collision with QEMU user-mode slirp (eth0=10.0.2.15/24)
    if [[ -n "${SVC0_PODMAN_NETWORK:-}" ]]; then
        PORT_ARGS+=("--network=${SVC0_PODMAN_NETWORK}")
    elif command -v pasta >/dev/null 2>&1; then
        PORT_ARGS+=("--network=pasta:-a,10.88.0.2,-n,24,-g,10.88.0.1")
    elif command -v slirp4netns >/dev/null 2>&1; then
        PORT_ARGS+=("--network=slirp4netns:cidr=10.88.0.0/24")
    fi

    PORT_ARGS+=(-p "127.0.0.1:${SSH_PORT}:${SSH_PORT}" -e "SVC0_SSH_PORT=${SSH_PORT}")
fi

SVC0_ENV_ARGS=()
if [[ -n "${SVC0_SSH_PUBKEY:-}" ]]; then
    PUBKEY_REAL="$(realpath "${SVC0_SSH_PUBKEY}" 2>/dev/null || echo "${SVC0_SSH_PUBKEY}")"
    if [[ -f "$PUBKEY_REAL" ]]; then
        EXTRA_MOUNTS+=(-v "$PUBKEY_REAL:$PUBKEY_REAL:ro")
    fi
    SVC0_ENV_ARGS+=(-e "SVC0_SSH_PUBKEY=$PUBKEY_REAL")
fi
for var_name in $(compgen -e SVC0_); do
    [[ "$var_name" == "SVC0_SSH_PORT" || "$var_name" == "SVC0_SSH_PUBKEY" ]] && continue
    SVC0_ENV_ARGS+=(-e "${var_name}=${!var_name}")
done

RUST_SYSROOT="$(rustc --print sysroot 2>/dev/null || echo "$HOME/.rustup/toolchains/stable-x86_64-unknown-linux-gnu")"
RUST_LLD_DIR="$RUST_SYSROOT/lib/rustlib/x86_64-unknown-linux-gnu/bin"

exec podman run --rm \
    --userns=keep-id \
    "${KVM_ARGS[@]}" \
    "${TTY_ARGS[@]}" \
    "${PORT_ARGS[@]}" \
    "${SVC0_ENV_ARGS[@]}" \
    -e HOME="$HOME" \
    -e PATH="$HOME/.local/bin:$HOME/.cargo/bin:$RUST_LLD_DIR:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin" \
    -e CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$WORK_DIR/target}" \
    -v "$HOME/.local:$HOME/.local" \
    -v "$HOME/.cache:$HOME/.cache" \
    -v "$HOME/.rustup:$HOME/.rustup:ro" \
    -v "$HOME/.cargo/bin:$HOME/.cargo/bin:ro" \
    -v "$HOME/.cargo/registry:$HOME/.cargo/registry" \
    -v "$HOME/.cargo/git:$HOME/.cargo/git" \
    -v "$REPO_ROOT:$REPO_ROOT" \
    "${EXTRA_MOUNTS[@]}" \
    -w "$WORK_DIR" \
    "$IMAGE" \
    "$@"

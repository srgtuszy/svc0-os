# svc0-os command runner (executes host-free via scripts/podman-run.sh)

set shell := ["bash", "-euo", "pipefail", "-c"]

default:
    @just --list

# Build the rootless Podman builder/runner container
builder:
    podman build -t localhost/svc0-builder:latest -f Containerfile .

# Compile stripped ~5 MB CONFIG_MODULES=n Linux kernels (x86_64 + aarch64)
kernels:
    ./scripts/podman-run.sh ./scripts/build-kernels.sh

# Download Gemma GGUFs and build read-only ext4 virtio-blk model disks
models profile="tiny":
    ./scripts/podman-run.sh ./scripts/fetch-models.sh {{profile}}
    ./scripts/podman-run.sh ./scripts/mk-model-disk.sh {{profile}}

# Check both musl targets across the workspace
check:
    ./scripts/podman-run.sh cargo check --workspace --target x86_64-unknown-linux-musl
    ./scripts/podman-run.sh cargo check --workspace --target aarch64-unknown-linux-musl

# Run unit tests across host-testable library logic
test:
    ./scripts/podman-run.sh cargo test --workspace --lib

# Build static musl release binaries and pack single-file initramfs.cpio archives
build:
    ./scripts/podman-run.sh cargo build --release --target x86_64-unknown-linux-musl -p pid1-init
    ./scripts/podman-run.sh cargo build --release --target aarch64-unknown-linux-musl -p pid1-init
    ./scripts/podman-run.sh ./scripts/pack-initramfs.sh

# Run headless QEMU verification gate (x86_64 KVM + aarch64 TCG)
smoke: build
    ./scripts/podman-run.sh ./scripts/qemu-smoke.sh

# Boot interactive x86_64 KVM VM with FunctionGemma-270M (512 MB RAM)
boot: build (models "tiny")
    SVC0_INTERACTIVE=1 ./scripts/podman-run.sh ./scripts/boot-interactive.sh x86_64 tiny

# Boot interactive x86_64 KVM VM with Gemma 4 E2B PLE mmap profile (4 GB RAM)
boot-gemma4: build (models "gemma4")
    SVC0_INTERACTIVE=1 ./scripts/podman-run.sh ./scripts/boot-interactive.sh x86_64 gemma4

# Boot interactive ARM64 QEMU TCG VM with FunctionGemma-270M
boot-arm64: build (models "tiny")
    SVC0_INTERACTIVE=1 ./scripts/podman-run.sh ./scripts/boot-interactive.sh aarch64 tiny

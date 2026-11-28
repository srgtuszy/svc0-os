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

# Download Gemma GGUFs and build read-only ext4 virtio-blk model disks (tiny | gemma3-1b | gemma4)
models profile="tiny":
    ./scripts/podman-run.sh ./scripts/fetch-models.sh {{profile}}
    ./scripts/podman-run.sh ./scripts/mk-model-disk.sh {{profile}}

# Build rootless persistent writable ext4 data disk (svc0-data) for OverlayFS packages & services
data-disk:
    ./scripts/podman-run.sh ./scripts/mk-data-disk.sh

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

# Boot interactive x86_64 KVM VM with FunctionGemma-270M (512 MB RAM + persistent data disk)
boot: build (models "tiny") data-disk
    SVC0_INTERACTIVE=1 ./scripts/podman-run.sh ./scripts/boot-interactive.sh x86_64 tiny

# Boot interactive x86_64 KVM VM with conversational Gemma 3 1B-IT (2 GB RAM + persistent data disk)
boot-gemma3: build (models "gemma3-1b") data-disk
    SVC0_INTERACTIVE=1 ./scripts/podman-run.sh ./scripts/boot-interactive.sh x86_64 gemma3-1b

# Boot interactive x86_64 KVM VM with Gemma 4 E2B PLE mmap profile (4 GB RAM + persistent data disk)
boot-gemma4: build (models "gemma4") data-disk
    SVC0_INTERACTIVE=1 ./scripts/podman-run.sh ./scripts/boot-interactive.sh x86_64 gemma4

# Boot interactive ARM64 QEMU TCG VM with FunctionGemma-270M
boot-arm64: build (models "tiny") data-disk
    SVC0_INTERACTIVE=1 ./scripts/podman-run.sh ./scripts/boot-interactive.sh aarch64 tiny

# Compile stripped 4K-page CONFIG_MODULES=n Raspberry Pi 5 (BCM2712 + RP1) kernel and DTBs
rpi5-kernel:
    ./scripts/podman-run.sh ./scripts/build-kernel-rpi5.sh

# Build rootless flashable Raspberry Pi 5 SD/NVMe image (default profile: gemma3-1b)
rpi5-image profile="gemma3-1b": build rpi5-kernel (models profile)
    ./scripts/podman-run.sh ./scripts/mk-rpi5-image.sh {{profile}}

# Run full-OS local KVM benchmark (CPU, Memory RssAnon/RssFile, Disk I/O, split TTFT/decode tok/s)
bench profile="tiny" *flags="": build
    ./scripts/podman-run.sh python3 ./scripts/bench.py --qemu x86_64 --profile {{profile}} --quiet {{flags}}

# Sweep all locally cached GGUF model profiles side-by-side on this machine
bench-matrix *flags="": build
    ./scripts/podman-run.sh python3 ./scripts/bench.py --matrix --quiet {{flags}}

# Simulate Raspberry Pi 5 hardware envelope locally (4x Cortex-A76, 4G RAM, sd|nvme I/O profile)
bench-rpi5-sim profile="tiny" storage="sd" *flags="": build
    ./scripts/podman-run.sh python3 ./scripts/bench.py --rpi5-sim --profile {{profile}} --storage {{storage}} --quiet {{flags}}

# Benchmark a live Raspberry Pi 5 over SSH (works with both upgraded /init and unmodified v0.2.0)
bench-rpi target *flags="":
    python3 ./scripts/bench.py --ssh {{target}} {{flags}}

# Compare two saved benchmark JSON runs side-by-side
bench-compare base cand:
    python3 ./scripts/bench.py --compare {{base}} {{cand}}

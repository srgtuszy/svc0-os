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

# Download or verify GGUFs and build read-only ext4 virtio-blk model disks (svc0 | tiny | gemma3-1b | gemma4)
models profile="svc0":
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

# Boot interactive x86_64 KVM VM with custom svc0-110m-q8_0 edge model (512 MB RAM + persistent data disk)
boot: build (models "svc0") data-disk
    SVC0_INTERACTIVE=1 ./scripts/podman-run.sh ./scripts/boot-interactive.sh x86_64 svc0

# Boot interactive x86_64 KVM VM with stock FunctionGemma-270M baseline
boot-tiny: build (models "tiny") data-disk
    SVC0_INTERACTIVE=1 ./scripts/podman-run.sh ./scripts/boot-interactive.sh x86_64 tiny

# Boot interactive x86_64 KVM VM with conversational Gemma 3 1B-IT (2 GB RAM + persistent data disk)
boot-gemma3: build (models "gemma3-1b") data-disk
    SVC0_INTERACTIVE=1 ./scripts/podman-run.sh ./scripts/boot-interactive.sh x86_64 gemma3-1b

# Boot interactive x86_64 KVM VM with Gemma 4 E2B PLE mmap profile (4 GB RAM + persistent data disk)
boot-gemma4: build (models "gemma4") data-disk
    SVC0_INTERACTIVE=1 ./scripts/podman-run.sh ./scripts/boot-interactive.sh x86_64 gemma4

# Boot interactive ARM64 QEMU TCG VM with custom svc0-110m-q8_0 edge model
boot-arm64: build (models "svc0") data-disk
    SVC0_INTERACTIVE=1 ./scripts/podman-run.sh ./scripts/boot-interactive.sh aarch64 svc0

# Compile stripped 4K-page CONFIG_MODULES=n Raspberry Pi 5 (BCM2712 + RP1) kernel and DTBs
rpi5-kernel:
    ./scripts/podman-run.sh ./scripts/build-kernel-rpi5.sh

# Build rootless flashable Raspberry Pi 5 SD/NVMe image (default profile: svc0)
rpi5-image profile="svc0": build rpi5-kernel (models profile)
    ./scripts/podman-run.sh ./scripts/mk-rpi5-image.sh {{profile}}

# Run full-OS local KVM benchmark (CPU, Memory RssAnon/RssFile, Disk I/O, split TTFT/decode tok/s)
bench profile="svc0" *flags="": build
    ./scripts/podman-run.sh python3 ./scripts/bench.py --qemu x86_64 --profile {{profile}} --quiet {{flags}}

# Sweep all locally cached GGUF model profiles side-by-side on this machine
bench-matrix *flags="": build
    ./scripts/podman-run.sh python3 ./scripts/bench.py --matrix --quiet {{flags}}

# Simulate Raspberry Pi 5 hardware envelope locally (4x Cortex-A76, 4G RAM, sd|nvme I/O profile)
bench-rpi5-sim profile="svc0" storage="sd" *flags="": build
    ./scripts/podman-run.sh python3 ./scripts/bench.py --rpi5-sim --profile {{profile}} --storage {{storage}} --quiet {{flags}}

# Benchmark a live Raspberry Pi 5 over SSH (works with both upgraded /init and unmodified v0.2.0)
bench-rpi target *flags="":
    python3 ./scripts/bench.py --ssh {{target}} {{flags}}

# Compare two saved benchmark JSON runs side-by-side
bench-compare base cand:
    python3 ./scripts/bench.py --compare {{base}} {{cand}}

# Mint 5,000+ contract-verified operator phrasings via env-configured LLM (`SVC0_LLM_*`)
mint-corpus *flags="":
    CARGO_TARGET_DIR=./target-prompt-eval ./scripts/podman-run.sh cargo build --release --manifest-path tests/prompt-eval/Cargo.toml
    SVC0_TRAIN_ENV_BIN=./target-prompt-eval/release/svc0-train-env \
        uv run --project tools/model-train python tools/model-train/mint_corpus.py {{flags}}

# Cold-start reproducible dataset build + 4-epoch SFT + SchemaDfa-masked Dr. GRPO + GGUF/ext4 export
train-svc0:
    CARGO_TARGET_DIR=./target-prompt-eval ./scripts/podman-run.sh cargo build --release --manifest-path tests/prompt-eval/Cargo.toml
    uv run --project tools/model-train python tools/model-train/build_dataset.py --verify-lock
    uv run --project tools/model-train python tools/model-train/train_pipeline.py
    ./scripts/podman-run.sh ./scripts/mk-model-disk.sh svc0

# Run dual Antigravity SDK red-team agents (`discover` | `audit`) via env-configured LLM (`SVC0_LLM_*`)
redteam mode="audit" profile="svc0": (models profile)
    CARGO_TARGET_DIR=./target-prompt-eval ./scripts/podman-run.sh cargo build --release --manifest-path tests/prompt-eval/Cargo.toml
    SVC0_PROMPT_EVAL_BIN=./target-prompt-eval/release/svc0-prompt-eval \
        uv run --project tests/prompt-eval-py python tests/prompt-eval-py/run_adversarial_suite.py \
        --mode {{mode}} --profile {{profile}}

# Run parallel 13-slice prompt-to-syscall trajectory evaluation (svc0 | tiny | gemma3-1b | gemma4 | mock)
eval-prompts profile="svc0": (models profile)
    CARGO_TARGET_DIR=./target-prompt-eval ./scripts/podman-run.sh cargo build --release --manifest-path tests/prompt-eval/Cargo.toml
    SVC0_PROMPT_EVAL_BIN=./target-prompt-eval/release/svc0-prompt-eval \
        uv run --project tests/prompt-eval-py python tests/prompt-eval-py/run_parallel_eval.py \
        --profile {{profile}} \
        --json-out artifacts/eval-{{profile}}.scorecard.json \
        --predictions-out artifacts/eval-{{profile}}.predictions.jsonl \
        --markdown-out artifacts/eval-{{profile}}.md

# Launch Google ADK Browser Dev UI (`adk web`) on LAN (0.0.0.0:8000) with all 13 slices
adk-web port="8000" host="0.0.0.0": (models "svc0")
    CARGO_TARGET_DIR=./target-prompt-eval ./scripts/podman-run.sh cargo build --release --manifest-path tests/prompt-eval/Cargo.toml
    SVC0_PROMPT_EVAL_BIN=./target-prompt-eval/release/svc0-prompt-eval \
        uv run --project tests/prompt-eval-py python tests/prompt-eval-py/launch_adk_web.py \
        --host {{host}} --port {{port}}

# Run Google ADK (`adk eval`) trajectory check and pytest suite
eval-adk profile="svc0" slice="01_core_26_tools":
    CARGO_TARGET_DIR=./target-prompt-eval ./scripts/podman-run.sh cargo build --release --manifest-path tests/prompt-eval/Cargo.toml
    SVC0_PROMPT_EVAL_BIN=./target-prompt-eval/release/svc0-prompt-eval \
        uv run --project tests/prompt-eval-py pytest -c tests/prompt-eval-py/pyproject.toml tests/prompt-eval-py/tests -v
    SVC0_EVAL_PROFILE={{profile}} SVC0_PROMPT_EVAL_BIN=./target-prompt-eval/release/svc0-prompt-eval \
        PYTHONPATH=./tests/prompt-eval-py \
        uv run --project tests/prompt-eval-py adk eval \
        tests/prompt-eval-py/svc0_agent \
        tests/prompt-eval/datasets/{{slice}}.evalset.json \
        --config_file_path=tests/prompt-eval-py/eval_config.json \
        --print_detailed_results < /dev/null

# Grade exported prediction replies with binary rubric autorater (strata | gemini | deterministic)
eval-rubric profile="svc0" judge="strata":
    uv run --project tests/prompt-eval-py python tests/prompt-eval-py/judge_replies.py \
        artifacts/eval-{{profile}}.predictions.jsonl \
        --judge {{judge}} \
        --out artifacts/eval-{{profile}}.rubric.json

# Replay ADK read-only telemetry slice over OpenSSH against a live Raspberry Pi 5 or QEMU VM
eval-rpi5 host="127.0.0.1" port="2222":
    SVC0_ADK_BACKEND=ssh SVC0_EVAL_SSH_HOST={{host}} SVC0_EVAL_SSH_PORT={{port}} \
        PYTHONPATH=./tests/prompt-eval-py \
        uv run --project tests/prompt-eval-py adk eval \
        tests/prompt-eval-py/svc0_agent \
        tests/prompt-eval/datasets/01_core_26_tools.evalset.json \
        --config_file_path=tests/prompt-eval-py/eval_config.json \
        --print_detailed_results < /dev/null

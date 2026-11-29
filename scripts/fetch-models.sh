#!/usr/bin/env bash
set -euo pipefail

PROFILE="${1:-svc0}"
REPO_ROOT="$(git -C "$(dirname "${BASH_SOURCE[0]}")/.." rev-parse --show-toplevel)"
DEST_DIR="$REPO_ROOT/artifacts/models/$PROFILE"
mkdir -p "$DEST_DIR"

case "$PROFILE" in
    svc0)
        URL="${SVC0_MODEL_URL:-}"
        NAME="svc0-110m-q8_0"
        ARCH="gemma3"
        ;;
    svc0-mixed)
        URL="${SVC0_MIXED_MODEL_URL:-}"
        NAME="svc0-110m-mixed"
        ARCH="gemma3"
        ;;
    tiny)
        URL="https://huggingface.co/ggml-org/functiongemma-270m-it-GGUF/resolve/main/functiongemma-270m-it-q8_0.gguf"
        NAME="FunctionGemma-270M-IT-Q8_0"
        ARCH="gemma3"
        ;;
    gemma3-1b)
        URL="https://huggingface.co/ggml-org/gemma-3-1b-it-GGUF/resolve/main/gemma-3-1b-it-Q8_0.gguf"
        NAME="Gemma-3-1B-IT-Q8_0"
        ARCH="gemma3"
        ;;
    gemma4)
        URL="https://huggingface.co/ggml-org/gemma-4-E2B-it-GGUF/resolve/main/gemma-4-E2B-it-Q4_0.gguf"
        NAME="Gemma-4-E2B-IT-Q4_0"
        ARCH="gemma4"
        ;;
    *)
        echo "Unknown model profile '$PROFILE' (expected 'svc0', 'svc0-mixed', 'tiny', 'gemma3-1b', or 'gemma4')" >&2
        exit 1
        ;;
esac

GGUF_PATH="$DEST_DIR/model.gguf"
COMMON_ROOT="$(cd "$(git -C "$REPO_ROOT" rev-parse --path-format=absolute --git-common-dir)/.." && pwd)"
SHARED_GGUF="$COMMON_ROOT/artifacts/models/$PROFILE/model.gguf"
if [[ ! -s "$GGUF_PATH" && -s "$SHARED_GGUF" ]]; then
    cp --reflink=auto "$SHARED_GGUF" "$GGUF_PATH"
fi

if [[ -s "$GGUF_PATH" ]]; then
    echo "[models] Cached $NAME already present at $GGUF_PATH ($(du -h "$GGUF_PATH" | cut -f1))"
elif [[ -n "$URL" ]]; then
    echo "[models] Downloading $NAME from $URL..."
    curl -fSL --retry 3 -o "${GGUF_PATH}.part" "$URL"
    mv "${GGUF_PATH}.part" "$GGUF_PATH"
else
    echo "[models] Missing local custom model $GGUF_PATH (build via tools/model-train/train_pipeline.py or set SVC0_MODEL_URL)" >&2
    exit 1
fi

cat > "$DEST_DIR/profile.json" <<EOF
{
  "profile": "$PROFILE",
  "name": "$NAME",
  "arch": "$ARCH"
}
EOF

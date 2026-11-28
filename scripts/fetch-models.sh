#!/usr/bin/env bash
set -euo pipefail

PROFILE="${1:-tiny}"
REPO_ROOT="$(git -C "$(dirname "${BASH_SOURCE[0]}")/.." rev-parse --show-toplevel)"
DEST_DIR="$REPO_ROOT/artifacts/models/$PROFILE"
mkdir -p "$DEST_DIR"

case "$PROFILE" in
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
        echo "Unknown model profile '$PROFILE' (expected 'tiny', 'gemma3-1b', or 'gemma4')" >&2
        exit 1
        ;;
esac

GGUF_PATH="$DEST_DIR/model.gguf"
if [[ -s "$GGUF_PATH" ]]; then
    echo "[models] Cached $NAME already present at $GGUF_PATH ($(du -h "$GGUF_PATH" | cut -f1))"
else
    echo "[models] Downloading $NAME from $URL..."
    curl -fSL --retry 3 -o "${GGUF_PATH}.part" "$URL"
    mv "${GGUF_PATH}.part" "$GGUF_PATH"
fi

cat > "$DEST_DIR/profile.json" <<EOF
{
  "profile": "$PROFILE",
  "name": "$NAME",
  "arch": "$ARCH"
}
EOF

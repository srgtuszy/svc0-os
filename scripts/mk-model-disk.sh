#!/usr/bin/env bash
set -euo pipefail

PROFILE="${1:-svc0}"
REPO_ROOT="$(git -C "$(dirname "${BASH_SOURCE[0]}")/.." rev-parse --show-toplevel)"
SRC_DIR="$REPO_ROOT/artifacts/models/$PROFILE"
OUT_IMG="$REPO_ROOT/artifacts/model-${PROFILE}.ext4"

if [[ ! -s "$SRC_DIR/model.gguf" ]]; then
    echo "[disk] Missing $SRC_DIR/model.gguf — run ./scripts/fetch-models.sh $PROFILE first" >&2
    exit 1
fi

if [[ -s "$OUT_IMG" && "$OUT_IMG" -nt "$SRC_DIR/model.gguf" ]]; then
    echo "[disk] Up-to-date virtio-blk image: $OUT_IMG ($(du -h "$OUT_IMG" | cut -f1))"
    exit 0
fi

BYTES="$(stat -c '%s' "$SRC_DIR/model.gguf")"
# Add 12% + 32 MiB ext4 inode/block-group overhead
SIZE_MIB=$(( (BYTES / 1048576) * 112 / 100 + 32 ))

rm -f "${OUT_IMG}.part"
echo "[disk] Building rootless journal-less 4K-aligned ext4 image ($SIZE_MIB MiB) -> $OUT_IMG"
mke2fs -q -t ext4 -O ^has_journal -b 4096 -m 0 -d "$SRC_DIR" "${OUT_IMG}.part" "${SIZE_MIB}M"
mv "${OUT_IMG}.part" "$OUT_IMG"
ls -lh "$OUT_IMG"

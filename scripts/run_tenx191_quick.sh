#!/usr/bin/env bash
set -euo pipefail

HEST_ROOT="${HEST_ROOT:-/mnt/afs/L202500353/data/HEST}"
SLIDE_ID="${SLIDE_ID:-TENX191}"
OUT="${OUT:-outputs/breast/results/${SLIDE_ID}_quick}"

python -m foundation4cell quick-train \
  --slide-id "$SLIDE_ID" \
  --cells "outputs/breast/reference/reference_cells/$SLIDE_ID/cells.parquet" \
  --embedding "outputs/breast/embeddings/uni_v2/$SLIDE_ID.h5" \
  --labels outputs/breast/reference/annotations.parquet \
  --hest-root "$HEST_ROOT" \
  --out "$OUT" \
  --seed 42

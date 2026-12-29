#!/usr/bin/env bash
set -euo pipefail
: "${HEST_ROOT:?Set HEST_ROOT to the HEST dataset root}"
SLIDE_ID="${SLIDE_ID:-TENX191}"
CENTER="${CENTER:-cellvit_nucleus}"
FOV="${FOV:-56}"
OUT="${OUT:-outputs/breast/results/${SLIDE_ID}_${CENTER}_fov_${FOV}}"
python -m foundation4cell quick-train \
  --slide-id "$SLIDE_ID" \
  --cells "outputs/breast/crop_centers/$CENTER/$SLIDE_ID/cells.parquet" \
  --embedding "outputs/breast/embeddings/uni_v2_calibrated/$CENTER/fov_$FOV/$SLIDE_ID.h5" \
  --labels outputs/breast/reference/annotations.parquet --hest-root "$HEST_ROOT" --out "$OUT" --seed 42

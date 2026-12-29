#!/usr/bin/env bash
set -euo pipefail
: "${HEST_ROOT:?Set HEST_ROOT to the HEST dataset root}"
SLIDE_ID="${SLIDE_ID:-TENX191}"
CENTER="${CENTER:-cellvit_nucleus}"
FOV="${FOV:-56}"
BATCH_SIZE="${BATCH_SIZE:-32}"
NUM_WORKERS="${NUM_WORKERS:-4}"
PREFETCH_FACTOR="${PREFETCH_FACTOR:-2}"
DEVICE="${DEVICE:-cuda:0}"
REF="outputs/breast/reference/reference_cells/$SLIDE_ID/cells.parquet"
CENTERS="outputs/breast/crop_centers/$CENTER/$SLIDE_ID"
DEST="outputs/breast/embeddings/uni_v2_calibrated/${CENTER}/fov_${FOV}/$SLIDE_ID.h5"
SLIDE="$HEST_ROOT/wsis/$SLIDE_ID.tif"
if [[ ! -f "$CENTERS/cells.parquet" || ! -f "$CENTERS/metadata.json" ]]; then
  python -m foundation4cell.centers --slide "$SLIDE" --cells "$REF" \
    --hest-root "$HEST_ROOT" --center-source "$CENTER" --out "$CENTERS"
fi
EXTRA=()
if [[ "${QC_ONLY:-0}" == 1 ]]; then EXTRA+=(--qc-only); fi
if [[ "${SKIP_QC:-0}" == 1 ]]; then EXTRA+=(--skip-qc); fi
python -m foundation4cell embed \
  --slide "$SLIDE" --cells "$CENTERS/cells.parquet" --hest-root "$HEST_ROOT" \
  --encoder uni_v2 --fov "$FOV" --batch-size "$BATCH_SIZE" --checkpoint-every 16 \
  --num-workers "$NUM_WORKERS" --prefetch-factor "$PREFETCH_FACTOR" \
  --device "$DEVICE" --out "$DEST" "${EXTRA[@]}"

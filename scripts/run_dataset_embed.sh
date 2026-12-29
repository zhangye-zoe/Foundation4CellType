#!/usr/bin/env bash
set -euo pipefail
: "${HEST_ROOT:?Set HEST_ROOT}"
: "${ORGAN:?Set ORGAN=breast, colon, or lung}"
: "${SLIDE_ID:?Set SLIDE_ID to a manifest slide ID}"
OUT_ROOT="${OUT_ROOT:-outputs}"
FOV="${FOV:-56}"
ENCODER="${ENCODER:-uni_v2}"
BATCH_SIZE="${BATCH_SIZE:-32}"
NUM_WORKERS="${NUM_WORKERS:-4}"
DEVICE="${DEVICE:-cuda:0}"
case "$ORGAN" in breast|colon|lung) ;; *) echo "Invalid ORGAN"; exit 1;; esac
CENTER_DIR="$OUT_ROOT/$ORGAN/crop_centers/cellvit_nucleus/$SLIDE_ID"
SLIDE=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["slide"])' "$CENTER_DIR/metadata.json")
DEST="$OUT_ROOT/$ORGAN/embeddings/${ENCODER}_calibrated/cellvit_nucleus/fov_$FOV/$SLIDE_ID.h5"
EXTRA=()
if [[ "${QC_ONLY:-0}" == 1 ]]; then EXTRA+=(--qc-only); fi
if [[ "${SKIP_QC:-0}" == 1 ]]; then EXTRA+=(--skip-qc); fi
python -m foundation4cell embed --slide "$SLIDE" --cells "$CENTER_DIR/cells.parquet" \
  --hest-root "$HEST_ROOT" --encoder "$ENCODER" --fov "$FOV" --batch-size "$BATCH_SIZE" \
  --checkpoint-every 16 --num-workers "$NUM_WORKERS" --device "$DEVICE" --out "$DEST" "${EXTRA[@]}"

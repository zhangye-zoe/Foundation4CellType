#!/usr/bin/env bash
set -euo pipefail

HEST_ROOT="${HEST_ROOT:-/mnt/afs/L202500353/data/HEST}"
OUT="${OUT:-outputs/breast}"
ENCODERS="${ENCODERS:-uni_v2}"
DEVICE="${DEVICE:-cuda:0}"
BATCH_SIZE="${BATCH_SIZE:-32}"
FOV="${FOV:-56}"
MPP="${MPP:-}"
MPP_ARGS=()
if [[ -n "$MPP" ]]; then
  MPP_ARGS=(--mpp "$MPP")
fi

python -m foundation4cell prepare-reference \
  --root "$HEST_ROOT" \
  --out "$OUT/reference" \
  --expected-files 12 \
  --seed 42

read -r -a ENCODER_LIST <<< "$ENCODERS"
for ENCODER in "${ENCODER_LIST[@]}"; do
  mkdir -p "$OUT/embeddings/$ENCODER"
  for CELLS in "$OUT"/reference/reference_cells/*/cells.parquet; do
    SLIDE_ID="$(basename "$(dirname "$CELLS")")"
    SLIDE="$(find "$HEST_ROOT/wsis" -type f \
      \( -name "${SLIDE_ID}.svs" -o -name "${SLIDE_ID}.tif" \
         -o -name "${SLIDE_ID}.tiff" -o -name "${SLIDE_ID}.ndpi" \) -print -quit)"
    if [[ -z "$SLIDE" ]]; then
      echo "[ERROR] WSI not found for $SLIDE_ID under $HEST_ROOT/wsis" >&2
      exit 1
    fi
    python -m foundation4cell embed \
      --slide "$SLIDE" \
      --cells "$CELLS" \
      --encoder "$ENCODER" \
      --fov "$FOV" \
      --batch-size "$BATCH_SIZE" \
      --device "$DEVICE" \
      "${MPP_ARGS[@]}" \
      --out "$OUT/embeddings/$ENCODER/${SLIDE_ID}.h5"
  done

  shopt -s nullglob
  FEATURES=("$OUT"/embeddings/"$ENCODER"/*.h5)
  if [[ ${#FEATURES[@]} -ne 12 ]]; then
    echo "[ERROR] Expected 12 embedding files for $ENCODER, found ${#FEATURES[@]}" >&2
    exit 1
  fi
  LABELS="$OUT/reference/annotations.parquet"

  for METHOD in linear knn sgd; do
    python -m foundation4cell train \
      --features "${FEATURES[@]}" \
      --labels "$LABELS" \
      --method "$METHOD" \
      --out "$OUT/results/${ENCODER}_${METHOD}"
  done

  python -m foundation4cell cluster \
    --features "${FEATURES[@]}" \
    --labels "$LABELS" \
    --out "$OUT/results/${ENCODER}_kmeans"
done

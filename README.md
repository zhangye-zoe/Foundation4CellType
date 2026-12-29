# Foundation4CellType

Reproducible cell-level pathology baselines: upstream nuclei segmentation, TRIDENT
foundation-model embeddings, taxonomy-aware reference labels, clustering and supervised
classification.

## Multi-organ dataset preparation (v2)

Start with a fresh output directory. The inventory uses the locally available HEST
metadata to identify breast, colon/colorectal and lung Xenium slides; unsupported
organ spellings, other technologies and missing files remain visible in the full audit.

```bash
export HEST_ROOT=/path/to/HEST
python -m foundation4cell.dataset scan --root "$HEST_ROOT" --out outputs
# Review outputs/dataset/slide_manifest.csv and reference_source_inventory.csv.
python -m foundation4cell.dataset prepare --root "$HEST_ROOT" --out outputs
# Prepare one slide instead: append --slide-id TENX191
ORGAN=breast SLIDE_ID=TENX191 QC_ONLY=1 bash scripts/run_dataset_embed.sh
# After inspecting QC:
ORGAN=breast SLIDE_ID=TENX191 SKIP_QC=1 bash scripts/run_dataset_embed.sh
```

Geometry is prepared independently of biological annotations. It uses ST cell IDs
and coordinates to validate identity, whole-slide nucleus matching, and CellViT
nucleus centers for crops. No artificial cell type is assigned. Per-organ outputs
separate `geometry/`, `crop_centers/`, `embeddings/`, `reference/` and
`results/`. The existing breast-only `prepare-reference` may be run separately
into `outputs/breast/reference`; colon and lung annotation sources require
explicit verified slide mappings and organ-specific label mappings before supervised
training. A successful geometry preparation does not imply labels exist. The
current matching QC tool calls the source coordinate table a reference manifest;
in v2 this means geometry/identity coverage, not biological label coverage.
The v2 manifests contain matched ST-associated nuclei, not all CellViT detections.
Retain the output status CSV and inspect failed or blocked slides. No raw HEST
files are modified.

## Install

Use the HEST/WSI environment with a CUDA-compatible PyTorch build and OpenSlide.

```bash
pip install -r requirements.txt
```

Install each upstream backend from its original repository and use its released checkpoint:
HoVer-Net, CellViT, CellViT++, Cellpose and TRIDENT. This repository provides inference
adapters; it does not reimplement or modify their network architectures.

## 1. Build the breast reference table

The 12 `*_cell_groups.csv` files are read from
`$HEST_ROOT/single_cell_reference/breast`. The filename section is mapped to TENX191–TENX202.
Cell IDs are joined exactly (after byte/string normalization) to HEST coordinates. Full-resolution
H&E pixel coordinates in `st/*.h5ad` are preferred; Xenium cell-polygon centroids are the fallback.
When both image-coordinate sources are available, their centroids are cross-checked. No row-number
IDs or nearest-neighbour label transfer are fabricated.

```bash
HEST_ROOT=/mnt/afs/L202500353/data/HEST

python -m foundation4cell prepare-reference \
  --root "$HEST_ROOT" \
  --out outputs/breast_reference \
  --expected-files 12 \
  --seed 42
```

The command writes `annotations.parquet`, per-slide `reference_cells/<slide_id>/cells.parquet`,
the fixed split assignments, taxonomy/mapping audits, coordinate-match audits and a manifest.
It stops if any slide has less than 95% coordinate matching or if two H&E coordinate sources
disagree by more than 50 px; inspect the audit before changing
`--min-coordinate-match` or `--max-coordinate-disagreement-px`.

The source label, cluster ID, mapping level, state and mapping note are retained. Unmapped,
mixed and non-cellular annotations are excluded from classification but written to
`excluded_annotations.parquet`. Broad/inferred mappings remain explicitly flagged. A directly
annotated parent category is represented as `Parent__unresolved` at the fine level when mapped
descendant classes are also observed; its coarse label is the root ancestor. This avoids treating
a parent and its children as parallel classes.

## 2. Extract cell embeddings

Each reference cell is cropped at its H&E full-resolution coordinate. The default field of view
is 56 µm and the crop is resized to 224 × 224 pixels before the encoder's own transforms.

```bash
for CELLS in outputs/breast_reference/reference_cells/*/cells.parquet; do
  SLIDE_ID=$(basename "$(dirname "$CELLS")")
  SLIDE=$(find "$HEST_ROOT/wsis" -type f \
    \( -name "${SLIDE_ID}.svs" -o -name "${SLIDE_ID}.tif" \
       -o -name "${SLIDE_ID}.tiff" -o -name "${SLIDE_ID}.ndpi" \) | head -n 1)
  test -n "$SLIDE" || { echo "WSI not found for $SLIDE_ID"; exit 1; }

  python -m foundation4cell embed \
    --slide "$SLIDE" \
    --cells "$CELLS" \
    --encoder uni_v2 \
    --fov 56 \
    --out "outputs/embeddings/uni_v2/${SLIDE_ID}.h5"
done
```

Use other encoder identifiers supported by the installed TRIDENT version (for example,
`virchow2` or `conch`) and store each encoder in a separate output directory. Checkpoint access
and upstream preprocessing remain governed by the corresponding original projects.

### Crop coordinate QC before embedding

Use the same crop geometry and resize implementation as the embedding pipeline.
The QC command samples populated ROIs, saves raw and resized cell patches, exact
level-0 crop bounds, high-resolution ROI overlays and a WSI ROI locator. It does
not run the encoder or modify embeddings/checkpoints. For HEST, calibrated JSON
MPP is preferred over TIFF MPP; use `--mpp` to override with a verified value.

```bash
python -m foundation4cell.crop_qc \
  --slide "$HEST_ROOT/wsis/TENX191.tif" \
  --cells outputs/breast/reference/reference_cells/TENX191/cells.parquet \
  --hest-root "$HEST_ROOT" \
  --embedding outputs/breast/embeddings/uni_v2/TENX191.h5 \
  --xenium-seg "$HEST_ROOT/xenium_seg/TENX191_xenium_nucleus_seg.parquet" \
  --out outputs/breast/crop_qc/TENX191
```

Omit `--embedding` to inspect cells before extraction. With it, QC samples only
completed feature rows and reproduces historical crop settings in a separate
folder if the recorded MPP/FOV differs from the calibrated settings. Optional
`--roi-center X Y` (repeatable) uses manual H&E level-0 pixel centers;
`--n-rois`, `--roi-um` and `--cells-per-roi` control automatic sampling.
`crop_boxes.csv` records exact bounds and physical width; `roi_overlay.png`
includes optional Xenium nucleus contours matched by verified IDs.

### Calibrated extraction with explicit center manifests

For HEST, the encoder uses per-slide JSON MPP and checks dimensions against the WSI.
A conflict with TIFF MPP is reported; invalid or contradictory HEST calibration requires
an explicit verified override. The new pipeline records MPP, FOV and crop-center source
in the checkpoint signature and HDF5. Never resume an old miscalibrated run into a new path.

```bash
export HEST_ROOT=/path/to/HEST
# First render ROI/cell QC only (no model or CUDA initialization).
QC_ONLY=1 bash scripts/run_breast_calibrated.sh
# Inspect the QC images before starting extraction.
bash scripts/run_breast_calibrated.sh
# Same command resumes atomically saved chunks after interruption.
# Once complete, or when a contiguous prefix is available:
bash scripts/run_breast_calibrated_quick.sh
```

The default center is `cellvit_nucleus`: only validated one-to-one CellViT–Xenium
matches retain reference IDs. Other modes: `CENTER=xenium_cell` (original reference
coordinates), `CENTER=xenium_nucleus` (exact-ID nucleus centroids). Each uses a separate
manifest and embedding directory. Matching is done before cropping, not by row number.
These are reference-supervised experimental manifests, not all-nuclei H&E-only inference.

Set `SLIDE_ID`, `FOV`, `DEVICE`, `BATCH_SIZE`, `NUM_WORKERS` and
`PREFETCH_FACTOR` to configure the runner. At 224 pixels, FOV 56 µm corresponds
to 0.25 µm/pixel, while 112 µm corresponds to 0.5 µm/pixel.
Use `NUM_WORKERS=0` if shared memory is small or a worker fails; worker count/prefetch
can change during resume, but batch size and checkpoint interval cannot. For a new batch
size use a different output path. Worker processes open independent OpenSlide handles
and preserve exact manifest order. Progress shows loader wait, inference/transfer and
checkpoint-write fractions (not exclusive CPU/GPU utilization). QC is automatic before
extraction; `SKIP_QC=1` is an explicit opt-out after inspection. Do not launch two writers
to the same output, especially across machines with uncertain shared filesystem locking.

## 3. Train and evaluate classifiers

All methods use the same `annotations.parquet` split file. Feature files are joined by the
composite key `(slide_id, cell_id)`, so repeated Xenium barcodes across slides are safe.

```bash
FEATURES=(outputs/embeddings/uni_v2/*.h5)
LABELS=outputs/breast_reference/annotations.parquet

python -m foundation4cell train \
  --features "${FEATURES[@]}" --labels "$LABELS" \
  --method linear --out outputs/results/uni_v2_linear

python -m foundation4cell train \
  --features "${FEATURES[@]}" --labels "$LABELS" \
  --method knn --k 20 --out outputs/results/uni_v2_knn

python -m foundation4cell train \
  --features "${FEATURES[@]}" --labels "$LABELS" \
  --method sgd --out outputs/results/uni_v2_sgd

python -m foundation4cell cluster \
  --features "${FEATURES[@]}" --labels "$LABELS" \
  --out outputs/results/uni_v2_kmeans
```

Linear probing uses standardized embeddings and L2 logistic regression; `C` is selected on
validation from `{0.1, 1, 10}`, then the model is refitted on train+validation. kNN uses cosine
distance, uniform voting and `k=20` (or the available training-set size if smaller). SGD is kept
as the original repository's additional linear baseline. K-Means is fit on train+validation and
evaluated on the held-out test partition; cluster IDs are never interpreted as cell identities.

## 4. Quick TENX191 pilot while UNI-v2 extraction is running

The quick workflow reads the completed `.npy` shards under
`<embedding-stem>.checkpoints`; it does not wait for the final HDF5 file and does not interrupt
the active embedding process. Only atomically completed shards are used. It verifies the saved
cell-ID and coordinate hashes against the original `cells.parquet` before using row order.

CellViT nuclei and Xenium nucleus polygons are matched with an STRtree, polygon IoU, mutual-best
matching, an IoU-gap check and a 5 µm centroid-distance limit. The accepted one-to-one pairs are
joined to the Xenium reference labels and available UNI-v2 features. The workflow trains fine-label
and five-way coarse-label logistic-regression baselines, selects `C` on validation, evaluates on
the spatial test split, and compares the five-way CellViT coarse labels on the same matched test
cells. The Xenium-to-five-way mapping is rule-based; ambiguous source labels are excluded.

Run from the Foundation4CellType project root:

```bash
HEST_ROOT=/mnt/afs/L202500353/data/HEST

python -m foundation4cell quick-train \
  --slide-id TENX191 \
  --cells outputs/breast/reference/reference_cells/TENX191/cells.parquet \
  --embedding outputs/breast/embeddings/uni_v2/TENX191.h5 \
  --labels outputs/breast/reference/annotations.parquet \
  --hest-root "$HEST_ROOT" \
  --out outputs/breast/results/TENX191_quick
```

If `TENX191.h5` is not complete yet, the command automatically reads
`outputs/breast/embeddings/uni_v2/TENX191.checkpoints`. By default it expects
`cellvit_seg/TENX191_cellvit_seg.parquet`,
`xenium_seg/TENX191_xenium_nucleus_seg.parquet`, and `wsis/TENX191.tif` under
`HEST_ROOT`; explicit paths can be supplied with `--cellvit-seg`, `--xenium-seg`, and
`--wsi`.

Outputs include `matched_nuclei.parquet`, `matched_feature_cells.parquet`,
`predictions.parquet`, `metrics.json`, model checkpoints, confusion matrices, PCA plots,
spatial overlays and an `alignment_qc.png` overlay of CellViT/Xenium nucleus boundaries.
This is a single-section rapid pilot using the currently available feature subset, not a
patient-independent or multi-slide benchmark.

## 5. Evaluation and split protocol

The default split is created independently within every slide: the bottom 20% by H&E pixel `y`
(largest `y`) is the spatially disjoint test stripe; the remaining 80% is stratified by fine label
into 80% train and 20% validation (approximately 64/16/20 overall). The same cell-level split is
reused for every encoder and classifier. This measures within-section spatial generalization, not
patient-independent generalization.

Supervised results report ACC, macro-F1, balanced accuracy and macro-AP at both fine and coarse
levels. Fine-level results additionally report ARI and NMI. Metrics are calculated per organ and
then averaged with equal organ weights. Test classes absent from training are explicitly listed;
they count as errors for ACC/mF1/BACC and are excluded from mAP only when the model has no
probability column for that class. The number of classes used for mAP is reported.

## 6. Nuclei segmentation adapters

```bash
python -m foundation4cell segment --backend hovernet --slide slide.svs --out outputs/hovernet
python -m foundation4cell segment --backend cellvit --slide slide.svs \
  --repo /path/CellViT --weights /path/model.pth \
  --patched-slide /path/preprocessed/slide --out outputs/cellvit
python -m foundation4cell segment --backend cellvitpp --slide slide.svs \
  --cellvit-model SAM --taxonomy pannuke --out outputs/cellvitpp
python -m foundation4cell segment --backend cellpose --slide slide.svs --out outputs/cellpose
```

Each adapter exports `cells.parquet` and `metadata.json` with level-0 coordinates and native
classes when the upstream model exposes them. Cellpose has no native biological classification
head. These segmentation outputs are separate from the Xenium-reference crop manifests:
transferring Xenium labels onto predicted H&E nuclei requires a separately validated spatial
matching procedure and is not silently assumed here.

## Reproducibility notes

The reference manifest records source files, coordinate source, matching coverage, taxonomy
mapping and random seed. Preserve it with every result. Broad/inferred source mappings are not
marker-confirmed labels; report them as such and consider a sensitivity analysis excluding
`mapping_level == "broad_inferred"`.

# Foundation4CellType

A modular baseline for nuclei segmentation and foundation-model-based cell classification in H&E whole-slide images.

## Installation

Use Python 3.10/3.11 and install OpenSlide system libraries and a CUDA-compatible PyTorch build.

```bash
pip install -r requirements.txt
```

Install backends in separate environments if dependencies conflict:

- [HoVer-Net](https://github.com/vqdang/hover_net): `pip install tiatoolbox==1.6.0`
- [CellViT](https://github.com/TIO-IKIM/CellViT): follow the original repository setup and WSI patch preprocessing.
- [CellViT++](https://github.com/TIO-IKIM/CellViT-Inference): `pip install cellvit`
- [Cellpose](https://github.com/MouseLand/cellpose): `pip install 'cellpose>=3.1,<4' scikit-image`
- [TRIDENT](https://github.com/mahmoodlab/TRIDENT): follow its installation and model access instructions.

## 1. Nuclei segmentation

```bash
python -m foundation4cell segment --backend hovernet --slide slide.svs --out outputs/hovernet
python -m foundation4cell segment --backend cellvit --slide slide.svs --repo /path/CellViT --weights /path/model.pth --patched-slide /path/preprocessed/slide --out outputs/cellvit
python -m foundation4cell segment --backend cellvitpp --slide slide.svs --cellvit-model SAM --taxonomy pannuke --out outputs/cellvitpp
python -m foundation4cell segment --backend cellpose --slide slide.svs --out outputs/cellpose
```

Existing CellViT/CellViT++ JSON and trusted HoVer-Net DAT can also be imported using `--native-json`. Supply `--native-mpp` for outputs expressed at a non-baseline resolution. Use `--mpp` when slide metadata is missing.

Each run exports `cells.parquet` and `metadata.json`: stable cell IDs, level-0 centroids, bounding boxes, nuclear contours, native class IDs/names and confidence (when available), taxonomy and slide resolution. Cellpose has no native biological classification head; its type fields remain null.

## 2. Cell embeddings

```bash
python -m foundation4cell embed --slide slide.svs --cells outputs/hovernet/cells.parquet --encoder uni_v2 --out outputs/uni2.h5
```

The default crop is 56 × 56 µm centered on each nucleus, resampled to 224 × 224 pixels before the encoder's own transforms. TRIDENT provides model-specific preprocessing and global embeddings (e.g. UNI/UNI2, Virchow2, CONCH). Features and cell IDs are stored in HDF5. This baseline uses per-cell crops, not shared dense tokens.

## 3. Cell typing

```bash
python -m foundation4cell cluster --features outputs/uni2.h5 --k 10 --out outputs/clusters.csv
python -m foundation4cell train --features outputs/train.h5 outputs/test.h5 --labels labels.csv --out outputs/probe
python -m foundation4cell predict --features outputs/uni2.h5 --model outputs/probe/linear.joblib --out outputs/predictions.csv
```

Clustering returns anonymous cluster IDs. Linear probing requires a CSV with `cell_id,label,split,patient_id`; splits are assigned before training, with no patient or slide overlap. Native predictions are retained separately and are not automatically treated as ground truth. Molecular label matching and hierarchical annotation will be added later.

## Status

Initial implementation; upstream model/checkpoint compatibility and WSI coordinate alignment require validation on real slides. Feature extraction streams batches to disk; clustering and probing currently load embeddings into memory. Research use only.

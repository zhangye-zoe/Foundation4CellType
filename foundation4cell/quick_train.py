"""Fast TENX191 CellViT-Xenium matching and UNI-v2 linear-probe baseline.

Uses complete embedding checkpoint shards while the full UNI-v2 extraction is
still running. CellViT and Xenium nuclei are matched one-to-one by polygon IoU.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import warnings
from pathlib import Path

import h5py
import joblib
import numpy as np
import pandas as pd
import geopandas as gpd
import shapely
from shapely.strtree import STRtree
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, average_precision_score, balanced_accuracy_score,
    confusion_matrix, f1_score,
)
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

COARSE5 = ["Neoplastic", "Non-neoplastic epithelial", "Inflammatory", "Stromal", "Necrotic"]
UNKNOWN = "Unknown"


def _norm_key(value) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(value).lower())


def _norm_id(value) -> str:
    if value is None:
        return ""
    if isinstance(value, (bytes, bytearray, np.bytes_)):
        return value.decode("utf-8", errors="ignore").strip()
    try:
        if pd.isna(value):
            return ""
    except Exception:
        pass
    text = str(value).strip()
    if text.startswith(("b'", 'b"')):
        try:
            import ast
            parsed = ast.literal_eval(text)
            if isinstance(parsed, bytes):
                return parsed.decode("utf-8", errors="ignore").strip()
        except Exception:
            pass
    return text


def _find_column(columns, aliases):
    lookup = {_norm_key(c): c for c in columns}
    for alias in aliases:
        key = _norm_key(alias)
        if key in lookup:
            return lookup[key]
    for alias in aliases:
        key = _norm_key(alias)
        if len(key) < 3:
            continue
        for norm, original in lookup.items():
            if key in norm:
                return original
    return None


def _read_table(path: Path) -> pd.DataFrame:
    return pd.read_parquet(path) if path.suffix.lower() in {".parquet", ".pq"} else pd.read_csv(path)


def _sha256_strings(values) -> str:
    digest = hashlib.sha256()
    for value in values:
        encoded = str(value).encode("utf-8")
        digest.update(len(encoded).to_bytes(8, "little"))
        digest.update(encoded)
    return digest.hexdigest()


def load_cells(path: Path, slide_id: str) -> pd.DataFrame:
    cells = _read_table(path)
    required = {"cell_id", "x", "y"}
    missing = required - set(cells.columns)
    if missing:
        raise ValueError(f"{path} is missing columns: {sorted(missing)}")
    cells = cells.copy()
    cells["cell_id"] = cells["cell_id"].map(_norm_id)
    if "slide_id" not in cells:
        cells["slide_id"] = slide_id
    cells["slide_id"] = cells["slide_id"].astype(str)
    cells["x"] = pd.to_numeric(cells["x"], errors="coerce")
    cells["y"] = pd.to_numeric(cells["y"], errors="coerce")
    if cells["cell_id"].eq("").any() or cells["cell_id"].duplicated().any():
        raise ValueError("cells.parquet must have unique, non-empty Xenium cell IDs.")
    if cells[["x", "y"]].isna().any().any() or not np.isfinite(cells[["x", "y"]].to_numpy()).all():
        raise ValueError("cells.parquet contains invalid H&E coordinates.")
    if cells["slide_id"].nunique() != 1 or cells["slide_id"].iloc[0] != slide_id:
        raise ValueError(f"Expected cells for {slide_id} only; found {cells.slide_id.unique().tolist()}.")
    return cells.reset_index(drop=True)


def load_features(embedding_path: Path, cells: pd.DataFrame, checkpoint_dir: Path | None):
    """Load final HDF5 or the contiguous, atomically completed NPY checkpoint shards."""
    if embedding_path.is_file():
        with h5py.File(embedding_path, "r") as h5:
            complete = bool(h5.attrs.get("complete", False))
            if complete and "features" in h5 and "cell_id" in h5:
                ids = [_norm_id(v) for v in h5["cell_id"].asstr()[:]]
                if len(ids) != len(set(ids)):
                    raise ValueError("Final embedding file contains duplicate cell IDs.")
                row_map = {cell_id: i for i, cell_id in enumerate(ids)}
                missing = [v for v in cells.cell_id if v not in row_map]
                if missing:
                    raise ValueError(f"Final embedding file is missing {len(missing)} cells from cells.parquet.")
                order = np.asarray([row_map[v] for v in cells.cell_id], dtype=np.int64)
                sort_idx = np.argsort(order)
                sorted_rows = order[sort_idx]
                inverse = np.argsort(sort_idx)
                if "coords" not in h5 or not np.allclose(
                    np.asarray(h5["coords"][sorted_rows])[inverse],cells[["x","y"]].to_numpy(float),rtol=0,atol=1e-8):
                    raise ValueError("Embedding coordinates do not match crop manifest.")
                features = np.asarray(h5["features"][sorted_rows], dtype=np.float32)[inverse]
                signature = {
                    "encoder": str(h5.attrs.get("encoder", "unknown")),
                    "fov_um": float(h5.attrs.get("fov_um", np.nan)),
                    "feature_dim": int(features.shape[1]),
                    "source": "complete_hdf5",
                    "mpp_x": float(h5.attrs.get("mpp_x", np.nan)),
                    "mpp_y": float(h5.attrs.get("mpp_y", np.nan)),
                    "center_source": str(h5.attrs.get("center_source", "legacy")),
                    "n_feature_cells": int(len(features)),
                }
                print(f"[FEATURES] Loaded complete HDF5: {features.shape}")
                return features, signature

    if checkpoint_dir is None:
        checkpoint_dir = embedding_path.parent / f"{embedding_path.stem}.checkpoints"
    manifest_path = checkpoint_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Neither a complete HDF5 embedding nor checkpoint manifest was found.\n"
            f"HDF5: {embedding_path}\nCheckpoints: {checkpoint_dir}"
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    payload = manifest.get("signature_payload", {})
    if int(payload.get("n_cells", -1)) != len(cells):
        raise ValueError("Checkpoint manifest cell count differs from cells.parquet.")
    ids_hash = _sha256_strings(cells.cell_id.astype(str).tolist())
    coords = np.ascontiguousarray(cells[["x", "y"]].to_numpy(dtype="<f8"))
    coords_hash = hashlib.sha256(coords.tobytes(order="C")).hexdigest()
    if payload.get("cell_id_sha256") != ids_hash:
        raise ValueError("Checkpoint cell-ID order does not match cells.parquet; refusing row-order alignment.")
    if payload.get("coordinates_sha256") != coords_hash:
        raise ValueError("Checkpoint coordinates do not match cells.parquet; refusing to use mismatched crops.")

    chunks = []
    for path in checkpoint_dir.glob("chunk_*.npy"):
        match = re.fullmatch(r"chunk_(\d+)_(\d+)\.npy", path.name)
        if match:
            chunks.append((int(match.group(1)), int(match.group(2)), path))
    chunks.sort(key=lambda item: item[0])
    if not chunks:
        raise RuntimeError(f"No completed feature shards found in {checkpoint_dir}.")

    cursor = 0
    arrays = []
    feature_dim = manifest.get("feature_dim")
    for start, end, path in chunks:
        if start != cursor:
            if start > cursor:
                warnings.warn(f"Checkpoint gap at rows {cursor}:{start}; using only the contiguous completed prefix.")
                break
            raise RuntimeError(f"Overlapping or unordered checkpoint shard: {path.name}")
        arr = np.load(path, mmap_mode="r", allow_pickle=False)
        if arr.ndim != 2 or arr.shape[0] != end - start:
            raise ValueError(f"Invalid checkpoint shard shape in {path}: {arr.shape}")
        if feature_dim is None:
            feature_dim = int(arr.shape[1])
        if arr.shape[1] != int(feature_dim):
            raise ValueError(f"Feature dimension mismatch in {path}.")
        arrays.append(np.asarray(arr, dtype=np.float32))
        cursor = end
    if cursor == 0:
        raise RuntimeError("No contiguous completed feature checkpoints were found.")
    features = np.concatenate(arrays, axis=0)
    if cursor > len(cells):
        raise ValueError("Checkpoint rows exceed the source cell table.")
    signature = {
        "encoder": str(payload.get("encoder", "unknown")),
        "fov_um": float(payload.get("fov_um", np.nan)),
        "feature_dim": int(features.shape[1]),
        "source": "checkpoint_shards",
        "mpp_x": float(payload.get("mpp_x", np.nan)),
        "mpp_y": float(payload.get("mpp_y", np.nan)),
        "center_source": str(payload.get("center_source", "legacy")),
        "checkpoint_dir": str(checkpoint_dir),
        "n_feature_cells": int(cursor),
        "n_source_cells": int(len(cells)),
    }
    print(f"[FEATURES] Loaded {cursor:,}/{len(cells):,} completed cells; shape={features.shape}")
    return features, signature


def infer_xenium_coarse5(row) -> str:
    text = " ".join(str(row.get(k, "")) for k in ["annotation_label", "source_label", "cell_state"]).lower()
    text = re.sub(r"[^a-z0-9]+", " ", text).strip()
    if re.search(r"\b(tumor adjacent|tumour adjacent|peritumoral)\b", text):
        return UNKNOWN
    if re.search(r"\b(tumor|tumour|malignant|neoplastic|carcinoma|dcis)\b", text):
        return "Neoplastic"
    if re.search(r"\b(myoepithelial|myoepithelium|normal epithelial|normal epithelium|benign epithelial|ductal epithelial|luminal|epithelial)\b", text):
        return "Non-neoplastic epithelial"
    if re.search(r"\b(t lymph|t cell|b lymph|b cell|nk cell|lymphocyte|macrophage|monocyte|dendritic|neutrophil|mast cell|plasma cell|immune|inflammatory|myeloid)\b", text):
        return "Inflammatory"
    if re.search(r"\b(stromal|fibroblast|caf|perivascular|endothelial|pericyte|smooth muscle|adipocyte|vascular)\b", text):
        return "Stromal"
    if re.search(r"\b(necrotic|necrosis|dead cells?)\b", text):
        return "Necrotic"
    return UNKNOWN


def load_annotations(path: Path, slide_id: str) -> pd.DataFrame:
    labels = _read_table(path).copy()
    required = {"slide_id", "cell_id", "fine_label", "coarse_label"}
    missing = required - set(labels.columns)
    if missing:
        raise ValueError(f"Annotation table is missing columns: {sorted(missing)}")
    labels["slide_id"] = labels["slide_id"].astype(str)
    labels = labels.loc[labels.slide_id.eq(slide_id)].copy()
    labels["cell_id"] = labels["cell_id"].map(_norm_id)
    if labels.duplicated(["slide_id", "cell_id"]).any():
        raise ValueError("Annotation table contains duplicate (slide_id, cell_id) keys.")
    labels["fine_label"] = labels["fine_label"].fillna("").astype(str).str.strip()
    labels["coarse_label"] = labels["coarse_label"].fillna("").astype(str).str.strip()
    if "annotation_label" not in labels:
        if "source_label" in labels:
            labels["annotation_label"] = labels["source_label"].astype(str).str.replace(
                r"^\s*\d+_+\s*", "", regex=True
            ).str.strip()
        else:
            labels["annotation_label"] = labels["fine_label"]
    if "split" not in labels:
        labels["split"] = ""
    labels["split"] = labels["split"].astype(str).str.lower().str.strip()
    labels["xenium_coarse5"] = labels.apply(infer_xenium_coarse5, axis=1)
    return labels


def canonical_cellvit(value) -> str:
    if isinstance(value, dict):
        value = value.get("name", value.get("label", ""))
    text = re.sub(r"[^a-z0-9]+", " ", str(value).lower()).strip()
    aliases = {
        "neoplastic": "Neoplastic", "neoplastic epithelial": "Neoplastic",
        "neoplastic cells": "Neoplastic", "tumor": "Neoplastic", "tumour": "Neoplastic",
        "non neoplastic epithelial": "Non-neoplastic epithelial",
        "non neoplastic": "Non-neoplastic epithelial", "normal epithelial": "Non-neoplastic epithelial",
        "normal epithelium": "Non-neoplastic epithelial", "epithelial": "Non-neoplastic epithelial",
        "epithelial cells": "Non-neoplastic epithelial", "inflammatory": "Inflammatory",
        "inflammatory cells": "Inflammatory", "inflammation": "Inflammatory", "immune": "Inflammatory",
        "stromal": "Stromal", "stromal cells": "Stromal", "connective": "Stromal",
        "connective tissue": "Stromal", "connective soft tissue": "Stromal",
        "necrotic": "Necrotic", "necrosis": "Necrotic", "dead": "Necrotic", "dead cells": "Necrotic",
    }
    return aliases.get(text, UNKNOWN)


def clean_polygons(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    gdf = gdf.loc[gdf.geometry.notna() & ~gdf.geometry.is_empty].copy()
    invalid = ~gdf.geometry.is_valid
    if invalid.any():
        try:
            gdf.loc[invalid, gdf.geometry.name] = gdf.loc[invalid].geometry.make_valid()
        except Exception:
            gdf.loc[invalid, gdf.geometry.name] = gdf.loc[invalid].geometry.buffer(0)
    gdf = gdf.loc[
        gdf.geometry.geom_type.isin(["Polygon", "MultiPolygon"]) & gdf.geometry.area.gt(0)
    ].copy()
    return gdf.reset_index(drop=True)


def load_cellvit(path: Path) -> gpd.GeoDataFrame:
    raw = gpd.read_parquet(path)
    if not hasattr(raw, "geometry"):
        if "geometry" not in raw.columns:
            raise ValueError(f"CellViT segmentation has no geometry column: {path}")
        raw = gpd.GeoDataFrame(raw, geometry="geometry")
    class_col = _find_column(raw.columns, [
        "class", "cell_type", "classification", "type", "label", "name", "native_label", "native_type",
    ])
    if class_col is None:
        warnings.warn("No CellViT class column detected; spatial matching will run, but CellViT baseline metrics will be unavailable.")
        original = np.repeat("Unknown", len(raw))
    else:
        original = raw[class_col].map(lambda v: v.get("name", v.get("label", "")) if isinstance(v, dict) else str(v)).to_numpy()
    out = gpd.GeoDataFrame({
        "cellvit_id": np.arange(len(raw), dtype=np.int64),
        "cellvit_original": original,
        "cellvit_coarse": [canonical_cellvit(v) for v in original],
    }, geometry=raw.geometry.to_numpy(), crs=getattr(raw, "crs", None))
    out = clean_polygons(out)
    print(f"[CELLVIT] {len(out):,} nuclei; classes={out.cellvit_original.value_counts().head(10).to_dict()}")
    return out


def load_xenium(path: Path, expected_ids: set[str], min_coverage: float = 0.50) -> tuple[gpd.GeoDataFrame, float, str]:
    raw = gpd.read_parquet(path)
    if not hasattr(raw, "geometry"):
        if "geometry" not in raw.columns:
            raise ValueError(f"Xenium segmentation has no geometry column: {path}")
        raw = gpd.GeoDataFrame(raw, geometry="geometry")
    aliases = {"cellid", "xeniumid", "barcode", "cellbarcode", "cellidentifier", "nucleusid", "id"}
    candidates = {}
    for col in raw.columns:
        if _norm_key(col) in aliases:
            candidates[str(col)] = raw[col].map(_norm_id)
    # A named/non-default index may hold the barcode. Never treat a RangeIndex as a cell ID.
    if not isinstance(raw.index, pd.RangeIndex):
        candidates["<index>"] = pd.Series([_norm_id(v) for v in raw.index], index=raw.index)
    if not candidates:
        raise ValueError("No explicit Xenium ID column or non-default index was found. Row-number matching is forbidden.")
    hits = {name: len(expected_ids.intersection(set(values))) for name, values in candidates.items()}
    best = max(hits, key=lambda name: (hits[name], name != "<index>"))
    coverage = hits[best] / max(len(expected_ids), 1)
    print(f"[XENIUM] ID intersections={hits}; selected={best}; coverage={coverage:.1%}")
    if coverage < min_coverage:
        raise ValueError(
            f"Only {coverage:.1%} of reference cell IDs were found in Xenium nucleus segmentation. "
            "Check sample/ID schema; do not match by row number."
        )
    if coverage < 0.90:
        warnings.warn("Xenium barcode coverage is below 90%; inspect the ID audit before interpreting results.")
    ids = candidates[best].to_numpy()
    out = gpd.GeoDataFrame({"xenium_id": ids}, geometry=raw.geometry.to_numpy(), crs=getattr(raw, "crs", None))
    out = out.loc[out.xenium_id.ne("")].copy()
    out = clean_polygons(out)
    duplicate = out.xenium_id.duplicated(keep=False)
    if duplicate.any():
        warnings.warn(f"Excluding {int(duplicate.sum()):,} Xenium nuclei with duplicated cell IDs.")
        out = out.loc[~duplicate].copy()
    out = out.reset_index(drop=True)
    print(f"[XENIUM] {len(out):,} unique nucleus polygons")
    return out, float(coverage), best


def best_two(scores, row_ids, other_ids, n):
    best = np.full(n, -1, dtype=np.int64)
    first = np.zeros(n, dtype=np.float32)
    second = np.zeros(n, dtype=np.float32)
    if len(scores) == 0:
        return best, first, second
    order = np.lexsort((other_ids, -scores, row_ids))
    r, s, o = row_ids[order], scores[order], other_ids[order]
    starts = np.r_[0, np.flatnonzero(r[1:] != r[:-1]) + 1]
    best[r[starts]] = o[starts]
    first[r[starts]] = s[starts]
    next_pos = starts + 1
    next_pos = next_pos[next_pos < len(r)]
    next_pos = next_pos[r[next_pos] == r[next_pos - 1]]
    second[r[next_pos]] = s[next_pos]
    return best, first, second


def match_nuclei(cv: gpd.GeoDataFrame, xe: gpd.GeoDataFrame, mpp: float,
                 min_iou: float = 0.20, min_gap: float = 0.05,
                 max_dist_um: float = 5.0, batch_size: int = 20000):
    a, b = cv.geometry.to_numpy(), xe.geometry.to_numpy()
    tree = STRtree(b)
    area_a, area_b = shapely.area(a), shapely.area(b)
    all_i, all_j, all_score = [], [], []
    for start in range(0, len(a), batch_size):
        i, j = tree.query(a[start:start + batch_size], predicate="intersects")
        if len(i) == 0:
            continue
        i = i + start
        inter = shapely.area(shapely.intersection(a[i], b[j]))
        union = area_a[i] + area_b[j] - inter
        iou = np.divide(inter, union, out=np.zeros_like(inter, dtype=np.float64), where=union > 0)
        good = iou > 0
        if good.any():
            all_i.append(i[good]); all_j.append(j[good]); all_score.append(iou[good])
    if not all_score:
        raise RuntimeError("No intersecting CellViT/Xenium nucleus polygons were found. Check coordinate frames.")
    i, j, score = np.concatenate(all_i), np.concatenate(all_j), np.concatenate(all_score)
    best_xe, best_iou, second_cv = best_two(score, i, j, len(a))
    best_cv, xe_best_iou, second_xe = best_two(score, j, i, len(b))
    cv_centers, xe_centers = shapely.centroid(a), shapely.centroid(b)
    has = np.flatnonzero(best_xe >= 0)
    partner = best_xe[has]
    cv_gap = best_iou - second_cv
    xe_gap = np.zeros(len(a), dtype=np.float32)
    distance = np.full(len(a), np.nan, dtype=np.float32)
    mutual = np.zeros(len(a), dtype=bool)
    xe_gap[has] = xe_best_iou[partner] - second_xe[partner]
    distance[has] = shapely.distance(cv_centers[has], xe_centers[partner]) * float(mpp)
    mutual[has] = best_cv[partner] == has
    passed = mutual & (best_iou >= min_iou) & (cv_gap >= min_gap) & (xe_gap >= min_gap) & (distance <= max_dist_um)
    status = np.select(
        [best_xe < 0, ~mutual, best_iou < min_iou, (cv_gap < min_gap) | (xe_gap < min_gap), distance > max_dist_um],
        ["No overlap", "Not mutual", "Low IoU", "Ambiguous overlap", "Too far"], default="Matched",
    )
    accepted = np.flatnonzero(passed)
    xe_idx = best_xe[accepted]
    cv_xy = np.column_stack([shapely.get_x(cv_centers), shapely.get_y(cv_centers)])
    pairs = pd.DataFrame({
        "cellvit_pos": accepted.astype(np.int64),
        "xenium_pos": xe_idx.astype(np.int64),
        "cellvit_id": cv.iloc[accepted].cellvit_id.to_numpy(),
        "xenium_id": xe.iloc[xe_idx].xenium_id.to_numpy(),
        "cellvit_original": cv.iloc[accepted].cellvit_original.to_numpy(),
        "cellvit_coarse": cv.iloc[accepted].cellvit_coarse.to_numpy(),
        "x": cv_xy[accepted, 0], "y": cv_xy[accepted, 1],
        "match_iou": best_iou[accepted], "match_distance_um": distance[accepted],
        "cv_gap": cv_gap[accepted], "xe_gap": xe_gap[accepted],
    })
    if pairs.xenium_id.duplicated().any():
        raise RuntimeError("Accepted matching is not one-to-one; inspect matching implementation.")
    audit = {
        "n_cellvit_nuclei": int(len(cv)), "n_xenium_nuclei": int(len(xe)),
        "n_matched_pairs": int(len(pairs)), "cellvit_match_rate": float(len(pairs) / max(len(cv), 1)),
        "xenium_match_rate": float(len(pairs) / max(len(xe), 1)),
        "median_iou": float(pairs.match_iou.median()) if len(pairs) else None,
        "median_distance_um": float(pairs.match_distance_um.median()) if len(pairs) else None,
        "status_counts": pd.Series(status).value_counts().to_dict(),
        "thresholds": {"min_iou": min_iou, "min_gap": min_gap, "max_dist_um": max_dist_um},
    }
    return pairs, audit, status, best_xe


def get_mpp(hest_root: Path, slide_id: str, override=None) -> float:
    """Read HEST's per-slide calibration before falling back to its CSV index.

    HEST JSON is preferred because OpenSlide's TIFF-derived MPP can disagree
    with the curated HEST calibration for some slides (TENX191 differs by 10x).
    """
    if override is not None:
        value = float(override)
        if not np.isfinite(value) or value <= 0:
            raise ValueError(f"Invalid --mpp value: {override}")
        return value

    json_path = hest_root / "metadata" / f"{slide_id}.json"
    if json_path.exists():
        with json_path.open() as handle:
            metadata = json.load(handle)
        embedded = pd.to_numeric(metadata.get("pixel_size_um_embedded"), errors="coerce")
        estimated = pd.to_numeric(metadata.get("pixel_size_um_estimated"), errors="coerce")
        valid_embedded = pd.notna(embedded) and np.isfinite(embedded) and embedded > 0
        valid_estimated = pd.notna(estimated) and np.isfinite(estimated) and estimated > 0
        if valid_embedded and valid_estimated:
            relative_diff = abs(float(embedded) - float(estimated)) / min(float(embedded), float(estimated))
            if relative_diff > 0.01:
                warnings.warn(
                    f"{slide_id}: HEST embedded and estimated MPP differ by "
                    f"{relative_diff:.1%}; using pixel_size_um_embedded.",
                    RuntimeWarning,
                )
            return float(embedded)
        if valid_embedded:
            return float(embedded)
        if valid_estimated:
            return float(estimated)

    for name in ["HEST_v1_3_0.csv", "HEST_v1_3_0(1).csv"]:
        path = hest_root / name
        if not path.exists():
            continue
        meta = pd.read_csv(path)
        id_col = _find_column(meta.columns, ["id", "sample_id"])
        embedded_col = _find_column(meta.columns, ["pixel_size_um_embedded"])
        estimated_col = _find_column(meta.columns, ["pixel_size_um_estimated"])
        if id_col:
            row = meta.loc[meta[id_col].astype(str).eq(slide_id)]
            if len(row):
                for mpp_col in [embedded_col, estimated_col]:
                    if mpp_col:
                        value = pd.to_numeric(row.iloc[0][mpp_col], errors="coerce")
                        if pd.notna(value) and np.isfinite(value) and value > 0:
                            return float(value)
    raise ValueError(
        f"Could not determine slide MPP for {slide_id} from HEST metadata; "
        "pass --mpp explicitly."
    )

def make_spatial_split(df: pd.DataFrame, seed: int = 42) -> np.ndarray:
    """Fallback split for partial embeddings: bottom spatial stripe test, stratified val."""
    n = len(df)
    if n < 10:
        raise ValueError("Fewer than 10 matched labelled cells; cannot make a stable quick split.")
    split = np.full(n, "train", dtype=object)
    order = np.argsort(-df.y.to_numpy(dtype=float))
    n_test = max(1, int(round(0.20 * n)))
    test_idx = order[:n_test]
    split[test_idx] = "test"
    remaining = np.flatnonzero(split != "test")
    rng = np.random.default_rng(seed)
    for label in sorted(df.iloc[remaining].fine_label.astype(str).unique()):
        idx = remaining[df.iloc[remaining].fine_label.astype(str).to_numpy() == label]
        idx = rng.permutation(idx)
        if len(idx) >= 2:
            n_val = max(1, int(round(0.20 * len(idx))))
            n_val = min(n_val, len(idx) - 1)
            split[idx[:n_val]] = "val"
    return split


def ensure_split(df: pd.DataFrame, seed: int = 42):
    if "split" in df and set(df.split.astype(str).str.lower()).issuperset({"train", "val", "test"}):
        split = df.split.astype(str).str.lower().to_numpy()
        if all(np.any(split == name) for name in ["train", "val", "test"]):
            return split, "reference_table_spatial_split"
    warnings.warn("The current feature subset does not contain all precomputed splits; creating a spatial split on matched available cells.")
    return make_spatial_split(df, seed=seed), "fallback_spatial_split_on_available_features"


def classification_metrics(y_true, y_pred, probabilities=None, classes=None):
    y_true = np.asarray(y_true, dtype=str)
    y_pred = np.asarray(y_pred, dtype=str)
    labels = sorted(set(y_true))
    result = {
        "ACC": float(accuracy_score(y_true, y_pred)),
        "BACC": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_F1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "n_test": int(len(y_true)),
        "test_classes": labels,
        "mAP": None,
        "mAP_n_classes": 0,
        "unsupported_test_classes": [],
    }
    if probabilities is not None and classes is not None:
        classes = list(map(str, classes))
        col = {name: i for i, name in enumerate(classes)}
        supported, unsupported, aps = [], [], []
        for label in labels:
            if label not in col:
                unsupported.append(label)
                continue
            binary = (y_true == label).astype(np.uint8)
            if binary.sum() == 0:
                continue
            aps.append(float(average_precision_score(binary, probabilities[:, col[label]])))
            supported.append(label)
        result["mAP"] = float(np.mean(aps)) if aps else None
        result["mAP_n_classes"] = len(aps)
        result["unsupported_test_classes"] = unsupported
    return result


def fit_linear_probe(X, y, split, out_dir: Path, prefix: str, seed: int = 42):
    y = np.asarray(y, dtype=str)
    split = np.asarray(split, dtype=str)
    train = split == "train"
    val = split == "val"
    test = split == "test"
    if len(np.unique(y[train])) < 2:
        warnings.warn(f"{prefix}: fewer than two training classes; classifier skipped.")
        return None
    trials, best_c, best_score = [], 1.0, -np.inf
    if val.any():
        for c in [0.1, 1.0, 10.0]:
            scaler = StandardScaler()
            x_train = scaler.fit_transform(X[train])
            x_val = scaler.transform(X[val])
            model = LogisticRegression(C=c, max_iter=3000, class_weight="balanced", random_state=seed)
            model.fit(x_train, y[train])
            classes = model.classes_.astype(str)
            prob = model.predict_proba(x_val)
            pred = classes[prob.argmax(axis=1)]
            score = f1_score(y[val], pred, labels=sorted(set(y[val])), average="macro", zero_division=0)
            trials.append({"C": c, "validation_macro_F1": float(score)})
            if score > best_score:
                best_score, best_c = float(score), float(c)
    fit = train | val
    scaler = StandardScaler()
    x_fit = scaler.fit_transform(X[fit])
    model = LogisticRegression(C=best_c, max_iter=3000, class_weight="balanced", random_state=seed)
    model.fit(x_fit, y[fit])
    all_prob = model.predict_proba(scaler.transform(X))
    classes = model.classes_.astype(str)
    all_pred = classes[all_prob.argmax(axis=1)]
    test_metrics = classification_metrics(y[test], all_pred[test], all_prob[test], classes) if test.any() else {}
    joblib.dump({"scaler": scaler, "model": model, "classes": classes.tolist(), "selected_C": best_c},
                out_dir / f"{prefix}_model.joblib")
    pd.DataFrame(trials).to_csv(out_dir / f"{prefix}_validation.csv", index=False)
    if test.any():
        plot_confusion(y[test], all_pred[test], out_dir / f"{prefix}_confusion.png", f"{prefix}: held-out test")
    print(f"[{prefix}] selected C={best_c}; test={test_metrics}")
    return {"predictions": all_pred, "probabilities": all_prob, "classes": classes,
            "metrics": test_metrics, "selected_C": best_c, "validation_trials": trials}


def plot_confusion(y_true, y_pred, path: Path, title: str):
    labels = sorted(set(map(str, y_true)) | set(map(str, y_pred)))
    if not labels:
        return
    cm = confusion_matrix(y_true, y_pred, labels=labels, normalize="true")
    fig, ax = plt.subplots(figsize=(max(6, 0.75 * len(labels)), max(5, 0.65 * len(labels))))
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Xenium reference")
    ax.set_title(title)
    fig.colorbar(im, ax=ax, label="Row-normalized fraction")
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _color_map(values):
    names = sorted(set(map(str, values)))
    cmap = plt.get_cmap("tab20", max(1, len(names)))
    return {name: cmap(i) for i, name in enumerate(names)}


def plot_spatial(df: pd.DataFrame, label_col: str, path: Path, title: str,
                 wsi_path: Path | None = None, max_points: int = 60000, seed: int = 42):
    if df.empty or label_col not in df:
        return
    plot_df = df
    if len(plot_df) > max_points:
        plot_df = plot_df.sample(max_points, random_state=seed)
    values = plot_df[label_col].fillna("Unknown").astype(str).to_numpy()
    colors = _color_map(values)
    fig, ax = plt.subplots(figsize=(12, 9))
    used_wsi = False
    if wsi_path is not None and wsi_path.is_file():
        try:
            import openslide
            with openslide.OpenSlide(str(wsi_path)) as slide:
                thumb = np.asarray(slide.get_thumbnail((2200, 2200)).convert("RGB"))
                ax.imshow(thumb)
                sx, sy = thumb.shape[1] / slide.dimensions[0], thumb.shape[0] / slide.dimensions[1]
                xx, yy = plot_df.x.to_numpy() * sx, plot_df.y.to_numpy() * sy
                used_wsi = True
        except Exception as exc:
            warnings.warn(f"Could not render WSI background: {exc}")
    if not used_wsi:
        xx, yy = plot_df.x.to_numpy(), plot_df.y.to_numpy()
        ax.set_xlabel("H&E x (level-0 pixels)")
        ax.set_ylabel("H&E y (level-0 pixels)")
    for name in sorted(colors):
        mask = values == name
        ax.scatter(xx[mask], yy[mask], s=3, alpha=0.78, color=colors[name], label=name, linewidths=0)
    ax.set_title(title)
    if used_wsi:
        ax.axis("off")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_pca(X: np.ndarray, labels, path: Path, title: str, max_points: int = 8000, seed: int = 42):
    if len(X) < 3:
        return
    rng = np.random.default_rng(seed)
    idx = np.arange(len(X))
    if len(idx) > max_points:
        idx = np.sort(rng.choice(idx, max_points, replace=False))
    xy = PCA(n_components=2, svd_solver="randomized", random_state=seed).fit_transform(X[idx])
    values = np.asarray(labels, dtype=str)[idx]
    colors = _color_map(values)
    fig, ax = plt.subplots(figsize=(9, 7))
    for name in sorted(colors):
        mask = values == name
        ax.scatter(xy[mask, 0], xy[mask, 1], s=5, alpha=0.65, color=colors[name], label=name)
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.set_title(title)
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _draw_geom(ax, geom, color, linewidth=1.0):
    if geom.geom_type == "Polygon":
        polys = [geom]
    elif geom.geom_type == "MultiPolygon":
        polys = list(geom.geoms)
    else:
        return
    for poly in polys:
        xy = np.asarray(poly.exterior.coords)
        ax.plot(xy[:, 0], xy[:, 1], color=color, linewidth=linewidth)


def plot_alignment_qc(cv, xe, pairs, wsi_path: Path | None, mpp: float, path: Path, seed: int = 42):
    if pairs.empty:
        return
    rng = np.random.default_rng(seed)
    center_x, center_y = float(pairs.x.median()), float(pairs.y.median())
    half = int(round(140.0 / max(mpp, 1e-6)))
    local = pairs.loc[
        pairs.x.between(center_x - half, center_x + half)
        & pairs.y.between(center_y - half, center_y + half)
    ]
    if local.empty:
        local = pairs
    subset = local if len(local) <= 180 else local.iloc[np.sort(rng.choice(len(local), 180, replace=False))]
    x0, y0 = int(center_x - half), int(center_y - half)
    fig, ax = plt.subplots(figsize=(9, 9))
    used_wsi = False
    if wsi_path is not None and wsi_path.is_file():
        try:
            import openslide
            with openslide.OpenSlide(str(wsi_path)) as slide:
                x0 = max(0, min(x0, slide.dimensions[0] - 1))
                y0 = max(0, min(y0, slide.dimensions[1] - 1))
                width = min(2 * half, slide.dimensions[0] - x0)
                height = min(2 * half, slide.dimensions[1] - y0)
                image = np.asarray(slide.read_region((x0, y0), 0, (width, height)).convert("RGB"))
                ax.imshow(image, extent=(x0, x0 + width, y0 + height, y0))
                used_wsi = True
        except Exception as exc:
            warnings.warn(f"Could not render alignment WSI ROI: {exc}")
    for row in subset.itertuples(index=False):
        _draw_geom(ax, cv.geometry.iloc[int(row.cellvit_pos)], "#00B8D9", 0.8)
        _draw_geom(ax, xe.geometry.iloc[int(row.xenium_pos)], "#F28E2B", 0.8)
    ax.set_title("CellViT (cyan) vs Xenium (orange) | matched nuclei")
    ax.set_aspect("equal")
    ax.set_xlim(x0, x0 + 2 * half)
    if used_wsi:
        ax.set_ylim(y0 + 2 * half, y0)
    ax.set_xlabel("H&E x (level-0 pixels)")
    ax.set_ylabel("H&E y (level-0 pixels)")
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def run(args):
    slide_id = args.slide_id
    out_dir = Path(args.out).expanduser()
    plot_dir = out_dir / "visualizations"
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_dir.mkdir(parents=True, exist_ok=True)
    hest_root = Path(args.hest_root).expanduser()
    cells = load_cells(Path(args.cells).expanduser(), slide_id)
    features, feature_signature = load_features(
        Path(args.embedding).expanduser(), cells,
        Path(args.checkpoint_dir).expanduser() if args.checkpoint_dir else None,
    )
    n_features = len(features)
    feature_cells = cells.iloc[:n_features].copy().reset_index(drop=True)
    feature_cells["feature_idx"] = np.arange(n_features, dtype=np.int64)
    labels = load_annotations(Path(args.labels).expanduser(), slide_id)
    expected_ids = set(cells.cell_id.astype(str))

    cellvit_path = Path(args.cellvit_seg).expanduser() if args.cellvit_seg else hest_root / "cellvit_seg" / f"{slide_id}_cellvit_seg.parquet"
    xenium_path = Path(args.xenium_seg).expanduser() if args.xenium_seg else hest_root / "xenium_seg" / f"{slide_id}_xenium_nucleus_seg.parquet"
    wsi_path = Path(args.wsi).expanduser() if args.wsi else hest_root / "wsis" / f"{slide_id}.tif"
    for path in [cellvit_path, xenium_path]:
        if not path.is_file():
            raise FileNotFoundError(f"Segmentation file not found: {path}")
    mpp = get_mpp(hest_root, slide_id, args.mpp)
    recorded = [feature_signature.get("mpp_x",np.nan),feature_signature.get("mpp_y",np.nan)]
    if not np.allclose(recorded,[mpp,mpp],rtol=.05,atol=0):
        if not args.allow_uncalibrated_features:
            raise ValueError(f"Embedding MPP {recorded} disagrees with HEST MPP {mpp}; re-extract calibrated features. Historical-only override: --allow-uncalibrated-features")
        warnings.warn("Historical uncalibrated embeddings explicitly enabled; not a calibrated cell-scale experiment.")
    print(f"[INPUT] slide={slide_id}; MPP={mpp:.6f}; available features={n_features:,}; dim={features.shape[1]}")

    cv = load_cellvit(cellvit_path)
    xe, barcode_coverage, id_source = load_xenium(xenium_path, expected_ids, args.min_barcode_coverage)
    pairs, match_audit, status, _ = match_nuclei(
        cv, xe, mpp, min_iou=args.min_iou, min_gap=args.min_gap,
        max_dist_um=args.max_dist_um, batch_size=args.match_batch_size,
    )
    match_audit.update({"xenium_barcode_coverage": barcode_coverage, "xenium_id_source": id_source, "mpp": mpp})
    pairs.to_parquet(out_dir / "matched_nuclei.parquet", index=False)
    pd.Series(status).value_counts().rename_axis("match_status").reset_index(name="n_cells").to_csv(out_dir / "match_status.csv", index=False)
    plot_alignment_qc(cv, xe, pairs, wsi_path, mpp, plot_dir / "alignment_qc.png", args.seed)

    # Only cells with a complete feature, a one-to-one nucleus match and an
    # explicit reference annotation enter supervised training.
    pair_fields = ["xenium_id", "cellvit_id", "cellvit_original", "cellvit_coarse", "match_iou", "match_distance_um"]
    # CellViT-centered manifests already contain pair metadata. Verify the fresh
    # match is identical before dropping duplicate columns for the label join.
    if "center_source" in cells and cells.center_source.eq("cellvit_nucleus").all():
        required = {"cellvit_id", "x", "y"}
        if not required.issubset(cells.columns):
            raise ValueError("CellViT center manifest lacks nucleus identity/coordinates.")
        check = cells[["cell_id","cellvit_id","x","y"]].merge(
            pairs[["xenium_id","cellvit_id","x","y"]],
            left_on="cell_id",right_on="xenium_id",how="left",validate="one_to_one",
            suffixes=("_manifest","_pair"))
        if (check.cellvit_id_pair.isna().any()
            or not np.array_equal(check.cellvit_id_manifest.to_numpy(),check.cellvit_id_pair.to_numpy())
            or not np.allclose(check[["x_manifest","y_manifest"]].to_numpy(float),
                              check[["x_pair","y_pair"]].to_numpy(float),rtol=0,atol=1e-8)):
            raise ValueError("CellViT center manifest disagrees with current nucleus matching; do not transfer labels.")
    clean_features = feature_cells.drop(columns=[c for c in pair_fields if c in feature_cells])
    matched = clean_features.merge(
        pairs[pair_fields],
        left_on="cell_id", right_on="xenium_id", how="inner", validate="one_to_one",
    )
    matched = matched.merge(labels, on=["slide_id", "cell_id"], how="inner", validate="one_to_one", suffixes=("", "_label"))
    matched = matched.loc[matched.fine_label.ne("")].copy().reset_index(drop=True)
    if matched.empty:
        raise RuntimeError("No feature rows remained after matching Xenium IDs and reference labels.")
    X = features[matched.feature_idx.to_numpy(dtype=np.int64)]
    split, split_policy = ensure_split(matched, seed=args.seed)
    matched["split_used"] = split
    print(f"[TRAIN DATA] {len(matched):,} matched labelled feature cells; fine classes={matched.fine_label.nunique()}; coarse5={matched.xenium_coarse5.nunique()}")
    print("[SPLIT]", pd.Series(split).value_counts().to_dict(), split_policy)
    matched.drop(columns=["feature_idx"]).to_parquet(out_dir / "matched_feature_cells.parquet", index=False)
    matched.groupby(["split_used", "fine_label"], dropna=False).size().rename("n_cells").reset_index().to_csv(out_dir / "split_class_counts.csv", index=False)
    matched[["annotation_label", "xenium_coarse5"]].drop_duplicates().sort_values("annotation_label").to_csv(out_dir / "xenium_to_cellvit_coarse_mapping.csv", index=False)

    # Fine-grained taxonomy baseline.
    fine_result = fit_linear_probe(X, matched.fine_label.astype(str).to_numpy(), split, out_dir, "fine", args.seed)
    # Five-way classifier is trained separately so its labels are directly comparable to CellViT.
    coarse_valid = matched.xenium_coarse5.isin(COARSE5).to_numpy()
    coarse_result = None
    if coarse_valid.sum() >= 10 and len(set(matched.loc[coarse_valid & (split == "train"), "xenium_coarse5"])) >= 2:
        coarse_result = fit_linear_probe(
            X[coarse_valid], matched.loc[coarse_valid, "xenium_coarse5"].astype(str).to_numpy(),
            split[coarse_valid], out_dir, "coarse5", args.seed,
        )
    else:
        warnings.warn("Insufficient five-way Xenium coarse labels for a separate coarse classifier.")

    result = matched.copy()
    if fine_result is not None:
        result["pred_fine"] = fine_result["predictions"]
        plot_confusion(
            result.loc[split == "test", "fine_label"].astype(str),
            result.loc[split == "test", "pred_fine"].astype(str),
            plot_dir / "fine_confusion.png", "UNI-v2 fine-level linear probe",
        )
        plot_pca(X, result.fine_label.astype(str), plot_dir / "uni_v2_pca_reference_fine.png", "UNI-v2 PCA | Xenium reference fine labels", args.max_plot_points, args.seed)
        plot_pca(X, result.pred_fine.astype(str), plot_dir / "uni_v2_pca_predicted_fine.png", "UNI-v2 PCA | predicted fine labels", args.max_plot_points, args.seed)
        plot_spatial(result, "fine_label", plot_dir / "spatial_reference_fine.png", f"{slide_id} | Xenium reference fine labels", wsi_path, args.max_plot_points, args.seed)
        plot_spatial(result, "pred_fine", plot_dir / "spatial_predicted_fine.png", f"{slide_id} | UNI-v2 predicted fine labels", wsi_path, args.max_plot_points, args.seed)
    if coarse_result is not None:
        coarse_valid_idx = np.flatnonzero(coarse_valid)
        result["pred_coarse5"] = "Not evaluated"
        result.loc[coarse_valid, "pred_coarse5"] = coarse_result["predictions"]
        plot_spatial(result.loc[coarse_valid], "xenium_coarse5", plot_dir / "spatial_reference_coarse5.png", f"{slide_id} | Xenium coarse reference", wsi_path, args.max_plot_points, args.seed)
        plot_spatial(result.loc[coarse_valid], "pred_coarse5", plot_dir / "spatial_predicted_coarse5.png", f"{slide_id} | UNI-v2 coarse predictions", wsi_path, args.max_plot_points, args.seed)
        # CellViT is evaluated on exactly the same test cells with a valid five-way reference.
        coarse_test = coarse_valid & (split == "test")
        cv_valid = coarse_test & matched.cellvit_coarse.isin(COARSE5).to_numpy()
        if cv_valid.any():
            cv_metrics = classification_metrics(
                matched.loc[cv_valid, "xenium_coarse5"].astype(str),
                matched.loc[cv_valid, "cellvit_coarse"].astype(str),
            )
            cv_metrics["coverage_on_coarse5_test"] = float(cv_valid.sum() / max(coarse_test.sum(), 1))
            plot_confusion(
                matched.loc[cv_valid, "xenium_coarse5"].astype(str),
                matched.loc[cv_valid, "cellvit_coarse"].astype(str),
                plot_dir / "cellvit_coarse5_confusion.png", "CellViT coarse baseline",
            )
        else:
            cv_metrics = {"n_test": 0, "note": "No valid CellViT coarse labels on the coarse test subset."}
    else:
        cv_metrics = {"n_test": 0, "note": "Coarse classifier was not trained."}

    result.to_parquet(out_dir / "predictions.parquet", index=False)
    metrics = {
        "slide_id": slide_id,
        "feature_signature": feature_signature,
        "matching": match_audit,
        "training": {
            "split_policy": split_policy,
            "n_matched_labelled_feature_cells": int(len(matched)),
            "n_fine_classes": int(matched.fine_label.nunique()),
            "fine_class_metrics": fine_result["metrics"] if fine_result else None,
            "fine_selected_C": fine_result["selected_C"] if fine_result else None,
            "coarse5_class_metrics": coarse_result["metrics"] if coarse_result else None,
            "coarse5_selected_C": coarse_result["selected_C"] if coarse_result else None,
            "cellvit_coarse5_baseline": cv_metrics,
        },
        "interpretation_note": (
            "This is a rapid single-section pilot using only currently completed UNI-v2 features. "
            "Xenium Custom Cell Groups are reference annotations, not absolute molecular ground truth. "
            "Five-way coarse mapping is rule-based and ambiguous labels are excluded. "
            "A partial-feature subset and within-section spatial split do not establish patient-independent generalization."
        ),
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False))
    (out_dir / "group_meeting_summary.txt").write_text(
        f"TENX191 quick baseline\n"
        f"Features available: {n_features:,}/{len(cells):,}\n"
        f"Matched labelled feature cells: {len(matched):,}\n"
        f"Split: {pd.Series(split).value_counts().to_dict()} ({split_policy})\n"
        f"Polygon matches: {match_audit['n_matched_pairs']:,} / CellViT {match_audit['n_cellvit_nuclei']:,}\n"
        f"Median IoU: {match_audit['median_iou']}\n"
        f"Fine metrics: {json.dumps(fine_result['metrics'] if fine_result else None, ensure_ascii=False)}\n"
        f"Coarse UNI-v2 metrics: {json.dumps(coarse_result['metrics'] if coarse_result else None, ensure_ascii=False)}\n"
        f"CellViT coarse baseline: {json.dumps(cv_metrics, ensure_ascii=False)}\n"
    )
    print(f"[DONE] Results written to {out_dir}")
    print(json.dumps(metrics["training"], indent=2, ensure_ascii=False))


def add_arguments(parser):
    parser.add_argument("--out", required=True, help="Directory for quick-training outputs.")
    parser.add_argument("--slide-id", required=True)
    parser.add_argument("--cells", required=True, help="Original cells.parquet passed to the embedding command.")
    parser.add_argument("--embedding", required=True, help="Final .h5 path; if incomplete/missing, sibling checkpoint shards are used.")
    parser.add_argument("--checkpoint-dir", help="Optional explicit checkpoint directory; default is <embedding-stem>.checkpoints.")
    parser.add_argument("--labels", required=True, help="prepare-reference annotations.parquet.")
    parser.add_argument("--hest-root", required=True)
    parser.add_argument("--cellvit-seg", help="Defaults to HEST_ROOT/cellvit_seg/<slide>_cellvit_seg.parquet.")
    parser.add_argument("--xenium-seg", help="Defaults to HEST_ROOT/xenium_seg/<slide>_xenium_nucleus_seg.parquet.")
    parser.add_argument("--wsi", help="Defaults to HEST_ROOT/wsis/<slide>.tif.")
    parser.add_argument("--mpp", type=float)
    parser.add_argument("--allow-uncalibrated-features", action="store_true", help="Historical experiments only.")
    parser.add_argument("--min-iou", type=float, default=0.20)
    parser.add_argument("--min-gap", type=float, default=0.05)
    parser.add_argument("--max-dist-um", type=float, default=5.0)
    parser.add_argument("--min-barcode-coverage", type=float, default=0.50)
    parser.add_argument("--match-batch-size", type=int, default=20000)
    parser.add_argument("--max-plot-points", type=int, default=12000)
    parser.add_argument("--seed", type=int, default=42)
    parser.set_defaults(func=run)

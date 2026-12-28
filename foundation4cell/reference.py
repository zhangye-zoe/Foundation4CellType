"""Build an auditable, cell-level reference dataset from HEST Xenium annotations.

The source cell-group labels are preserved verbatim. Taxonomy mappings are explicit
and are never presented as marker-validated labels when they are only broad/inferred.
"""
from __future__ import annotations

import ast
import hashlib
import json
import re
import unicodedata
import warnings
from pathlib import Path

import numpy as np
import pandas as pd


SECTION_TO_SLIDE = {
    "S1-Top": "TENX191", "S1-Middle": "TENX192", "S1-Bottom": "TENX193",
    "S2-Top": "TENX194", "S2-Middle": "TENX195", "S2-Bottom": "TENX196",
    "S3-Top": "TENX197", "S3-Middle": "TENX198", "S3-Bottom": "TENX199",
    "S4-Top": "TENX200", "S4-Middle": "TENX201", "S4-Bottom": "TENX202",
}

# The hierarchy is copied from the user's breast reference-audit notebook.
TAXONOMY = [
    ("Epithelial", "root", "EPCAM KRT8 KRT18 KRT19 KRT5", "core"),
    ("Immune", "root", "PTPRC CD3D CD79A LST1", "core"),
    ("Stromal", "root", "COL1A1 DCN LUM ACTA2 RGS5", "core"),
    ("Vascular", "root", "PECAM1 VWF CLDN5", "core"),
    ("Adipose", "root", "ADIPOQ PLIN1 FABP4", "core"),
    ("Neural", "root", "SOX10 S100B PLP1", "core"),
    ("T cell", "Immune", "CD3D CD3E TRAC CD2", "core"),
    ("B cell", "Immune", "MS4A1 CD79A CD79B CD19", "core"),
    ("Plasma cell", "Immune", "MZB1 JCHAIN SDC1 TNFRSF17", "core"),
    ("NK cell", "Immune", "NKG7 GNLY KLRD1 NCR1", "core"),
    ("Macrophage", "Immune", "C1QA C1QB CD68 CSF1R", "core"),
    ("Monocyte", "Immune", "FCN1 LYZ S100A8 CD14", "core"),
    ("Dendritic cell", "Immune", "CD1C FCER1A CLEC9A XCR1", "extended"),
    ("Neutrophil", "Immune", "FCGR3B CSF3R CXCR2 S100A9", "core"),
    ("Mast cell", "Immune", "TPSAB1 TPSB2 KIT MS4A2", "core"),
    ("Eosinophil", "Immune", "CLC PRG2 RNASE2 SIGLEC8", "extended"),
    ("Fibroblast", "Stromal", "DCN LUM COL1A1 COL1A2", "core"),
    ("Smooth muscle", "Stromal", "MYH11 ACTG2 TAGLN ACTA2", "core"),
    ("Pericyte", "Stromal", "RGS5 CSPG4 PDGFRB NOTCH3", "core"),
    ("Blood endothelial", "Vascular", "PECAM1 VWF CLDN5 EMCN", "core"),
    ("Lymphatic endothelial", "Vascular", "PROX1 LYVE1 PDPN FLT4", "extended"),
    ("Adipocyte", "Adipose", "ADIPOQ PLIN1 LEP CIDEC", "core"),
    ("Glial cell", "Neural", "SOX10 PLP1 S100B MPZ", "extended"),
    ("CD4 T cell", "T cell", "CD4 IL7R LTB CCR7", "extended"),
    ("CD8 T cell", "T cell", "CD8A CD8B CCL5", "extended"),
    ("Regulatory T cell", "T cell", "FOXP3 IL2RA CTLA4 IKZF2", "extended"),
    ("Luminal hormone responsive", "Epithelial", "ESR1 PGR FOXA1 GATA3", "core"),
    ("Luminal secretory", "Epithelial", "ELF5 EHF KIT LTF", "core"),
    ("Basal-myoepithelial", "Epithelial", "KRT5 KRT14 TP63 ACTA2 MYLK", "core"),
]

# source label -> (taxonomy node, mapping level, retained cell state, note)
LABEL_MAP = {
    "tumor cells": ("Epithelial", "broad_inferred", "Tumor",
                    "Tumor cells are assigned to epithelial lineage at broad level for breast carcinoma; not marker-confirmed here."),
    "epithelial and tumor cells": ("Epithelial", "broad_inferred", "Tumor / epithelial",
                                   "Combined source label; broad epithelial assignment only."),
    "alveolar epithelial cells": ("Epithelial", "broad", "Alveolar epithelial",
                                  "Broad epithelial lineage; not assigned to a specific luminal subtype."),
    "proliferating tumor cells": ("Epithelial", "broad_inferred", "Tumor / proliferating",
                                  "Tumor identity and proliferation state are kept as separate attributes."),
    "proliferative tumor cells": ("Epithelial", "broad_inferred", "Tumor / proliferating",
                                 "Tumor identity and proliferation state are kept as separate attributes."),
    "ductal epithelial cells": ("Epithelial", "broad", "Ductal epithelial",
                                "Broad epithelial lineage."),
    "inflammatory tumor cells": ("Epithelial", "broad_inferred", "Tumor / inflammatory",
                                 "Tumor identity and inflammatory state are kept as separate attributes."),
    "normal epithelial cells": ("Epithelial", "broad", "Normal",
                                "Broad epithelial lineage."),
    "myoepithelial cells": ("Basal-myoepithelial", "subtype", "Myoepithelial",
                            "Mapped to the predefined basal-myoepithelial group."),
    "myoepithelial": ("Basal-myoepithelial", "subtype", "Myoepithelial",
                      "Mapped to the predefined basal-myoepithelial group."),
    "normal myoepithelial cells": ("Basal-myoepithelial", "subtype", "Normal",
                                   "Myoepithelial identity; normal state retained separately."),
    "tumor adjacent myoepithelial cells": ("Basal-myoepithelial", "subtype", "Tumor-adjacent",
                                           "Myoepithelial identity; spatial context retained separately."),
    "stromal cells": ("Stromal", "broad", "",
                      "Broad stromal annotation."),
    "perivascular cells": ("Stromal", "broad_coarse", "Perivascular",
                           "Kept at stromal level; not assumed to be pericytes or smooth muscle."),
    "cxcl14 positive cafs": ("Fibroblast", "subtype_inferred", "CXCL14+ CAF",
                             "CAF mapped to fibroblast lineage; marker-defined subtype retained."),
    "mmp11 positive cafs": ("Fibroblast", "subtype_inferred", "MMP11+ CAF",
                            "CAF mapped to fibroblast lineage; marker-defined subtype retained."),
    "macrophages": ("Macrophage", "subtype", "",
                    "Macrophage annotation."),
    "activated macrophages": ("Macrophage", "subtype", "Activated",
                              "Macrophage identity; activation state retained."),
    "t lymphocytes": ("T cell", "subtype", "",
                      "T-cell annotation; CD4/CD8 not resolved."),
    "effector t lymphocytes": ("T cell", "subtype", "Effector",
                               "T-cell identity; effector state retained; not assigned to CD4/CD8."),
    "b lymphocytes": ("B cell", "subtype", "",
                      "B-cell annotation."),
    "plasma cells": ("Plasma cell", "subtype", "",
                     "Plasma-cell annotation."),
    "dendritic cells": ("Dendritic cell", "subtype", "",
                        "Dendritic-cell annotation."),
    "mast cells": ("Mast cell", "subtype", "",
                   "Mast-cell annotation."),
    "myeloid cells": ("Immune", "broad", "Myeloid",
                      "Myeloid cells retained at broad immune level; subtype unresolved."),
    "mmp9 positive myeloid cells": ("Immune", "broad", "MMP9+ myeloid",
                                    "Myeloid cells retained at broad immune level; subtype unresolved."),
    "activated lymphoid cells": ("Immune", "broad", "Activated lymphoid",
                                 "Lymphoid subtype unresolved."),
    "endothelial cells": ("Vascular", "broad", "",
                          "Generic endothelial annotation; blood vs lymphatic not resolved."),
    "endothelial": ("Vascular", "broad", "",
                    "Generic endothelial annotation; blood vs lymphatic not resolved."),
    "lymphatic endothelial cells": ("Lymphatic endothelial", "subtype", "",
                                    "Lymphatic endothelial annotation."),
    "adipocytes": ("Adipocyte", "subtype", "",
                   "Adipocyte annotation."),
    "necrotic cells": (None, "non_cellular", "Necrotic",
                       "Not counted as a cell identity."),
    "epithelial and myoepithelial cells": (None, "ambiguous_mixed", "",
                                           "Mixed source label; not forced into a single cell type."),
}

ID_KEYS = ["cellid", "cellbarcode", "barcode", "nucleusid", "cellidentifier"]
LABEL_KEYS = ["cellgroup", "group", "celltype", "annotation", "phenotype",
              "label", "cellclass", "classification"]


def normalize_label(value: object) -> str:
    value = unicodedata.normalize("NFKC", str(value)).strip().lower()
    value = value.replace("&", " and ").replace("+", " positive ")
    return re.sub(r"[^a-z0-9]+", " ", value).strip()


def normalize_cell_id(value: object) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="strict").strip()
    text = str(value).strip()
    # Parquet indices sometimes stringify bytes as "b'barcode'".
    if len(text) >= 3 and text[:2] in ("b'", 'b"'):
        try:
            parsed = ast.literal_eval(text)
            if isinstance(parsed, bytes):
                return parsed.decode("utf-8", errors="strict").strip()
        except (ValueError, SyntaxError):
            pass
    return text


def find_column(columns, candidates, override=None):
    if override:
        if override not in columns:
            raise KeyError(f"{override!r} not found. Available columns: {list(columns)}")
        return override
    normalized = {column: re.sub(r"[^a-z0-9]+", "", str(column).lower()) for column in columns}
    for candidate in candidates:
        for column, value in normalized.items():
            if value == candidate:
                return column
    for candidate in candidates:
        for column, value in normalized.items():
            if candidate in value:
                return column
    return None


def parse_section(filename: str) -> str:
    stem = Path(filename).stem
    match = re.search(r"_(S\d+)_(Top|Mid|Middle|Bot|Bottom)_cell_groups$", stem, re.I)
    if not match:
        raise ValueError(
            f"Cannot parse section from {filename!r}; expected '*_S1_Top_cell_groups.csv' style."
        )
    position = {
        "top": "Top", "mid": "Middle", "middle": "Middle",
        "bot": "Bottom", "bottom": "Bottom",
    }[match.group(2).lower()]
    return f"{match.group(1).upper()}-{position}"


def map_label(label: object) -> dict:
    key = normalize_label(label)
    if key in LABEL_MAP:
        target, level, state, note = LABEL_MAP[key]
        return {
            "target_type": target,
            "mapping_level": level,
            "cell_state": state,
            "mapping_note": note,
        }
    return {
        "target_type": None,
        "mapping_level": "unmapped",
        "cell_state": "",
        "mapping_note": "No explicit mapping; review manually.",
    }


def _read_annotation_files(ref_dir: Path, expected_files: int | None = 12,
                           id_overrides=None, label_overrides=None):
    files = sorted(ref_dir.glob("*_cell_groups.csv"))
    if not files:
        raise FileNotFoundError(f"No *_cell_groups.csv files found in {ref_dir}")
    if expected_files == 0:
        expected_files = None
    if expected_files is not None and len(files) != expected_files:
        raise ValueError(
            f"Expected {expected_files} cell-group files, found {len(files)}: "
            f"{[p.name for p in files]}"
        )

    records, audits, conflicts = [], [], []
    seen_slides = set()
    for path in files:
        section = parse_section(path.name)
        slide_id = SECTION_TO_SLIDE.get(section)
        if slide_id is None:
            raise ValueError(f"No slide mapping configured for section {section}")
        if slide_id in seen_slides:
            raise ValueError(f"More than one annotation file maps to {slide_id}")
        seen_slides.add(slide_id)

        raw = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
        id_col = find_column(raw.columns, ID_KEYS, (id_overrides or {}).get(path.name))
        label_col = find_column(raw.columns, LABEL_KEYS, (label_overrides or {}).get(path.name))
        if id_col is None:
            raise ValueError(
                f"No cell-ID column found in {path.name}; refusing to substitute row numbers. "
                f"Columns: {list(raw.columns)}"
            )
        if label_col is None:
            raise ValueError(f"No group/label column found in {path.name}: {list(raw.columns)}")

        ids = raw[id_col].map(normalize_cell_id)
        source_labels = raw[label_col].astype(str).str.strip()
        valid = ids.ne("") & source_labels.ne("")
        source = pd.DataFrame({
            "organ": "Breast",
            "slide_id": slide_id,
            "section": section,
            "source_file": path.name,
            "cell_id": ids,
            "source_label": source_labels,
        }).loc[valid].copy()

        source["cluster_id"] = source["source_label"].str.extract(r"^\s*(\d+)_", expand=False)
        source["annotation_label"] = source["source_label"].str.replace(
            r"^\s*\d+_+\s*", "", regex=True
        ).str.strip()
        source["annotation_label_norm"] = source["annotation_label"].map(normalize_label)

        duplicate_mask = source.duplicated("cell_id", keep=False)
        duplicate_rows = int(duplicate_mask.sum())
        conflicting = source.groupby("cell_id")["annotation_label_norm"].nunique()
        conflicting_ids = set(conflicting[conflicting > 1].index)
        if conflicting_ids:
            for cell_id in sorted(conflicting_ids):
                conflicts.append({
                    "slide_id": slide_id, "cell_id": cell_id,
                    "reason": "conflicting_source_labels",
                    "source_labels": " | ".join(sorted(
                        source.loc[source.cell_id.eq(cell_id), "source_label"].unique()
                    )),
                })
            source = source.loc[~source.cell_id.isin(conflicting_ids)].copy()

        source = source.drop_duplicates("cell_id", keep="first")
        records.append(source)
        audits.append({
            "slide_id": slide_id,
            "section": section,
            "file": path.name,
            "n_input_rows": len(raw),
            "id_column": id_col,
            "label_column": label_col,
            "n_missing_id_or_label": int((~valid).sum()),
            "n_duplicate_rows": duplicate_rows,
            "n_conflicting_cell_ids": len(conflicting_ids),
            "n_unique_cells": len(source),
            "n_source_labels": source.annotation_label.nunique(),
        })

    expected_slides = set(SECTION_TO_SLIDE.values())
    if expected_files is not None and seen_slides != expected_slides:
        raise ValueError(
            f"Annotation files do not cover the expected 12 slides. "
            f"Missing={sorted(expected_slides-seen_slides)}, extra={sorted(seen_slides-expected_slides)}"
        )
    return (
        pd.concat(records, ignore_index=True),
        pd.DataFrame(audits).sort_values("slide_id"),
        pd.DataFrame(conflicts),
    )


def _read_st_coordinates(path: Path):
    try:
        import anndata as ad
    except ImportError as exc:
        raise ImportError("Reading HEST .h5ad files requires `anndata` (pip install anndata).") from exc

    adata = ad.read_h5ad(path, backed="r")
    try:
        obs = adata.obs.copy()
        if "cell_id" in obs.columns:
            ids = obs["cell_id"].map(normalize_cell_id)
        else:
            ids = pd.Series([normalize_cell_id(v) for v in adata.obs_names], index=obs.index)

        candidates = [
            (("pxl_col_in_fullres", "pxl_row_in_fullres"), "st.obs.pxl_fullres"),
            (("he_x", "he_y"), "st.obs.he_xy"),
            (("x", "y"), "st.obs.xy"),
        ]
        for (x_col, y_col), source in candidates:
            if x_col in obs.columns and y_col in obs.columns:
                frame = pd.DataFrame({
                    "cell_id": ids.to_numpy(),
                    "x": pd.to_numeric(obs[x_col], errors="coerce").to_numpy(),
                    "y": pd.to_numeric(obs[y_col], errors="coerce").to_numpy(),
                    "coordinate_source": source,
                })
                frame = frame.replace([np.inf, -np.inf], np.nan).dropna(subset=["cell_id", "x", "y"])
                frame = frame.loc[frame.cell_id.ne("")]
                return frame, source

        if "spatial" in adata.obsm:
            spatial = np.asarray(adata.obsm["spatial"])
            if spatial.ndim == 2 and spatial.shape[1] >= 2 and len(spatial) == len(ids):
                frame = pd.DataFrame({
                    "cell_id": ids.to_numpy(),
                    "x": spatial[:, 0].astype(float),
                    "y": spatial[:, 1].astype(float),
                    "coordinate_source": "st.obsm.spatial",
                })
                frame = frame.replace([np.inf, -np.inf], np.nan).dropna(subset=["cell_id", "x", "y"])
                frame = frame.loc[frame.cell_id.ne("")]
                return frame, "st.obsm.spatial"
        return None, "st_no_image_coordinates"
    finally:
        if getattr(adata, "isbacked", False):
            adata.file.close()


def _read_segmentation_coordinates(path: Path):
    try:
        import geopandas as gpd
    except ImportError as exc:
        raise ImportError("Reading Xenium segmentation parquet requires `geopandas`.") from exc

    gdf = gpd.read_parquet(path)
    if "cell_id" in gdf.columns:
        ids = gdf["cell_id"].map(normalize_cell_id)
    else:
        ids = pd.Series([normalize_cell_id(v) for v in gdf.index], index=gdf.index)

    geometry = gdf.geometry
    valid = geometry.notna()
    centroids = geometry.loc[valid].centroid
    frame = pd.DataFrame({
        "cell_id": ids.loc[valid].to_numpy(),
        "x": centroids.x.to_numpy(dtype=float),
        "y": centroids.y.to_numpy(dtype=float),
        "coordinate_source": "xenium_seg.geometry_centroid",
    })
    frame = frame.loc[frame.cell_id.ne("")].replace([np.inf, -np.inf], np.nan)
    return frame.dropna(subset=["x", "y"]), "xenium_seg.geometry_centroid"


def _deduplicate_coordinates(frame: pd.DataFrame, source: str) -> pd.DataFrame:
    """Keep one coordinate per cell ID without guessing ambiguous locations.

    Exact duplicate coordinates are collapsed. If a cell ID maps to multiple
    distinct coordinates, all rows for that ID are excluded rather than
    arbitrarily choosing one or aborting the entire slide.
    """
    frame = frame.copy()
    duplicate_mask = frame["cell_id"].duplicated(keep=False)
    n_duplicate_ids = int(frame.loc[duplicate_mask, "cell_id"].nunique())
    bad_ids = []

    if n_duplicate_ids:
        duplicated = frame.loc[duplicate_mask]
        inconsistent = duplicated.groupby("cell_id")[["x", "y"]].nunique().max(axis=1)
        bad = inconsistent[inconsistent > 1]
        bad_ids = bad.index.tolist()

        if bad_ids:
            warnings.warn(
                f"{source}: excluding {len(bad_ids)} cell IDs with conflicting "
                "coordinates; no coordinate was selected arbitrarily."
            )
            frame = frame.loc[~frame["cell_id"].isin(bad_ids)].copy()

        frame = frame.drop_duplicates("cell_id", keep="first")

    frame.attrs["n_duplicate_coordinate_ids"] = n_duplicate_ids
    frame.attrs["n_conflicting_coordinate_ids_excluded"] = len(bad_ids)
    return frame


def _find_file(folder: Path, exact_name: str, pattern: str):
    exact = folder / exact_name
    if exact.exists():
        return exact
    matches = sorted(folder.glob(pattern))
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        raise ValueError(f"Multiple files match {pattern!r} in {folder}: {matches}")
    return None


def _load_slide_coordinates(root: Path, slide_id: str, annotation_ids: set[str]):
    st_path = _find_file(root / "st", f"{slide_id}.h5ad", f"{slide_id}*.h5ad")
    seg_path = _find_file(
        root / "xenium_seg",
        f"{slide_id}_xenium_cell_seg.parquet",
        f"{slide_id}*xenium_cell_seg.parquet",
    )

    candidates = []
    if st_path is not None:
        st_frame, st_source = _read_st_coordinates(st_path)
        if st_frame is not None and not st_frame.empty:
            st_frame = _deduplicate_coordinates(st_frame, st_source)
            st_priority = 0 if st_source == "st.obs.pxl_fullres" else (
                1 if st_source == "st.obs.he_xy" else 3
            )
            candidates.append((st_frame, st_source, len(set(st_frame.cell_id) & annotation_ids), st_priority))
    if seg_path is not None:
        seg_frame, seg_source = _read_segmentation_coordinates(seg_path)
        if not seg_frame.empty:
            seg_frame = _deduplicate_coordinates(seg_frame, seg_source)
            candidates.append((seg_frame, seg_source, len(set(seg_frame.cell_id) & annotation_ids), 2))

    if not candidates:
        raise FileNotFoundError(
            f"No usable cell coordinates for {slide_id}. Checked {st_path} and {seg_path}."
        )

    # Prefer full-resolution H&E coordinates from AnnData when coverage is equal;
    # segmentation centroids are the fallback and an independent cross-check.
    candidates.sort(key=lambda item: (item[2], -item[3]), reverse=True)
    chosen, source, matched_n, _ = candidates[0]

    crosscheck = {}
    if len(candidates) > 1:
        other, other_source, _, _ = candidates[1]
        common = chosen[["cell_id", "x", "y"]].merge(
            other[["cell_id", "x", "y"]],
            on="cell_id", suffixes=("_chosen", "_other")
        )
        if len(common):
            distance = np.sqrt(
                (common.x_chosen - common.x_other) ** 2
                + (common.y_chosen - common.y_other) ** 2
            )
            crosscheck = {
                "crosscheck_source": other_source,
                "crosscheck_n": int(len(common)),
                "crosscheck_median_distance_px": float(distance.median()),
                "crosscheck_p95_distance_px": float(distance.quantile(.95)),
            }
            if float(distance.median()) > 50:
                warnings.warn(
                    f"{slide_id}: {source} and {other_source} coordinates differ "
                    f"(median {distance.median():.1f} px). Verify the coordinate frame before embedding."
                )
    return chosen, source, {
        "st_file": str(st_path) if st_path else "",
        "xenium_seg_file": str(seg_path) if seg_path else "",
        "n_coordinate_cells": int(len(chosen)),
        "n_annotation_ids_with_coordinates": int(matched_n),
        "n_duplicate_coordinate_ids": int(
            chosen.attrs.get("n_duplicate_coordinate_ids", 0)
        ),
        "n_conflicting_coordinate_ids_excluded": int(
            chosen.attrs.get("n_conflicting_coordinate_ids_excluded", 0)
        ),
        **crosscheck,
    }


def _parent_map():
    return {name: parent for name, parent, _, _ in TAXONOMY}


def _root_of(node: str) -> str:
    parents = _parent_map()
    if node not in parents:
        raise KeyError(f"Mapped target {node!r} is absent from TAXONOMY.")
    while parents[node] != "root":
        node = parents[node]
        if node not in parents:
            raise ValueError(f"Broken taxonomy path for {node!r}")
    return node


def _is_descendant(node: str, ancestor: str) -> bool:
    parents = _parent_map()
    while node in parents and parents[node] != "root":
        node = parents[node]
        if node == ancestor:
            return True
    return False


def assign_hierarchical_labels(mapped: pd.DataFrame) -> pd.DataFrame:
    """Make mutually exclusive fine labels and derive coarse labels from the tree.

    A directly annotated parent is marked unresolved only if at least one of its
    descendants is actually represented by a mapped cell in this dataset.
    """
    out = mapped.copy()
    valid = out["target_type"].notna()
    observed_nodes = set(out.loc[valid, "target_type"].astype(str))
    has_observed_descendants = {
        node: any(_is_descendant(other, node) for other in observed_nodes if other != node)
        for node in observed_nodes
    }
    out["coarse_label"] = None
    out["fine_label"] = None
    out["fine_is_unresolved"] = False
    for idx in out.index[valid]:
        node = str(out.at[idx, "target_type"])
        root = _root_of(node)
        unresolved = bool(has_observed_descendants.get(node, False))
        out.at[idx, "coarse_label"] = root
        out.at[idx, "fine_label"] = f"{node}__unresolved" if unresolved else node
        out.at[idx, "fine_is_unresolved"] = unresolved
    return out


def _stable_seed(seed: int, *parts: str) -> int:
    payload = "|".join([str(seed), *map(str, parts)]).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:4], "little")


def create_splits(df: pd.DataFrame, seed: int = 42, test_fraction: float = 0.20,
                  val_fraction: float = 0.20, test_region: str = "bottom") -> pd.DataFrame:
    """Per-slide spatial test stripe + stratified train/validation split.

    `val_fraction` is relative to the non-test 80%; default gives approximately
    64/16/20 overall. Pixel y increases downwards in H&E full-resolution images,
    so `bottom` reserves the largest-y cells for testing.
    """
    if not 0 < test_fraction < 0.5 or not 0 < val_fraction < 0.5:
        raise ValueError("test_fraction and val_fraction must be between 0 and 0.5.")
    if test_region not in {"bottom", "top", "left", "right", "random"}:
        raise ValueError("test_region must be bottom, top, left, right, or random.")
    if df[["slide_id", "cell_id", "fine_label", "x", "y"]].isna().any().any():
        raise ValueError("Splitting requires non-null slide_id, cell_id, fine_label, x and y.")

    out = df.copy()
    out["split"] = ""
    for slide_id, slide in out.groupby("slide_id", sort=True):
        n = len(slide)
        if n < 5:
            raise ValueError(f"{slide_id} has only {n} mapped cells; cannot make 3 reliable splits.")
        n_test = max(1, int(round(n * test_fraction)))
        n_test = min(n_test, n - 2)
        if test_region == "bottom":
            order = slide.sort_values(["y", "x", "cell_id"], ascending=[False, True, True]).index
        elif test_region == "top":
            order = slide.sort_values(["y", "x", "cell_id"], ascending=[True, True, True]).index
        elif test_region == "left":
            order = slide.sort_values(["x", "y", "cell_id"], ascending=[True, True, True]).index
        elif test_region == "right":
            order = slide.sort_values(["x", "y", "cell_id"], ascending=[False, True, True]).index
        else:
            rng = np.random.default_rng(_stable_seed(seed, slide_id, "test"))
            order = rng.permutation(slide.index.to_numpy())

        test_idx = set(order[:n_test])
        remaining = slide.index[~slide.index.isin(test_idx)]
        out.loc[list(test_idx), "split"] = "test"

        # Stratify train/validation within each section. Singleton classes remain
        # in train because a class cannot be represented in both partitions.
        for label, group in out.loc[remaining].groupby("fine_label", sort=True):
            indices = group.index.to_numpy()
            rng = np.random.default_rng(_stable_seed(seed, slide_id, label, "validation"))
            indices = rng.permutation(indices)
            if len(indices) <= 1:
                val_n = 0
            else:
                val_n = int(round(len(indices) * val_fraction))
                val_n = max(1, min(len(indices) - 1, val_n))
            val_idx = indices[:val_n]
            train_idx = indices[val_n:]
            out.loc[train_idx, "split"] = "train"
            if len(val_idx):
                out.loc[val_idx, "split"] = "val"

    if out["split"].eq("").any():
        raise RuntimeError("Some cells were not assigned to a split.")
    return out


def _write_table(frame: pd.DataFrame, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() == ".parquet":
        frame.to_parquet(path, index=False)
    else:
        frame.to_csv(path, index=False)


def run(a):
    root = Path(a.root).expanduser()
    ref_dir = Path(a.ref_dir).expanduser() if a.ref_dir else root / "single_cell_reference" / "breast"
    out_dir = Path(a.out).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)

    annotations, file_audit, conflicts = _read_annotation_files(
        ref_dir,
        expected_files=a.expected_files,
        id_overrides={},
        label_overrides={},
    )
    mapped_values = annotations["annotation_label"].map(map_label)
    mapped = pd.concat([annotations, pd.DataFrame(mapped_values.tolist(), index=annotations.index)], axis=1)
    mapped["include_in_classification"] = mapped["target_type"].notna()
    mapped = assign_hierarchical_labels(mapped)

    all_merged, slide_audits, unmatched_frames = [], [], []
    for slide_id, ann in mapped.groupby("slide_id", sort=True):
        ann_ids = set(ann.cell_id)
        coords, coordinate_source, coord_info = _load_slide_coordinates(root, slide_id, ann_ids)
        merged = ann.merge(coords, on="cell_id", how="left", validate="one_to_one")
        matched = merged["x"].notna() & merged["y"].notna()
        unmatched = merged.loc[~matched].copy()
        if len(unmatched):
            unmatched_frames.append(unmatched)
        valid_class = merged["include_in_classification"] & matched
        slide_audits.append({
            "slide_id": slide_id,
            "n_annotation_rows": int(len(ann)),
            "n_mapped_classification_rows": int(ann.include_in_classification.sum()),
            "n_coordinate_matches": int(matched.sum()),
            "n_coordinate_unmatched": int((~matched).sum()),
            "coordinate_match_rate": float(matched.mean()) if len(matched) else 0.0,
            "n_training_eligible": int(valid_class.sum()),
            "coordinate_source": coordinate_source,
            **coord_info,
        })
        all_merged.append(merged.loc[valid_class].copy())

        # A separate crop manifest per slide uses Xenium cell IDs and H&E pixel
        # centroids; these are reference-cell crops, not H&E segmentation IDs.
        cell_dir = out_dir / "reference_cells" / slide_id
        cell_dir.mkdir(parents=True, exist_ok=True)
        cell_manifest = merged.loc[valid_class, ["slide_id", "cell_id", "x", "y"]].copy()
        cell_manifest.to_parquet(cell_dir / "cells.parquet", index=False)
        (cell_dir / "metadata.json").write_text(json.dumps({
            "slide_id": slide_id,
            "coordinate_system": "H&E full-resolution pixel coordinates",
            "coordinate_source": coordinate_source,
            "source_st_file": coord_info.get("st_file", ""),
            "source_xenium_seg_file": coord_info.get("xenium_seg_file", ""),
            "n_cells": int(len(cell_manifest)),
            "cell_ids_are_xenium_reference_ids": True,
        }, indent=2))

    slide_audit = pd.DataFrame(slide_audits).sort_values("slide_id")
    _write_table(file_audit, out_dir / "annotation_file_audit.csv")
    _write_table(slide_audit, out_dir / "coordinate_match_audit.csv")
    _write_table(conflicts, out_dir / "conflicting_cell_ids.csv")
    if unmatched_frames:
        _write_table(pd.concat(unmatched_frames, ignore_index=True), out_dir / "unmatched_coordinates.parquet")
    else:
        _write_table(pd.DataFrame(columns=mapped.columns.tolist() + ["x", "y", "coordinate_source"]),
                     out_dir / "unmatched_coordinates.parquet")

    match_rates = slide_audit["coordinate_match_rate"]
    if (match_rates < a.min_coordinate_match).any():
        bad = slide_audit.loc[match_rates < a.min_coordinate_match, ["slide_id", "coordinate_match_rate"]]
        raise RuntimeError(
            f"Coordinate match rate below --min-coordinate-match={a.min_coordinate_match}. "
            f"Inspect {out_dir/'coordinate_match_audit.csv'} before training:\n{bad.to_string(index=False)}"
        )

    if not all_merged:
        raise RuntimeError("No cells could be joined to coordinates.")
    dataset = pd.concat(all_merged, ignore_index=True)
    if a.expected_files != 0:
        missing_slides = set(SECTION_TO_SLIDE.values()) - set(dataset.slide_id.astype(str))
        if missing_slides:
            raise RuntimeError(
                "No mapped, coordinate-matched cells remain for these expected slides: "
                f"{sorted(missing_slides)}. Inspect annotation and coordinate audits."
            )

    # When both sources represent H&E full-resolution pixels, a large centroid
    # discrepancy is a coordinate-frame warning and should stop embedding.
    image_sources = {
        "st.obs.pxl_fullres", "st.obs.he_xy", "st.obs.xy",
        "st.obsm.spatial", "xenium_seg.geometry_centroid",
    }
    disagreement = slide_audit.loc[
        slide_audit.get("crosscheck_median_distance_px", pd.Series(index=slide_audit.index, dtype=float)).notna()
        & slide_audit.get("crosscheck_source", pd.Series(index=slide_audit.index, dtype=str)).isin(image_sources)
        & slide_audit["coordinate_source"].isin(image_sources)
        & (pd.to_numeric(
            slide_audit.get("crosscheck_median_distance_px", pd.Series(index=slide_audit.index, dtype=float)),
            errors="coerce",
        ) > a.max_coordinate_disagreement_px)
    ]
    if len(disagreement):
        raise RuntimeError(
            "Coordinate sources disagree beyond --max-coordinate-disagreement-px. "
            f"Inspect {out_dir/'coordinate_match_audit.csv'}:\n"
            f"{disagreement[['slide_id','coordinate_source','crosscheck_source','crosscheck_median_distance_px']].to_string(index=False)}"
        )

    dataset = create_splits(
        dataset, seed=a.seed, test_fraction=a.test_fraction,
        val_fraction=a.val_fraction, test_region=a.test_region,
    )

    # Keep all provenance fields. The split file and annotations are the single
    # source of truth shared by every encoder and classifier.
    _write_table(dataset, out_dir / "annotations.parquet")
    _write_table(dataset, out_dir / "annotations.csv")

    split_counts = (
        dataset.groupby(["slide_id", "split", "fine_label", "coarse_label"], dropna=False)
        .size().rename("n_cells").reset_index()
    )
    _write_table(split_counts, out_dir / "split_class_counts.csv")

    mapping_audit = (
        mapped.groupby(["annotation_label", "target_type", "mapping_level"], dropna=False)
        .agg(n_cells=("cell_id", "size"),
             n_slides=("slide_id", "nunique"),
             source_labels=("source_label", lambda x: " | ".join(sorted(set(x)))))
        .reset_index()
        .sort_values("n_cells", ascending=False)
    )
    _write_table(mapping_audit, out_dir / "mapping_audit.csv")
    _write_table(
        mapped.loc[~mapped.include_in_classification].copy(),
        out_dir / "excluded_annotations.parquet",
    )

    parent_map = _parent_map()
    observed_nodes = sorted(set(dataset.target_type))
    presence_rows = []
    for node, parent, markers, priority in TAXONOMY:
        descendants = {candidate for candidate in observed_nodes if _is_descendant(candidate, node)}
        direct = dataset.loc[dataset.target_type.eq(node)]
        inclusive = dataset.loc[dataset.target_type.eq(node) | dataset.target_type.isin(descendants)]
        presence_rows.append({
            "cell_type": node,
            "parent": parent,
            "root": _root_of(node),
            "markers_reference_only": markers,
            "priority": priority,
            "direct_n_cells": int(len(direct)),
            "direct_n_slides": int(direct.slide_id.nunique()),
            "n_cells_including_descendants": int(len(inclusive)),
            "n_slides_including_descendants": int(inclusive.slide_id.nunique()),
            "status": "present" if len(inclusive) else "not_explicitly_labelled",
        })
    _write_table(pd.DataFrame(presence_rows), out_dir / "taxonomy_presence_summary.csv")

    fine_to_coarse = (
        dataset[["fine_label", "coarse_label"]].drop_duplicates()
        .sort_values(["coarse_label", "fine_label"])
    )
    if fine_to_coarse.fine_label.duplicated().any():
        raise RuntimeError("A fine label maps to more than one coarse label.")
    taxonomy_payload = {
        "taxonomy": [
            {"cell_type": n, "parent": p, "markers_reference_only": m, "priority": q}
            for n, p, m, q in TAXONOMY
        ],
        "fine_to_coarse": dict(zip(fine_to_coarse.fine_label, fine_to_coarse.coarse_label)),
        "label_map": {
            key: {"target_type": value[0], "mapping_level": value[1],
                  "cell_state": value[2], "mapping_note": value[3]}
            for key, value in LABEL_MAP.items()
        },
        "fine_label_rule": (
            "A mapped parent node with at least one observed mapped descendant is represented "
            "as '<node>__unresolved'; other mapped nodes retain their taxonomy name."
        ),
        "coarse_label_rule": "Map every target node to its root ancestor in TAXONOMY.",
        "non_cellular_and_ambiguous_labels_excluded": True,
        "organ": "Breast",
    }
    (out_dir / "taxonomy.json").write_text(json.dumps(taxonomy_payload, indent=2))

    manifest = {
        "root": str(root),
        "reference_dir": str(ref_dir),
        "n_annotation_files": int(len(file_audit)),
        "n_cells_used": int(len(dataset)),
        "n_slides": int(dataset.slide_id.nunique()),
        "n_fine_classes": int(dataset.fine_label.nunique()),
        "n_coarse_classes": int(dataset.coarse_label.nunique()),
        "split_fractions": {
            "train_approx": (1 - a.test_fraction) * (1 - a.val_fraction),
            "validation_approx": (1 - a.test_fraction) * a.val_fraction,
            "test": a.test_fraction,
        },
        "test_region": a.test_region,
        "seed": a.seed,
        "coordinate_match_minimum": a.min_coordinate_match,
        "max_coordinate_disagreement_px": a.max_coordinate_disagreement_px,
        "coordinate_audit": slide_audit.to_dict(orient="records"),
        "scientific_note": (
            "Source Custom Cell Groups are cluster-level biological annotations. "
            "Broad/inferred mappings are explicitly flagged and are not marker validation. "
            "Spatial within-slide splits do not measure patient-independent generalization."
        ),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(
        f"Prepared {len(dataset):,} cells from {dataset.slide_id.nunique()} slides; "
        f"{dataset.fine_label.nunique()} fine labels and {dataset.coarse_label.nunique()} coarse labels."
    )
    print(f"Outputs: {out_dir}")


def add_arguments(parser):
    parser.add_argument("--root", required=True, help="HEST data root containing st/ and xenium_seg/.")
    parser.add_argument("--ref-dir", help="Defaults to ROOT/single_cell_reference/breast.")
    parser.add_argument("--out", required=True, help="Output directory for annotations, splits and crop manifests.")
    parser.add_argument("--expected-files", type=int, default=12,
                        help="Expected number of *_cell_groups.csv files; set 0 to allow a partial section set.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test-fraction", type=float, default=0.20)
    parser.add_argument("--val-fraction", type=float, default=0.20,
                        help="Fraction of the non-test cells; default gives approximately 64/16/20.")
    parser.add_argument("--test-region", choices=["bottom", "top", "left", "right", "random"], default="bottom")
    parser.add_argument("--min-coordinate-match", type=float, default=0.95,
                        help="Fail if any slide has a lower annotation-to-coordinate match rate.")
    parser.add_argument("--max-coordinate-disagreement-px", type=float, default=50.0,
                        help="Fail when independent H&E pixel-coordinate sources disagree by a larger median distance.")
    parser.set_defaults(func=run)
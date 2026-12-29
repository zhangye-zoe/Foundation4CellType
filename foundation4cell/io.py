import json
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image

COLUMNS = ["slide_id", "cell_id", "x", "y", "xmin", "ymin", "xmax", "ymax",
           "contour", "native_type", "native_label", "native_score", "backend", "taxonomy"]

def open_slide(path, mpp=None):
    import openslide
    slide = openslide.OpenSlide(str(path))
    try:
        if mpp is not None:
            mx = my = float(mpp)
        else:
            mx = float(slide.properties["openslide.mpp-x"])
            my = float(slide.properties["openslide.mpp-y"])
        if not (np.isfinite(mx) and np.isfinite(my) and mx > 0 and my > 0):
            raise ValueError("MPP must be positive and finite")
    except Exception:
        slide.close()
        raise ValueError("Missing or invalid slide MPP; supply --mpp explicitly.")
    return slide, mx, my

def resolve_slide_mpp(slide, slide_path, slide_id, hest_root=None, override=None):
    """Calibrate level-0 pixels. HEST metadata takes precedence over TIFF tags."""
    def positive(v):
        try:
            v = float(v)
            return v if np.isfinite(v) and v > 0 else None
        except (TypeError, ValueError):
            return None
    slide_path = Path(slide_path)
    root = Path(hest_root) if hest_root else slide_path.parent.parent
    meta_path = root / "metadata" / f"{slide_id}.json"
    meta = json.loads(meta_path.read_text()) if meta_path.is_file() else {}
    if meta.get("id") is not None and str(meta["id"]) != str(slide_id):
        raise ValueError(f"HEST metadata ID does not match {slide_id}: {meta_path}")
    for key, axis in [("fullres_px_width", 0), ("fullres_px_height", 1)]:
        if meta.get(key) is not None and int(meta[key]) != slide.dimensions[axis]:
            raise ValueError(f"HEST metadata dimensions disagree with WSI: {key}")
    embedded = positive(meta.get("pixel_size_um_embedded"))
    estimated = positive(meta.get("pixel_size_um_estimated"))
    if embedded and estimated and abs(embedded-estimated)/min(embedded,estimated) > 0.05:
        if override is None:
            raise ValueError(f"HEST MPP values disagree: {embedded} vs {estimated}. Verify and pass --mpp.")
        warnings.warn(f"HEST MPP values disagree: {embedded} vs {estimated}; using explicit override.")
    tx = positive(slide.properties.get("openslide.mpp-x"))
    ty = positive(slide.properties.get("openslide.mpp-y"))
    if override is not None:
        value = positive(override)
        if value is None:
            raise ValueError("Invalid explicit MPP.")
        mx = my = value
        source = "explicit"
        curated = embedded or estimated
        if curated and abs(value-curated)/curated > 0.05:
            warnings.warn(f"Explicit MPP {value} differs from HEST {curated}.")
    elif embedded or estimated:
        mx = my = embedded or estimated
        key = "pixel_size_um_embedded" if embedded else "pixel_size_um_estimated"
        source = f"{meta_path}:{key}"
    elif hest_root or (root / "metadata").is_dir() or slide_path.parent.name == "wsis":
        raise ValueError(f"No valid HEST calibration in {meta_path}; verify and pass --mpp.")
    else:
        if tx is None or ty is None:
            raise ValueError("Missing TIFF MPP; pass a verified --mpp.")
        mx, my, source = tx, ty, "openslide"
        warnings.warn("No HEST metadata found; using OpenSlide MPP. Verify its physical scale.")
    if any(t is not None and abs(t-m)/m > 0.05 for t,m in [(tx,mx),(ty,my)]):
        warnings.warn(f"MPP mismatch: OpenSlide=({tx},{ty}), selected=({mx},{my}); source={source}.")
    return float(mx), float(my), source

def read_rgb(slide, x, y, w, h, level=0):
    rgba = slide.read_region((int(x), int(y)), level, (int(w), int(h))).convert("RGBA")
    bg = Image.new("RGBA", rgba.size, "white")
    return Image.alpha_composite(bg, rgba).convert("RGB")

def crop_bounds(x, y, mx, my, fov=56.):
    """Exact level-0 crop bounds, right and bottom exclusive."""
    w, h = max(1, round(fov/mx)), max(1, round(fov/my))
    left, top = round(x-w/2), round(y-h/2)
    return left, top, left+w, top+h

def crop_cell_raw(slide, x, y, mx, my, fov=56.):
    left, top, right, bottom = crop_bounds(x, y, mx, my, fov)
    return read_rgb(slide, left, top, right-left, bottom-top)

def resize_cell(image, size=224):
    return image.resize((size,size), Image.Resampling.BILINEAR)

def crop_cell(slide, x, y, mx, my, fov=56., size=224):
    return resize_cell(crop_cell_raw(slide, x, y, mx, my, fov), size)

def cell_record(slide_id, idx, centroid, contour, backend, taxonomy=None,
                native_type=None, native_label=None, native_score=None):
    c = np.asarray(contour, dtype=float).reshape(-1,2)
    xy = np.asarray(centroid,dtype=float).reshape(2)
    if len(c)<3 or not np.isfinite(c).all() or not np.isfinite(xy).all():
        return None
    lo, hi = c.min(0), c.max(0)
    return dict(slide_id=str(slide_id),cell_id=f"{slide_id}:{backend}:{idx}",
                x=float(xy[0]),y=float(xy[1]),xmin=float(lo[0]),ymin=float(lo[1]),
                xmax=float(hi[0]),ymax=float(hi[1]),contour=json.dumps(c.tolist(),separators=(",",":")),
                native_type=None if native_type is None else str(native_type),
                native_label=None if native_label is None else str(native_label),
                native_score=None if native_score is None else float(native_score),
                backend=backend,taxonomy=taxonomy)

def save_cells(rows, out, metadata):
    out=Path(out)
    out.mkdir(parents=True,exist_ok=True)
    df=pd.DataFrame([r for r in rows if r is not None],columns=COLUMNS)
    if df.cell_id.duplicated().any():
        raise ValueError("Duplicate cell IDs")
    df.to_parquet(out/"cells.parquet",index=False)
    (out/"metadata.json").write_text(json.dumps(metadata,indent=2))
    return df

def load_cells(path):
    df=pd.read_parquet(path)
    if df.cell_id.isna().any() or df.cell_id.duplicated().any():
        raise ValueError("Cell IDs must be unique and non-null")
    if not np.isfinite(df[["x","y"]].to_numpy()).all():
        raise ValueError("Invalid coordinates")
    return df

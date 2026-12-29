import json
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

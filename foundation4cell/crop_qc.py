"""Inspect real cell crops and their exact WSI locations, without inference."""
import argparse
import hashlib
import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
import h5py
from PIL import ImageDraw, ImageFont
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from .io import load_cells, open_slide, read_rgb, crop_bounds, crop_cell_raw, resize_cell, resolve_slide_mpp


def embedding_info(path, cells):
    """Read old crop settings and select only durable feature rows."""
    if path.is_file():
        with h5py.File(path, "r") as h:
            if not bool(h.attrs.get("complete", False)):
                raise ValueError("Embedding HDF5 is not marked complete.")
            if str(h.attrs["slide_id"]) != str(cells.slide_id.iloc[0]):
                raise ValueError("Embedding and cell manifest refer to different slides.")
            ids = h["cell_id"].asstr()[:]
            if not np.array_equal(ids, cells.cell_id.astype(str).to_numpy()):
                raise ValueError("HDF5 cell IDs/order differ from cells.parquet.")
            if "coords" not in h or not np.array_equal(
                np.asarray(h["coords"]), cells[["x", "y"]].to_numpy(dtype=float)
            ):
                raise ValueError("HDF5 coordinates differ from cells.parquet.")
            if h["features"].shape[0] != len(cells):
                raise ValueError("HDF5 feature count differs from cells.parquet.")
            info = {k: float(h.attrs[k]) for k in ("mpp_x", "mpp_y", "fov_um")}
            info["crop_pixels"] = int(h.attrs.get("crop_pixels", 224))
            return info, np.arange(len(cells))
    root = path.parent / (path.stem + ".checkpoints")
    manifest = json.loads((root / "manifest.json").read_text())
    info = manifest["signature_payload"]
    digest = hashlib.sha256()
    for cell_id in cells.cell_id.astype(str):
        encoded = cell_id.encode("utf-8")
        digest.update(len(encoded).to_bytes(8, "little"))
        digest.update(encoded)
    coords = np.ascontiguousarray(cells[["x", "y"]].to_numpy(dtype="<f8"))
    if (int(info["n_cells"]) != len(cells)
        or info["cell_id_sha256"] != digest.hexdigest()
        or info["coordinates_sha256"] != hashlib.sha256(coords.tobytes()).hexdigest()
        or str(info["slide_id"]) != str(cells.slide_id.iloc[0])):
        raise ValueError("Checkpoint does not match the supplied cell manifest.")
    ranges = []
    step = int(info["batch_size"]) * int(info["checkpoint_every"])
    for p in root.glob("chunk_*.npy"):
        m = re.fullmatch(r"chunk_(\d+)_(\d+)\.npy", p.name)
        if m is None:
            continue
        start, end = map(int, m.groups())
        if start < 0 or start >= len(cells) or start % step or end != min(start+step, len(cells)):
            raise ValueError(f"Unexpected shard range: {p}")
        shard = np.load(p, mmap_mode="r", allow_pickle=False)
        if shard.ndim != 2 or len(shard) != end-start:
            raise ValueError(f"Invalid checkpoint shape: {p}")
        if manifest.get("feature_dim") is not None and shard.shape[1] != int(manifest["feature_dim"]):
            raise ValueError(f"Invalid checkpoint feature dimension: {p}")
        ranges.append(np.arange(start, end))
    if not ranges:
        raise ValueError("No completed feature shards.")
    return info, np.unique(np.concatenate(ranges))


def calibration(args, slide, sid):
    mx, my, source = resolve_slide_mpp(slide,args.slide,sid,args.hest_root,args.mpp)
    if not np.isclose(mx,my):
        raise ValueError("ROI QC requires isotropic MPP; verify calibration.")
    return mx, source


def select_rois(cells, roi_px, n_rois, per_roi, centers, seed):
    """Select populated spatial tiles, then spread sampled cells within each ROI."""
    xy = cells[["x", "y"]].to_numpy(float)
    rng = np.random.default_rng(seed)
    half = roi_px / 2
    if centers:
        candidates = [np.asarray(c, dtype=float) for c in centers]
    else:
        tiles = np.floor(xy / roi_px).astype(np.int64)
        keys, counts = np.unique(tiles, axis=0, return_counts=True)
        order = np.argsort(-counts, kind="stable")
        # Prefer occupied, non-adjacent tiles; use other occupied tiles if needed.
        pool = [(keys[k].astype(float)+0.5)*roi_px for k in order]
        candidates = []
        for c in pool:
            if all(np.max(np.abs(c-old)) >= 1.5*roi_px for old in candidates):
                candidates.append(c)
            if len(candidates) >= n_rois:
                break
        for c in pool:
            if len(candidates) >= n_rois:
                break
            if not any(np.array_equal(c, old) for old in candidates):
                candidates.append(c)
    used = set()
    results = []
    for c in candidates:
        inside = np.flatnonzero(np.all(np.abs(xy-c) < half, axis=1))
        inside = np.asarray([i for i in inside if i not in used], dtype=np.int64)
        if len(inside) == 0:
            if centers:
                print(f"[WARN] No eligible cells in ROI centered at {c.tolist()}")
            continue
        # Seeded farthest-point sampling: avoids showing only adjacent nuclei.
        selected = [int(rng.choice(inside))]
        d = np.sum((xy[inside]-xy[selected[0]])**2, axis=1)
        while len(selected) < min(per_roi, len(inside)):
            d[np.isin(inside, selected)] = -1
            i = int(inside[np.argmax(d)])
            selected.append(i)
            d = np.minimum(d, np.sum((xy[inside]-xy[i])**2, axis=1))
        used.update(selected)
        results.append((c, cells.iloc[selected].copy()))
    if not results:
        raise ValueError("No cells found in requested ROIs.")
    return results


def polygons_for_cells(path, expected_ids, selected_ids):
    """Use the same verified Xenium ID resolution as quick-train."""
    from .quick_train import load_xenium
    gdf, coverage, source = load_xenium(Path(path), expected_ids)
    gdf = gdf.loc[gdf.xenium_id.isin(selected_ids)]
    print(f"[NUCLEI] Found {len(gdf)}/{len(selected_ids)} sampled Xenium polygons; ID source={source}")
    return dict(zip(gdf.xenium_id, gdf.geometry))


def draw_polygon(ax, geom, color):
    if geom is None or geom.is_empty:
        return
    parts = list(geom.geoms) if geom.geom_type == "MultiPolygon" else [geom]
    for part in parts:
        if part.geom_type == "Polygon":
            xy = np.asarray(part.exterior.coords)
            ax.plot(xy[:, 0], xy[:, 1], color=color, linewidth=1.3)


def render_mode(slide, rois, out, name, mx, my, fov, size, roi_px, calibrated_mpp, polygons, cv_polygons=None):
    mode = out / name
    mode.mkdir(parents=True, exist_ok=True)
    records, regions = [], []
    W, H = slide.dimensions
    for ri, (center, subset) in enumerate(rois, 1):
        folder = mode / f"roi_{ri:02d}"
        folder.mkdir(parents=True, exist_ok=True)
        patchdir = folder / "patches"
        patchdir.mkdir(exist_ok=True)
        bounds = [crop_bounds(r.x, r.y, mx, my, fov) for r in subset.itertuples()]
        margin = 30
        x0 = min(math.floor(center[0]-roi_px/2), min(b[0] for b in bounds))-margin
        y0 = min(math.floor(center[1]-roi_px/2), min(b[1] for b in bounds))-margin
        x1 = max(math.ceil(center[0]+roi_px/2), max(b[2] for b in bounds))+margin
        y1 = max(math.ceil(center[1]+roi_px/2), max(b[3] for b in bounds))+margin
        if max(x1-x0, y1-y0) > 10000:
            raise ValueError("ROI exceeds 10000 native pixels. Reduce --roi-um or inspect MPP.")
        image = read_rgb(slide, x0, y0, x1-x0, y1-y0)
        image.save(folder / "roi_raw.png")
        # Draw at native resolution; every rectangle uses the actual crop bounds.
        overlay = image.copy()
        draw = ImageDraw.Draw(overlay)
        try:
            font = ImageFont.truetype("DejaVuSans.ttf", 23)
        except OSError:
            font = ImageFont.load_default()
        line = max(2, round(max(image.size)/800))
        fig, ax = plt.subplots(figsize=(12, 12))
        ax.imshow(image, extent=(x0, x1, y1, y0))
        cols = min(4, len(subset))
        rows = math.ceil(len(subset)/cols)
        gallery, axes = plt.subplots(rows, cols, figsize=(3.4*cols, 3.5*rows), squeeze=False)
        for a in axes.flat:
            a.axis("off")
        colors = plt.get_cmap("tab10")
        for i, (row, box) in enumerate(zip(subset.itertuples(), bounds), 1):
            left, top, right, bottom = box
            patch_id = f"R{ri:02d}_C{i:02d}"
            cell_id = str(row.cell_id)
            color = colors((i-1)%10)
            rgb = tuple(round(v*255) for v in color[:3])
            raw = crop_cell_raw(slide, row.x, row.y, mx, my, fov)
            patch = resize_cell(raw, size)
            raw_path = patchdir / f"{patch_id}_raw.png"
            crop_path = patchdir / f"{patch_id}_{size}px.png"
            raw.save(raw_path)
            patch.save(crop_path)
            draw.rectangle((left-x0, top-y0, right-x0-1, bottom-y0-1), outline=rgb, width=line)
            cx, cy = row.x-x0, row.y-y0
            draw.line((cx-9,cy,cx+9,cy), fill=rgb, width=line)
            draw.line((cx,cy-9,cx,cy+9), fill=rgb, width=line)
            draw.text((left-x0+3, top-y0+3), patch_id, font=font, fill=rgb, stroke_width=2, stroke_fill="white")
            ax.add_patch(Rectangle((left,top), right-left,bottom-top,
                         linewidth=1.5, edgecolor=color, facecolor="none"))
            ax.plot(row.x,row.y, marker="+", markersize=8, markeredgewidth=1.5, color=color)
            ax.text(left, top, patch_id, color="white", fontsize=8,
                    bbox=dict(facecolor=color, edgecolor="none", pad=1))
            geom = polygons.get(cell_id)
            draw_polygon(ax, geom, "#00E5FF")
            cv_geom = (cv_polygons or {}).get(getattr(row, "cellvit_id", None))
            draw_polygon(ax, cv_geom, "#FFD54F")
            distance = None
            contains = None
            if geom is not None:
                from shapely.geometry import Point
                point = Point(row.x, row.y)
                distance = float(point.distance(geom.centroid)*calibrated_mpp)
                contains = bool(geom.covers(point))
            gax = axes.flat[i-1]
            gax.imshow(patch)
            # Crosshair at the true center in resized-patch coordinates.
            px = (row.x-left)/(right-left)*size-0.5
            py = (row.y-top)/(bottom-top)*size-0.5
            gax.plot(px, py, marker="+", color="#00E5FF", markersize=8, markeredgewidth=1.3)
            gax.set_title(f"{patch_id} | {cell_id}", fontsize=9)
            records.append({
                "mode": name, "roi": ri, "patch_id": patch_id, "cell_id": cell_id,
                "manifest_row": int(row.manifest_row), "center_x": float(row.x), "center_y": float(row.y),
                "left": left, "top": top, "right_exclusive": right, "bottom_exclusive": bottom,
                "width_px": right-left, "height_px": bottom-top,
                "mpp_x_used": mx, "mpp_y_used": my, "requested_fov_um": fov,
                "actual_width_um_calibrated": (right-left)*calibrated_mpp,
                "actual_height_um_calibrated": (bottom-top)*calibrated_mpp,
                "outside_slide": left<0 or top<0 or right>W or bottom>H,
                "xenium_polygon_found": geom is not None,
                "cellvit_polygon_found": cv_geom is not None,
                "center_inside_xenium_nucleus": contains,
                "center_to_nucleus_centroid_um": distance,
                "raw_png": str(raw_path.relative_to(out)),
                "resized_png": str(crop_path.relative_to(out)),
            })
        overlay.save(folder / "roi_crop_boxes_native.png")
        # 50 um scale bar uses the calibrated physical scale, even in historical mode.
        bar = 50/calibrated_mpp
        sx, sy = x0+0.04*(x1-x0), y1-0.04*(y1-y0)
        ax.plot([sx,sx+bar],[sy,sy],color="white",linewidth=4,solid_capstyle="butt")
        ax.text(sx+bar/2,sy-0.012*(y1-y0),"50 µm",color="white",ha="center",
                fontsize=9,bbox=dict(facecolor="black",alpha=.65,pad=1))
        ax.set_xlim(x0,x1); ax.set_ylim(y1,y0); ax.set_aspect("equal"); ax.axis("off")
        ax.set_title(f"{name} | ROI {ri:02d} | crop boxes + centers"
                     + (" + Xenium nuclei (cyan)" if polygons else "")
                     + (" + CellViT nuclei (yellow)" if cv_polygons else ""), fontsize=12)
        fig.tight_layout()
        fig.savefig(folder / "roi_overlay.png", dpi=180, bbox_inches="tight")
        plt.close(fig)
        gallery.suptitle(f"{name} | ROI {ri:02d} | resized {size}×{size} patches")
        gallery.tight_layout()
        gallery.savefig(folder / "patch_gallery.png", dpi=180, bbox_inches="tight")
        plt.close(gallery)
        regions.append(dict(mode=name,roi=ri,left=x0,top=y0,right=x1,bottom=y1,n_cells=len(subset)))
        print(f"[ROI] {name}/roi_{ri:02d}: {len(subset)} cells, {x1-x0}×{y1-y0} native px")
    return records, regions


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--slide", required=True)
    p.add_argument("--cells", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--hest-root")
    p.add_argument("--mpp", type=float, help="Verified native WSI MPP override.")
    p.add_argument("--fov", type=float, help="Physical crop FOV (defaults to old embedding FOV or 56 µm).")
    p.add_argument("--embedding", help="Existing H5 or its expected path; read durable checkpoints if needed.")
    p.add_argument("--xenium-seg", help="Optional Xenium nucleus GeoParquet to verify centers by exact ID.")
    p.add_argument("--cellvit-seg", help="CellViT nucleus GeoParquet; requires cellvit_id in crop manifest.")
    p.add_argument("--n-rois", type=int, default=3)
    p.add_argument("--roi-um", type=float, default=400)
    p.add_argument("--cells-per-roi", type=int, default=8)
    p.add_argument("--roi-center", type=float, nargs=2, action="append", metavar=("X","Y"),
                   help="Manually specify a level-0 pixel center; repeat for multiple ROIs.")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    run(args)


def run(args):
    if args.n_rois < 1 or args.cells_per_roi < 1 or not np.isfinite(args.roi_um) or args.roi_um <= 0:
        raise ValueError("Positive ROI count, size and cells-per-ROI required.")
    cells = load_cells(args.cells).reset_index(drop=True)
    if cells.empty or cells.slide_id.nunique() != 1:
        raise ValueError("Supply exactly one slide's nonempty cell manifest.")
    sid = str(cells.slide_id.iloc[0])
    cells["cell_id"] = cells.cell_id.astype(str)
    cells["manifest_row"] = np.arange(len(cells))
    all_ids = set(cells.cell_id)
    info = None
    if args.embedding:
        info, indices = embedding_info(Path(args.embedding), cells)
        cells = cells.iloc[indices].copy()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    # OpenSlide's TIFF MPP is intentionally bypassed until independently calibrated.
    slide, _, _ = open_slide(args.slide, 1.0)
    try:
        mpp, source = calibration(args, slide, sid)
        W, H = slide.dimensions
        xy = cells[["x","y"]].to_numpy(float)
        if np.any(xy < 0) or np.any(xy[:,0] >= W) or np.any(xy[:,1] >= H):
            raise ValueError("Some eligible cell centers are outside WSI dimensions.")
        fov = float(args.fov if args.fov is not None else (info["fov_um"] if info else 56))
        size = int(info.get("crop_pixels",224)) if info else 224
        if not np.isfinite(fov) or fov <= 0 or size <= 0:
            raise ValueError("Invalid FOV/crop size.")
        roi_px = args.roi_um/mpp
        rois = select_rois(cells, roi_px, args.n_rois, args.cells_per_roi, args.roi_center, args.seed)
        selected = set(str(v) for _, sub in rois for v in sub.cell_id)
        polygons = polygons_for_cells(args.xenium_seg, all_ids, selected) if args.xenium_seg else {}
        cv_polygons = {}
        if getattr(args,"cellvit_seg",None):
            if "cellvit_id" not in cells:
                raise ValueError("CellViT QC requires cellvit_id from the crop-center manifest.")
            from .quick_train import load_cellvit
            cv = load_cellvit(Path(args.cellvit_seg))
            selected_cv = set(v for _,sub in rois for v in sub.cellvit_id)
            cv = cv.loc[cv.cellvit_id.isin(selected_cv)]
            cv_polygons = dict(zip(cv.cellvit_id,cv.geometry))
            print(f"[CELLVIT QC] {len(cv_polygons)}/{len(selected_cv)} polygons found")
        print(f"[INPUT] {sid} | eligible cells={len(cells):,} | calibrated MPP={mpp:.9f} | FOV={fov} µm")
        modes = [("calibrated", mpp, mpp, fov, size)]
        if info:
            mx,my,old_fov = (float(info[k]) for k in ("mpp_x","mpp_y","fov_um"))
            if not all(np.isfinite(v) and v>0 for v in (mx,my,old_fov)):
                raise ValueError("Invalid historical crop settings.")
            print(f"[HISTORICAL] MPP=({mx:.9f},{my:.9f}), FOV={old_fov} µm")
            # Always reproduce historical settings separately, even if close.
            if not np.allclose([mx,my,old_fov],[mpp,mpp,fov],rtol=1e-10,atol=1e-12):
                modes.append(("historical",mx,my,old_fov,size))
        records, regions = [], []
        for mode,mx,my,ff,ss in modes:
            rr, rg = render_mode(slide,rois,out,mode,mx,my,ff,ss,roi_px,mpp,polygons,cv_polygons)
            records.extend(rr); regions.extend(rg)
        pd.DataFrame(records).to_csv(out/"crop_boxes.csv",index=False)
        pd.DataFrame(regions).to_csv(out/"roi_boxes.csv",index=False)
        thumb = slide.get_thumbnail((1200,1600)).convert("RGB")
        fig, ax = plt.subplots(figsize=(8,10))
        ax.imshow(thumb,extent=(0,W,H,0))
        for r in regions:
            if r["mode"] != "calibrated":
                continue
            ax.add_patch(Rectangle((r["left"],r["top"]),r["right"]-r["left"],
                         r["bottom"]-r["top"],edgecolor="#FFB000",facecolor="none",linewidth=1.5))
            ax.text(r["left"],r["top"],f"ROI {r['roi']:02d}",color="black",
                    bbox=dict(facecolor="#FFB000",edgecolor="none",pad=2),fontsize=8)
        ax.set_xlim(0,W); ax.set_ylim(H,0); ax.axis("off")
        ax.set_title(f"{sid} | ROI locations (calibrated)")
        fig.tight_layout(); fig.savefig(out/"wsi_roi_locations.png",dpi=180,bbox_inches="tight")
        plt.close(fig)
        report = dict(slide_id=sid, slide_dimensions=[W,H], eligible_cells=len(cells),
                      sampled_cells=len(selected), calibrated_mpp=mpp, calibration_source=source,
                      openslide_mpp_x=slide.properties.get("openslide.mpp-x"),
                      openslide_mpp_y=slide.properties.get("openslide.mpp-y"),
                      historical_settings={k:info.get(k) for k in ("mpp_x","mpp_y","fov_um","crop_pixels")} if info else None,
                      modes=[v[0] for v in modes],
                      center_source=str(cells.center_source.iloc[0]) if "center_source" in cells else "reference_coordinates",
                      coordinate_system="H&E level-0 pixels; right/bottom exclusive",
                      note="Nucleus containment is diagnostic only; reference crops may be centered on whole-cell centroids.")
        (out/"qc_summary.json").write_text(json.dumps(report,indent=2))
        print(f"[DONE] {len(selected)} unique cells; results: {out}")
    finally:
        slide.close()


if __name__ == "__main__":
    main()

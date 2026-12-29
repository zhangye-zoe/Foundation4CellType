"""Create explicit crop-center manifests with Xenium identity preserved."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from .io import load_cells, open_slide, resolve_slide_mpp
from .quick_train import load_xenium, load_cellvit, match_nuclei, _norm_id


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--slide", required=True)
    p.add_argument("--cells", required=True, help="Original reference cells.parquet")
    p.add_argument("--hest-root", required=True)
    p.add_argument("--out", required=True, help="New crop-center manifest directory")
    p.add_argument("--center-source", choices=["xenium_cell","xenium_nucleus","cellvit_nucleus"], default="cellvit_nucleus")
    p.add_argument("--mpp", type=float)
    p.add_argument("--xenium-seg")
    p.add_argument("--cellvit-seg")
    p.add_argument("--min-iou", type=float, default=.20)
    p.add_argument("--min-gap", type=float, default=.05)
    p.add_argument("--max-dist-um", type=float, default=5.)
    args = p.parse_args()
    cells = load_cells(args.cells).reset_index(drop=True)
    if cells.empty or cells.slide_id.nunique() != 1:
        raise ValueError("Expected nonempty reference coordinates from one slide.")
    sid = str(cells.slide_id.iloc[0])
    cells["cell_id"] = cells.cell_id.map(_norm_id)
    if cells.cell_id.eq("").any() or cells.cell_id.duplicated().any():
        raise ValueError("Invalid normalized reference IDs.")
    cells = cells[["slide_id","cell_id","x","y"]].rename(columns={"x":"reference_x","y":"reference_y"})
    root = Path(args.hest_root)
    out = Path(args.out)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Refusing to overwrite existing crop manifest: {out}")
    slide, _, _ = open_slide(args.slide, 1.)
    try:
        mx,my,source = resolve_slide_mpp(slide,args.slide,sid,root,args.mpp)
        W,H = slide.dimensions
    finally:
        slide.close()
    if not np.isclose(mx,my):
        raise ValueError("Matching currently requires isotropic pixel calibration.")
    audit = {"n_reference_cells":len(cells)}
    xe_path = Path(args.xenium_seg) if args.xenium_seg else root/"xenium_seg"/f"{sid}_xenium_nucleus_seg.parquet"
    cv_path = Path(args.cellvit_seg) if args.cellvit_seg else root/"cellvit_seg"/f"{sid}_cellvit_seg.parquet"
    pairs = None
    if args.center_source == "xenium_cell":
        result = cells.assign(x=cells.reference_x,y=cells.reference_y)
    else:
        xe,coverage,id_source = load_xenium(xe_path,set(cells.cell_id))
        audit.update(xenium_id_source=id_source,xenium_id_coverage=coverage)
        if args.center_source == "xenium_nucleus":
            xy = xe.geometry.centroid
            centers = pd.DataFrame({"cell_id":xe.xenium_id,"x":xy.x,"y":xy.y})
        else:
            cv = load_cellvit(cv_path)
            pairs,match_audit,_,_ = match_nuclei(cv,xe,mx,min_iou=args.min_iou,
                   min_gap=args.min_gap,max_dist_um=args.max_dist_um)
            audit.update(match_audit)
            centers = pairs[["xenium_id","cellvit_id","x","y","match_iou","match_distance_um"]].rename(
                columns={"xenium_id":"cell_id"})
        result = cells.merge(centers,on="cell_id",how="inner",validate="one_to_one",sort=False)
    result["center_source"] = args.center_source
    xy = result[["x","y"]].to_numpy(float)
    if result.empty or not np.isfinite(xy).all() or np.any(xy<0) or np.any(xy[:,0]>=W) or np.any(xy[:,1]>=H):
        raise ValueError("Empty manifest or invalid level-0 crop centers.")
    result["center_shift_um"] = np.hypot(result.x-result.reference_x,result.y-result.reference_y)*mx
    out.mkdir(parents=True,exist_ok=True)
    result.to_parquet(out/"cells.parquet",index=False)
    if pairs is not None:
        pairs.to_parquet(out/"matched_nuclei.parquet",index=False)
    audit.update(n_selected=len(result),median_center_shift_um=float(result.center_shift_um.median()))
    (out/"audit.json").write_text(json.dumps(audit,indent=2))
    metadata = dict(slide_id=sid,slide=str(Path(args.slide).resolve()),width=W,height=H,
                    center_source=args.center_source,coordinate_source=args.center_source,
                    coordinate_system="H&E level-0 pixels",mpp_x=mx,mpp_y=my,mpp_source=source,
                    reference_cells=str(Path(args.cells).resolve()),
                    xenium_seg=str(xe_path) if args.center_source!="xenium_cell" else None,
                    cellvit_seg=str(cv_path) if args.center_source=="cellvit_nucleus" else None,
                    n_cells=len(result),cell_ids_are_xenium_reference_ids=True)
    (out/"metadata.json").write_text(json.dumps(metadata,indent=2))
    print(f"[CENTERS] {sid} {args.center_source}: {len(result):,}/{len(cells):,} cells; MPP={mx:.9f}")
    print(f"[DONE] {out}")


if __name__ == "__main__":
    main()

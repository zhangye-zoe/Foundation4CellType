"""Inventory and prepare label-independent HEST Xenium geometry across organs."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ORGANS = ("breast", "colon", "lung")
ALIASES = {
    "breast": {"breast", "mammary", "mammary gland", "breast tissue"},
    "colon": {"colon", "colorectal", "large intestine", "large bowel", "bowel", "rectum", "colon tissue", "colorectum"},
    "lung": {"lung", "lungs", "lung tissue", "pulmonary"},
}


def normalize(v):
    return " ".join(str(v or "").lower().replace("_", " ").replace("-", " ").split())


def organ_of(v):
    value = normalize(v)
    return next((k for k, aliases in ALIASES.items() if value in aliases), "")


def choose(paths):
    paths = sorted({str(p.resolve()) for p in paths if p.is_file()})
    if len(paths) == 1:
        return paths[0], ""
    return "", "missing" if not paths else "ambiguous: " + " | ".join(paths)


def scan(root, out):
    root = root.resolve()
    if not (root/"metadata").is_dir():
        raise FileNotFoundError(root/"metadata")
    out = out.resolve()
    dataset = out/"dataset"
    dataset.mkdir(parents=True, exist_ok=True)
    rows, issues = [], []
    for p in sorted((root/"metadata").glob("*.json")):
        sid = p.stem
        try:
            meta = json.loads(p.read_text())
            if not isinstance(meta, dict):
                raise ValueError("metadata is not a JSON object")
            if meta.get("id") is not None and str(meta["id"]) != sid:
                raise ValueError(f"metadata ID {meta['id']} differs from filename")
        except (ValueError, OSError) as exc:
            issues.append({"file":str(p),"reason":str(exc)})
            continue
        organ_raw = str(meta.get("organ") or "")
        organ = organ_of(organ_raw)
        tech = str(meta.get("st_technology") or "")
        xenium = "xenium" in normalize(tech)
        paths = {
            "wsi": [root/"wsis"/f"{sid}{ext}" for ext in (".tif",".tiff",".svs",".ndpi")],
            "st": [root/"st"/f"{sid}.h5ad"],
            "cellvit_seg": [root/"cellvit_seg"/f"{sid}_cellvit_seg.parquet"],
            "xenium_nucleus_seg": [root/"xenium_seg"/f"{sid}_xenium_nucleus_seg.parquet"],
            "xenium_cell_seg": [root/"xenium_seg"/f"{sid}_xenium_cell_seg.parquet"],
            "transcripts": list((root/"transcripts").glob(f"{sid}_*"))+[root/"transcripts"/f"{sid}.parquet"],
            "tissue_seg": list((root/"tissue_seg").glob(f"{sid}_*"))+[root/"tissue_seg"/f"{sid}.parquet"],
            "thumbnail": list((root/"thumbnails").glob(f"{sid}.*")),
        }
        r = dict(slide_id=sid, organ=organ, organ_original=organ_raw,
                 technology=tech, selected=bool(organ and xenium),
                 patient=str(meta.get("patient") or ""),
                 subseries=str(meta.get("subseries") or ""),
                 dataset_title=str(meta.get("dataset_title") or ""),
                 disease_state=str(meta.get("disease_state") or ""),
                 metadata=str(p.resolve()),
                 mpp_embedded=meta.get("pixel_size_um_embedded"),
                 mpp_estimated=meta.get("pixel_size_um_estimated"))
        for k, candidates in paths.items():
            r[k], r[k+"_status"] = choose(candidates)
        required = ["wsi","st","cellvit_seg","xenium_nucleus_seg"]
        r["geometry_ready"] = bool(r["selected"] and all(r[k] for k in required))
        r["geometry_blockers"] = "; ".join(f"{k}: {r[k+'_status']}" for k in required if not r[k])
        rows.append(r)
    frame = pd.DataFrame(rows)
    if frame.empty:
        raise ValueError("No readable per-slide metadata JSON.")
    frame.to_csv(dataset/"data_availability.csv",index=False)
    selected = frame.loc[frame.selected].copy().sort_values(["organ","slide_id"])
    selected.to_csv(dataset/"slide_manifest.csv",index=False)
    pd.DataFrame(issues,columns=["file","reason"]).to_csv(dataset/"metadata_issues.csv",index=False)
    # Inventory source files, not inferred slide-to-label mappings.
    candidates=[]
    refroot=root/"single_cell_reference"
    if refroot.is_dir():
        for p in sorted(refroot.rglob("*")):
            if p.is_file() and p.suffix.lower() in (".csv",".tsv",".parquet",".h5ad",".xlsx",".json",".gz"):
                rel=p.relative_to(refroot)
                candidate_organ=next((o for part in rel.parts[:-1] if (o:=organ_of(part))),"")
                candidates.append(dict(path=str(p.resolve()),relative_path=str(rel),organ_hint=candidate_organ,
                                       size_bytes=p.stat().st_size))
    pd.DataFrame(candidates,columns=["path","relative_path","organ_hint","size_bytes"]).to_csv(
        dataset/"reference_source_inventory.csv",index=False)
    summary=[]
    for organ in ORGANS:
        d=selected.loc[selected.organ.eq(organ)]
        summary.append(dict(organ=organ,n_xenium_slides=len(d),n_geometry_ready=int(d.geometry_ready.sum()),
                            n_reference_candidate_files=sum(c["organ_hint"]==organ for c in candidates)))
    pd.DataFrame(summary).to_csv(dataset/"organ_summary.csv",index=False)
    print(pd.DataFrame(summary).to_string(index=False))
    print("\nSelected slides:")
    print(selected[["organ","slide_id","geometry_ready","geometry_blockers"]].to_string(index=False))
    print(f"\n[SCAN] {len(frame)} readable metadata files; {len(selected)} selected Xenium slides; {len(issues)} metadata issues")
    print("[NOTE] Reference source inventory does not establish available cell labels or slide identity.")
    print(f"[DONE] {dataset}")
    return selected


def prepare_one(row, root, out):
    from .reference import _read_st_coordinates, _deduplicate_coordinates
    from .io import open_slide, resolve_slide_mpp
    sid, organ = str(row.slide_id), str(row.organ)
    folder=out/organ
    geom=folder/"geometry"/"xenium_cells"/sid
    centers=folder/"crop_centers"/"cellvit_nucleus"/sid
    done=centers/"metadata.json"
    if done.is_file() and (centers/"cells.parquet").is_file() and (centers/"matched_nuclei.parquet").is_file():
        meta=json.loads(done.read_text())
        if meta.get("slide_id")!=sid or meta.get("center_source")!="cellvit_nucleus":
            raise ValueError(f"Existing center manifest identity mismatch: {centers}")
        if Path(meta["reference_cells"]).resolve()!=(geom/"cells.parquet").resolve():
            raise ValueError("Existing centers use a different geometry source; use a clean output directory.")
        return "existing", int(meta["n_cells"])
    if centers.exists() and any(centers.iterdir()):
        raise ValueError(f"Partial center directory exists: {centers}; inspect or move it before retrying.")
    # Use ST IDs and full-resolution coordinates for identity validation only,
    # never treat expression clusters or reference-source files as labels.
    coords,source=_read_st_coordinates(Path(row.st))
    if coords is None or coords.empty:
        raise ValueError("ST file has no usable image coordinates; review coordinate frame.")
    coords=_deduplicate_coordinates(coords,source).reset_index(drop=True)
    slide,_,_=open_slide(row.wsi,1.)
    try:
        mx,my,mpp_source=resolve_slide_mpp(slide,row.wsi,sid,root)
        W,H=slide.dimensions
    finally:
        slide.close()
    xy=coords[["x","y"]].to_numpy(float)
    valid=np.isfinite(xy).all(axis=1)&(xy[:,0]>=0)&(xy[:,0]<W)&(xy[:,1]>=0)&(xy[:,1]<H)
    if not valid.all():
        raise ValueError(f"{int((~valid).sum())} ST coordinates outside H&E WSI; inspect registration before proceeding.")
    coords.insert(0,"slide_id",sid)
    geom.mkdir(parents=True,exist_ok=True)
    coords[["slide_id","cell_id","x","y"]].to_parquet(geom/"cells.parquet",index=False)
    (geom/"metadata.json").write_text(json.dumps(dict(slide_id=sid,organ=organ,
        coordinate_source=source,coordinate_system="candidate H&E full-resolution pixels",
        source_st_file=row.st,n_cells=len(coords),mpp_x=mx,mpp_y=my,mpp_source=mpp_source,
        cell_ids_are_xenium_reference_ids=True,biological_labels_present=False),indent=2))
    # Existing matching implementation checks ST/Xenium ID coverage, then
    # matches all valid nucleus polygons before retaining ST-associated pairs.
    subprocess.run([sys.executable,"-m","foundation4cell.centers",
        "--slide",row.wsi,"--cells",str(geom/"cells.parquet"),"--hest-root",str(root),
        "--xenium-seg",row.xenium_nucleus_seg,"--cellvit-seg",row.cellvit_seg,
        "--center-source","cellvit_nucleus","--out",str(centers)],check=True)
    meta=json.loads(done.read_text())
    meta["biological_labels_present"]=False
    meta["organ"]=organ
    meta["reference_cells_role"]="ST geometry and cell identity only; annotations stored separately"
    done.write_text(json.dumps(meta,indent=2))
    return "prepared",int(meta["n_cells"])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=["scan","prepare"])
    p.add_argument("--root",required=True)
    p.add_argument("--out",default="outputs")
    p.add_argument("--organs",nargs="+",choices=ORGANS,default=list(ORGANS))
    p.add_argument("--slide-id",action="append",help="Optional exact slide IDs; repeat to select several.")
    a=p.parse_args()
    root,out=Path(a.root).resolve(),Path(a.out).resolve()
    selected=scan(root,out)
    if a.stage=="scan":
        return
    selected=selected.loc[selected.organ.isin(a.organs)]
    if a.slide_id:
        missing=set(a.slide_id)-set(selected.slide_id)
        if missing:
            raise ValueError(f"Requested slides not in selected organ/technology manifest: {sorted(missing)}")
        selected=selected.loc[selected.slide_id.isin(a.slide_id)]
    if selected.empty:
        raise ValueError("No target slides. Inspect organ and technology values in data_availability.csv.")
    records=[]
    for row in selected.itertuples(index=False):
        print(f"\n[SLIDE] {row.organ}/{row.slide_id}",flush=True)
        n=None
        if not row.geometry_ready:
            status,detail="blocked",row.geometry_blockers
        else:
            try:
                status,n=prepare_one(row,root,out)
                detail=""
            except Exception as exc:
                status,detail="failed",str(exc)
        records.append(dict(organ=row.organ,slide_id=row.slide_id,status=status,n_crop_cells=n,detail=detail))
        # Keep progress after every slide. Do not hide incomplete datasets.
        pd.DataFrame(records).to_csv(out/"dataset"/"geometry_preparation_status.csv",index=False)
        print(f"[{status.upper()}] {row.slide_id}: {n if n is not None else detail}",flush=True)
    print(pd.DataFrame(records).to_string(index=False))
    if any(r["status"] in ("failed","blocked") for r in records):
        raise SystemExit("Some slides remain incomplete; inspect geometry_preparation_status.csv.")


if __name__=="__main__":
    main()

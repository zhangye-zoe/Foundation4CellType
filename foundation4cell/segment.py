"""Upstream inference adapters; all exported coordinates are level-0 (x,y)."""
import json
import subprocess
import sys
from pathlib import Path
import numpy as np
from .io import open_slide, read_rgb, cell_record, save_cells

PANNUKE_HOVER = {0:"background",1:"neoplastic",2:"inflammatory",3:"connective",4:"dead",5:"epithelial"}

def import_native(path, slide_id, backend, scale_x=1., scale_y=1., taxonomy=None):
    path=Path(path)
    scale=np.array([scale_x,scale_y])
    if backend=="hovernet":
        import joblib
        data=joblib.load(path)
        items=data.values()
        labels=PANNUKE_HOVER if taxonomy=="pannuke" else {}
    else:
        data=json.loads(path.read_text())
        items=data["cells"]
        labels={int(k):v for k,v in data.get("type_map",{}).items()}
    rows=[]
    for i,c in enumerate(items):
        t=c.get("type")
        rows.append(cell_record(slide_id,i,np.asarray(c["centroid"])*scale,
            np.asarray(c["contour"])*scale,backend,taxonomy,t,
            labels.get(int(t)) if t is not None else None,c.get("type_prob")))
    return rows

def hovernet(a, raw):
    # TIAToolbox 1.6 API. Its native output is at model processing resolution.
    from tiatoolbox.models.engine.nucleus_instance_segmentor import NucleusInstanceSegmentor
    engine=NucleusInstanceSegmentor(pretrained_model="hovernet_fast-pannuke",
         pretrained_weights=a.weights, batch_size=a.batch_size,
         num_loader_workers=2,num_postproc_workers=2,auto_generate_mask=True)
    result=engine.predict([str(Path(a.slide).resolve())],mode="wsi",
                          save_dir=str(raw),device=a.device,crash_on_exception=True)
    if len(result)!=1:
        raise RuntimeError("HoVer-Net did not return one slide")
    p=Path(str(result[0][1])+".dat")
    if not p.exists():
        p=Path(result[0][1])
    return p

def cellvit(a,raw):
    # Original CellViT requires upstream pre-extracted patches and checkpoint.
    if not all([a.repo,a.weights,a.patched_slide]):
        raise ValueError("Original CellViT requires --repo --weights --patched-slide (upstream preprocessing).")
    repo=Path(a.repo).resolve()
    patched=Path(a.patched_slide).resolve()
    cmd=[sys.executable,str(repo/"cell_segmentation/inference/cell_detection.py"),
         "--model",str(Path(a.weights).resolve()),"--gpu",str(a.gpu),
         "--batch_size",str(a.batch_size),"process_wsi","--wsi_path",
         str(Path(a.slide).resolve()),"--patched_slide_path",str(patched)]
    subprocess.run(cmd,cwd=repo,check=True)
    matches=list((patched/"cell_detection").rglob("cells.json"))
    if len(matches)!=1:
        raise RuntimeError("Expected one cells.json; use import --native-json to select the output.")
    return matches[0]

def cellvitpp(a,raw,mpp):
    import yaml
    raw.mkdir(parents=True,exist_ok=False)
    config={"model":a.cellvit_model,"nuclei_taxonomy":a.taxonomy or "pannuke",
            "inference":{"gpu":a.gpu,"batch_size":a.batch_size},
            "output_format":{"outdir":str(raw.resolve()),"compression":False,
                             "geojson":True,"graph":False},
            "process_wsi":{"wsi_path":str(Path(a.slide).resolve()),"wsi_mpp":mpp}}
    config_file=raw.parent/"cellvit_config.yaml"
    config_file.write_text(yaml.safe_dump(config))
    subprocess.run(["cellvit-inference","--config",str(config_file.resolve())],check=True)
    matches=list(raw.rglob("cells.json"))
    if len(matches)!=1:
        raise RuntimeError("Expected exactly one CellViT++ cells.json")
    return matches[0]

def cellpose(a,slide,mx,my,slide_id):
    # Cellpose 3.x nuclei checkpoint; no native biological cell type head.
    from cellpose import models
    from skimage.color import rgb2hed
    from skimage.measure import regionprops,find_contours
    from PIL import Image
    kwargs={"gpu":a.device.startswith("cuda")}
    if a.weights:
        kwargs["pretrained_model"]=a.weights
    else:
        kwargs["model_type"]="nuclei"
    model=models.CellposeModel(**kwargs)
    target=a.seg_mpp
    core=a.tile_size
    halo=a.halo
    if core<=0 or halo<1 or target<=0:
        raise ValueError("Invalid tile geometry")
    width,height=slide.dimensions
    step_x=max(1,round(core*target/mx))
    step_y=max(1,round(core*target/my))
    pad_x=max(1,round(halo*target/mx))
    pad_y=max(1,round(halo*target/my))
    rows=[]
    for top in range(0,height,step_y):
        for left in range(0,width,step_x):
            x0,y0=left-pad_x,top-pad_y
            rw,rh=step_x+2*pad_x,step_y+2*pad_y
            image=np.asarray(read_rgb(slide,x0,y0,rw,rh).resize(
                (core+2*halo,core+2*halo),Image.Resampling.BILINEAR))
            if (image.min(axis=2)<220).mean()<0.01:
                continue
            h=np.maximum(rgb2hed(image)[...,0],0).astype(np.float32)
            masks,_,_=model.eval(h,channels=[0,0],diameter=a.diameter)
            sx,sy=rw/image.shape[1],rh/image.shape[0]
            for region in regionprops(masks):
                cy,cx=region.centroid
                gx,gy=x0+(cx+.5)*sx,y0+(cy+.5)*sy
                if not (left<=gx<min(left+step_x,width) and top<=gy<min(top+step_y,height)):
                    continue
                # Pad to obtain closed contours even at local bounding-box edges.
                rings=find_contours(np.pad(region.image,1),.5)
                if not rings:
                    continue
                ring=max(rings,key=len)-1
                ry,rx=region.bbox[:2]
                contour=np.column_stack((x0+(ring[:,1]+rx+.5)*sx,y0+(ring[:,0]+ry+.5)*sy))
                rec=cell_record(slide_id,len(rows),(gx,gy),contour,"cellpose")
                if rec is not None:
                    rows.append(rec)
    return rows

def run(a):
    out=Path(a.out)
    out.mkdir(parents=True,exist_ok=True)
    if (out/"cells.parquet").exists():
        raise FileExistsError("Output exists; choose a new directory.")
    slide,mx,my=open_slide(a.slide,a.mpp)
    slide_id=a.slide_id or Path(a.slide).stem
    try:
        taxonomy=a.taxonomy or ("pannuke" if a.backend!="cellpose" else None)
        source=None
        scale_x=scale_y=1.
        if a.native_json:
            if a.backend=="cellpose":
                raise ValueError("Native import supports HoVer-Net and CellViT JSON only")
            source=Path(a.native_json)
            if a.native_mpp is not None:
                scale_x,scale_y=a.native_mpp/mx,a.native_mpp/my
            rows=import_native(source,slide_id,a.backend,scale_x,scale_y,taxonomy)
        elif a.backend=="cellpose":
            rows=cellpose(a,slide,mx,my,slide_id)
        else:
            raw=out/"native"
            if a.backend=="hovernet":
                source=hovernet(a,raw)
                # HoVer-Net fast PanNuke model runs at 0.25 um/px.
                m=a.native_mpp if a.native_mpp is not None else .25
                scale_x,scale_y=m/mx,m/my
            elif a.backend=="cellvit":
                source=cellvit(a,raw)
            else:
                if abs(mx-my)>1e-6:
                    raise ValueError("CellViT++ adapter currently requires isotropic MPP")
                source=cellvitpp(a,raw,mx)
            if a.backend!="hovernet" and a.native_mpp is not None:
                scale_x,scale_y=a.native_mpp/mx,a.native_mpp/my
            rows=import_native(source,slide_id,a.backend,scale_x,scale_y,taxonomy)
        valid=[r for r in rows if r is not None]
        w,h=slide.dimensions
        if any(not (0<=r["x"]<w and 0<=r["y"]<h) for r in valid):
            raise ValueError("Centroids outside slide; verify native coordinate resolution.")
        meta={"slide":str(Path(a.slide).resolve()),"slide_id":slide_id,
              "mpp_x":mx,"mpp_y":my,"width":w,"height":h,"coordinate_system":"level0_xy",
              "backend":a.backend,"taxonomy":taxonomy,"native_file":str(source) if source else None,
              "native_scale_xy":[scale_x,scale_y],"weights":a.weights,"count":len(valid)}
        save_cells(valid,out,meta)
        print(f"Saved {len(valid)} cells to {out}")
    finally:
        slide.close()

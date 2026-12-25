"""Extract 56 um cell-centered crops using TRIDENT patch encoders."""
from pathlib import Path
import json
import numpy as np
import h5py
from .io import open_slide,crop_cell,load_cells

def run(a):
    import torch
    from trident.patch_encoder_models import encoder_factory
    df=load_cells(a.cells)
    if df.empty or df.slide_id.nunique()!=1:
        raise ValueError("Supply nonempty cells from exactly one slide.")
    if a.batch_size<1 or a.fov<=0:
        raise ValueError("Invalid batch size or field of view")
    meta_path=Path(a.cells).parent/"metadata.json"
    meta=json.loads(meta_path.read_text())
    if str(Path(a.slide).resolve())!=meta["slide"] and not a.allow_relocated_slide:
        raise ValueError("Slide path differs from segmentation metadata.")
    slide,mx,my=open_slide(a.slide,a.mpp)
    dest=Path(a.out)
    dest.parent.mkdir(parents=True,exist_ok=True)
    tmp=dest.with_suffix(dest.suffix+".partial")
    try:
        if not np.allclose([mx,my],[meta["mpp_x"],meta["mpp_y"]]) or list(slide.dimensions)!=[meta["width"],meta["height"]]:
            raise ValueError("Slide resolution or dimensions differ from segmentation.")
        enc=encoder_factory(a.encoder).eval().to(a.device)
        transform=enc.eval_transforms
        if dest.exists() or tmp.exists():
            raise FileExistsError("Choose a new output path or remove an incomplete .partial file.")
        ids=df.cell_id.astype(str).tolist()
        coords=df[["x","y"]].to_numpy()
        with h5py.File(tmp,"w") as f:
            f.attrs.update(encoder=a.encoder,fov_um=a.fov,crop_pixels=224,
                           slide_id=str(df.slide_id.iloc[0]),mpp_x=mx,mpp_y=my)
            f.create_dataset("cell_id",data=np.asarray(ids,dtype=object),dtype=h5py.string_dtype("utf-8"))
            f.create_dataset("coords",data=coords)
            ds=None
            with torch.inference_mode():
                for start in range(0,len(df),a.batch_size):
                    xy=coords[start:start+a.batch_size]
                    batch=torch.stack([transform(crop_cell(slide,x,y,mx,my,a.fov)) for x,y in xy]).to(a.device)
                    precision=getattr(enc,"precision",torch.float32)
                    use_amp=a.device.startswith("cuda") and precision in (torch.float16,torch.bfloat16)
                    with torch.autocast(device_type="cuda" if a.device.startswith("cuda") else "cpu",
                                        dtype=precision if use_amp else None,enabled=use_amp):
                        z=enc(batch)
                    if not isinstance(z,torch.Tensor) or z.ndim!=2 or z.shape[0]!=len(xy):
                        raise ValueError("Expected one global vector per cell; check encoder adapter.")
                    z=z.float().cpu().numpy()
                    if not np.isfinite(z).all():
                        raise ValueError("Nonfinite embedding")
                    if ds is None:
                        ds=f.create_dataset("features",shape=(len(df),z.shape[1]),dtype="f4",
                                            chunks=(min(1024,len(df)),z.shape[1]))
                    ds[start:start+len(xy)]=z
        tmp.replace(dest)
    finally:
        slide.close()

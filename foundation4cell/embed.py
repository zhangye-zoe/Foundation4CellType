"""Extract fixed-FOV cell-centered crops using TRIDENT patch encoders."""
from pathlib import Path
import json

import h5py
import numpy as np

from .io import open_slide, crop_cell, load_cells


def run(a):
    import torch
    from trident.patch_encoder_models import encoder_factory

    df = load_cells(a.cells)
    if df.empty or df.slide_id.nunique() != 1:
        raise ValueError("Supply nonempty cells from exactly one slide.")
    if a.batch_size < 1 or a.fov <= 0:
        raise ValueError("Invalid batch size or field of view.")

    meta_path = Path(a.cells).parent / "metadata.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    if meta.get("slide") and str(Path(a.slide).resolve()) != meta["slide"] and not a.allow_relocated_slide:
        raise ValueError("Slide path differs from segmentation metadata; use --allow-relocated-slide if verified.")

    slide, mx, my = open_slide(a.slide, a.mpp)
    dest = Path(a.out)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".partial")
    try:
        expected_mpp = [meta.get("mpp_x"), meta.get("mpp_y")]
        if all(v is not None for v in expected_mpp):
            if not np.allclose([mx, my], expected_mpp, rtol=1e-4, atol=1e-6):
                raise ValueError("Slide MPP differs from source metadata.")
        expected_dims = [meta.get("width"), meta.get("height")]
        if all(v is not None for v in expected_dims):
            if list(slide.dimensions) != [int(v) for v in expected_dims]:
                raise ValueError("Slide dimensions differ from source metadata.")

        coords = df[["x", "y"]].to_numpy(dtype=float)
        width, height = slide.dimensions
        if (
            (coords[:, 0] < 0).any() or (coords[:, 0] >= width).any()
            or (coords[:, 1] < 0).any() or (coords[:, 1] >= height).any()
        ):
            raise ValueError(
                "Cell coordinates fall outside the supplied WSI. "
                "Verify that HEST coordinates are full-resolution H&E pixels."
            )

        encoder = encoder_factory(a.encoder).eval().to(a.device)
        transform = encoder.eval_transforms
        if dest.exists() or tmp.exists():
            raise FileExistsError("Choose a new output path or remove an incomplete .partial file.")

        ids = df.cell_id.astype(str).tolist()
        with h5py.File(tmp, "w") as handle:
            handle.attrs.update(
                encoder=a.encoder,
                fov_um=a.fov,
                crop_pixels=224,
                slide_id=str(df.slide_id.iloc[0]),
                mpp_x=mx,
                mpp_y=my,
                coordinate_source=str(meta.get("coordinate_source", "cells.parquet")),
            )
            handle.create_dataset(
                "cell_id", data=np.asarray(ids, dtype=object),
                dtype=h5py.string_dtype("utf-8"),
            )
            handle.create_dataset("coords", data=coords)
            feature_ds = None
            with torch.inference_mode():
                for start in range(0, len(df), a.batch_size):
                    xy = coords[start:start + a.batch_size]
                    batch = torch.stack([
                        transform(crop_cell(slide, x, y, mx, my, a.fov))
                        for x, y in xy
                    ]).to(a.device)
                    precision = getattr(encoder, "precision", torch.float32)
                    use_amp = a.device.startswith("cuda") and precision in (torch.float16, torch.bfloat16)
                    with torch.autocast(
                        device_type="cuda" if a.device.startswith("cuda") else "cpu",
                        dtype=precision if use_amp else None,
                        enabled=use_amp,
                    ):
                        embedding = encoder(batch)
                    if not isinstance(embedding, torch.Tensor) or embedding.ndim != 2 or embedding.shape[0] != len(xy):
                        raise ValueError("Expected one global vector per cell; check the TRIDENT encoder adapter.")
                    embedding = embedding.float().cpu().numpy()
                    if not np.isfinite(embedding).all():
                        raise ValueError("Non-finite embedding encountered.")
                    if feature_ds is None:
                        feature_ds = handle.create_dataset(
                            "features",
                            shape=(len(df), embedding.shape[1]),
                            dtype="f4",
                            chunks=(min(1024, len(df)), embedding.shape[1]),
                        )
                    feature_ds[start:start + len(xy)] = embedding
        tmp.replace(dest)
    finally:
        slide.close()

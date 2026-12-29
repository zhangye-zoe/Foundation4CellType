"""Extract fixed-FOV cell-centered embeddings with resumable checkpoints."""
from pathlib import Path
import hashlib
import json
import os
import shutil
import time
import fcntl
from argparse import Namespace

import h5py
import numpy as np
from tqdm.auto import tqdm

from .io import open_slide, crop_cell, load_cells, resolve_slide_mpp


def _sha256_strings(values):
    digest = hashlib.sha256()
    for value in values:
        encoded = str(value).encode("utf-8")
        digest.update(len(encoded).to_bytes(8, "little"))
        digest.update(encoded)
    return digest.hexdigest()


def _atomic_write_json(path: Path, payload):
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    with tmp.open("w", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, sort_keys=True)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)
    try:
        fd = os.open(str(path.parent), os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except OSError:
        pass


def _atomic_save_npy(path: Path, array):
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    with tmp.open("wb") as stream:
        np.save(stream, np.asarray(array, dtype=np.float32), allow_pickle=False)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)
    try:
        fd = os.open(str(path.parent), os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except OSError:
        pass


def _chunk_name(start: int, end: int) -> str:
    return f"chunk_{start:09d}_{end:09d}.npy"


def _encoder_checkpoint_info(encoder_name):
    """Return a lightweight identity for a locally registered encoder checkpoint."""
    try:
        import trident
        registry_path = (
            Path(trident.__file__).resolve().parent
            / "patch_encoder_models"
            / "local_ckpts.json"
        )
        registry = json.loads(registry_path.read_text(encoding="utf-8"))
        value = registry.get(str(encoder_name))
        if isinstance(value, dict):
            value = value.get("path") or value.get("checkpoint")
        if value:
            checkpoint = Path(value).expanduser()
            if checkpoint.is_file():
                stat = checkpoint.stat()
                return {
                    "path": str(checkpoint.resolve()),
                    "size_bytes": int(stat.st_size),
                    "mtime_ns": int(stat.st_mtime_ns),
                }
    except (OSError, ValueError, TypeError, ImportError):
        pass
    return None


def _run_signature(df, slide_path, slide, mx, my, a, checkpoint_every, precision, checkpoint_info):
    stat = slide_path.stat()
    coords = np.ascontiguousarray(df[["x", "y"]].to_numpy(dtype="<f8"))
    payload = {
        "schema_version": 1,
        "pipeline_version": "calibrated_centers_prefetch_v2",
        "center_source": str(a.center_source),
        "mpp_source": str(a.mpp_source),
        "encoder_checkpoint": checkpoint_info,
        "slide_path": str(slide_path),
        "slide_size_bytes": int(stat.st_size),
        "slide_mtime_ns": int(stat.st_mtime_ns),
        "slide_dimensions": [int(v) for v in slide.dimensions],
        "mpp_x": float(mx),
        "mpp_y": float(my),
        "slide_id": str(df.slide_id.iloc[0]),
        "n_cells": int(len(df)),
        "cell_id_sha256": _sha256_strings(df.cell_id.astype(str).tolist()),
        "coordinates_sha256": hashlib.sha256(coords.tobytes(order="C")).hexdigest(),
        "encoder": str(a.encoder),
        "fov_um": float(a.fov),
        "crop_pixels": 224,
        "batch_size": int(a.batch_size),
        "checkpoint_every": int(checkpoint_every),
        "device_type": "cuda" if str(a.device).startswith("cuda") else "cpu",
        "precision": str(precision),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return payload, hashlib.sha256(encoded).hexdigest()


def _load_or_create_manifest(checkpoint_dir, signature_payload, signature):
    manifest_path = checkpoint_dir / "manifest.json"
    if manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise RuntimeError(
                f"Cannot read checkpoint manifest {manifest_path}; preserve the directory and inspect it."
            ) from exc
        if manifest.get("signature") != signature:
            raise ValueError(
                "Existing embedding checkpoints do not match the current inputs or settings "
                "(cell IDs/order, coordinates, WSI, encoder, FOV, batch size, or checkpoint interval). "
                f"Use a new --out path or deliberately remove {checkpoint_dir} to start over."
            )
        return manifest

    existing = list(checkpoint_dir.glob("chunk_*.npy"))
    if existing:
        raise RuntimeError(
            f"Checkpoint chunks exist but manifest.json is missing in {checkpoint_dir}. "
            "Do not delete them automatically; inspect or restore the manifest."
        )

    manifest = {
        "schema_version": 1,
        "signature": signature,
        "signature_payload": signature_payload,
        "feature_dim": None,
    }
    _atomic_write_json(manifest_path, manifest)
    return manifest


class CellCropDataset:
    """One lazily opened OpenSlide handle per spawned worker; no CUDA in workers."""
    def __init__(self, slide_path, coords, mx, my, fov, transform):
        self.slide_path = str(slide_path)
        self.coords = coords
        self.mx, self.my, self.fov = mx, my, fov
        self.transform = transform
        self.slide = None

    def __len__(self):
        return len(self.coords)

    def __getitem__(self, idx):
        if self.slide is None:
            self.slide, _, _ = open_slide(self.slide_path, 1.)
        x,y = self.coords[idx]
        return idx, self.transform(crop_cell(self.slide,x,y,self.mx,self.my,self.fov))

    def __getstate__(self):
        state = self.__dict__.copy()
        state["slide"] = None
        return state

    def close(self):
        if self.slide is not None:
            self.slide.close()
            self.slide = None


def run(a):
    # Serialize writers to the same output on filesystems supporting POSIX locks.
    dest = Path(a.out).expanduser()
    dest.parent.mkdir(parents=True, exist_ok=True)
    if a.qc_only:
        return _run(a)
    lock_path = dest.with_suffix(dest.suffix + ".lock")
    with lock_path.open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"Another process is writing {dest}") from exc
        return _run(a)


def _run(a):
    df = load_cells(a.cells)
    if df.empty or df.slide_id.nunique() != 1:
        raise ValueError("Supply nonempty cells from exactly one slide.")
    if a.batch_size < 1 or not np.isfinite(a.fov) or a.fov <= 0 or a.num_workers < 0 or a.prefetch_factor < 1:
        raise ValueError("Invalid batch size or field of view.")

    checkpoint_every = int(getattr(a, "checkpoint_every", 16))
    if checkpoint_every < 1:
        raise ValueError("--checkpoint-every must be >= 1.")

    meta_path = Path(a.cells).parent / "metadata.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    slide_path = Path(a.slide).expanduser().resolve()
    if meta.get("slide") and str(slide_path) != meta["slide"] and not a.allow_relocated_slide:
        raise ValueError("Slide path differs from segmentation metadata; use --allow-relocated-slide if verified.")

    dest = Path(a.out).expanduser()
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and not a.qc_only:
        raise FileExistsError(
            f"Completed embedding already exists: {dest}. Choose another --out path or move the existing file."
        )

    slide, _, _ = open_slide(slide_path, 1.)
    dataset = None
    try:
        sid = str(df.slide_id.iloc[0])
        mx,my,a.mpp_source = resolve_slide_mpp(slide,slide_path,sid,a.hest_root,a.mpp)
        a.center_source = str(meta.get("center_source",meta.get("coordinate_source","reference_coordinates")))
        if "center_source" in df and (df.center_source.nunique()!=1 or str(df.center_source.iloc[0])!=a.center_source):
            raise ValueError("Cell center source disagrees with manifest metadata.")
        print(f"[CALIBRATION] {sid} | MPP=({mx:.9f},{my:.9f}) | source={a.mpp_source}")
        print(f"[CROP] center={a.center_source} | FOV={a.fov} um | native crop={round(a.fov/mx)}x{round(a.fov/my)} pixels")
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

        if not a.skip_qc:
            from .crop_qc import run as run_qc
            root = Path(a.hest_root) if a.hest_root else slide_path.parent.parent
            xe = root/"xenium_seg"/f"{sid}_xenium_nucleus_seg.parquet"
            cv = root/"cellvit_seg"/f"{sid}_cellvit_seg.parquet"
            if not np.isclose(mx,my):
                raise ValueError("Automatic ROI QC requires isotropic MPP. Verify scale before using --skip-qc.")
            run_qc(Namespace(slide=str(slide_path),cells=a.cells,
                   out=a.qc_out or str(dest.parent/(dest.stem+".crop_qc")),
                   hest_root=a.hest_root,mpp=mx,fov=a.fov,embedding=None,
                   xenium_seg=str(xe) if xe.is_file() and meta.get("cell_ids_are_xenium_reference_ids") else None,
                   cellvit_seg=str(cv) if cv.is_file() and "cellvit_id" in df else None,
                   n_rois=a.qc_n_rois,roi_um=a.qc_roi_um,cells_per_roi=a.qc_cells_per_roi,
                   roi_center=None,seed=42))
        if a.qc_only:
            print("[QC ONLY] No encoder loaded and no embedding/checkpoint written.")
            return

        import torch
        from torch.utils.data import DataLoader
        from trident.patch_encoder_models import encoder_factory
        encoder = encoder_factory(a.encoder).eval().to(a.device)
        transform = encoder.eval_transforms
        precision = getattr(encoder, "precision", torch.float32)

        checkpoint_info = _encoder_checkpoint_info(a.encoder)
        signature_payload, signature = _run_signature(
            df, slide_path, slide, mx, my, a, checkpoint_every, precision, checkpoint_info
        )

        # Each checkpoint is an atomic .npy shard. If the process is killed
        # while writing one shard, only that unfinished shard is recomputed.
        checkpoint_dir = dest.parent / f"{dest.stem}.checkpoints"
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        for stale_tmp in checkpoint_dir.glob("*.tmp.*"):
            stale_tmp.unlink(missing_ok=True)

        manifest = _load_or_create_manifest(
            checkpoint_dir, signature_payload, signature
        )
        manifest_path = checkpoint_dir / "manifest.json"

        n_cells = len(df)
        chunk_cells = a.batch_size * checkpoint_every
        ranges = [
            (start, min(start + chunk_cells, n_cells))
            for start in range(0, n_cells, chunk_cells)
        ]
        expected_names = {_chunk_name(start, end) for start, end in ranges}
        existing_names = {p.name for p in checkpoint_dir.glob("chunk_*.npy")}
        unexpected = existing_names - expected_names
        if unexpected:
            raise RuntimeError(
                f"Unexpected checkpoint files in {checkpoint_dir}: {sorted(unexpected)[:5]}"
            )

        feature_dim = manifest.get("feature_dim")
        completed_cells = 0
        for start, end in ranges:
            shard_path = checkpoint_dir / _chunk_name(start, end)
            if not shard_path.exists():
                continue
            try:
                shard = np.load(shard_path, mmap_mode="r", allow_pickle=False)
            except Exception as exc:
                raise RuntimeError(
                    f"Checkpoint shard is unreadable: {shard_path}. "
                    "Preserve it for inspection; do not treat it as completed."
                ) from exc
            if shard.ndim != 2 or shard.shape[0] != end - start:
                raise RuntimeError(f"Checkpoint shard has an invalid shape: {shard_path} ({shard.shape})")
            if feature_dim is None:
                feature_dim = int(shard.shape[1])
            if shard.shape[1] != int(feature_dim):
                raise RuntimeError(f"Checkpoint feature dimension mismatch: {shard_path}")
            if not np.issubdtype(shard.dtype, np.floating):
                raise RuntimeError(f"Checkpoint shard is not floating point: {shard_path}")
            completed_cells += end - start
            del shard

        if manifest.get("feature_dim") != feature_dim and feature_dim is not None:
            manifest["feature_dim"] = int(feature_dim)
            _atomic_write_json(manifest_path, manifest)

        slide_id = str(df.slide_id.iloc[0])
        pending = [(start,end) for start,end in ranges
                   if not (checkpoint_dir/_chunk_name(start,end)).exists()]
        batches = [list(range(b,min(b+a.batch_size,end)))
                   for start,end in pending for b in range(start,end,a.batch_size)]
        dataset = CellCropDataset(slide_path,coords,mx,my,a.fov,transform)
        pin = str(a.device).startswith("cuda") and not a.no_pin_memory
        workers = a.num_workers
        # Containers often have a 64 MiB /dev/shm limit. Estimate using the
        # actual encoder transform output; this is a conservative guard, not
        # a guarantee about all PyTorch shared-memory allocations.
        if workers and batches and Path("/dev/shm").is_dir():
            _, example = dataset[batches[0][0]]
            dataset.close()
            batch_bytes = example.nelement()*example.element_size()*a.batch_size
            del example
            available = shutil.disk_usage("/dev/shm").free
            max_workers = max(0, int((available*.8/max(batch_bytes,1)-2)/a.prefetch_factor))
            if max_workers < workers:
                workers = max_workers
                print(f"[WARN] /dev/shm={available/2**20:.0f} MiB free; reducing workers from {a.num_workers} to {workers}. Increase container shared memory for parallel loading.")
        kwargs = dict(dataset=dataset,batch_sampler=batches,num_workers=workers,pin_memory=pin)
        if workers:
            kwargs.update(multiprocessing_context="spawn",prefetch_factor=a.prefetch_factor)
        loader = DataLoader(**kwargs)
        iterator = iter(loader) if batches else iter(())
        data_wait = infer_time = save_time = 0.
        newly_processed = 0
        print(f"[LOADER] workers={workers}, batch={a.batch_size}, pin_memory={pin}, pending={n_cells-completed_cells:,}")
        with tqdm(
            total=n_cells,
            initial=completed_cells,
            desc=f"{slide_id} | {a.encoder}",
            unit="cells",
            unit_scale=True,
            dynamic_ncols=True,
        ) as pbar:
            with torch.inference_mode():
                for start, end in pending:
                    shard_path = checkpoint_dir / _chunk_name(start, end)
                    pieces = []
                    for batch_start in range(start, end, a.batch_size):
                        batch_end = min(batch_start + a.batch_size, end)
                        t = time.perf_counter()
                        batch_ids, batch = next(iterator)
                        data_wait += time.perf_counter()-t
                        expected = np.arange(batch_start,batch_end)
                        if not np.array_equal(batch_ids.numpy(),expected):
                            raise RuntimeError("DataLoader changed crop order; refusing checkpoint write.")
                        t = time.perf_counter()
                        batch = batch.to(a.device, non_blocking=pin)

                        use_amp = (
                            str(a.device).startswith("cuda")
                            and precision in (torch.float16, torch.bfloat16)
                        )
                        with torch.autocast(
                            device_type="cuda" if str(a.device).startswith("cuda") else "cpu",
                            dtype=precision if use_amp else None,
                            enabled=use_amp,
                        ):
                            embedding = encoder(batch)

                        if (
                            not isinstance(embedding, torch.Tensor)
                            or embedding.ndim != 2
                            or embedding.shape[0] != batch_end-batch_start
                        ):
                            raise ValueError(
                                "Expected one global vector per cell; check the TRIDENT encoder adapter."
                            )
                        embedding = embedding.float().cpu().numpy()
                        infer_time += time.perf_counter()-t
                        if not np.isfinite(embedding).all():
                            raise ValueError("Non-finite embedding encountered.")
                        if feature_dim is None:
                            feature_dim = int(embedding.shape[1])
                            manifest["feature_dim"] = feature_dim
                            _atomic_write_json(manifest_path, manifest)
                        elif embedding.shape[1] != int(feature_dim):
                            raise ValueError(
                                f"Encoder feature dimension changed: expected {feature_dim}, "
                                f"received {embedding.shape[1]}."
                            )

                        pieces.append(embedding)
                        pbar.update(batch_end-batch_start)
                        newly_processed += batch_end-batch_start

                    shard_features = np.concatenate(pieces, axis=0)
                    t = time.perf_counter()
                    _atomic_save_npy(shard_path, shard_features)
                    save_time += time.perf_counter()-t
                    total = max(data_wait+infer_time+save_time,1e-9)
                    pbar.set_postfix_str(
                        f"saved {end:,} | wait {data_wait/total:.0%} | infer+copy {infer_time/total:.0%} | save {save_time/total:.0%}"
                    )
        del iterator, loader
        print(f"[TIMING] new={newly_processed:,}, loader_wait={data_wait:.2f}s, inference_transfer={infer_time:.2f}s, checkpoint_write={save_time:.2f}s")

        if feature_dim is None:
            raise RuntimeError("No embeddings were produced; no checkpoint shard contains features.")

        # Assemble the standard HDF5 output from durable checkpoint shards.
        # If assembly is interrupted, the shards remain and the next run only
        # repeats this merge step, not the model inference.
        tmp = dest.with_suffix(dest.suffix + ".partial")
        ids = df.cell_id.astype(str).tolist()
        with h5py.File(tmp, "w") as handle:
            handle.attrs.update(
                encoder=a.encoder,
                fov_um=a.fov,
                crop_pixels=224,
                slide_id=slide_id,
                mpp_x=mx,
                mpp_y=my,
                coordinate_source=str(meta.get("coordinate_source", "cells.parquet")),
                center_source=a.center_source,
                mpp_source=a.mpp_source,
                run_signature=signature,
                n_cells=n_cells,
                feature_dim=int(feature_dim),
                checkpoint_every=checkpoint_every,
                checkpoint_chunk_cells=chunk_cells,
                complete=False,
            )
            handle.create_dataset(
                "cell_id",
                data=np.asarray(ids, dtype=object),
                dtype=h5py.string_dtype("utf-8"),
            )
            handle.create_dataset("coords", data=coords)
            feature_ds = handle.create_dataset(
                "features",
                shape=(n_cells, int(feature_dim)),
                dtype="f4",
                chunks=(min(256, n_cells), int(feature_dim)),
            )

            for start, end in ranges:
                shard_path = checkpoint_dir / _chunk_name(start, end)
                shard = np.load(shard_path, mmap_mode="r", allow_pickle=False)
                if shard.shape != (end - start, int(feature_dim)):
                    raise RuntimeError(f"Invalid checkpoint shard during final assembly: {shard_path}")
                feature_ds[start:end] = shard
                feature_ds.flush()
                handle.flush()
                del shard

            handle.attrs["complete"] = True
            handle.flush()

        os.replace(tmp, dest)

        # The final HDF5 is now complete and atomically published. Checkpoints
        # are no longer needed; remove them to avoid keeping a second full copy.
        shutil.rmtree(checkpoint_dir, ignore_errors=True)
        print(f"Embedding completed: {dest}")
        print(f"Embedding shape: ({n_cells}, {feature_dim})")
    finally:
        if dataset is not None:
            dataset.close()
        slide.close()

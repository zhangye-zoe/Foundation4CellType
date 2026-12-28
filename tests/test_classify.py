import json
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pandas as pd

import foundation4cell.classify as classify


def test_linear_probe_uses_composite_cell_keys_and_writes_metrics(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    feature_files = []
    label_rows = []
    classes = ["A", "B", "C"]
    for slide in ["TENX191", "TENX192"]:
        features = []
        ids = []
        for split, n in [("train", 20), ("val", 5), ("test", 5)]:
            for label_index, label in enumerate(classes):
                for i in range(n):
                    # Intentionally reuse the same cell barcodes across slides.
                    cell_id = f"shared_barcode_{split}_{label}_{i}"
                    vector = np.zeros(6, dtype=np.float32)
                    vector[label_index] = 4.0
                    vector += rng.normal(0, 0.1, size=6).astype(np.float32)
                    features.append(vector)
                    ids.append(cell_id)
                    label_rows.append({
                        "slide_id": slide, "cell_id": cell_id, "organ": "Breast",
                        "split": split, "fine_label": label,
                        "coarse_label": "Immune" if label != "C" else "Stromal",
                    })
        path = tmp_path / f"{slide}.h5"
        with h5py.File(path, "w") as handle:
            handle.attrs["encoder"] = "test_encoder"
            handle.attrs["fov_um"] = 56.0
            handle.attrs["slide_id"] = slide
            handle.create_dataset("features", data=np.asarray(features, dtype=np.float32))
            handle.create_dataset(
                "cell_id", data=np.asarray(ids, dtype=object),
                dtype=h5py.string_dtype("utf-8"),
            )
        feature_files.append(str(path))

    labels_path = tmp_path / "labels.csv"
    pd.DataFrame(label_rows).to_csv(labels_path, index=False)

    # Keep this unit test independent of the optional parquet engine.
    def write_test_output(frame, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(path, index=False)

    monkeypatch.setattr(classify, "output", write_test_output)
    args = SimpleNamespace(
        features=feature_files, labels=str(labels_path), out=str(tmp_path / "result"),
        method="linear", seed=42, c_values=[0.1, 1.0, 10.0], k=20, alpha=0.0001,
    )
    classify.train(args)

    metrics = json.loads((tmp_path / "result" / "metrics.json").read_text())
    assert metrics["overall_equal_weighted"]["fine_ACC"] > 0.95
    assert (tmp_path / "result" / "model.joblib").exists()
    assert (tmp_path / "result" / "test_predictions.parquet").exists()
    assert (tmp_path / "result" / "per_organ_metrics.csv").exists()

"""Cell embedding clustering and supervised evaluation."""
from __future__ import annotations

import json
from pathlib import Path

import h5py
import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import MiniBatchKMeans
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import (
    accuracy_score, adjusted_rand_score, average_precision_score,
    balanced_accuracy_score, f1_score, normalized_mutual_info_score,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler


def load_features(paths):
    xs, ids, slides = [], [], []
    signature = None
    for path in paths:
        with h5py.File(path, "r") as handle:
            sig = (
                str(handle.attrs["encoder"]),
                float(handle.attrs["fov_um"]),
                int(handle["features"].shape[1]),
            )
            if signature is not None and signature != sig:
                raise ValueError("Inconsistent embedding model, FOV or feature dimension.")
            signature = sig
            features = handle["features"][:]
            cell_ids = handle["cell_id"].asstr()[:]
            slide_id = str(handle.attrs["slide_id"])
            if len(features) != len(cell_ids):
                raise ValueError(f"Feature/cell ID length mismatch in {path}.")
            xs.append(features)
            ids.extend(cell_ids.tolist())
            slides.extend([slide_id] * len(cell_ids))

    if not xs:
        raise ValueError("No feature files supplied.")
    x = np.concatenate(xs, axis=0)
    meta = pd.DataFrame({"slide_id": slides, "cell_id": ids})
    if meta.duplicated(["slide_id", "cell_id"]).any():
        duplicated = meta.loc[meta.duplicated(["slide_id", "cell_id"], keep=False)]
        raise ValueError(
            "Duplicate (slide_id, cell_id) pairs across feature files: "
            f"{duplicated.head().to_dict(orient='records')}"
        )
    if not np.isfinite(x).all():
        raise ValueError("Non-finite embeddings detected.")
    return x, meta, signature


def read_table(path):
    path = Path(path)
    if path.suffix.lower() in {".parquet", ".pq"}:
        return pd.read_parquet(path)
    return pd.read_csv(path)


def output(frame, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() in {".parquet", ".pq"}:
        frame.to_parquet(path, index=False)
    else:
        frame.to_csv(path, index=False)


def _join_labels(meta, labels):
    required = {
        "slide_id", "cell_id", "organ", "split", "fine_label", "coarse_label"
    }
    missing = required - set(labels.columns)
    if missing:
        raise ValueError(f"Label table is missing required columns: {sorted(missing)}")
    labels = labels.copy()
    labels["slide_id"] = labels["slide_id"].astype(str)
    labels["cell_id"] = labels["cell_id"].astype(str)
    if labels.duplicated(["slide_id", "cell_id"]).any():
        raise ValueError("Label table contains duplicate (slide_id, cell_id) pairs.")
    merged = meta.merge(
        labels[list(required)], on=["slide_id", "cell_id"],
        how="left", validate="one_to_one", sort=False,
    )
    missing_labels = merged["fine_label"].isna()
    if missing_labels.any():
        examples = merged.loc[missing_labels, ["slide_id", "cell_id"]].head(10)
        raise ValueError(
            f"{int(missing_labels.sum())} embedded cells have no reference label. "
            "Check slide_id/cell_id matching. Examples:\n"
            f"{examples.to_string(index=False)}"
        )
    if not set(merged["split"].unique()).issubset({"train", "val", "test"}):
        raise ValueError("Split values must be train, val or test.")
    return merged


def _macro_ap(y_true, probabilities, classes, supported_classes=None):
    """Macro AP over test-present classes supported by the fitted model."""
    class_to_col = {str(label): i for i, label in enumerate(classes)}
    test_classes = sorted(set(map(str, y_true)))
    available = set(class_to_col) if supported_classes is None else set(map(str, supported_classes))
    supported = [label for label in test_classes if label in class_to_col and label in available]
    unsupported = [label for label in test_classes if label not in supported]
    aps = []
    for label in supported:
        binary = (np.asarray(y_true, dtype=str) == label).astype(np.uint8)
        if binary.sum() == 0:
            continue
        aps.append(average_precision_score(binary, probabilities[:, class_to_col[label]]))
    return (float(np.mean(aps)) if aps else None, len(aps), unsupported)


def _classification_metrics(y_true, y_pred, probabilities, classes, include_partition=False,
                            supported_classes=None):
    y_true = np.asarray(y_true, dtype=str)
    y_pred = np.asarray(y_pred, dtype=str)
    active = sorted(set(y_true))
    ap, n_ap, unsupported = _macro_ap(
        y_true, probabilities, classes, supported_classes=supported_classes
    )
    metrics = {
        "ACC": float(accuracy_score(y_true, y_pred)),
        "mF1": float(f1_score(y_true, y_pred, labels=active, average="macro", zero_division=0)),
        "BACC": float(balanced_accuracy_score(y_true, y_pred)),
        "mAP": ap,
        "mAP_n_classes": int(n_ap),
        "n_test": int(len(y_true)),
        "n_classes_test": int(len(active)),
        "unsupported_test_classes": unsupported,
    }
    if include_partition:
        metrics["ARI"] = float(adjusted_rand_score(y_true, y_pred))
        metrics["NMI"] = float(normalized_mutual_info_score(y_true, y_pred))
    return metrics


def _aggregate_coarse_probabilities(fine_prob, fine_classes, fine_to_coarse, coarse_labels):
    coarse_classes = sorted(
        set(map(str, coarse_labels)) | set(map(str, fine_to_coarse.values()))
    )
    coarse_index = {label: i for i, label in enumerate(coarse_classes)}
    coarse_prob = np.zeros((fine_prob.shape[0], len(coarse_classes)), dtype=np.float64)
    for col, fine_label in enumerate(map(str, fine_classes)):
        root = fine_to_coarse.get(fine_label)
        if root is not None:
            coarse_prob[:, coarse_index[str(root)]] += fine_prob[:, col]
    return coarse_classes, coarse_prob


def _evaluate_by_organ(test, fine_prob, fine_classes, fine_to_coarse):
    fine_pred = np.asarray(fine_classes, dtype=str)[fine_prob.argmax(axis=1)]
    coarse_classes, coarse_prob = _aggregate_coarse_probabilities(
        fine_prob, fine_classes, fine_to_coarse, test["coarse_label"].astype(str)
    )
    coarse_pred = np.asarray(coarse_classes, dtype=str)[coarse_prob.argmax(axis=1)]
    coarse_supported = {
        str(fine_to_coarse[str(label)]) for label in fine_classes
        if str(label) in fine_to_coarse
    }

    predictions = test[[
        "slide_id", "cell_id", "organ", "split", "fine_label", "coarse_label"
    ]].copy()
    predictions["pred_fine"] = fine_pred
    predictions["pred_coarse"] = coarse_pred
    for index, label in enumerate(fine_classes):
        predictions[f"prob_fine::{label}"] = fine_prob[:, index]
    for index, label in enumerate(coarse_classes):
        predictions[f"prob_coarse::{label}"] = coarse_prob[:, index]

    rows = []
    for organ, indices in test.groupby("organ", sort=True).groups.items():
        positions = test.index.get_indexer(indices)
        y_fine = test.loc[indices, "fine_label"].astype(str).to_numpy()
        y_coarse = test.loc[indices, "coarse_label"].astype(str).to_numpy()
        fine_metrics = _classification_metrics(
            y_fine, fine_pred[positions], fine_prob[positions], fine_classes,
            include_partition=True,
        )
        coarse_metrics = _classification_metrics(
            y_coarse, coarse_pred[positions], coarse_prob[positions], coarse_classes,
            include_partition=False, supported_classes=coarse_supported,
        )
        row = {"organ": organ}
        row.update({f"fine_{key}": value for key, value in fine_metrics.items()})
        row.update({f"coarse_{key}": value for key, value in coarse_metrics.items()})
        rows.append(row)

    per_organ = pd.DataFrame(rows)
    numeric_metrics = [
        col for col in per_organ.columns
        if col != "organ" and pd.api.types.is_numeric_dtype(per_organ[col])
    ]
    overall = {"aggregation": "equal-weight mean across organs", "n_organs": int(len(per_organ))}
    for metric in numeric_metrics:
        values = pd.to_numeric(per_organ[metric], errors="coerce")
        overall[metric] = float(values.mean()) if values.notna().any() else None
    return predictions, per_organ, overall


def _make_estimator(method, seed, c=1.0, k=20, alpha=0.0001):
    if method == "linear":
        return StandardScaler(), LogisticRegression(
            C=float(c), solver="lbfgs", max_iter=5000, random_state=seed,
        )
    if method == "sgd":
        return StandardScaler(), SGDClassifier(
            loss="log_loss", class_weight="balanced", alpha=float(alpha),
            random_state=seed, max_iter=1000, tol=1e-4,
        )
    if method == "knn":
        return None, KNeighborsClassifier(
            n_neighbors=int(k), metric="cosine", weights="uniform", algorithm="brute",
        )
    raise ValueError(f"Unknown classifier method: {method}")


def _fit_predict(method, x_train, y_train, x_eval, seed, c=1.0, k=20, alpha=0.0001):
    scaler, estimator = _make_estimator(method, seed, c=c, k=k, alpha=alpha)
    if method == "knn":
        estimator.set_params(n_neighbors=min(int(k), len(y_train)))
        estimator.fit(x_train, y_train)
        return scaler, estimator, estimator.predict_proba(x_eval)
    x_train_fit = scaler.fit_transform(x_train)
    x_eval_fit = scaler.transform(x_eval)
    estimator.fit(x_train_fit, y_train)
    return scaler, estimator, estimator.predict_proba(x_eval_fit)


def _select_linear_c(x_train, y_train, x_val, y_val, c_values, seed):
    if len(x_val) == 0:
        return float(c_values[0]), []
    trials = []
    best_c, best_score = float(c_values[0]), -np.inf
    for c in c_values:
        scaler, estimator, probabilities = _fit_predict(
            "linear", x_train, y_train, x_val, seed, c=float(c)
        )
        classes = estimator.classes_.astype(str)
        prediction = classes[probabilities.argmax(axis=1)]
        score = f1_score(
            np.asarray(y_val, dtype=str), prediction,
            labels=sorted(set(map(str, y_val))), average="macro", zero_division=0,
        )
        trials.append({"C": float(c), "validation_mF1": float(score)})
        if score > best_score:
            best_c, best_score = float(c), float(score)
    return best_c, trials


def train(a):
    x, meta, signature = load_features(a.features)
    labels = read_table(a.labels)
    df = _join_labels(meta, labels)

    train_mask = df["split"].eq("train").to_numpy()
    val_mask = df["split"].eq("val").to_numpy()
    test_mask = df["split"].eq("test").to_numpy()
    if not train_mask.any() or not test_mask.any():
        raise ValueError("Need non-empty train and test splits.")
    if not val_mask.any():
        raise ValueError("Validation split is empty; regenerate the reference split.")

    y = df["fine_label"].astype(str).to_numpy()
    if len(set(y[train_mask])) < 2:
        raise ValueError("Training partition contains fewer than two fine classes.")
    if a.method == "linear":
        best_c, trials = _select_linear_c(
            x[train_mask], y[train_mask], x[val_mask], y[val_mask],
            a.c_values, a.seed,
        )
    else:
        best_c, trials = None, []

    fit_mask = train_mask | val_mask
    fit_x, fit_y = x[fit_mask], y[fit_mask]
    if a.method == "knn":
        selected_k = min(a.k, len(fit_y))
    else:
        selected_k = a.k

    scaler, estimator = _make_estimator(
        a.method, a.seed, c=best_c or 1.0, k=selected_k, alpha=a.alpha
    )
    if scaler is None:
        estimator.fit(fit_x, fit_y)
    else:
        estimator.fit(scaler.fit_transform(fit_x), fit_y)

    test = df.loc[test_mask].reset_index(drop=True)
    test_x = x[test_mask]
    model_input = test_x if scaler is None else scaler.transform(test_x)
    fine_prob = estimator.predict_proba(model_input)
    fine_classes = estimator.classes_.astype(str)

    mapping_rows = labels[["fine_label", "coarse_label"]].drop_duplicates()
    if mapping_rows["fine_label"].duplicated().any():
        raise ValueError("A fine label maps to multiple coarse labels in the reference table.")
    fine_to_coarse = dict(zip(
        mapping_rows["fine_label"].astype(str), mapping_rows["coarse_label"].astype(str)
    ))

    predictions, per_organ, overall = _evaluate_by_organ(
        test, fine_prob, fine_classes, fine_to_coarse
    )
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    output(predictions, out / "test_predictions.parquet")
    output(per_organ, out / "per_organ_metrics.csv")
    (out / "metrics.json").write_text(json.dumps({
        "method": a.method,
        "embedding_signature": {
            "encoder": signature[0], "fov_um": signature[1], "dimension": signature[2],
        },
        "selected_C": best_c,
        "selected_k": selected_k if a.method == "knn" else None,
        "validation_trials": trials,
        "overall_equal_weighted": overall,
        "split_policy": "per-slide spatial test stripe; stratified validation within remaining cells",
        "fine_label_definition": "Mutually exclusive observed taxonomy leaves; directly annotated parent labels with observed descendants use an unresolved suffix.",
        "coarse_label_definition": "Root ancestor in the supplied breast taxonomy.",
        "metrics_note": (
            "mAP is macro-averaged over test-present classes for which the fitted model has a probability column. "
            "Classes absent from training are listed as unsupported; ACC/mF1/BACC still count them as errors."
        ),
    }, indent=2))
    joblib.dump({
        "method": a.method,
        "scaler": scaler,
        "estimator": estimator,
        "signature": signature,
        "fine_to_coarse": fine_to_coarse,
        "fine_classes": fine_classes.tolist(),
    }, out / "model.joblib")
    print(json.dumps(overall, indent=2))


def predict(a):
    x, meta, signature = load_features(a.features)
    model = joblib.load(a.model)
    if model["signature"] != signature:
        raise ValueError("Embedding signature differs from the trained classifier.")
    estimator = model["estimator"]
    scaler = model["scaler"]
    model_input = x if scaler is None else scaler.transform(x)
    probabilities = estimator.predict_proba(model_input)
    fine_classes = estimator.classes_.astype(str)
    fine_pred = fine_classes[probabilities.argmax(axis=1)]

    fine_to_coarse = model["fine_to_coarse"]
    coarse_classes, coarse_prob = _aggregate_coarse_probabilities(
        probabilities, fine_classes, fine_to_coarse,
        [fine_to_coarse.get(label, "Unknown") for label in fine_classes],
    )
    coarse_pred = np.asarray(coarse_classes, dtype=str)[coarse_prob.argmax(axis=1)]

    result = meta.copy()
    result["pred_fine"] = fine_pred
    result["pred_coarse"] = coarse_pred
    for index, label in enumerate(fine_classes):
        result[f"prob_fine::{label}"] = probabilities[:, index]
    for index, label in enumerate(coarse_classes):
        result[f"prob_coarse::{label}"] = coarse_prob[:, index]
    output(result, a.out)


def cluster(a):
    x, meta, signature = load_features(a.features)
    labels = None
    if a.labels:
        labels = _join_labels(meta, read_table(a.labels))
        fit_mask = labels["split"].isin(["train", "val"]).to_numpy()
        k = int(a.k) if a.k is not None else int(
            labels.loc[fit_mask, "fine_label"].nunique()
        )
        eval_mask = labels["split"].eq("test").to_numpy()
        if not fit_mask.any() or not eval_mask.any():
            raise ValueError("Clustering evaluation requires non-empty train/val and test splits.")
    elif a.k is not None:
        k = int(a.k)
        fit_mask = np.ones(len(meta), dtype=bool)
        eval_mask = np.ones(len(meta), dtype=bool)
    else:
        raise ValueError("Supply --k or --labels (to infer k from fine-label count).")

    if not 2 <= k <= int(fit_mask.sum()):
        raise ValueError("Invalid cluster count for the selected fitting partition.")

    scaler = StandardScaler()
    x_fit = scaler.fit_transform(x[fit_mask])
    estimator = MiniBatchKMeans(
        n_clusters=k, batch_size=4096, n_init=3, random_state=a.seed,
    )
    estimator.fit(x_fit)
    cluster_ids = estimator.predict(scaler.transform(x))
    result = meta.copy()
    result["cluster_id"] = cluster_ids

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    output(result, out / "clusters.parquet")
    joblib.dump({"scaler": scaler, "estimator": estimator, "signature": signature},
                out / "kmeans.joblib")

    if labels is not None:
        evaluated = result.merge(
            labels[["slide_id", "cell_id", "organ", "split", "fine_label", "coarse_label"]],
            on=["slide_id", "cell_id"], how="inner", validate="one_to_one",
        )
        evaluated = evaluated.loc[evaluated.split.eq("test")]
        rows = []
        for organ, group in evaluated.groupby("organ", sort=True):
            rows.append({
                "organ": organ,
                "n_test_cells": int(len(group)),
                "ARI_fine": float(adjusted_rand_score(group.fine_label, group.cluster_id)),
                "NMI_fine": float(normalized_mutual_info_score(group.fine_label, group.cluster_id)),
                "ARI_coarse": float(adjusted_rand_score(group.coarse_label, group.cluster_id)),
                "NMI_coarse": float(normalized_mutual_info_score(group.coarse_label, group.cluster_id)),
            })
        per_organ = pd.DataFrame(rows)
        output(per_organ, out / "per_organ_clustering_metrics.csv")
        metric_columns = [
            col for col in per_organ.columns
            if col != "organ" and pd.api.types.is_numeric_dtype(per_organ[col])
        ]
        overall = {
            col: float(per_organ[col].mean())
            for col in metric_columns if per_organ[col].notna().any()
        }
        (out / "clustering_metrics.json").write_text(json.dumps({
            "k": k,
            "fit_partition": "train+validation",
            "evaluation_partition": "test",
            "aggregation": "equal-weight mean across organs",
            "overall": overall,
            "per_organ": rows,
            "note": "Cluster IDs are anonymous and are not interpreted as biological cell types.",
        }, indent=2))
        print(json.dumps(overall, indent=2))


"""Resumable TabPFN runs on PTB-XL (Phase 3.3).

Task (decision #20): multi-label superclasses as 5 binary problems. For each
(feature set, superclass, seed) one TabPFN is fitted on the training folds 1-8 and
predicts probabilities for the validation fold 9 and the test fold 10. Nothing else is
fitted. Seeds 0-4 only change TabPFN's random_state (decisions #25, #26).

A feature set is one feature file stem (`c22_100hz`) or several joined with '+'
(`c22_100hz+nk_100hz`): the columns are concatenated, rows aligned by ecg_id.

Each finished unit writes, atomically, a JSON with metrics and timings and an .npz
with the probabilities, so macro AUC and bootstrap intervals (3.4) are computed later
from the saved predictions without re-running TabPFN.
"""

import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Iterable

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score

from .ptbxl import SUPERCLASSES, split_of
from .ptbxl_features import load_features
from .runner import is_done, write_json_atomic

N_SEEDS = 5  # decision #25
EVAL_SPLITS = ("val", "test")


# ------------------------------------------------------------------ labels (light file)

def labels_file(cache_dir: str | Path) -> Path:
    return Path(cache_dir) / "ptbxl_labels.npz"


def save_labels(path: str | Path, data: dict) -> None:
    """Labels, folds and patients from a load_cache() dict, without the signals (for Colab)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.npz")
    labels = data["labels"]
    np.savez(tmp, ecg_id=labels.index.to_numpy(), labels=labels.to_numpy(np.int8),
             superclasses=np.asarray(labels.columns, dtype=str),
             strat_fold=data["strat_fold"].to_numpy(), patient_id=data["patient_id"].to_numpy())
    os.replace(tmp, path)


def load_labels(path: str | Path) -> pd.DataFrame:
    """DataFrame by ecg_id: one 0/1 column per superclass, plus strat_fold, patient_id, split."""
    with np.load(path, allow_pickle=False) as data:
        index = pd.Index(data["ecg_id"], name="ecg_id")
        frame = pd.DataFrame(data["labels"], index=index, columns=[str(c) for c in data["superclasses"]])
        frame["strat_fold"] = data["strat_fold"]
        frame["patient_id"] = data["patient_id"]
    frame["split"] = split_of(frame["strat_fold"])
    return frame


# ------------------------------------------------------------------ feature sets

def load_feature_set(features_dir: str | Path, feature_set: str, ecg_id) -> tuple[np.ndarray, list[str]]:
    """Columns of every file in `feature_set` ('a+b'), rows in the order of `ecg_id`."""
    blocks, names = [], []
    for stem in feature_set.split("+"):
        F, ids, columns = load_features(Path(features_dir) / f"{stem}.npz")
        if not np.array_equal(ids, ecg_id):
            order = pd.Index(ids).get_indexer(ecg_id)
            if (order < 0).any():
                raise ValueError(f"{stem}: {int((order < 0).sum())} records missing")
            F = F[order]
        blocks.append(np.asarray(F, dtype=np.float32))
        names += [f"{stem}:{c}" for c in (columns or range(F.shape[1]))]
    return np.concatenate(blocks, axis=1), names


# ------------------------------------------------------------------ metrics

def binary_metrics(y_true, prob, threshold: float = 0.5) -> dict:
    """AUC from the probability of class 1; the rest at the given threshold."""
    y_true = np.asarray(y_true)
    y_pred = (np.asarray(prob) >= threshold).astype(int)
    return {
        "auc": roc_auc_score(y_true, prob),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
    }


def positive_proba(classifier, X) -> np.ndarray:
    proba = classifier.predict_proba(X)
    classes = list(getattr(classifier, "classes_", [0, 1]))
    return np.asarray(proba)[:, classes.index(1)]


# ------------------------------------------------------------------ units

def unit_paths(results_dir: str | Path, feature_set: str, superclass: str, seed: int) -> tuple[Path, Path]:
    base = Path(results_dir) / feature_set / superclass / f"seed_{seed}"
    return base.with_suffix(".json"), base.with_suffix(".npz")


def run_feature_set(
    feature_set: str,
    superclasses: Iterable[str],
    seeds: Iterable[int],
    *,
    labels: pd.DataFrame,
    features_dir: str | Path,
    results_dir: str | Path,
    make_classifier: Callable[[int], object],
    env: dict | None = None,
    log: Callable[[str], None] = print,
) -> int:
    """Runs the pending (superclass, seed) units of one feature set. Returns how many ran."""
    pending = [(c, s) for c in superclasses for s in seeds
               if not is_done(unit_paths(results_dir, feature_set, c, s)[0])]
    if not pending:
        return 0
    start = time.time()
    X, _ = load_feature_set(features_dir, feature_set, labels.index.to_numpy())
    load_s = time.time() - start
    split = labels["split"].to_numpy()
    train = split == "train"
    evaluate = {name: split == name for name in EVAL_SPLITS}
    log(f"  {feature_set}: X {X.shape}, train {train.sum()}, loaded in {load_s:.0f}s")

    ran = 0
    for superclass, seed in pending:
        # Another session may have finished this unit since `pending` was built.
        if is_done(unit_paths(results_dir, feature_set, superclass, seed)[0]):
            log(f"  {feature_set} {superclass} seed {seed}: done by another session, skipping")
            continue
        ran += 1
        y = labels[superclass].to_numpy()
        _reset_peak_memory()
        classifier = make_classifier(seed)
        t0 = time.time()
        classifier.fit(X[train], y[train])
        fit_s = time.time() - t0
        t0 = time.time()
        probs = {name: positive_proba(classifier, X[mask]) for name, mask in evaluate.items()}
        predict_s = time.time() - t0

        record = {"feature_set": feature_set, "superclass": superclass, "seed": seed,
                  "n_train": int(train.sum()), "n_features": int(X.shape[1]),
                  "train_prevalence": float(y[train].mean())}
        for name, mask in evaluate.items():
            record.update({f"{name}_{k}": v for k, v in binary_metrics(y[mask], probs[name]).items()})
            record[f"n_{name}"] = int(mask.sum())
        record.update({"fit_s": round(fit_s, 3), "predict_s": round(predict_s, 3),
                       "peak_gpu_gb": _peak_memory_gb(),
                       "finished_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), **(env or {})})

        json_path, npz_path = unit_paths(results_dir, feature_set, superclass, seed)
        npz_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = npz_path.with_name(npz_path.stem + ".tmp.npz")
        np.savez(tmp, **{f"{name}_ecg_id": labels.index.to_numpy()[mask] for name, mask in evaluate.items()},
                 **{f"{name}_prob": probs[name] for name in EVAL_SPLITS})
        os.replace(tmp, npz_path)
        write_json_atomic(json_path, record)  # last: the JSON marks the unit as done
        log(f"  {feature_set} {superclass} seed {seed}: test AUC {record['test_auc']:.4f} "
            f"val AUC {record['val_auc']:.4f} ({fit_s + predict_s:.0f}s, GPU {record['peak_gpu_gb']} GB)")
    return ran


def collect_ptbxl_results(results_dir: str | Path) -> pd.DataFrame:
    import json

    records = [json.loads(p.read_text()) for p in sorted(Path(results_dir).glob("*/*/seed_*.json"))]
    return pd.DataFrame(records)


def _reset_peak_memory() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
    except ImportError:
        pass


def _peak_memory_gb():
    try:
        import torch

        if torch.cuda.is_available():
            return round(torch.cuda.max_memory_allocated() / 1e9, 2)
    except ImportError:
        pass
    return None


__all__ = ["SUPERCLASSES", "N_SEEDS", "run_feature_set", "load_labels", "save_labels", "labels_file",
           "load_feature_set", "binary_metrics", "unit_paths", "collect_ptbxl_results"]

"""Analysis of the PTB-XL TabPFN runs (Phase 3.4), from the saved test probabilities.

Main metric (decision #20): macro AUC on fold 10 = mean of the 5 superclass AUCs. For a
feature set it is averaged over the 5 TabPFN seeds (#25).

Uncertainty (decision #31): paired bootstrap over the records of fold 10. Every feature set
is evaluated on the *same* resampled records, so the difference between two feature sets
gets its own interval and a two-sided p-value (share of resamples on the other side of 0,
doubled). Within a resample, the seed-averaged macro AUC is computed exactly as above.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from .ptbxl import SUPERCLASSES
from .ptbxl_runner import collect_ptbxl_results, unit_paths

N_BOOTSTRAP = 1000  # decision #31


def auc(y_true, score) -> float:
    """ROC AUC via the Mann-Whitney rank sum (ties get average ranks), = sklearn's roc_auc_score."""
    y_true = np.asarray(y_true, dtype=bool)
    n_pos = int(y_true.sum())
    n_neg = len(y_true) - n_pos
    if n_pos == 0 or n_neg == 0:
        return np.nan
    ranks = rankdata(score)
    return (ranks[y_true].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def load_test_predictions(results_dir: str | Path, labels: pd.DataFrame):
    """(probabilities, y, ecg_id): probs[feature_set] has shape (n_seeds, n_classes, n_test)."""
    table = collect_ptbxl_results(results_dir)
    test_ids = labels.index[labels["split"] == "test"].to_numpy()
    seeds = sorted(table["seed"].unique())
    probs = {}
    for feature_set in sorted(table["feature_set"].unique()):
        P = np.full((len(seeds), len(SUPERCLASSES), len(test_ids)), np.nan)
        for i, seed in enumerate(seeds):
            for j, superclass in enumerate(SUPERCLASSES):
                _, npz = unit_paths(results_dir, feature_set, superclass, seed)
                with np.load(npz) as data:
                    order = pd.Index(data["test_ecg_id"]).get_indexer(test_ids)
                    if (order < 0).any():
                        raise ValueError(f"{npz}: test records missing")
                    P[i, j] = data["test_prob"][order]
        if np.isnan(P).any():
            raise ValueError(f"{feature_set}: incomplete predictions")
        probs[feature_set] = P
    y = labels.loc[test_ids, list(SUPERCLASSES)].to_numpy().T  # (n_classes, n_test)
    return probs, y, test_ids


def macro_auc(P, y, idx=None) -> np.ndarray:
    """Macro AUC per seed: P (n_seeds, n_classes, n), y (n_classes, n) -> (n_seeds,)."""
    if idx is not None:
        P, y = P[..., idx], y[:, idx]
    return np.array([[auc(y[c], P[s, c]) for c in range(len(y))] for s in range(len(P))]).mean(axis=1)


def bootstrap_macro_auc(probs: dict, y, n_bootstrap: int = N_BOOTSTRAP, seed: int = 0) -> pd.DataFrame:
    """Seed-averaged macro AUC of every feature set on the same resampled test records.

    Returns a (n_bootstrap x feature sets) table.
    """
    rng = np.random.default_rng(seed)
    n = y.shape[1]
    rows = []
    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, n)
        rows.append({fs: macro_auc(P, y, idx).mean() for fs, P in probs.items()})
    return pd.DataFrame(rows)


def interval(values, level: float = 0.95) -> tuple[float, float]:
    tail = (1 - level) / 2 * 100
    return tuple(np.percentile(values, [tail, 100 - tail]))


def paired_difference(boot: pd.DataFrame, a: str, b: str, point: float) -> dict:
    """a - b: point difference, 95% percentile interval and two-sided bootstrap p-value."""
    diff = boot[a] - boot[b]
    low, high = interval(diff)
    p = 2 * min((diff <= 0).mean(), (diff >= 0).mean())
    return {"a": a, "b": b, "diff": point, "ci_low": low, "ci_high": high, "p_value": min(1.0, p)}

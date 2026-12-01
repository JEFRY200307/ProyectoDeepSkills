"""Generic feature extractors on PTB-XL with strict train/test separation (Phase 3.1).

Same extractors and settings as Phase 2 (features.py), on the 12 leads as channels:
- catch22: 22 features per lead, nothing fitted.
- tsfresh: EfficientFCParameters per lead, extracted per record (nothing fitted), then
  imputed with the column max/min/median of the *training rows only* (decision #24).
  tsfresh's `impute` computes those statistics on whatever it is given; here they are
  computed once on train with the same tsfresh helpers and applied to every split.
- MultiROCKET: fitted on the training rows only, then transforms every row.
"""

import os
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from .features import (
    N_JOBS_DEFAULT,
    chunk_bounds,
    chunk_path,
    extract_catch22,
    extract_tsfresh_raw,
    load_chunks,
    save_chunk,
)

GENERIC_EXTRACTORS = ("c22", "tsfresh", "multirocket")


def extract_tsfresh_raw_chunked(X, parts_dir: str | Path, chunk_size: int = 1000,
                                n_jobs: int = N_JOBS_DEFAULT, fc_parameters=None,
                                log: Callable[[str], None] = print) -> pd.DataFrame:
    """Raw (not imputed) tsfresh features of all rows, extracted in row blocks saved to disk.

    The long format of 21 388 records x 12 leads x 1000 samples does not fit in a laptop's
    RAM at once. Every feature is computed per series, so blocks give the same table
    (decision #19); finished blocks are skipped, so the call can resume after a stop.
    """
    n_chunks = max(1, -(-len(X) // chunk_size))
    for chunk, (start, end) in enumerate(chunk_bounds(len(X), n_chunks)):
        path = chunk_path(parts_dir, chunk, n_chunks)
        if path.exists():
            continue
        log(f"  tsfresh block {chunk + 1}/{n_chunks}: rows {start}-{end}")
        save_chunk(path, extract_tsfresh_raw(X[start:end], n_jobs=n_jobs, fc_parameters=fc_parameters))
    return load_chunks(parts_dir, n_chunks)


def feature_file(features_dir: str | Path, extractor: str, sampling_rate: int) -> Path:
    return Path(features_dir) / f"{extractor}_{sampling_rate}hz.npz"


def save_features(path: str | Path, F, ecg_id, columns=None) -> None:
    """Atomic write of a feature matrix with the ecg_id of each row (and column names if any)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.npz")
    names = np.asarray([] if columns is None else list(columns), dtype=str)
    np.savez(tmp, F=F, ecg_id=np.asarray(ecg_id), columns=names)
    os.replace(tmp, path)


def load_features(path: str | Path):
    """Returns (F, ecg_id, column names or None)."""
    with np.load(path, allow_pickle=False) as data:
        columns = list(data["columns"]) or None
        return data["F"], data["ecg_id"], columns


def impute_with_train(raw: pd.DataFrame, train_mask) -> np.ndarray:
    """tsfresh imputation (-inf -> min, +inf -> max, NaN -> median; all-NaN -> 0) with the
    statistics of the training rows only, applied to all rows.

    For the training rows this is exactly tsfresh's `impute` (dataframe_functions.py:49-77).
    """
    from tsfresh.utilities.dataframe_functions import get_range_values_per_column, impute_dataframe_range

    train_mask = np.asarray(train_mask, dtype=bool)
    if not train_mask.any():
        raise ValueError("No training rows to fit the imputation on")
    col_to_max, col_to_min, col_to_median = get_range_values_per_column(raw[train_mask])
    imputed = impute_dataframe_range(raw.copy(), col_to_max, col_to_min, col_to_median)
    return imputed.to_numpy(dtype=np.float64)


def extract_multirocket_fit_train(X, train_mask, random_state: int, n_jobs: int = N_JOBS_DEFAULT,
                                  batch_size: int = 2000) -> np.ndarray:
    """MultiROCKET fitted on X[train_mask]; all rows transformed in batches (memory)."""
    from aeon.transformations.collection.convolution_based import MultiRocket

    train_mask = np.asarray(train_mask, dtype=bool)
    transformer = MultiRocket(random_state=random_state, n_jobs=n_jobs)
    transformer.fit(X[train_mask])
    parts = [np.asarray(transformer.transform(X[i:i + batch_size]), dtype=np.float32)
             for i in range(0, len(X), batch_size)]
    return np.concatenate(parts)


def generic_features(X, train_mask, extractor: str, *, random_state: int = 0,
                     n_jobs: int = N_JOBS_DEFAULT, fc_parameters=None) -> np.ndarray:
    """Feature matrix for every row of X (n_records, 12, T), fitted on the training rows only.

    `fc_parameters` only exists so tests can use a cheaper tsfresh profile.
    """
    if extractor == "c22":
        return extract_catch22(X)
    if extractor == "tsfresh":
        raw = extract_tsfresh_raw(X, n_jobs=n_jobs, fc_parameters=fc_parameters)
        return impute_with_train(raw, train_mask)
    if extractor == "multirocket":
        return extract_multirocket_fit_train(X, train_mask, random_state=random_state, n_jobs=n_jobs)
    raise ValueError(f"Unknown extractor {extractor!r}; expected one of {GENERIC_EXTRACTORS}")

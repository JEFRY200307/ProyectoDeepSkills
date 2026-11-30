"""PTB-XL 1.0.3 loading, diagnostic superclass labels and official folds (Phase 3).

Decisions #20-#23 in docs/supuestos.md:
- Multi-label task over the 5 diagnostic superclasses.
- Official folds: 1-8 train, 9 validation (inspection only), 10 test. PTB-XL assigns
  all records of a patient to the same fold; `shared_patients` checks it.
- Raw signal in mV, no normalization. Leads in (n_records, 12, n_timepoints) layout,
  the one aeon and the Phase 2 extractors use.

The superclass rule is the one in example_physionet.py:25-33, shipped with PTB-XL 1.0.3
(checked 29 nov 2026): every code in `scp_codes` whose statement has diagnostic == 1
contributes its `diagnostic_class`, whatever its likelihood, without duplicates. Records
with no superclass are dropped by the caller. Unlike that example (folds 1-9 for
training, lines 39-42), fold 9 is kept apart for validation (decision #20).
"""

import ast
import os
import time
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

SUPERCLASSES = ("NORM", "MI", "STTC", "CD", "HYP")
TRAIN_FOLDS = tuple(range(1, 9))
VAL_FOLD = 9
TEST_FOLD = 10
LEADS = ("I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6")


def load_metadata(root: str | Path) -> pd.DataFrame:
    """ptbxl_database.csv indexed by ecg_id, with scp_codes parsed into dicts."""
    meta = pd.read_csv(Path(root) / "ptbxl_database.csv", index_col="ecg_id")
    meta["scp_codes"] = meta["scp_codes"].apply(ast.literal_eval)
    meta["patient_id"] = meta["patient_id"].astype(int)
    meta["strat_fold"] = meta["strat_fold"].astype(int)
    return meta


def load_diagnostic_statements(root: str | Path) -> pd.DataFrame:
    """scp_statements.csv restricted to diagnostic statements (diagnostic == 1)."""
    statements = pd.read_csv(Path(root) / "scp_statements.csv", index_col=0)
    return statements[statements["diagnostic"] == 1]


def superclasses_of(scp_codes: dict, statements: pd.DataFrame) -> list[str]:
    """Diagnostic superclasses of one record (example_physionet.py, aggregate_diagnostic)."""
    found = {statements.loc[code, "diagnostic_class"] for code in scp_codes if code in statements.index}
    return sorted(found)


def label_matrix(meta: pd.DataFrame, statements: pd.DataFrame) -> pd.DataFrame:
    """Multi-hot labels (n_records x 5 superclasses), int8, indexed like `meta`."""
    labels = pd.DataFrame(0, index=meta.index, columns=list(SUPERCLASSES), dtype=np.int8)
    for ecg_id, codes in meta["scp_codes"].items():
        for superclass in superclasses_of(codes, statements):
            if superclass not in SUPERCLASSES:
                raise ValueError(f"Unexpected superclass {superclass!r} in record {ecg_id}")
            labels.loc[ecg_id, superclass] = 1
    return labels


def split_of(folds: pd.Series) -> pd.Series:
    """'train' for folds 1-8, 'val' for 9, 'test' for 10."""
    split = pd.Series("train", index=folds.index)
    split[folds == VAL_FOLD] = "val"
    split[folds == TEST_FOLD] = "test"
    unknown = ~folds.isin(TRAIN_FOLDS + (VAL_FOLD, TEST_FOLD))
    if unknown.any():
        raise ValueError(f"Unknown strat_fold values: {sorted(folds[unknown].unique())}")
    return split


def shared_patients(patient_id: pd.Series, split: pd.Series) -> set[int]:
    """Patients whose records fall in more than one of train/val/test (must be empty)."""
    n_splits = pd.DataFrame({"patient": patient_id, "split": split}).groupby("patient")["split"].nunique()
    return set(n_splits[n_splits > 1].index)


def label_summary(labels: pd.DataFrame, patient_id: pd.Series, split: pd.Series) -> pd.DataFrame:
    """Records, patients, positives per superclass and multi-label records, per split and overall."""
    rows = []
    for name in ("train", "val", "test", "all"):
        mask = np.ones(len(split), dtype=bool) if name == "all" else (split == name).to_numpy()
        subset = labels[mask]
        rows.append({"split": name, "records": len(subset), "patients": patient_id[mask].nunique(),
                     **{c: int(subset[c].sum()) for c in SUPERCLASSES},
                     "multi_label": int((subset.sum(axis=1) > 1).sum())})
    return pd.DataFrame(rows)


def load_signals(root: str | Path, meta: pd.DataFrame, sampling_rate: int,
                 log: Callable[[str], None] = print, every: int = 2000):
    """All records as float32 (n_records, 12, n_timepoints) in mV, in `meta` order.

    Returns the array and the lead names read from the headers (checked to be the same
    for every record).
    """
    import wfdb

    column = {100: "filename_lr", 500: "filename_hr"}[sampling_rate]
    signals, leads = None, None
    start = time.time()
    for i, filename in enumerate(meta[column]):
        signal, fields = wfdb.rdsamp(str(Path(root) / filename))
        if fields["fs"] != sampling_rate:
            raise ValueError(f"{filename}: fs={fields['fs']}, expected {sampling_rate}")
        names = tuple(name.upper() for name in fields["sig_name"])
        if leads is None:
            leads = names
            signals = np.empty((len(meta), len(leads), signal.shape[0]), dtype=np.float32)
        elif names != leads:
            raise ValueError(f"{filename}: leads {names} differ from {leads}")
        signals[i] = signal.T
        if every and (i + 1) % every == 0:
            log(f"  {i + 1}/{len(meta)} records ({time.time() - start:.0f}s)")
    return signals, leads


def cache_file(cache_dir: str | Path, sampling_rate: int) -> Path:
    return Path(cache_dir) / f"ptbxl_{sampling_rate}hz.npz"


def save_cache(path: str | Path, X, labels: pd.DataFrame, meta: pd.DataFrame, leads) -> None:
    """Atomic write of signals, labels and the columns needed for splitting."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez(
        tmp, X=X, labels=labels.to_numpy(np.int8), ecg_id=labels.index.to_numpy(),
        patient_id=meta.loc[labels.index, "patient_id"].to_numpy(),
        strat_fold=meta.loc[labels.index, "strat_fold"].to_numpy(),
        superclasses=np.asarray(labels.columns, dtype=str), leads=np.asarray(leads, dtype=str),
    )
    os.replace(tmp, path)


def load_cache(path: str | Path) -> dict:
    """The cached arrays: X, labels (DataFrame by ecg_id), patient_id, strat_fold, split, leads."""
    with np.load(path, allow_pickle=False) as data:
        ecg_id = data["ecg_id"]
        labels = pd.DataFrame(data["labels"], index=pd.Index(ecg_id, name="ecg_id"),
                              columns=list(data["superclasses"]))
        folds = pd.Series(data["strat_fold"], index=labels.index)
        return {
            "X": data["X"],
            "labels": labels,
            "patient_id": pd.Series(data["patient_id"], index=labels.index),
            "strat_fold": folds,
            "split": split_of(folds),
            "leads": tuple(str(lead) for lead in data["leads"]),
        }

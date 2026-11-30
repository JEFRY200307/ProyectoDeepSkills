import numpy as np
import pandas as pd
import pytest

from ts2tabpfn.ptbxl import (
    LEADS,
    SUPERCLASSES,
    cache_file,
    label_matrix,
    label_summary,
    load_cache,
    load_diagnostic_statements,
    load_metadata,
    load_signals,
    save_cache,
    shared_patients,
    split_of,
    superclasses_of,
)

# A miniature PTB-XL: 5 records, 4 patients, folds 1, 2, 9, 10.
RECORDS = [
    # ecg_id, patient_id, scp_codes, strat_fold
    (1, 10, "{'NORM': 100.0, 'SR': 0.0}", 1),
    (2, 10, "{'IMI': 50.0, 'NDT': 100.0}", 1),      # MI + STTC, low likelihood still counts
    (3, 11, "{'LVH': 100.0, 'SR': 0.0}", 2),        # HYP
    (4, 12, "{'SR': 0.0}", 9),                      # rhythm only: no superclass
    (5, 13, "{'CLBBB': 100.0, 'ISCAL': 80.0}", 10),  # CD + STTC
]
STATEMENTS = pd.DataFrame(
    {"diagnostic": [1, 1, 1, 1, 1, 1, np.nan],
     "diagnostic_class": ["NORM", "MI", "STTC", "HYP", "CD", "STTC", np.nan]},
    index=pd.Index(["NORM", "IMI", "NDT", "LVH", "CLBBB", "ISCAL", "SR"]),
)


@pytest.fixture
def mini_ptbxl(tmp_path):
    import wfdb

    rng = np.random.default_rng(0)
    rows, signals = [], {}
    for ecg_id, patient, codes, fold in RECORDS:
        name = f"{ecg_id:05d}_lr"
        rel = f"records100/00000/{name}"
        signal = np.round(rng.normal(0, 0.5, (1000, 12)), 3)
        (tmp_path / "records100" / "00000").mkdir(parents=True, exist_ok=True)
        wfdb.wrsamp(name, fs=100, units=["mV"] * 12, sig_name=[lead if not lead.startswith("AV") else
                                                                  "a" + lead[1:] for lead in LEADS],
                    p_signal=signal, fmt=["16"] * 12, adc_gain=[1000.0] * 12, baseline=[0] * 12,
                    write_dir=str(tmp_path / "records100" / "00000"))
        signals[ecg_id] = signal
        rows.append({"ecg_id": ecg_id, "patient_id": float(patient), "scp_codes": codes,
                     "strat_fold": fold, "filename_lr": rel, "filename_hr": rel.replace("lr", "hr")})
    pd.DataFrame(rows).to_csv(tmp_path / "ptbxl_database.csv", index=False)
    STATEMENTS.to_csv(tmp_path / "scp_statements.csv")
    return tmp_path, signals


def test_superclasses_follow_diagnostic_statements_only():
    statements = STATEMENTS[STATEMENTS["diagnostic"] == 1]
    assert superclasses_of({"IMI": 50.0, "NDT": 100.0}, statements) == ["MI", "STTC"]
    assert superclasses_of({"SR": 0.0}, statements) == []
    assert superclasses_of({"NDT": 100.0, "ISCAL": 15.0}, statements) == ["STTC"]  # no duplicates


def test_label_matrix_is_multi_hot(mini_ptbxl):
    root, _ = mini_ptbxl
    meta = load_metadata(root)
    labels = label_matrix(meta, load_diagnostic_statements(root))
    assert list(labels.columns) == list(SUPERCLASSES)
    assert labels.loc[1].to_dict() == {"NORM": 1, "MI": 0, "STTC": 0, "CD": 0, "HYP": 0}
    assert labels.loc[2, ["MI", "STTC"]].tolist() == [1, 1]
    assert labels.loc[4].sum() == 0
    assert labels.loc[5, ["CD", "STTC"]].tolist() == [1, 1]
    assert meta["patient_id"].dtype.kind == "i"


def test_split_of_official_folds():
    folds = pd.Series([1, 8, 9, 10])
    assert split_of(folds).tolist() == ["train", "train", "val", "test"]
    with pytest.raises(ValueError, match="Unknown strat_fold"):
        split_of(pd.Series([11]))


def test_shared_patients_detects_leaks():
    patients = pd.Series([1, 1, 2, 3])
    assert shared_patients(patients, pd.Series(["train", "train", "val", "test"])) == set()
    assert shared_patients(patients, pd.Series(["train", "test", "val", "test"])) == {1}


def test_label_summary_counts(mini_ptbxl):
    root, _ = mini_ptbxl
    meta = load_metadata(root)
    labels = label_matrix(meta, load_diagnostic_statements(root))
    summary = label_summary(labels, meta["patient_id"], split_of(meta["strat_fold"])).set_index("split")
    assert summary.loc["train", ["records", "patients", "NORM", "MI", "STTC", "HYP", "multi_label"]].tolist() \
        == [3, 2, 1, 1, 1, 1, 1]
    assert summary.loc["val", ["records", "patients"]].tolist() == [1, 1]
    assert summary.loc["test", ["CD", "STTC", "multi_label"]].tolist() == [1, 1, 1]
    assert summary.loc["all", "records"] == 5 and summary.loc["all", "patients"] == 4


def test_load_signals_layout_and_values(mini_ptbxl):
    root, signals = mini_ptbxl
    meta = load_metadata(root)
    X, leads = load_signals(root, meta, 100, log=lambda _: None)
    assert X.shape == (5, 12, 1000) and X.dtype == np.float32
    assert leads == LEADS
    np.testing.assert_allclose(X[2], signals[3].T, atol=1e-6)  # (leads, time) per record


def test_load_signals_rejects_wrong_rate(mini_ptbxl):
    root, _ = mini_ptbxl
    meta = load_metadata(root)
    meta["filename_hr"] = meta["filename_lr"]  # 100 Hz files read as if they were 500 Hz
    with pytest.raises(ValueError, match="expected 500"):
        load_signals(root, meta, 500, log=lambda _: None)


def test_cache_roundtrip(mini_ptbxl, tmp_path):
    root, _ = mini_ptbxl
    meta = load_metadata(root)
    labels = label_matrix(meta, load_diagnostic_statements(root))
    keep = labels.index[labels.sum(axis=1) > 0]
    X, leads = load_signals(root, meta.loc[keep], 100, log=lambda _: None)
    path = cache_file(tmp_path / "cache", 100)
    save_cache(path, X, labels.loc[keep], meta, leads)
    data = load_cache(path)
    np.testing.assert_array_equal(data["X"], X)
    pd.testing.assert_frame_equal(data["labels"], labels.loc[keep], check_names=False)
    assert data["split"].tolist() == ["train", "train", "train", "test"]
    assert data["patient_id"].tolist() == [10, 10, 11, 13]
    assert data["leads"] == LEADS
    assert not list(path.parent.glob("*.tmp*"))

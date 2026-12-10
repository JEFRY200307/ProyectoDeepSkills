import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from ts2tabpfn.ptbxl_analysis import (
    auc,
    bootstrap_macro_auc,
    interval,
    load_test_predictions,
    macro_auc,
    paired_difference,
)
from ts2tabpfn.ptbxl_runner import unit_paths

SUPER = ["NORM", "MI", "STTC", "CD", "HYP"]


def test_auc_equals_sklearn_with_ties():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 300)
    score = np.round(rng.random(300) + 0.3 * y, 1)  # many ties
    assert auc(y, score) == pytest.approx(roc_auc_score(y, score), abs=1e-12)
    assert np.isnan(auc(np.ones(5), np.arange(5)))


def test_macro_auc_per_seed():
    y = np.array([[0, 0, 1, 1], [0, 1, 0, 1]])
    P = np.array([[[0.1, 0.2, 0.8, 0.9], [0.1, 0.9, 0.2, 0.8]],     # perfect, perfect
                  [[0.9, 0.8, 0.2, 0.1], [0.1, 0.9, 0.2, 0.8]]])    # reversed, perfect
    np.testing.assert_allclose(macro_auc(P, y), [1.0, 0.5])
    np.testing.assert_allclose(macro_auc(P, y, idx=np.array([0, 3, 1, 2])), [1.0, 0.5])


def test_bootstrap_is_paired_and_reproducible():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, (5, 200))
    good = y[None] + 0.8 * rng.standard_normal((3, 5, 200))
    probs = {"good": good, "same": good.copy(), "noise": rng.random((3, 5, 200))}
    boot = bootstrap_macro_auc(probs, y, n_bootstrap=50, seed=0)
    assert boot.shape == (50, 3)
    np.testing.assert_array_equal(boot["good"], boot["same"])  # same records in every resample
    pd.testing.assert_frame_equal(boot, bootstrap_macro_auc(probs, y, n_bootstrap=50, seed=0))

    point = macro_auc(good, y).mean() - macro_auc(probs["noise"], y).mean()
    d = paired_difference(boot, "good", "noise", point)
    assert d["ci_low"] > 0 and d["p_value"] == 0.0
    same = paired_difference(boot, "good", "same", 0.0)
    assert same["diff"] == 0 and same["p_value"] == 1.0
    low, high = interval(boot["good"])
    assert low <= boot["good"].median() <= high


def test_load_test_predictions_aligns_records(tmp_path):
    ids = np.array([10, 11, 12, 13])
    labels = pd.DataFrame(0, index=pd.Index(ids, name="ecg_id"), columns=SUPER)
    labels["split"] = ["train", "test", "test", "val"]
    labels.loc[12, "MI"] = 1
    import json

    for seed in (0, 1):
        for k, c in enumerate(SUPER):
            json_path, npz = unit_paths(tmp_path, "fs", c, seed)
            npz.parent.mkdir(parents=True, exist_ok=True)
            # stored in reverse test order: must be realigned
            np.savez(npz, test_ecg_id=np.array([12, 11]), test_prob=np.array([0.1 * k + seed, 0.5]))
            json_path.write_text(json.dumps({"feature_set": "fs", "superclass": c, "seed": seed}))
    probs, y, test_ids = load_test_predictions(tmp_path, labels)
    assert test_ids.tolist() == [11, 12]
    assert probs["fs"].shape == (2, 5, 2)
    assert probs["fs"][1, 2].tolist() == [0.5, 1.2]
    assert y[:, 1].tolist() == [0, 1, 0, 0, 0]

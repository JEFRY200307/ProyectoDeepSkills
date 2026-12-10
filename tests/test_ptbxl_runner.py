import json

import numpy as np
import pandas as pd
import pytest

from ts2tabpfn.ptbxl_features import save_features
from ts2tabpfn.ptbxl_runner import (
    binary_metrics,
    collect_ptbxl_results,
    load_feature_set,
    load_labels,
    positive_proba,
    run_feature_set,
    save_labels,
    unit_paths,
)

SUPER = ["NORM", "MI", "STTC", "CD", "HYP"]


@pytest.fixture
def ptbxl_like(tmp_path):
    """60 records: folds 1-8 train, 9 val, 10 test; NORM depends on feature 0."""
    rng = np.random.default_rng(0)
    n = 60
    ecg_id = np.arange(100, 100 + n)
    folds = np.resize(np.arange(1, 11), n)
    F = rng.standard_normal((n, 3)).astype(np.float32)
    labels = pd.DataFrame(rng.integers(0, 2, (n, 5)), index=pd.Index(ecg_id, name="ecg_id"), columns=SUPER)
    labels["NORM"] = (F[:, 0] > 0).astype(int)
    from ts2tabpfn.ptbxl import split_of

    folds_s = pd.Series(folds, index=labels.index)
    data = {"labels": labels, "strat_fold": folds_s, "patient_id": pd.Series(ecg_id * 10, index=labels.index),
            "split": split_of(folds_s)}
    save_labels(tmp_path / "labels.npz", data)
    features = tmp_path / "features"
    save_features(features / "a_100hz.npz", F[:, :2], ecg_id, ["x0", "x1"])
    perm = rng.permutation(n)  # stored in another order: must be realigned by ecg_id
    save_features(features / "b_100hz.npz", F[perm, 2:], ecg_id[perm], ["x2"])
    return load_labels(tmp_path / "labels.npz"), features, F


class RecordingClassifier:
    """Logistic regression that remembers what it was fitted on."""

    fitted_rows = []

    def __init__(self, random_state):
        from sklearn.linear_model import LogisticRegression

        self.model = LogisticRegression(random_state=random_state)

    def fit(self, X, y):
        RecordingClassifier.fitted_rows.append(X.copy())
        self.model.fit(X, y)
        self.classes_ = self.model.classes_
        return self

    def predict_proba(self, X):
        return self.model.predict_proba(X)


def test_labels_roundtrip(ptbxl_like):
    labels, _, _ = ptbxl_like
    assert list(labels.columns[:5]) == SUPER
    assert (labels["split"] == "train").sum() == 48
    assert set(labels.loc[labels["strat_fold"] == 10, "split"]) == {"test"}
    assert (labels["patient_id"] == labels.index * 10).all()


def test_load_feature_set_concatenates_and_realigns(ptbxl_like):
    labels, features, F = ptbxl_like
    X, names = load_feature_set(features, "a_100hz+b_100hz", labels.index.to_numpy())
    np.testing.assert_array_equal(X, F)
    assert names == ["a_100hz:x0", "a_100hz:x1", "b_100hz:x2"]
    with pytest.raises(ValueError, match="missing"):
        load_feature_set(features, "a_100hz", np.array([1, 2]))


def test_binary_metrics():
    m = binary_metrics([0, 0, 1, 1], [0.1, 0.6, 0.4, 0.9])
    assert m["auc"] == pytest.approx(0.75)
    assert m["accuracy"] == pytest.approx(0.5) and m["f1"] == pytest.approx(0.5)


def test_positive_proba_uses_class_order():
    class Reversed:
        classes_ = np.array([1, 0])

        def predict_proba(self, X):
            return np.array([[0.8, 0.2]])

    assert positive_proba(Reversed(), None)[0] == pytest.approx(0.8)


def test_run_fits_on_train_only_saves_and_resumes(ptbxl_like, tmp_path):
    labels, features, F = ptbxl_like
    RecordingClassifier.fitted_rows = []
    results = tmp_path / "results"
    kwargs = dict(labels=labels, features_dir=features, results_dir=results,
                  make_classifier=RecordingClassifier, log=lambda _: None)
    assert run_feature_set("a_100hz+b_100hz", ["NORM", "MI"], [0, 1], **kwargs) == 4

    train = (labels["split"] == "train").to_numpy()
    for X_fit in RecordingClassifier.fitted_rows:
        np.testing.assert_array_equal(X_fit, F[train])  # never a val/test row

    json_path, npz_path = unit_paths(results, "a_100hz+b_100hz", "NORM", 0)
    record = json.loads(json_path.read_text())
    assert record["n_train"] == 48 and record["n_val"] == 6 and record["n_test"] == 6
    assert record["test_auc"] > 0.8  # NORM is learnable from feature 0
    with np.load(npz_path) as saved:
        test = (labels["split"] == "test").to_numpy()
        np.testing.assert_array_equal(saved["test_ecg_id"], labels.index[test])
        assert saved["test_prob"].shape == (6,)
        assert binary_metrics(labels["NORM"][test], saved["test_prob"])["auc"] == pytest.approx(record["test_auc"])

    assert run_feature_set("a_100hz+b_100hz", ["NORM", "MI"], [0, 1], **kwargs) == 0  # resumes
    assert run_feature_set("a_100hz+b_100hz", ["NORM", "MI"], [0, 1, 2], **kwargs) == 2
    table = collect_ptbxl_results(results)
    assert len(table) == 6 and set(table["seed"]) == {0, 1, 2}


def test_unit_finished_by_another_session_is_skipped(ptbxl_like, tmp_path):
    """Two sessions on the same feature set: a unit done meanwhile by the other one is not redone."""
    labels, features, _ = ptbxl_like
    results = tmp_path / "results"
    kwargs = dict(labels=labels, features_dir=features, results_dir=results, log=lambda _: None)

    class OtherSessionFinishesMI:
        """While this session fits its first unit, another session completes (MI, seed 0)."""

        def __init__(self, random_state):
            self.inner = RecordingClassifier(random_state)

        def fit(self, X, y):
            if not unit_paths(results, "a_100hz", "MI", 0)[0].exists():
                run_feature_set("a_100hz", ["MI"], [0], make_classifier=RecordingClassifier, **kwargs)
            self.inner.fit(X, y)
            self.classes_ = self.inner.classes_
            return self

        def predict_proba(self, X):
            return self.inner.predict_proba(X)

    RecordingClassifier.fitted_rows = []
    ran = run_feature_set("a_100hz", ["NORM", "MI"], [0], make_classifier=OtherSessionFinishesMI, **kwargs)
    assert ran == 1  # NORM here; MI was skipped because the other session finished it
    assert len(RecordingClassifier.fitted_rows) == 2  # one fit in each session, none repeated
    assert len(collect_ptbxl_results(results)) == 2

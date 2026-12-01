import numpy as np
import pandas as pd
import pytest
from tsfresh.feature_extraction import MinimalFCParameters
from tsfresh.utilities.dataframe_functions import impute

from ts2tabpfn.ptbxl_features import (
    extract_multirocket_fit_train,
    extract_tsfresh_raw_chunked,
    feature_file,
    generic_features,
    impute_with_train,
    load_features,
    save_features,
)


@pytest.fixture
def ecg_like():
    """12 records, 3 leads, 80 samples; the first 8 are 'train'."""
    rng = np.random.default_rng(1)
    t = np.linspace(0, 2, 80)
    X = np.stack([np.sin(2 * np.pi * (1 + i % 3) * t)[None, :] * [1.0, 0.5, 2.0][j]
                  for i in range(12) for j in range(3)]).reshape(12, 3, 80)
    X = X + 0.05 * rng.standard_normal(X.shape)
    train = np.array([True] * 8 + [False] * 4)
    return X.astype(np.float32), train


def test_impute_with_train_uses_train_statistics_only():
    raw = pd.DataFrame({
        "a": [1.0, 3.0, np.nan, 100.0, np.nan],      # train median 2 -> test NaN gets 2, not 3
        "b": [np.inf, 5.0, -np.inf, -np.inf, 7.0],   # train finite max/min = 5
        "c": [np.nan, np.nan, np.nan, 4.0, np.nan],  # no finite value in train -> 0
    })
    train = np.array([True, True, True, False, False])
    out = impute_with_train(raw, train)
    np.testing.assert_array_equal(out[:, 0], [1.0, 3.0, 2.0, 100.0, 2.0])
    np.testing.assert_array_equal(out[:, 1], [5.0, 5.0, 5.0, 5.0, 7.0])
    np.testing.assert_array_equal(out[:, 2], [0.0, 0.0, 0.0, 4.0, 0.0])


def test_impute_with_train_equals_tsfresh_impute_on_train_rows():
    raw = pd.DataFrame({"a": [1.0, np.nan, 4.0, np.inf], "b": [-np.inf, 2.0, 2.0, 9.0]})
    train = np.array([True, True, True, False])
    expected = impute(raw[train].copy()).to_numpy()
    np.testing.assert_array_equal(impute_with_train(raw, train)[train], expected)
    with pytest.raises(ValueError, match="No training rows"):
        impute_with_train(raw, np.zeros(4, dtype=bool))


@pytest.mark.parametrize("extractor", ["c22", "tsfresh", "multirocket"])
def test_test_rows_never_change_train_features(ecg_like, extractor):
    """Strict separation: altering the test records leaves every training row's features unchanged."""
    X, train = ecg_like
    kwargs = dict(random_state=0, n_jobs=1, fc_parameters=MinimalFCParameters())
    base = generic_features(X, train, extractor, **kwargs)
    X_alt = X.copy()
    X_alt[~train] = 10.0 * np.random.default_rng(2).standard_normal(X_alt[~train].shape)
    alt = generic_features(X_alt, train, extractor, **kwargs)
    assert base.shape[0] == len(X)
    np.testing.assert_allclose(alt[train], base[train], rtol=1e-6, atol=1e-6)
    assert not np.allclose(alt[~train], base[~train])  # the test rows themselves do change


def test_multirocket_batches_match_one_transform(ecg_like):
    X, train = ecg_like
    a = extract_multirocket_fit_train(X, train, random_state=3, n_jobs=1, batch_size=5)
    b = extract_multirocket_fit_train(X, train, random_state=3, n_jobs=1, batch_size=1000)
    np.testing.assert_array_equal(a, b)
    assert a.dtype == np.float32


def test_tsfresh_raw_chunked_equals_one_call_and_resumes(ecg_like, tmp_path):
    from ts2tabpfn.features import extract_tsfresh_raw

    X, _ = ecg_like
    fc = MinimalFCParameters()
    expected = extract_tsfresh_raw(X, n_jobs=1, fc_parameters=fc)
    parts = tmp_path / "parts"
    full = extract_tsfresh_raw_chunked(X, parts, chunk_size=5, n_jobs=1, fc_parameters=fc, log=lambda _: None)
    assert len(list(parts.glob("part_*.npz"))) == 3  # 12 rows in blocks of <= 5
    np.testing.assert_allclose(full[list(expected.columns)].to_numpy(), expected.to_numpy(), rtol=1e-12)

    messages = []
    again = extract_tsfresh_raw_chunked(X, parts, chunk_size=5, n_jobs=1, fc_parameters=fc, log=messages.append)
    assert messages == []  # every block was already on disk
    pd.testing.assert_frame_equal(again, full)


def test_feature_file_roundtrip(tmp_path):
    F = np.arange(12, dtype=np.float32).reshape(4, 3)
    path = feature_file(tmp_path, "tsfresh", 100)
    assert path.name == "tsfresh_100hz.npz"
    save_features(path, F, ecg_id=[5, 7, 9, 11], columns=["a", "b", "c"])
    F2, ids, cols = load_features(path)
    np.testing.assert_array_equal(F2, F)
    assert ids.tolist() == [5, 7, 9, 11] and cols == ["a", "b", "c"]
    save_features(path, F, ecg_id=[5, 7, 9, 11])
    assert load_features(path)[2] is None
    assert not list(tmp_path.glob("*.tmp*"))


def test_unknown_extractor(ecg_like):
    X, train = ecg_like
    with pytest.raises(ValueError, match="Unknown extractor"):
        generic_features(X, train, "rocket")

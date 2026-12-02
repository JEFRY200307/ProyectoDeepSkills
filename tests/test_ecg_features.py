import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

from ts2tabpfn.ecg_features import (
    AXIS_CODES,
    ECGFE_COLUMNS,
    axis_deviation,
    ecgfe_record,
    extract_ecgfe,
    extract_nk,
    nk_columns,
    nk_lead,
    specific_features,
    NK_FEATURES,
    wavelet_analysis,
)
from ts2tabpfn.ptbxl import LEADS

REF = Path(__file__).resolve().parents[1] / "references" / "ECG_Feature_Extraction" / "ECG_Feature_Extraction.py"


@pytest.fixture(scope="module")
def ref():
    """The original module, imported read-only."""
    pytest.importorskip("neurokit2")
    spec = importlib.util.spec_from_file_location("ecgfe_reference", REF)
    module = importlib.util.module_from_spec(spec)
    sys.modules["ecgfe_reference"] = module
    spec.loader.exec_module(module)
    return module


def synthetic_12_lead(sampling_rate: int, heart_rate: int = 70, seed: int = 0) -> np.ndarray:
    import neurokit2 as nk

    base = nk.ecg_simulate(duration=10, sampling_rate=sampling_rate, heart_rate=heart_rate,
                           noise=0.01, random_state=seed)
    gains = np.linspace(-1.0, 1.5, 12)
    gains[[2, 4, 5, 8]] = [0.8, -0.4, 1.0, 1.2]  # III, aVL, aVF, V3
    return (gains[:, None] * base[None, :]).astype(np.float32)


def reference_row(ref, record, sampling_rate):
    """The original extraction() loop body (:434-443) with sampling_rate passed through."""
    lead = {name: np.asarray(record[k], dtype=np.float64) for k, name in enumerate(LEADS)}
    v3, avf = lead["V3"], lead["AVF"]
    hr = ref.HR_counter(v3, sampling_rate)
    rr = ref.RR_ratio(v3, sampling_rate)
    durations = ref.wave_duration(avf, sampling_rate)
    amplitudes = ref.mean_PQRS_amplitude(v3, avf, sampling_rate)
    axis = AXIS_CODES[ref.calculate_axis_deviation(lead["III"], lead["AVL"], lead["AVF"])]
    return np.array([hr, rr, *durations, *amplitudes, axis], dtype=float)


def test_wavelet_analysis_matches_reference(ref):
    x = np.random.default_rng(0).standard_normal(1000)
    np.testing.assert_array_equal(wavelet_analysis(x), ref.wavelet_analysis(x, "sym4"))


@pytest.mark.parametrize("sampling_rate", [100, 500])
def test_ecgfe_matches_reference(ref, sampling_rate, capsys):
    record = synthetic_12_lead(sampling_rate)
    ours = ecgfe_record(record, sampling_rate)
    expected = reference_row(ref, record, sampling_rate)
    assert ours.shape == (len(ECGFE_COLUMNS),)
    assert np.isfinite(ours).all()
    np.testing.assert_allclose(ours, expected, rtol=1e-12, equal_nan=True)
    assert abs(ours[0] - 70) <= 3  # simulated heart rate


def test_nan_delineation_matches_reference(ref, monkeypatch):
    """A NaN in the delineation (missed P wave) is dropped from the means, as in the original."""
    import neurokit2 as nk

    real = nk.ecg_process

    def with_missing_p(signal, sampling_rate):
        signals, info = real(signal, sampling_rate=sampling_rate)
        info["ECG_P_Peaks"] = [np.nan] + list(info["ECG_P_Peaks"][1:])
        return signals, info

    monkeypatch.setattr(nk, "ecg_process", with_missing_p)
    record = synthetic_12_lead(100)
    ours = ecgfe_record(record, 100)
    expected = reference_row(ref, record, 100)
    assert np.isfinite(ours).all()
    np.testing.assert_allclose(ours, expected, rtol=1e-12)


def test_flat_record_gives_nan_not_error():
    out = ecgfe_record(np.zeros((12, 1000), dtype=np.float32), 100)
    assert np.isnan(out[:11]).all()
    assert out[11] in AXIS_CODES.values()


def test_axis_deviation_rules():
    pos, neg = np.ones(10), -np.ones(10)
    assert axis_deviation(pos, neg, pos) == "Normal or Left Axis Deviation"
    assert axis_deviation(neg, pos, neg) == "Right Axis Deviation"
    assert axis_deviation(pos, pos, neg) == "Left Axis Deviation"
    assert axis_deviation(pos, neg, neg) == "Right Axis Deviation"


def test_extract_ecgfe_parallel_equals_serial():
    X = np.stack([synthetic_12_lead(100, heart_rate=hr, seed=hr) for hr in (60, 80, 100)])
    serial = extract_ecgfe(X, 100, n_jobs=1)
    parallel = extract_ecgfe(X, 100, n_jobs=2)
    assert serial.shape == (3, len(ECGFE_COLUMNS))
    np.testing.assert_array_equal(serial, parallel)


@pytest.mark.parametrize("sampling_rate", [100, 500])
def test_nk_on_synthetic_ecg_is_plausible(sampling_rate):
    pytest.importorskip("neurokit2")
    record = synthetic_12_lead(sampling_rate)
    F, columns = specific_features(record[None], "nk", sampling_rate)
    assert F.shape == (1, 12 * len(NK_FEATURES)) and len(columns) == F.shape[1]
    v3 = dict(zip(NK_FEATURES, F[0, 8 * len(NK_FEATURES):9 * len(NK_FEATURES)]))
    assert abs(v3["HR_mean"] - 70) <= 3
    assert 0.04 <= v3["QRS_dur"] <= 0.16 and 0.08 <= v3["PR_int"] <= 0.30 and 0.25 <= v3["QT_int"] <= 0.50
    assert v3["R_amp"] > 0 and v3["delineated"] > 0.5


def test_nk_lead_arithmetic(monkeypatch):
    """Known delineation -> exact summaries (rate, NaN-skipping means, amplitudes, fraction)."""
    import neurokit2 as nk
    import pandas as pd

    fs = 100
    r = np.array([100, 200, 300])
    info = {"ECG_R_Peaks": r, "ECG_P_Onsets": r - 20, "ECG_P_Peaks": r - 15, "ECG_P_Offsets": r - 10,
            "ECG_R_Onsets": r - 5, "ECG_Q_Peaks": r - 3, "ECG_S_Peaks": r + 3, "ECG_R_Offsets": r + 5,
            "ECG_T_Onsets": [r[0] + 15, np.nan, r[2] + 15], "ECG_T_Peaks": r + 25, "ECG_T_Offsets": r + 35}
    clean = np.zeros(400)
    clean[r] = 1.0
    clean[r - 15] = 0.1
    monkeypatch.setattr(nk, "ecg_process", lambda s, sampling_rate: (pd.DataFrame({"ECG_Clean": clean}), info))
    out = dict(zip(NK_FEATURES, nk_lead(np.zeros(400), fs)))
    assert out["HR_mean"] == pytest.approx(60) and out["HR_std"] == pytest.approx(0)
    assert out["P_dur"] == pytest.approx(0.10) and out["QRS_dur"] == pytest.approx(0.10)
    assert out["PR_int"] == pytest.approx(0.15) and out["QT_int"] == pytest.approx(0.40)
    assert out["ST_int"] == pytest.approx(0.10)  # beat 2 has no T onset and is skipped
    assert out["R_amp"] == pytest.approx(1.0) and out["P_amp"] == pytest.approx(0.1)
    assert out["delineated"] == pytest.approx(2 / 3)


def test_nk_flat_lead_is_nan_only_there():
    pytest.importorskip("neurokit2")
    record = synthetic_12_lead(100)
    record[10] = 0.0  # flat V5, like ecg_id 12722
    F = extract_nk(record[None], 100)[0].reshape(12, len(NK_FEATURES))
    assert np.isnan(F[10, :2]).all()
    assert np.isfinite(F[8]).all()
    assert nk_columns()[:2] == ["I_HR_mean", "I_HR_std"]


def test_unknown_specific_extractor():
    with pytest.raises(ValueError, match="Unknown extractor"):
        specific_features(np.zeros((1, 12, 100)), "hrv", 100)


def test_nk_lead_unaligned_delineation(monkeypatch):
    """Lists of other length than the R peaks: no pairing (durations NaN), rate and amplitudes kept."""
    import neurokit2 as nk
    import pandas as pd

    r = np.array([100, 200, 300])
    info = {key: r - 1 for key in ("ECG_P_Onsets", "ECG_P_Peaks", "ECG_P_Offsets", "ECG_R_Onsets", "ECG_Q_Peaks",
                                   "ECG_S_Peaks", "ECG_R_Offsets", "ECG_T_Onsets", "ECG_T_Peaks")}
    info.update({"ECG_R_Peaks": r, "ECG_T_Offsets": [r[0] + 30, r[1] + 30]})  # one short
    clean = np.zeros(400)
    clean[r] = 1.0
    monkeypatch.setattr(nk, "ecg_process", lambda s, sampling_rate: (pd.DataFrame({"ECG_Clean": clean}), info))
    out = dict(zip(NK_FEATURES, nk_lead(np.zeros(400), 100)))
    assert out["HR_mean"] == pytest.approx(60) and out["R_amp"] == pytest.approx(1.0)
    assert all(np.isnan(out[f]) for f in ("P_dur", "QRS_dur", "T_dur", "PR_int", "QT_int", "ST_int", "delineated"))

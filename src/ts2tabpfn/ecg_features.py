"""ECG-specific features for PTB-XL (Phase 3.2): `ecgfe` (below) and `nk` (further down).

`ecgfe`: the 12 features of ECG_Feature_Extraction (references/ECG_Feature_Extraction/
ECG_Feature_Extraction.py, Apache-2.0), adapted. The signal processing is the original's:
- sym4 stationary wavelet, level 3, cA3 and cD1 zeroed, then inverse (wavelet_analysis, :69-86);
- nk.ecg_process on the reconstructed V3 (HR, RR ratio, P/Q/R/S amplitudes) and aVF
  (durations, intervals, P amplitude) (HR_counter :194-219, RR_ratio :335-366,
  PQRS_extraction :145-187, mean_PQRS_amplitude :227-247, wave_duration :255-327);
- axis from the mean of the raw III, aVL and aVF (calculate_axis_deviation :373-407);
- the same rounding as the original (HR to 0 decimals, RR ratio and durations to 2,
  PR/ST to 3).

Changes, all recorded in docs/supuestos.md (#29):
1. `sampling_rate` is a parameter (the original fixes 500 Hz in every default).
2. Every record is processed (the original loops over `range(20000)`, :431).
3. nk.ecg_process runs once per lead and record; the original repeats it on the same
   signal (3x on V3, 2x on aVF). It is deterministic, so the values are the same.
4. The axis string is coded as an integer (AXIS_CODES); TabPFN needs numbers.
5. Errors are not printed; a failing group of features is NaN, as in the original.
The original runs unchanged on neurokit2 0.3.0 (its requirements pin 0.2.7); the tests
check that both give the same 12 values.
"""

import warnings

import numpy as np
import pywt

from .ptbxl import LEADS

ECGFE_COLUMNS = ("HR", "RR", "R_wave_duration", "P_wave_duration", "T_wave_duration",
                 "PR_interval", "ST_interval", "R_peak", "P_peak", "Q_peak", "S_peak", "Axis")
AXIS_CODES = {"Normal or Left Axis Deviation": 0, "Left Axis Deviation": 1, "Right Axis Deviation": 2}


def wavelet_analysis(ecg, wavelet: str = "sym4", level: int = 3) -> np.ndarray:
    """ECG_Feature_Extraction.py:69-86 unchanged: drop cA3 and cD1, reconstruct.

    The kept band scales with the sampling rate (cD3+cD2: fs/16 to fs/4), so it is
    31-125 Hz at 500 Hz and 6.25-25 Hz at 100 Hz (decision #29).
    """
    coefs = pywt.swt(ecg, wavelet=wavelet, level=level, axis=0, trim_approx=True)
    coefs[-1] = np.zeros_like(coefs[-1])
    coefs[0] = np.zeros_like(coefs[0])
    return pywt.iswt(coefs, wavelet=wavelet, axis=0)


def _process(ecg, sampling_rate: int):
    """Wavelet reconstruction and nk.ecg_process; (reconstructed signal, info dict)."""
    import neurokit2 as nk

    rec = np.squeeze(wavelet_analysis(ecg, "sym4"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _, info = nk.ecg_process(rec, sampling_rate=sampling_rate)
    return rec, info


def _valid(indices) -> np.ndarray:
    arr = np.asarray(indices, dtype=float)
    return arr[~np.isnan(arr)].astype(int)


def _mean_seconds(offsets, onsets, sampling_rate: int) -> float:
    diff = np.asarray(offsets, dtype=float) - np.asarray(onsets, dtype=float)
    return np.mean(diff[~np.isnan(diff)]) / sampling_rate


def _heart_rate(v3_info, sampling_rate: int):
    """HR_counter (:194-219)."""
    return (round(60 / np.mean(np.diff(v3_info["ECG_R_Peaks"]) / sampling_rate), 0),)


def _rr_ratio(v3_info, sampling_rate: int):
    """RR_ratio (:335-366): mean of RR(i) / RR(i+1)."""
    rr = np.diff(v3_info["ECG_R_Peaks"]) / sampling_rate
    return (round(np.mean([rr[i] / rr[i + 1] for i in range(len(rr) - 1)]), 2),)


def _durations(avf_info, sampling_rate: int):
    """wave_duration (:255-327): QRS (Q->S), P and T durations, PR (P onset->Q), ST (S->T onset)."""
    i = avf_info
    return (round(_mean_seconds(i["ECG_S_Peaks"], i["ECG_Q_Peaks"], sampling_rate), 2),
            round(_mean_seconds(i["ECG_P_Offsets"], i["ECG_P_Onsets"], sampling_rate), 2),
            round(_mean_seconds(i["ECG_T_Offsets"], i["ECG_T_Onsets"], sampling_rate), 2),
            round(_mean_seconds(i["ECG_Q_Peaks"], i["ECG_P_Onsets"], sampling_rate), 3),
            round(_mean_seconds(i["ECG_T_Onsets"], i["ECG_S_Peaks"], sampling_rate), 3))


def _amplitudes(v3_rec, v3_info, avf_rec, avf_info):
    """mean_PQRS_amplitude (:227-247): R, Q, S on V3 and P on aVF, reconstructed signals."""
    return (v3_rec[v3_info["ECG_R_Peaks"]].mean(),
            avf_rec[_valid(avf_info["ECG_P_Peaks"])].mean(),
            v3_rec[_valid(v3_info["ECG_Q_Peaks"])].mean(),
            v3_rec[_valid(v3_info["ECG_S_Peaks"])].mean())


def axis_deviation(lead_iii, avl, avf) -> str:
    """calculate_axis_deviation (:373-407) unchanged: means of the whole raw leads."""
    if np.mean(lead_iii) > 0 and np.mean(avf) > 0:
        return "Normal or Left Axis Deviation"
    if np.mean(lead_iii) < 0 and np.mean(avf) < 0:
        return "Right Axis Deviation"
    return "Left Axis Deviation" if np.mean(avl) > 0 else "Right Axis Deviation"


def ecgfe_record(record, sampling_rate: int, leads=LEADS) -> np.ndarray:
    """The 12 ECGFE_COLUMNS of one record (12, T); NaN where a group of features fails."""
    lead = {name: np.asarray(record[k], dtype=np.float64) for k, name in enumerate(leads)}
    out = np.full(len(ECGFE_COLUMNS), np.nan)
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            v3_rec, v3_info = _process(lead["V3"], sampling_rate)
        except Exception:
            v3_rec = v3_info = None
        try:
            avf_rec, avf_info = _process(lead["AVF"], sampling_rate)
        except Exception:
            avf_rec = avf_info = None
        groups = [
            (slice(0, 1), lambda: _heart_rate(v3_info, sampling_rate)),
            (slice(1, 2), lambda: _rr_ratio(v3_info, sampling_rate)),
            (slice(2, 7), lambda: _durations(avf_info, sampling_rate)),
            (slice(7, 11), lambda: _amplitudes(v3_rec, v3_info, avf_rec, avf_info)),
            (slice(11, 12), lambda: (AXIS_CODES[axis_deviation(lead["III"], lead["AVL"], lead["AVF"])],)),
        ]
        for where, compute in groups:
            try:
                out[where] = compute()
            except Exception:
                pass
    return out


def extract_ecgfe(X, sampling_rate: int, n_jobs: int = 1, leads=LEADS) -> np.ndarray:
    """(n_records, 12) features of X (n_records, 12, T). Nothing is fitted."""
    return _per_record(ecgfe_record, X, sampling_rate, n_jobs, leads, len(ECGFE_COLUMNS))


# ---------------------------------------------------------------------------------------
# `nk`: NeuroKit2 directly on each of the 12 leads (decision #30).
# nk.ecg_process with its defaults (neurokit cleaning, R peaks, DWT delineation) on the raw
# lead; the delineation lists are one entry per R peak, NaN where a wave was not found.
# Per lead, beats are summarised by their mean (NaN beats skipped):
#   rate: 60 / RR in bpm, mean and std;
#   durations in s: P (P on->off), QRS (R on->off), T (T on->off), PR (P on->R on),
#     QT (R on->T off), ST (R off->T on);
#   amplitudes in mV on ECG_Clean at the P, Q, R, S and T peaks;
#   delineated: fraction of beats with all 11 points found.
# ---------------------------------------------------------------------------------------

NK_FEATURES = ("HR_mean", "HR_std", "P_dur", "QRS_dur", "T_dur", "PR_int", "QT_int", "ST_int",
               "P_amp", "Q_amp", "R_amp", "S_amp", "T_amp", "delineated")
_NK_POINTS = ("ECG_P_Onsets", "ECG_P_Peaks", "ECG_P_Offsets", "ECG_R_Onsets", "ECG_Q_Peaks", "ECG_R_Peaks",
              "ECG_S_Peaks", "ECG_R_Offsets", "ECG_T_Onsets", "ECG_T_Peaks", "ECG_T_Offsets")
_NK_INTERVALS = (("ECG_P_Onsets", "ECG_P_Offsets"), ("ECG_R_Onsets", "ECG_R_Offsets"),
                 ("ECG_T_Onsets", "ECG_T_Offsets"), ("ECG_P_Onsets", "ECG_R_Onsets"),
                 ("ECG_R_Onsets", "ECG_T_Offsets"), ("ECG_R_Offsets", "ECG_T_Onsets"))
_NK_AMPLITUDES = ("ECG_P_Peaks", "ECG_Q_Peaks", "ECG_R_Peaks", "ECG_S_Peaks", "ECG_T_Peaks")


def nk_columns(leads=LEADS) -> list[str]:
    return [f"{lead}_{feature}" for lead in leads for feature in NK_FEATURES]


def _nanmean(values) -> float:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    return float(values.mean()) if len(values) else np.nan


def nk_lead(signal, sampling_rate: int) -> np.ndarray:
    """The len(NK_FEATURES) values of one lead; NaN where NeuroKit2 fails on it.

    Durations and the delineated fraction pair points of the same beat, so they need every
    delineation list to have one entry per R peak; when NeuroKit2 returns lists of other
    lengths they are NaN (rate and amplitudes do not need the pairing).
    """
    import neurokit2 as nk

    out = np.full(len(NK_FEATURES), np.nan)
    try:
        signals, info = nk.ecg_process(np.asarray(signal, dtype=np.float64), sampling_rate=sampling_rate)
        points = {key: np.asarray(info[key], dtype=float).ravel() for key in _NK_POINTS}
        clean = signals["ECG_Clean"].to_numpy()
    except Exception:
        return out
    n_beats = len(points["ECG_R_Peaks"])
    rate = 60 / (np.diff(points["ECG_R_Peaks"]) / sampling_rate)
    if len(rate):
        out[0] = rate.mean()
        out[1] = rate.std() if len(rate) > 1 else np.nan
    for k, key in enumerate(_NK_AMPLITUDES):
        idx = points[key][np.isfinite(points[key])].astype(int)
        idx = idx[(idx >= 0) & (idx < len(clean))]
        out[8 + k] = clean[idx].mean() if len(idx) else np.nan
    if n_beats and all(len(points[key]) == n_beats for key in _NK_POINTS):
        for k, (start, end) in enumerate(_NK_INTERVALS):
            out[2 + k] = _nanmean((points[end] - points[start]) / sampling_rate)
        out[13] = np.all([np.isfinite(points[key]) for key in _NK_POINTS], axis=0).mean()
    return out


def nk_record(record, sampling_rate: int, leads=LEADS) -> np.ndarray:
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return np.concatenate([nk_lead(record[k], sampling_rate) for k in range(len(leads))])


def extract_nk(X, sampling_rate: int, n_jobs: int = 1, leads=LEADS) -> np.ndarray:
    """(n_records, 12 x len(NK_FEATURES)) features of X (n_records, 12, T). Nothing is fitted."""
    return _per_record(nk_record, X, sampling_rate, n_jobs, leads, len(leads) * len(NK_FEATURES))


def _per_record(fn, X, sampling_rate, n_jobs, leads, n_columns) -> np.ndarray:
    from joblib import Parallel, delayed

    rows = Parallel(n_jobs=n_jobs, batch_size=16)(
        delayed(fn)(X[i], sampling_rate, leads) for i in range(len(X)))
    return np.asarray(rows, dtype=np.float64).reshape(len(X), n_columns)


SPECIFIC_EXTRACTORS = ("ecgfe", "nk")


def specific_features(X, extractor: str, sampling_rate: int, n_jobs: int = 1, leads=LEADS):
    """(F, column names) of an ECG-specific extractor."""
    if extractor == "ecgfe":
        return extract_ecgfe(X, sampling_rate, n_jobs, leads), list(ECGFE_COLUMNS)
    if extractor == "nk":
        return extract_nk(X, sampling_rate, n_jobs, leads), nk_columns(leads)
    raise ValueError(f"Unknown extractor {extractor!r}; expected one of {SPECIFIC_EXTRACTORS}")

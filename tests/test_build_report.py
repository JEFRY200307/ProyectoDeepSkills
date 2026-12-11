import importlib.util
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("build_report", ROOT / "scripts" / "build_report.py")
build_report = importlib.util.module_from_spec(spec)
spec.loader.exec_module(build_report)


def test_report_data_matches_results_csvs():
    d = build_report.data()
    summary = pd.read_csv(ROOT / "results" / "ptbxl_auc_summary.csv")
    assert [r["feature_set"] for r in d["phase3"]] == summary["feature_set"].tolist()
    assert abs(d["phase3"][0]["test_macro_auc"] - summary["test_macro_auc"].iloc[0]) < 1e-6
    assert {r["extractor"] for r in d["phase2"]} == {"c22", "multirocket", "tsfresh"}
    assert all(len(d["scatter"][e]) == 134 for e in ("c22", "multirocket", "tsfresh"))
    labels = set(summary["label"])
    assert all(r["a"] in labels and r["b"] in labels for r in d["paired"])
    assert d["ptbxl"]["test"]["records"] == 2158


def test_template_has_single_data_slot():
    template = (ROOT / "scripts" / "report_template.html").read_text(encoding="utf-8")
    assert template.count("__DATA__") == 1

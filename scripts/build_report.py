"""Phase 4: builds report.html (repo root) from the CSVs in results/. No number is typed by hand.

python scripts/build_report.py
"""

import json
import subprocess
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"


def commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                              cwd=ROOT, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def data() -> dict:
    summary2 = pd.read_csv(RES / "compare_summary.csv")
    scatter = {}
    for ext in ("c22", "multirocket", "tsfresh"):
        df = pd.read_csv(RES / f"compare_{ext}.csv")
        scatter[ext] = df[["dataset", "ours", "authors"]].round(4).values.tolist()
    s3 = pd.read_csv(RES / "ptbxl_auc_summary.csv")
    labels = dict(zip(s3["feature_set"], s3["label"]))
    paired = pd.read_csv(RES / "ptbxl_auc_paired.csv")
    paired["a"] = paired["a"].map(labels)
    paired["b"] = paired["b"].map(labels)
    rho = pd.read_csv(RES / "ptbxl_specific_100_vs_500hz.csv").groupby("extractor")["spearman"].median().round(2)
    ptb = pd.read_csv(RES / "ptbxl_labels.csv").set_index("split")
    cols = ["feature_set", "label", "group", "n_features", "test_macro_auc", "ci_low", "ci_high", "seed_std",
            "val_macro_auc", "test_macro_f1", "test_auc_NORM", "test_auc_MI", "test_auc_STTC", "test_auc_CD",
            "test_auc_HYP", "tabpfn_s_per_unit", "extraction_min", "gpus"]
    return {
        "phase2": summary2.round(4).to_dict("records"),
        "scatter": scatter,
        "phase3": s3[cols].round(6).to_dict("records"),
        "paired": paired.round(6).to_dict("records"),
        "rho": rho.to_dict(),
        "ptbxl": {k: ptb.loc[k].to_dict() for k in ("train", "val", "test", "all")},
        "commit": commit(),
        "run_commits": sorted(set(" ".join(s3["run_commits"]).split())),
    }


def main() -> None:
    template = (ROOT / "scripts" / "report_template.html").read_text(encoding="utf-8")
    payload = json.dumps(data(), ensure_ascii=False).replace("</", "<\\/")
    (ROOT / "report.html").write_text(template.replace("__DATA__", payload), encoding="utf-8")
    print("wrote report.html")


if __name__ == "__main__":
    main()

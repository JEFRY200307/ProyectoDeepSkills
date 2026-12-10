"""Phase 3.4: summary tables and figure of the PTB-XL TabPFN runs.

Reads the saved units (data/processed/ptbxl/tabpfn/results, downloaded from Drive) and writes:
  results/ptbxl_auc_summary.csv    one row per feature set: macro AUC on fold 10 (mean of the
                                   5 seeds), seed std, 95% bootstrap interval, val macro AUC,
                                   AUC per superclass, F1, time per unit, extraction time
  results/ptbxl_auc_paired.csv     paired bootstrap differences between feature sets
  results/ptbxl_auc.png            macro AUC with 95% intervals

python scripts/analyze_ptbxl.py
"""

import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ts2tabpfn.ptbxl import SUPERCLASSES  # noqa: E402
from ts2tabpfn.ptbxl_analysis import (  # noqa: E402
    N_BOOTSTRAP,
    bootstrap_macro_auc,
    interval,
    load_test_predictions,
    macro_auc,
    paired_difference,
)
from ts2tabpfn.ptbxl_runner import collect_ptbxl_results, load_labels  # noqa: E402

REFERENCE = "nk_100hz"
GROUP_COLORS = {"genérico": "#257de0", "específico": "#f47230", "combinado": "#00b894"}  # dataviz slots 1-3
GROUP_MARKERS = {"genérico": "o", "específico": "s", "combinado": "D"}
NAMES = {"c22": "catch22", "tsfresh": "tsfresh", "multirocket": "MultiROCKET", "nk": "NeuroKit2 (nk)",
         "ecgfe": "ECG_Feature_Extraction"}


def group_of(feature_set: str) -> str:
    if "+" in feature_set:
        return "combinado"
    return "específico" if feature_set.split("_")[0] in ("nk", "ecgfe") else "genérico"


def label_of(feature_set: str) -> str:
    parts = []
    for stem in feature_set.split("+"):
        name, rate = stem.rsplit("_", 1)
        parts.append(NAMES[name] + (f" {rate.replace('hz', ' Hz')}" if rate != "100hz" else ""))
    return " + ".join(parts)


def extraction_minutes(feature_set: str, times: pd.DataFrame) -> float:
    total = 0.0
    for stem in feature_set.split("+"):
        name, rate = stem.rsplit("_", 1)
        row = times[(times["extractor"] == name) & (times["sampling_rate"] == int(rate[:-2]))]
        total += float(row["minutes"].iloc[-1]) if len(row) else np.nan
    return total


def git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                              cwd=ROOT, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results-dir", default=str(ROOT / "data" / "processed" / "ptbxl" / "tabpfn" / "results"))
    parser.add_argument("--labels", default=str(ROOT / "data" / "processed" / "ptbxl" / "ptbxl_labels.npz"))
    parser.add_argument("--out-dir", default=str(ROOT / "results"))
    parser.add_argument("--n-bootstrap", type=int, default=N_BOOTSTRAP)
    args = parser.parse_args()
    out = Path(args.out_dir)

    labels = load_labels(args.labels)
    units = collect_ptbxl_results(args.results_dir)
    probs, y, _ = load_test_predictions(args.results_dir, labels)
    print(f"{len(units)} units, {len(probs)} feature sets, {y.shape[1]} test records", flush=True)

    boot = bootstrap_macro_auc(probs, y, n_bootstrap=args.n_bootstrap, seed=0)
    times = pd.read_csv(ROOT / "results" / "ptbxl_extraction_times.csv")
    commit = git_commit()

    rows = []
    for fs, P in probs.items():
        per_seed = macro_auc(P, y)
        u = units[units["feature_set"] == fs]
        low, high = interval(boot[fs])
        row = {"feature_set": fs, "label": label_of(fs), "group": group_of(fs), "n_features": int(u["n_features"].iloc[0]),
               "test_macro_auc": per_seed.mean(), "seed_std": per_seed.std(ddof=1), "ci_low": low, "ci_high": high,
               "val_macro_auc": u.groupby("seed")["val_auc"].mean().mean(),
               "test_macro_f1": u.groupby("seed")["test_f1"].mean().mean()}
        row.update({f"test_auc_{c}": u.loc[u["superclass"] == c, "test_auc"].mean() for c in SUPERCLASSES})
        row.update({"tabpfn_s_per_unit": (u["fit_s"] + u["predict_s"]).median(),
                    "extraction_min": extraction_minutes(fs, times), "n_units": len(u),
                    "gpus": "; ".join(f"{k} {v}" for k, v in u["gpu"].value_counts().items()),
                    "run_commits": " ".join(sorted(u["git_commit"].dropna().unique())),
                    "analysis_commit": commit, "n_bootstrap": args.n_bootstrap})
        rows.append(row)
    summary = pd.DataFrame(rows).sort_values("test_macro_auc", ascending=False)
    summary.to_csv(out / "ptbxl_auc_summary.csv", index=False, float_format="%.4f")

    point = summary.set_index("feature_set")["test_macro_auc"]
    pairs = [(fs, REFERENCE) for fs in point.index if fs != REFERENCE]
    pairs += [(fs, fs.split("+")[0]) for fs in point.index if "+" in fs]          # combined vs its generic
    pairs += [("nk_500hz", "nk_100hz"), ("ecgfe_500hz", "ecgfe_100hz")]           # 500 Hz control
    pairs = list(dict.fromkeys(p for p in pairs if p[0] in point.index and p[1] in point.index))
    paired = pd.DataFrame([paired_difference(boot, a, b, point[a] - point[b]) for a, b in pairs])
    # p = 0 means < 1/n_bootstrap; Holm correction over all the comparisons of the table
    paired["p_value"] = paired["p_value"].clip(lower=1 / args.n_bootstrap)
    from statsmodels.stats.multitest import multipletests

    paired["p_holm"] = multipletests(paired["p_value"], method="holm")[1]
    paired.to_csv(out / "ptbxl_auc_paired.csv", index=False, float_format="%.4f")

    plot(summary, out / "ptbxl_auc.png", y.shape[1], args.n_bootstrap, commit)
    print(summary[["feature_set", "test_macro_auc", "ci_low", "ci_high", "seed_std", "val_macro_auc"]]
          .round(4).to_string(index=False))
    print(paired.round(4).to_string(index=False))


def plot(summary: pd.DataFrame, path: Path, n_test: int, n_bootstrap: int, commit: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = summary.iloc[::-1]  # best on top
    fig, (full, zoom) = plt.subplots(1, 2, figsize=(10, 5.2), dpi=150, sharey=True,
                                     gridspec_kw={"width_ratios": [1, 1.6]})
    ypos = np.arange(len(data))
    zoom_lo, zoom_hi = 0.885, 0.94
    for ax, (lo, hi), labelled in ((full, (0.6, 0.97), False), (zoom, (zoom_lo, zoom_hi), True)):
        for yi, (_, r) in zip(ypos, data.iterrows()):
            color = GROUP_COLORS[r["group"]]
            if not lo <= r["test_macro_auc"] <= hi:
                if labelled:
                    ax.text(lo + 0.001, yi, f"\u25c0 {r['test_macro_auc']:.3f} (fuera del zoom)", va="center",
                            fontsize=8, color="#666666")
                continue
            ax.plot([r["ci_low"], r["ci_high"]], [yi, yi], color=color, lw=2, solid_capstyle="round")
            ax.plot(r["test_macro_auc"], yi, GROUP_MARKERS[r["group"]], color=color, ms=8, mec="white", mew=2)
            if labelled:
                ax.text(r["ci_high"] + 0.0012, yi, f"{r['test_macro_auc']:.3f}", va="center", fontsize=9,
                        color="#191919")
        ax.set_xlim(lo, hi)
        ax.grid(axis="x", color="#e6e6e6", lw=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color("#cccccc")
        ax.tick_params(axis="y", length=0)
        ax.tick_params(axis="x", colors="#666666", labelsize=8)
    full.axvspan(zoom_lo, zoom_hi, color="#f2f2f2", zorder=0)
    full.set_yticks(ypos, data["label"], fontsize=9, color="#191919")
    full.set_title("Escala completa", fontsize=9, color="#666666", loc="left")
    zoom.set_title(f"Zoom {zoom_lo}-{zoom_hi} (zona gris)", fontsize=9, color="#666666", loc="left")
    fig.supxlabel("AUC macro en el fold 10 (media de 5 semillas, IC 95 % bootstrap)", fontsize=9, color="#666666", y=0.055)
    fig.suptitle("PTB-XL, 5 superclases: AUC macro de TabPFN 2.5 por conjunto de features",
                 fontsize=11, color="#191919", x=0.01, ha="left")
    ax = zoom
    handles = [plt.Line2D([], [], marker=GROUP_MARKERS[g], color=c, lw=2, ms=7, mec="white", mew=1.5, label=g)
               for g, c in GROUP_COLORS.items()]
    ax.legend(handles=handles, loc="lower right", frameon=False, fontsize=9)
    fig.text(0.01, 0.01, f"Contexto: folds 1-8 (17 084). Test: fold 10 ({n_test}). Bootstrap pareado, "
             f"{n_bootstrap} remuestreos. Commit {commit}.", fontsize=7, color="#666666")
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(path, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()

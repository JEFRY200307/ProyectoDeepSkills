"""Load PTB-XL 1.0.3, build the superclass labels and cache the signals (Phase 3.0).

Drops records with no diagnostic superclass, checks that no patient is shared between
train (folds 1-8), val (9) and test (10), and writes:
- <cache-dir>/ptbxl_<rate>hz.npz: signals (n, 12, T) in mV, labels, folds, patients
- results/ptbxl_labels.csv: records, patients and positives per superclass and split

python scripts/prepare_ptbxl.py --root data/raw/ptbxl/<extracted folder> --sampling-rate 100
"""

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ts2tabpfn.ptbxl import (  # noqa: E402
    cache_file,
    label_matrix,
    label_summary,
    load_diagnostic_statements,
    load_metadata,
    load_signals,
    save_cache,
    shared_patients,
    split_of,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", required=True, help="folder with ptbxl_database.csv")
    parser.add_argument("--sampling-rate", type=int, choices=(100, 500), default=100)
    parser.add_argument("--cache-dir", default=str(ROOT / "data" / "processed" / "ptbxl"))
    parser.add_argument("--summary", default=str(ROOT / "results" / "ptbxl_labels.csv"))
    args = parser.parse_args()

    meta = load_metadata(args.root)
    labels = label_matrix(meta, load_diagnostic_statements(args.root))
    keep = labels.index[labels.sum(axis=1) > 0]
    print(f"{len(meta)} records, {meta['patient_id'].nunique()} patients; "
          f"{len(meta) - len(keep)} without a diagnostic superclass are dropped")
    meta, labels = meta.loc[keep], labels.loc[keep]

    split = split_of(meta["strat_fold"])
    leaked = shared_patients(meta["patient_id"], split)
    if leaked:
        sys.exit(f"Patients in more than one split: {sorted(leaked)[:10]} ... ({len(leaked)})")
    print("no patient is shared between train, val and test")

    summary = label_summary(labels, meta["patient_id"], split)
    print(summary.to_string(index=False))
    Path(args.summary).parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.summary, index=False)

    start = time.time()
    X, leads = load_signals(args.root, meta, args.sampling_rate)
    path = cache_file(args.cache_dir, args.sampling_rate)
    save_cache(path, X, labels, meta, leads)
    print(f"cached {X.shape} {X.dtype} in {time.time() - start:.0f}s -> {path}")


if __name__ == "__main__":
    main()

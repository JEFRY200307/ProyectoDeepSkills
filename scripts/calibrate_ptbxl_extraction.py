"""Measure the cost of the generic extractors on a random subset of PTB-XL (Phase 3.1).

Times each extractor on n records (fitted on the subset's training rows), and projects
the cost of the 21 388 records linearly (all three are per-record transforms once fitted).
Appends one row per extractor to results/ptbxl_extraction_calibration.csv.

python scripts/calibrate_ptbxl_extraction.py --n-records 500 --extractors c22 tsfresh multirocket
"""

import argparse
import os
import platform
import socket
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ts2tabpfn import SEED  # noqa: E402
from ts2tabpfn.ptbxl import cache_file, load_cache  # noqa: E402
from ts2tabpfn.ptbxl_features import GENERIC_EXTRACTORS, generic_features  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cache-dir", default=str(ROOT / "data" / "processed" / "ptbxl"))
    parser.add_argument("--sampling-rate", type=int, default=100)
    parser.add_argument("--n-records", type=int, default=500)
    parser.add_argument("--extractors", nargs="+", default=list(GENERIC_EXTRACTORS))
    parser.add_argument("--n-jobs", type=int, default=os.cpu_count() or 1)
    parser.add_argument("--out", default=str(ROOT / "results" / "ptbxl_extraction_calibration.csv"))
    args = parser.parse_args()

    data = load_cache(cache_file(args.cache_dir, args.sampling_rate))
    n_total = len(data["X"])
    rows_idx = np.sort(np.random.default_rng(SEED).choice(n_total, size=args.n_records, replace=False))
    X = data["X"][rows_idx]
    train = (data["split"].to_numpy()[rows_idx] == "train")
    print(f"{args.n_records} of {n_total} records ({train.sum()} train), shape {X.shape}, n_jobs={args.n_jobs}")

    rows = []
    for extractor in args.extractors:
        start = time.time()
        features = generic_features(X, train, extractor, random_state=SEED, n_jobs=args.n_jobs)
        seconds = time.time() - start
        per_record = seconds / args.n_records
        row = {
            "extractor": extractor, "sampling_rate": args.sampling_rate, "n_records": args.n_records,
            "n_features": features.shape[1], "seconds": round(seconds, 1),
            "s_per_record": round(per_record, 4), "projected_h_all": round(per_record * n_total / 3600, 2),
            "non_finite": int((~np.isfinite(features)).sum()), "n_jobs": args.n_jobs,
            "host": socket.gethostname(), "cpu": platform.processor(),
            "measured_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        rows.append(row)
        print(f"{extractor}: {features.shape[1]} features, {seconds:.1f}s ({per_record:.3f} s/record) "
              f"-> ~{row['projected_h_all']} h for {n_total} records with {args.n_jobs} jobs", flush=True)

    out = Path(args.out)
    table = pd.DataFrame(rows)
    if out.exists():
        table = pd.concat([pd.read_csv(out), table], ignore_index=True)
    table.to_csv(out, index=False)


if __name__ == "__main__":
    main()

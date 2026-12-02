"""Extract the features of all PTB-XL records (Phases 3.1 and 3.2). Resumable.

Generic extractors (c22, tsfresh, multirocket) fit only on the training folds (1-8):
tsfresh imputation (decision #24) and MultiROCKET (random_state = 0 once, decision #26).
tsfresh goes in row blocks saved to disk, so an interrupted run continues where it stopped.
ECG-specific extractors (ecgfe, nk; decisions #29, #30) fit nothing. Extractors whose
output file exists are skipped.

Writes <features-dir>/<extractor>_<rate>hz.npz (F, ecg_id, column names) and appends the
timings to results/ptbxl_extraction_times.csv.

python scripts/extract_ptbxl_features.py --extractors c22 multirocket tsfresh
python scripts/extract_ptbxl_features.py --extractors ecgfe nk --sampling-rate 500
"""

import argparse
import os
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
from ts2tabpfn.ecg_features import SPECIFIC_EXTRACTORS, specific_features  # noqa: E402
from ts2tabpfn.ptbxl import cache_file, load_cache  # noqa: E402
from ts2tabpfn.ptbxl_features import (  # noqa: E402
    GENERIC_EXTRACTORS,
    extract_tsfresh_raw_chunked,
    feature_file,
    generic_features,
    impute_with_train,
    save_features,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cache-dir", default=str(ROOT / "data" / "processed" / "ptbxl"))
    parser.add_argument("--features-dir", default=str(ROOT / "data" / "processed" / "ptbxl" / "features"))
    parser.add_argument("--sampling-rate", type=int, default=100)
    parser.add_argument("--extractors", nargs="+", default=list(GENERIC_EXTRACTORS),
                        choices=GENERIC_EXTRACTORS + SPECIFIC_EXTRACTORS)
    parser.add_argument("--n-jobs", type=int, default=os.cpu_count() or 1)
    parser.add_argument("--chunk-size", type=int, default=1000, help="records per tsfresh block")
    parser.add_argument("--times", default=str(ROOT / "results" / "ptbxl_extraction_times.csv"))
    args = parser.parse_args()

    data = load_cache(cache_file(args.cache_dir, args.sampling_rate))
    X, ecg_id = data["X"], data["labels"].index.to_numpy()
    train = (data["split"] == "train").to_numpy()
    print(f"{X.shape} records, {train.sum()} train; n_jobs={args.n_jobs}", flush=True)

    for extractor in args.extractors:
        path = feature_file(args.features_dir, extractor, args.sampling_rate)
        if path.exists():
            print(f"{extractor}: {path.name} exists, skipping", flush=True)
            continue
        print(f"{extractor}: extracting", flush=True)
        start = time.time()
        columns = None
        if extractor == "tsfresh":
            parts = Path(args.features_dir) / f"tsfresh_parts_{args.sampling_rate}hz"
            raw = extract_tsfresh_raw_chunked(X, parts, chunk_size=args.chunk_size, n_jobs=args.n_jobs,
                                              log=lambda msg: print(msg, flush=True))
            F, columns = impute_with_train(raw, train), list(raw.columns)
        elif extractor in SPECIFIC_EXTRACTORS:
            F, columns = specific_features(X, extractor, args.sampling_rate, n_jobs=args.n_jobs,
                                           leads=data["leads"])
        else:
            F = generic_features(X, train, extractor, random_state=SEED, n_jobs=args.n_jobs)
        seconds = time.time() - start
        save_features(path, F, ecg_id, columns)
        print(f"{extractor}: {F.shape} {F.dtype} in {seconds / 60:.1f} min, "
              f"non-finite={int((~np.isfinite(F)).sum())} -> {path}", flush=True)

        row = pd.DataFrame([{
            "extractor": extractor, "sampling_rate": args.sampling_rate, "n_records": len(F),
            "n_features": F.shape[1], "minutes": round(seconds / 60, 1), "n_jobs": args.n_jobs,
            "host": socket.gethostname(), "finished_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }])
        times = Path(args.times)
        if times.exists():
            row = pd.concat([pd.read_csv(times), row], ignore_index=True)
        row.to_csv(times, index=False)


if __name__ == "__main__":
    main()

"""TabPFN on the PTB-XL superclasses (Phase 3.3). Resumable: finished units are skipped.

One unit = (feature set, superclass, seed): TabPFN fitted on folds 1-8, probabilities for
folds 9 and 10 saved to <results-dir>/<feature set>/<superclass>/seed_<k>.{json,npz}.
Same TabPFN configuration as Phase 2 (model.make_classifier).

Two sessions can share the work by splitting --superclasses or --feature-sets; units never
collide because each writes its own files.

# Calibration: one unit per feature set
python scripts/run_ptbxl.py --labels .../ptbxl_labels.npz --features-dir .../features \
    --results-dir .../results --feature-sets c22_100hz multirocket_100hz --superclasses NORM --seeds 0

# Everything for the 7 single feature sets
python scripts/run_ptbxl.py --labels ... --features-dir ... --results-dir ...

# Prepare the light labels file (laptop, once)
python scripts/run_ptbxl.py --export-labels data/processed/ptbxl/ptbxl_100hz.npz
"""

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ts2tabpfn.ptbxl import SUPERCLASSES  # noqa: E402
from ts2tabpfn.ptbxl_runner import N_SEEDS, labels_file, load_labels, run_feature_set  # noqa: E402
from ts2tabpfn.runner import environment_info, parse_range  # noqa: E402

# Cheapest first, so results show up early (columns: 12, 168, 168, 12, 264, 9324, 49728)
SINGLE_FEATURE_SETS = ("ecgfe_100hz", "nk_100hz", "nk_500hz", "ecgfe_500hz", "c22_100hz",
                       "tsfresh_100hz", "multirocket_100hz")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--labels")
    parser.add_argument("--features-dir")
    parser.add_argument("--results-dir")
    parser.add_argument("--feature-sets", nargs="+", default=list(SINGLE_FEATURE_SETS),
                        help="file stems; join with '+' to concatenate, e.g. c22_100hz+nk_100hz")
    parser.add_argument("--superclasses", nargs="+", default=list(SUPERCLASSES), choices=SUPERCLASSES)
    parser.add_argument("--seeds", default=f"0-{N_SEEDS - 1}")
    parser.add_argument("--device", default=None, help="default: cuda if available")
    parser.add_argument("--export-labels", metavar="CACHE_NPZ",
                        help="write ptbxl_labels.npz next to this signal cache and exit")
    args = parser.parse_args()

    if args.export_labels:
        from ts2tabpfn.ptbxl import load_cache
        from ts2tabpfn.ptbxl_runner import save_labels

        cache = Path(args.export_labels)
        out = labels_file(cache.parent)
        save_labels(out, load_cache(cache))
        print(f"wrote {out}")
        return
    for name in ("labels", "features_dir", "results_dir"):
        if getattr(args, name) is None:
            parser.error(f"--{name.replace('_', '-')} is required")

    from ts2tabpfn.model import default_device, make_classifier

    device = args.device or default_device()
    env = environment_info()
    labels = load_labels(args.labels)
    seeds = parse_range(args.seeds)
    print(f"feature sets={args.feature_sets} superclasses={args.superclasses} seeds={seeds} "
          f"device={device} gpu={env.get('gpu')}", flush=True)

    failed = []
    for i, feature_set in enumerate(args.feature_sets, 1):
        print(f"[{i}/{len(args.feature_sets)}] {feature_set}", flush=True)
        start = time.time()
        try:
            n = run_feature_set(feature_set, args.superclasses, seeds, labels=labels,
                                features_dir=args.features_dir, results_dir=args.results_dir,
                                make_classifier=lambda seed: make_classifier(seed, device), env=env,
                                log=lambda msg: print(msg, flush=True))
            print(f"  done: {n} new units in {time.time() - start:.0f}s", flush=True)
        except Exception as error:  # one failing feature set must not stop the others
            failed.append(feature_set)
            print(f"  FAILED {feature_set}: {type(error).__name__}: {error}", flush=True)
    if failed:
        print("failed:", failed)
        sys.exit(1)


if __name__ == "__main__":
    main()

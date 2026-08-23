"""One command to validate every implementation against the same frozen data.

    uv run harness                       # all trackers, all modalities
    uv run harness cv-kf                 # subset by registry name
    uv run harness --modality radar      # single-sensor ablation
    uv run harness --check-golden        # assert pinned reference numbers
    uv run harness --refresh             # regenerate the dataset file
"""
import argparse

from . import data, evals, loop
from .implementations import REGISTRY


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("names", nargs="*", help="tracker names (default: all registered)")
    ap.add_argument("--seed", type=int, default=data.SEED)
    ap.add_argument("--modality", choices=["all", "both", "eo", "radar"], default="all")
    ap.add_argument("--refresh", action="store_true", help="regenerate the dataset file")
    ap.add_argument("--check-golden", action="store_true",
                    help="fail (exit 1) unless cv-kf reproduces pinned numbers")
    args = ap.parse_args()

    events = data.get_events(args.seed, refresh=args.refresh)
    n_eo = sum(1 for e in events if e[2] == "eo")
    print(f"dataset: {data.dataset_path(args.seed).name} | "
          f"{n_eo} EO plots + {len(events) - n_eo} radar detections")

    names = args.names or list(REGISTRY)
    unknown = [n for n in names if n not in REGISTRY]
    if unknown:
        raise SystemExit(f"unknown trackers {unknown}; registered: {list(REGISTRY)}")

    modalities = ["both", "eo", "radar"] if args.modality == "all" else [args.modality]

    results = {}
    for name in names:
        cls = REGISTRY[name]
        for mod in modalities:
            keep = None if mod == "both" else mod
            tracker = cls()
            log = loop.run_tracker(tracker, loop.subset(events, keep))
            m = evals.metrics(log, tracker.roll)
            results[f"{name}:{mod}"] = m
            print(evals.format_report(f"{name}:{mod}", m))

    if len(results) > 1:
        print("\n=== comparison (identical frozen dataset) ===")
        print(evals.comparison_table(results))

    if args.check_golden and args.seed == data.SEED:
        bad = []
        for mod in modalities:
            key = f"cv-kf:{mod}"
            if key in results:
                bad += evals.check_golden(results[key], mod, args.seed)
        if bad:
            raise SystemExit("GOLDEN MISMATCH:\n  " + "\n  ".join(bad))
        print("\ngolden check: OK (cv-kf matches pinned seed-7 numbers)")


if __name__ == "__main__":
    main()

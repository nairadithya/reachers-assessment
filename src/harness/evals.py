"""Metrics, per-tracker reports, and the cross-tracker comparison table.

All quantities here are defined against ground truth, so any implementation
that satisfies the Tracker contract is scored identically.
"""
import numpy as np

from .data import BURN_IN, CHI2_HI, CHI2_LO, DT_END, RECOVER, SEGMENTS, TURN_END, TURN_START, truth

HORIZONS = (0.5, 1.0, 2.0)

# Golden reference: cv-kf on seed 7, dataset file events_seed7.npz.
# Pinned so refactors that silently change behaviour are caught by --check-golden.
GOLDEN_SEED = 7
GOLDEN = {
    ("cv-kf", "both", "straight"): {"rmse": 3.4, "nees": 2.2, "out": 7.4, "pred": {0.5: 3.6, 1.0: 3.8, 2.0: 4.5}},
    ("cv-kf", "both", "turn"): {"rmse": 22.0, "nees": 139.9, "out": 95.7, "pred": {0.5: 27.6, 1.0: 33.9, 2.0: 48.4}},
    ("cv-kf", "both", "recovery"): {"rmse": 17.3, "nees": 60.9, "out": 80.6, "pred": {0.5: 20.6, 1.0: 24.0, 2.0: 30.8}},
    ("cv-kf", "eo", "straight"): {"rmse": 5.2, "nees": 4.5, "out": 8.8, "pred": {0.5: 5.5, 1.0: 5.8, 2.0: 6.7}},
    ("cv-kf", "eo", "turn"): {"rmse": 23.4, "nees": 146.0, "out": 95.0, "pred": {0.5: 29.2, 1.0: 35.7, 2.0: 50.5}},
    ("cv-kf", "eo", "recovery"): {"rmse": 18.8, "nees": 61.5, "out": 100.0, "pred": {0.5: 22.4, 1.0: 26.0, 2.0: 33.2}},
    ("cv-kf", "radar", "straight"): {"rmse": 12.6, "nees": 6.4, "out": 13.0, "pred": {0.5: 13.2, 1.0: 14.1, 2.0: 15.8}},
    ("cv-kf", "radar", "turn"): {"rmse": 36.6, "nees": 171.8, "out": 93.3, "pred": {0.5: 44.3, 1.0: 52.6, 2.0: 70.9}},
    ("cv-kf", "radar", "recovery"): {"rmse": 52.8, "nees": 150.8, "out": 100.0, "pred": {0.5: 59.4, 1.0: 66.1, 2.0: 79.8}},
}


def segment_of(t) -> str:
    if TURN_START < t < TURN_END:
        return "turn"
    if TURN_END <= t < TURN_END + RECOVER:
        return "recovery"
    return "straight"


def metrics(log, roll, horizons=HORIZONS) -> dict:
    """Per-segment filtered RMSE, mean NEES, NEES out-of-band %, and open-loop
    prediction RMSE at each horizon via the tracker's own `roll`."""
    err = {s: [] for s in SEGMENTS}
    nees = {s: [] for s in SEGMENTS}
    pred = {h: {s: [] for s in SEGMENTS} for h in horizons}
    rmse = lambda v: float(np.sqrt(np.mean(np.square(v)))) if v else float("nan")
    for tm, x, P in log:
        if tm < BURN_IN or tm >= DT_END:
            continue
        seg = segment_of(tm)
        xt = truth(tm)
        err[seg].append(np.linalg.norm(x[:2] - xt[:2]))
        nees[seg].append((xt - x) @ np.linalg.inv(P) @ (xt - x))
        for h in horizons:
            if tm + h <= DT_END:
                pred[h][seg].append(np.linalg.norm(roll(x, h)[:2] - truth(tm + h)[:2]))
    return {seg: dict(
        rmse=rmse(err[seg]),
        nees=float(np.mean(nees[seg])) if nees[seg] else float("nan"),
        out=100.0 * sum(1 for n in nees[seg] if not CHI2_LO <= n <= CHI2_HI) / max(len(nees[seg]), 1),
        pred={h: rmse(pred[h][seg]) for h in horizons},
        n=len(err[seg]),
    ) for seg in SEGMENTS}


def format_report(name: str, m: dict) -> str:
    lines = [f"--- {name} ---",
             f"{'segment':<10}{'RMSE[m]':>9}{'NEES':>7}{'out%':>6}"
             + "".join(f"{'T=' + str(h) + 's':>8}" for h in HORIZONS)]
    for seg in SEGMENTS:
        d = m[seg]
        lines.append(f"{seg:<10}{d['rmse']:>9.1f}{d['nees']:>7.1f}{d['out']:>6.0f}"
                     + "".join(f"{d['pred'][h]:>8.1f}" for h in HORIZONS))
    return "\n".join(lines)


def comparison_table(results: dict[str, dict]) -> str:
    """results: label -> metrics dict. Rows are segment x metric."""
    labels = list(results)
    rows = []
    for seg in SEGMENTS:
        for metric in ("rmse", "nees", "out"):
            rows.append((f"{seg}.{metric}", [results[l][seg][metric] for l in labels]))
        for h in HORIZONS:
            rows.append((f"{seg}.T={h}s coast",
                         [results[l][seg]["pred"][h] for l in labels]))
    width = max(len(r[0]) for r in rows) + 2
    out = [f"{'metric':<{width}}" + "".join(f"{l:>12}" for l in labels),
           "-" * (width + 12 * len(labels))]
    for name, vals in rows:
        out.append(f"{name:<{width}}" + "".join(f"{v:>12.1f}" for v in vals))
    return "\n".join(out)


def check_golden(m: dict, modality: str, seed: int, tol: float = 0.06):
    """Compare one cv-kf metrics dict against pinned values. Returns mismatches."""
    if seed != GOLDEN_SEED:
        return [f"golden values pinned for seed {GOLDEN_SEED}, not {seed}"]
    bad = []
    for seg in SEGMENTS:
        g = GOLDEN.get(("cv-kf", modality, seg))
        if g is None:
            continue
        d = m[seg]
        for key, gv in (("rmse", g["rmse"]), ("nees", g["nees"]), ("out", g["out"])):
            if abs(d[key] - gv) > max(tol, tol * abs(gv)):
                bad.append(f"{modality}/{seg}/{key}: got {d[key]:.2f}, golden {gv}")
        for h, gpv in g["pred"].items():
            if abs(d["pred"][h] - gpv) > max(tol, tol * gpv):
                bad.append(f"{modality}/{seg}/pred@{h}: got {d['pred'][h]:.2f}, golden {gpv}")
    return bad


# re-exported for report footers / external tools
__all__ = ["HORIZONS", "metrics", "format_report", "comparison_table", "check_golden",
           "segment_of", "BURN_IN", "CHI2_LO", "CHI2_HI", "DT_END", "RECOVER",
           "SEGMENTS", "TURN_START", "TURN_END", "truth"]

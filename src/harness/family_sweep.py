"""Family sweep: the frozen seed-7 exam scored against N fresh family draws.

    uv run python -m harness.family_sweep [--n 20] [--skip-gates]
    uv run python -m harness.family_sweep --determinism-check   # two full passes

Every headline number in the submission comes from ONE frozen seed-7
trajectory, and "n = 1" is the first objection a reviewer raises. This driver
streams N fresh members through horizonnet's own maneuver generator
(`_sample_events`, conditioned on containing a turn) and runs EVERY registered
tracker on every draw, so single-trajectory claims become distributions:
mean +/- sd per segment x metric x tracker/modality, horizonnet-vs-cv-kf win
rates, and the seed-7 value as a z-score against the family distribution.
The frozen exam itself is never used for training anything; it is only ever
scored here, alongside its siblings.

Pre-registered hypotheses (fixed BEFORE any number was produced):

    HB-1  fair exam: seed-7 cv-kf sits within +/-1 family sd of the family
          mean on >= 8 of the 9 segment x modality RMSE cells.
    HB-2  ordering persists: horizonnet turn RMSE < cv-kf turn RMSE on
          >= 80% of both-modality draws.
    HB-3  overconfidence is not a fluke: cv-kf turn NEES > horizonnet turn
          NEES on every draw.
    Caveat clause: wherever the family sd rivals the cv-horizonnet difference,
    every single-trajectory comparison in the submission earns an explicit
    caveat, stated once, prominently — that IS the finding.

Design notes, stated up front:

+ Seeds are `default_rng(300 + i)` for draw i, chosen once, before running,
  with NO shape criteria — unlike the bearing channel's RNG_OFFSET there is
  nothing to select for here; only reproducibility matters.
+ One documented deviation from the handoff's literal spec ("redraw while the
  segment list is straight-only"): draws whose turn starts before
  TURN_START_MIN are redrawn too, because the post-burn-in straight bucket
  [BURN_IN, t0) would be empty or sliver-thin and its NaN cells would break
  HB-1's nine-cell test. The guard is weaker than the exam's own schedule
  (seed 7 starts its turn at t = 20 s) and is applied identically to every
  draw, so it cannot favour any tracker.
+ `evals.metrics` is frozen and hardcodes the seed-7 segment boundaries and
  truth, so this module reimplements its ~20-line bucketing locally
  (`local_metrics`) on the DRAWN boundaries and GATES the reimplementation:
  fed a synthetic stream with seed-7-shaped segments it must reproduce
  `evals.metrics` to 1e-12 on cv-kf AND horizonnet logs.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from . import data, evals, loop
from .data import (BURN_IN, CHI2_HI, CHI2_LO, DT_END, RECOVER, SEGMENTS,
                   TURN_START, TURN_END)
from .implementations import REGISTRY
from .implementations.horizonnet import _sample_events, _truth_at

#: draw i of the sweep uses np.random.default_rng(SEED_BASE + i); frozen.
SEED_BASE = 300
#: number of family draws (uv run python -m harness.family_sweep --n N).
N_DEFAULT = 20
#: empty-cell guard: redraw unless the drawn turn starts at/after this.
#: Seed 7's own turn starts at 20 s; burn-in ends at 10 s.
TURN_START_MIN = 12.0
#: tolerance for the local-metrics == evals.metrics equivalence gate.
METRICS_TOL = 1e-12
#: fixed display/aggregation order; asserted to cover REGISTRY exactly.
ORDER = ("cv-kf", "svae-lds", "imm", "kalmannet", "horizonnet", "sensornet",
         "ens-hnet", "ens-snet", "cv-kf-rf", "horizonnet-rf", "ens-hnet-rf")
MODALITIES = ("both", "eo", "radar")
#: the frozen scenario as a segment list, for the equivalence gate.
SEGS_SEED7 = ((0.0, TURN_START, 0.0),
              (TURN_START, TURN_END, data.OMEGA),
              (TURN_END, np.inf, 0.0))
OUT_PATH = Path(__file__).resolve().parents[2] / "info" / "family_sweep.json"


# ------------------------------------------------------------------ streams
def draw_stream(rng):
    """(events, segs, (t0, t1)) of one family member conditioned on carrying
    a turn that starts at/after TURN_START_MIN (see module docstring).
    `_sample_events` yields (t, kind, z); the harness contract everywhere else
    (data.py, loop.py) is (t, z, kind) — reordered here, values untouched."""
    while True:
        raw, segs = _sample_events(rng, "both")
        turn = next(((a, b) for a, b, w in segs if w != 0.0), None)
        if turn is not None and turn[0] >= TURN_START_MIN:
            return [(t, z, k) for (t, k, z) in raw], segs, turn


def truth_of(segs):
    return lambda t: _truth_at(segs, t)


# ------------------------------------------------------------------- metrics
def local_metrics(log, roll, truth_fn, t0, t1, horizons=None):
    """evals.metrics' bucketing verbatim, on drawn boundaries: filtered RMSE,
    mean NEES, chi-square out-of-band %, and open-loop coast RMSE per segment.
    Segment edges match evals.segment_of's strict inequalities (t0 excluded
    from the turn, t1 included in recovery); entries outside
    [BURN_IN, DT_END) are skipped exactly as there."""
    if horizons is None:
        horizons = evals.HORIZONS

    def seg_of(t):
        if t0 < t < t1:
            return "turn"
        if t1 <= t < t1 + RECOVER:
            return "recovery"
        return "straight"

    err = {s: [] for s in SEGMENTS}
    nees = {s: [] for s in SEGMENTS}
    pred = {h: {s: [] for s in SEGMENTS} for h in horizons}
    rmse = lambda v: float(np.sqrt(np.mean(np.square(v)))) if v else float("nan")
    for tm, x, P in log:
        if tm < BURN_IN or tm >= DT_END:
            continue
        seg = seg_of(tm)
        xt = truth_fn(tm)
        err[seg].append(np.linalg.norm(x[:2] - xt[:2]))
        nees[seg].append((xt - x) @ np.linalg.inv(P) @ (xt - x))
        for h in horizons:
            if tm + h <= DT_END:
                pred[h][seg].append(
                    np.linalg.norm(roll(x, h)[:2] - truth_fn(tm + h)[:2]))
    return {seg: dict(
        rmse=rmse(err[seg]),
        nees=float(np.mean(nees[seg])) if nees[seg] else float("nan"),
        out=100.0 * sum(1 for n in nees[seg]
                        if not CHI2_LO <= n <= CHI2_HI) / max(len(nees[seg]), 1),
        pred={h: rmse(pred[h][seg]) for h in horizons},
        n=len(err[seg]),
    ) for seg in SEGMENTS}


def _metrics_diff(ma, mb, tol=METRICS_TOL):
    """Cell-wise mismatches between two metrics dicts."""
    bad = []
    for seg in SEGMENTS:
        for key in ("rmse", "nees", "out", "n"):
            if abs(ma[seg][key] - mb[seg][key]) > tol:
                bad.append(f"{seg}/{key}: {ma[seg][key]} vs {mb[seg][key]}")
        for h, vb in ma[seg]["pred"].items():
            if abs(vb - mb[seg]["pred"][h]) > tol:
                bad.append(f"{seg}/pred@{h}: {vb} vs {mb[seg]['pred'][h]}")
    return bad


def _logs_equal(la, lb):
    return len(la) == len(lb) and all(
        ta == tb and np.array_equal(xa, xb) and np.array_equal(Pa, Pb)
        for (ta, xa, Pa), (tb, xb, Pb) in zip(la, lb))


def _events_equal(ea, eb):
    return len(ea) == len(eb) and all(
        ta == tb and np.array_equal(za, zb) and ka == kb
        for (ta, za, ka), (tb, zb, kb) in zip(ea, eb))


# --------------------------------------------------------------------- sweep
def sweep(n=N_DEFAULT):
    """Per-draw records: every REGISTRY entry on every draw x modality."""
    rows = []
    for i in range(n):
        rng = np.random.default_rng(SEED_BASE + i)
        events, segs, (t0, t1) = draw_stream(rng)
        t0, t1 = float(t0), float(t1)
        tf = truth_of(segs)
        for mod in MODALITIES:
            ev = loop.subset(events, None if mod == "both" else mod)
            for name in ORDER:
                trk = REGISTRY[name]()
                log = loop.run_tracker(trk, ev)
                m = local_metrics(log, trk.roll, tf, t0, t1)
                rows.append(dict(draw=i, seed=SEED_BASE + i, modality=mod,
                                 tracker=name, t_turn=t0, t_turn_end=t1,
                                 metrics=m))
    return rows


def seed7_reference():
    """cv-kf on the frozen dataset, scored by local_metrics with the frozen
    boundaries — the 'exam' value that gets z-scored against the family."""
    tf = truth_of(SEGS_SEED7)
    std = data.get_events(data.SEED)
    out = {}
    for mod in MODALITIES:
        cv = REGISTRY["cv-kf"]()
        log = loop.run_tracker(cv, loop.subset(std, None if mod == "both" else mod))
        out[mod] = local_metrics(log, cv.roll, tf, TURN_START, TURN_END)
    return out


def _cell(by, key, seg, metric):
    return by[key][seg][metric]


# -------------------------------------------------------------------- output
def _fmt_ms(mean, sd):
    return f"{mean:>8.1f}\u00b1{sd:<7.1f}"


def _clean(o):
    if isinstance(o, float) and not np.isfinite(o):
        return None
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    return o


def aggregate(rows):
    """(per-cell mean/sd, rows indexed by (draw, modality, tracker))."""
    cells = {}
    for r in rows:
        for seg in SEGMENTS:
            c = cells.setdefault((r["tracker"], r["modality"], seg), {})
            for met in ("rmse", "nees", "out"):
                c.setdefault(met, []).append(r["metrics"][seg][met])
            for h in r["metrics"][seg]["pred"]:
                c.setdefault(f"coast{h}", []).append(r["metrics"][seg]["pred"][h])
    stats = {}
    for k, c in cells.items():
        stats[k] = {met: (float(np.mean(v)), float(np.std(v, ddof=1)))
                    for met, v in c.items()}
    by = {(r["draw"], r["modality"], r["tracker"]): r["metrics"] for r in rows}
    return stats, by


def _block(title, stats, metric, n):
    """One metric, all trackers: columns modality x segment, mean+-sd."""
    print(f"\n=== {title} (mean\u00b1sd over {n} draws) ===")
    head = f"{'tracker':<15}"
    for mod in MODALITIES:
        head += "".join(f"{mod[:2] + '.' + s[:4]:>16}" for s in SEGMENTS) + "  "
    print(head)
    for name in ORDER:
        line = f"{name:<15}"
        for mod in MODALITIES:
            for seg in SEGMENTS:
                mu, sd = stats[(name, mod, seg)][metric]
                line += _fmt_ms(mu, sd)
            line += "  "
        print(line)


def main(n=N_DEFAULT, skip_gates=False, determinism_check=False):
    t_start = time.perf_counter()
    if set(REGISTRY) != set(ORDER):
        raise SystemExit(f"registry/order mismatch: {set(REGISTRY) ^ set(ORDER)}")

    print("=== gates ===")
    bad = []
    std = data.get_events(data.SEED)
    cv = REGISTRY["cv-kf"]()
    for mod in MODALITIES:
        m = evals.metrics(loop.run_tracker(
            cv, loop.subset(std, None if mod == "both" else mod)), cv.roll)
        bad += [f"golden/{b}" for b in evals.check_golden(m, mod, data.SEED)]

    truth7 = truth_of(SEGS_SEED7)
    for name in ("cv-kf", "horizonnet"):
        trk = REGISTRY[name]()
        log = loop.run_tracker(trk, std)
        ma = evals.metrics(log, trk.roll)
        mb = local_metrics(log, trk.roll, truth7, TURN_START, TURN_END)
        bad += [f"equivalence/{name}/{x}" for x in _metrics_diff(ma, mb)]

    for i in range(min(3, n)):
        ra = draw_stream(np.random.default_rng(SEED_BASE + i))
        rb = draw_stream(np.random.default_rng(SEED_BASE + i))
        if not (_events_equal(ra[0], rb[0]) and ra[1] == rb[1] and ra[2] == rb[2]):
            bad.append(f"determinism/stream-{i}")
    ev0, _, _ = draw_stream(np.random.default_rng(SEED_BASE))
    for name in ORDER:
        la = loop.run_tracker(REGISTRY[name](), ev0)
        lb = loop.run_tracker(REGISTRY[name](), ev0)
        if not _logs_equal(la, lb):
            bad.append(f"determinism/run/{name}")
    lines = [
        f"gate golden       : {'OK' if not any(b.startswith('golden') for b in bad) else 'FAIL'}",
        f"gate equivalence  : {'OK (local == evals.metrics, 1e-12)' if not any(b.startswith('equivalence') for b in bad) else 'FAIL'}",
        f"gate determinism  : {'OK' if not any(b.startswith('determinism') for b in bad) else 'FAIL'}",
    ]
    print("\n".join(lines))
    if bad:
        raise SystemExit("GATE FAILURE:\n  " + "\n  ".join(bad))

    rows = sweep(n)
    print(f"\nsweep: {n} draws (seeds {SEED_BASE}..{SEED_BASE + n - 1})"
          f" x {len(MODALITIES)} modalities x {len(ORDER)} trackers"
          f" in {time.perf_counter() - t_start:.0f} s")
    d0 = [r for r in rows if r["modality"] == "both"]
    w = [r["t_turn"] for r in d0]
    dur = [r["t_turn_end"] - r["t_turn"] for r in d0]
    print(f"drawn schedules: turn start {min(w):.1f}-{max(w):.1f} s,"
          f" duration {min(dur):.1f}-{max(dur):.1f} s"
          f" (redraw guard: start >= {TURN_START_MIN:.0f} s);"
          f" rate magnitudes span the menu by construction")

    stats, by = aggregate(rows)

    wins = {mod: sum(1 for i in range(n)
                     if _cell(by, (i, mod, "horizonnet"), "turn", "rmse")
                     < _cell(by, (i, mod, "cv-kf"), "turn", "rmse"))
            for mod in MODALITIES}
    print("\n=== HB-2: horizonnet turn-RMSE win rate vs cv-kf ===")
    for mod in MODALITIES:
        bar = "PASS" if (mod == "both" and wins[mod] / n >= 0.80) else "—"
        print(f"  {mod:<6}{wins[mod]:>3}/{n}  {bar}")

    nees_wins = {mod: sum(1 for i in range(n)
                          if _cell(by, (i, mod, "cv-kf"), "turn", "nees")
                          > _cell(by, (i, mod, "horizonnet"), "turn", "nees"))
                 for mod in MODALITIES}
    print("\n=== HB-3: cv-kf turn NEES > horizonnet turn NEES ===")
    print("  " + "  ".join(f"{mod} {nees_wins[mod]}/{n}" for mod in MODALITIES))

    ref = seed7_reference()
    zs = []
    print("\n=== HB-1: seed-7 cv-kf as z-score vs family (RMSE cells) ===")
    print(f"{'cell':<22}{'seed7':>8}{'family':>9}{'sd':>7}{'z':>7}")
    for mod in MODALITIES:
        for seg in SEGMENTS:
            mu, sd = stats[("cv-kf", mod, seg)]["rmse"]
            v = ref[mod][seg]["rmse"]
            z = (v - mu) / sd if sd > 0 else float("nan")
            zs.append(z)
            print(f"{mod + '/' + seg:<22}{v:>8.1f}{mu:>9.1f}{sd:>7.1f}{z:>7.1f}")
    ok1 = sum(1 for z in zs if abs(z) <= 1.0)
    print(f"verdict HB-1 (fair exam): {'PASS' if ok1 >= 8 else 'FAIL'} — "
          f"within +-1 sd on {ok1}/9 cells")

    caveats = []
    for mod in MODALITIES:
        dh = stats[("horizonnet", mod, "turn")]["rmse"]
        dc = stats[("cv-kf", mod, "turn")]["rmse"]
        diff = dh[0] - dc[0]
        spread_rival = min(dh[1], dc[1]) > abs(diff)
        if spread_rival:
            caveats.append(mod)
    print(f"\nverdict HB-2 (ordering persists): "
          f"{'PASS' if wins['both'] / n >= 0.80 else 'FAIL'} — "
          f"{wins['both']}/{n} both-modality draws")
    print(f"verdict HB-3 (overconfidence systematic): "
          f"{'PASS' if all(nees_wins[m] == n for m in MODALITIES) else 'PARTIAL'} — "
          + ", ".join(f"{m} {nees_wins[m]}/{n}" for m in MODALITIES))
    if caveats:
        print(f"\nCAVEAT CLAUSE TRIGGERED ({', '.join(caveats)}): family sd rivals"
              " the horizonnet-cv difference in turn RMSE — every"
              " single-trajectory comparison in the submission carries an"
              " explicit caveat.")
    else:
        print("\ncaveat clause: not triggered — differences exceed the family sd"
              " in turn RMSE everywhere.")

    _block("RMSE [m]", stats, "rmse", n)
    _block("NEES (published-P audit)", stats, "nees", n)
    _block("coast RMSE at T=2 s [m]", stats, "coast2.0", n)

    OUT_PATH.write_text(json.dumps(_clean(dict(
        config=dict(seed_base=SEED_BASE, n=n,
                    turn_start_min=TURN_START_MIN, order=list(ORDER)),
        seed7_cv_kf_rmse={f"{m}/{s}": ref[m][s]["rmse"]
                          for m in MODALITIES for s in SEGMENTS},
        stats={f"{k[0]}|{k[1]}|{k[2]}": v for k, v in stats.items()},
        draws=rows)), indent=1))
    print(f"\ntables + raw per-draw records -> {OUT_PATH}")
    if determinism_check:
        rows2 = sweep(n)
        print("determinism-check:",
              "OK (two full sweeps identical)" if rows == rows2 else "FAIL")
        if rows != rows2:
            raise SystemExit("two sweeps differ")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=N_DEFAULT)
    ap.add_argument("--skip-gates", action="store_true",
                    help="jump straight to the sweep (development use)")
    ap.add_argument("--determinism-check", action="store_true",
                    help="run the whole sweep twice and require identical records")
    args = ap.parse_args()
    main(n=args.n, skip_gates=args.skip_gates,
         determinism_check=args.determinism_check)

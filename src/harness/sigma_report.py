"""Sigma-head report: gates, calibration, trust correlation, off-manifold probes.

    uv run python -m harness.sigma_report                  # gates + everything
    uv run python -m harness.sigma_report --skip-gates     # development use
    uv run python -m harness.sigma_report --check-train    # + full retrain check

Sections, in order:

1. GATES, before any analysis: (a) cv-kf reproduces GOLDEN — the control
   condition holds; (b) HorizonNetSigma's tracks are BITWISE horizonnet's on
   the eo/radar/both subsets (the head never touches the flow; proven, not
   trusted); (c) the parent's sha256 equals what the head's manifest recorded
   at train time; (d) the ship-nothing guard recomputed live — trained val
   NLL must beat the best CONSTANT sigma baseline on the val pairs, else Part
   A is a null result; (--check-train) e) the head refits to IDENTICAL
   tensors.
2. HS-A1 calibration on HELD-OUT family pairs (fresh generator seed, never
   trained on): per-axis z-score std within [0.85, 1.15], 95% coverage within
   [93, 97]%; per-rung rms-z shows WHERE any misfit lives.
3. HS-A2/A3 trust block on the LIVE seed-7 run: sigma(s, 2 s), the
   composition gap, and the true 2 s coast error, all on the SAME events
   with the SAME cut as the guide's gap/error scatter (t >= burn-in,
   t + T < DT_END; Pearson on logs, figure's own floors).
       HS-A2  sigma carries trust signal iff corr(sigma, error) >=
              corr(gap, error); a near-constant sigma CONFIRMS instead the
              identifiability diagnosis from the ensemble entry (a confident
              family teaches its heads nothing to be unsure about) and the
              gap stays primary.
       HS-A3  complementary, not redundant: partial correlation of sigma
              with true error GIVEN the gap, materially nonzero (|r| >= 0.2,
              pre-registered); else the head drops from the runtime answer
              and the submission says the gap suffices.
4. HS-A4 off-manifold probes: states produced by bearing-only filtered runs
   (anisotropic posteriors) and episodic runs (post-silence covariance
   shapes) — does sigma inflate where posterior shape leaves the training
   manifold? Either outcome feeds the runtime-detector section; a quiet head
   off-manifold is the honest limitation of learned scatter. The 1.5x
   inflation FLAG below is descriptive, NOT pre-registered.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from . import data, evals, loop
from .data import BURN_IN, DT_END
from .data_bearing import events_with_rf
from .data_episodes import episode_stream_stats, events_with_episodes
from .implementations import REGISTRY
from .implementations import horizonnet as hz
from .implementations import sigma_head as sh

#: the horizon every hypothesis below is cut at (matches the guide's cuts).
T_SIGMA = 2.0
#: log-floor constants of the guide's gap/error scatter, reused verbatim so
#: the two channels' correlations are measured identically.
FLOOR_GAP, FLOOR_ERR, FLOOR_SIG = 1e-4, 1e-2, 1e-2
#: HS-A3 materiality bar (pre-registered in HANDOFF_SIGMA_SWEEP §A.5).
PARTIAL_R_BAR = 0.2
#: descriptive off-manifold inflation flag (NOT pre-registered).
INFLATE_FLAG = 1.5
Z95 = 1.959964
OUT_PATH = Path(__file__).resolve().parents[2] / "info" / "sigma_report.json"


# ------------------------------------------------------------------ helpers
def _sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _logs_equal(la, lb):
    return len(la) == len(lb) and all(
        ta == tb and np.array_equal(xa, xb) and np.array_equal(Pa, Pb)
        for (ta, xa, Pa), (tb, xb, Pb) in zip(la, lb))


def _pearson(a, b):
    return float(np.corrcoef(a, b)[0, 1])


def _log_pearson(a, b, fa, fb):
    return _pearson(np.log(np.maximum(a, fa)), np.log(np.maximum(b, fb)))


def _partial_r_log(sig, err, gap):
    """Partial correlation of log-sigma with log-error, controlling log-gap."""
    r_se = _pearson(np.log(np.maximum(sig, FLOOR_SIG)),
                    np.log(np.maximum(err, FLOOR_ERR)))
    r_sg = _pearson(np.log(np.maximum(sig, FLOOR_SIG)),
                    np.log(np.maximum(gap, FLOOR_GAP)))
    r_eg = _pearson(np.log(np.maximum(err, FLOOR_ERR)),
                    np.log(np.maximum(gap, FLOOR_GAP)))
    return float((r_se - r_sg * r_eg)
                 / np.sqrt((1 - r_sg ** 2) * (1 - r_eg ** 2)))


def _loaded():
    mf = torch.load(sh.WEIGHTS_PATH, map_location="cpu")
    head = sh.SigmaHead().double()
    head.load_state_dict(mf["state_dict"])
    head.eval()
    return mf, head


# -------------------------------------------------------------------- gates
def check_gates(check_train=False):
    bad = []
    std = data.get_events(data.SEED)
    cv = REGISTRY["cv-kf"]()
    for mod in ("both", "eo", "radar"):
        m = evals.metrics(loop.run_tracker(
            cv, loop.subset(std, None if mod == "both" else mod)), cv.roll)
        bad += [f"golden/{b}" for b in evals.check_golden(m, mod, data.SEED)]

    for mod in ("both", "eo", "radar"):
        ev = loop.subset(std, None if mod == "both" else mod)
        a = loop.run_tracker(sh.HorizonNetSigma(), ev)
        b = loop.run_tracker(REGISTRY["horizonnet"](), ev)
        if not _logs_equal(a, b):
            bad.append(f"bitwise/sigma-head/{mod}")

    mf, head = _loaded()
    parent = sh.load_parent()
    if _sha256(hz.WEIGHTS_PATH) != mf["parent_sha256"]:
        bad.append("parent-sha/differs from manifest")
    vs, vT, vy = sh.val_pairs()
    vnll = sh._nll(head, parent, vs, vT, vy).item()
    if not vnll < mf["baseline_nll"]:
        bad.append("ship-guard/val NLL not below constant baseline")

    det_line = "skipped"
    if check_train:
        sd2, info2 = sh.fit(verbose=False)
        same = set(sd2) == set(mf["state_dict"]) and all(
            torch.equal(sd2[k], mf["state_dict"][k]) for k in sd2)
        det_line = f"{'OK' if same else 'FAIL'} ({info2['epochs_run']} epochs refit)"
        if not same:
            bad.append("train-determinism/refit tensors differ")

    g = lambda tag: any(x.startswith(tag) for x in bad)
    lines = [
        f"gate golden     : {'OK' if not g('golden') else 'FAIL'}",
        f"gate bitwise    : {'OK (HorizonNetSigma == horizonnet, 3 subsets)' if not g('bitwise') else 'FAIL'}",
        f"gate parent sha : {'OK' if not g('parent-sha') else 'FAIL'}  [{_sha256(hz.WEIGHTS_PATH)[:12]}\u2026]",
        f"gate ship-guard : {'OK' if not g('ship-guard') else 'FAIL'}"
        f"  (val NLL {vnll:.4f} < constant baseline {mf['baseline_nll']:.4f})",
        f"gate retrain    : {det_line}",
    ]
    return lines, bad, mf, head, parent


# -------------------------------------------------------------------- blocks
def hs_a1(head, parent):
    print("\n=== HS-A1: calibration on held-out family pairs ===")
    s, T, y = hz._build_pairs(np.random.default_rng(sh.VAL_HOLDOUT_SEED),
                              32, 256, hz.STREAM_TRACKS)
    r, sig = sh.eval_pairs(head, parent, s, T, y)
    z = r / sig
    res = {}
    oks = []
    for d, nm in enumerate(("x", "y")):
        zd = z[:, d]
        cov = 100.0 * float(np.mean(np.abs(zd) <= Z95))
        ok = 0.85 <= float(np.std(zd)) <= 1.15 and 93.0 <= cov <= 97.0
        oks.append(ok)
        res[nm] = dict(std=float(np.std(zd)), bias=float(np.mean(zd)),
                       cover95=cov)
        print(f"  {nm}: z std {np.std(zd):.3f}  bias {np.mean(zd):+.3f}  "
              f"coverage {cov:.1f}%  {'in band' if ok else 'OUT OF BAND'}")
    rungs = {}
    tn = T.numpy()
    for Tv in hz.LADDER:
        m = tn == Tv
        if m.any():
            rms = float(np.sqrt(np.mean(z[m] ** 2)))
            rungs[Tv] = dict(n=int(m.sum()), rms_z=rms)
            print(f"    T={Tv:>5} s: n={int(m.sum()):>6}  pooled rms z {rms:.3f}")
    verdict = "PASS" if all(oks) else "FAIL"
    print(f"verdict HS-A1 (calibrated in-distribution): {verdict}")
    return dict(res, per_rung=rungs, verdict=verdict,
                n=int(len(z)))


def _trust_events(sig_trk):
    """The guide-scatter cut, exactly: frozen both-run entries with
    t >= BURN_IN and t + T < DT_END."""
    log = loop.run_tracker(sig_trk, data.get_events(data.SEED))
    rows = []
    for tm, x, _P in log:
        if tm < BURN_IN or tm + T_SIGMA >= DT_END:
            continue
        rows.append(dict(
            t=float(tm),
            gap=float(sig_trk.compose_gap(x, T_SIGMA)),
            err=float(np.linalg.norm(
                sig_trk.roll(x, T_SIGMA)[:2] - data.truth(tm + T_SIGMA)[:2])),
            sig=float(np.linalg.norm(sig_trk.sigma(x, T_SIGMA))),
            seg=evals.segment_of(tm)))
    return rows


def hs_a23(rows):
    print(f"\n=== HS-A2/A3: sigma vs composition gap as trust signal "
          f"(live seed-7 run, T = {T_SIGMA:.0f} s, n = {len(rows)}) ===")
    pick = lambda key: np.array([r[key] for r in rows])
    sig, err, gap = pick("sig"), pick("err"), pick("gap")
    st = np.array([r["seg"] == "straight" for r in rows])

    def block(mask, label):
        rg = _log_pearson(gap[mask], err[mask], FLOOR_GAP, FLOOR_ERR)
        rs = _log_pearson(sig[mask], err[mask], FLOOR_SIG, FLOOR_ERR)
        pr = _partial_r_log(sig[mask], err[mask], gap[mask])
        print(f"  {label:<16} corr(gap, err) {rg:+.2f}   "
              f"corr(sigma, err) {rs:+.2f}   partial r(sigma | gap) {pr:+.2f}")
        return rg, rs, pr

    rg_a, rs_a, pr_a = block(np.ones(len(rows), bool), "all segments")
    rg_s, rs_s, pr_s = block(st, "straight only")
    q10, q90 = np.percentile(sig, [10, 90])
    spread = float(q90 / q10)
    print(f"  sigma spread: p10 {q10:.2f} m, median {np.median(sig):.2f} m, "
          f"p90 {q90:.2f} m  (p90/p10 = {spread:.1f})")

    a2 = rs_a >= rg_a
    near_const = spread < 1.5
    if near_const:
        v2 = (f"NEAR-CONSTANT SIGMA — confirms the ensemble entry's "
              f"identifiability diagnosis; the gap stays primary "
              f"(corr {rs_a:+.2f} vs {rg_a:+.2f})")
    else:
        v2 = (f"{'PASS' if a2 else 'FAIL'} — corr(sigma, err) "
              f"{rs_a:+.2f} {'>=' if a2 else '<'} corr(gap, err) {rg_a:+.2f}")
    print(f"verdict HS-A2 (carries trust signal): {v2}")

    a3_pos = pr_a >= PARTIAL_R_BAR
    a3_neg = pr_a <= -PARTIAL_R_BAR
    if a3_pos:
        v3 = f"complementary (partial r {pr_a:+.2f} >= +{PARTIAL_R_BAR})"
    elif a3_neg:
        v3 = (f"CONFLICTS with the gap given it (partial r {pr_a:+.2f} <= "
              f"-{PARTIAL_R_BAR}) — sigma is flat where the gap fires "
              f"(mid-turn); the two channels disagree about trust there")
    else:
        v3 = (f"redundant given the gap (partial r {pr_a:+.2f}) — drop the "
              f"head from the runtime answer; the gap suffices")
    print(f"verdict HS-A3 (complementary, not redundant): {v3}")
    return dict(r_gap=rg_a, r_sigma=rs_a, partial_r=pr_a,
                r_gap_straight=rg_s, r_sigma_straight=rs_s,
                partial_r_straight=pr_s, sigma_p10=float(q10),
                sigma_med=float(np.median(sig)), sigma_p90=float(q90),
                near_constant=bool(near_const), a2_pass=bool(a2),
                a3_pass=bool(a3_pos), a3_conflict=bool(a3_neg))


def _sigma_list(sig_trk, log, pred=None):
    out = []
    for tm, x, _P in log:
        if tm < BURN_IN or tm + T_SIGMA >= DT_END:
            continue
        if pred is not None and not pred(float(tm)):
            continue
        out.append(float(np.linalg.norm(sig_trk.sigma(x, T_SIGMA))))
    return out


def _in_spans(t, spans):
    return any(a <= t < b for a, b in spans)


def hs_a4(ref_rows):
    print(f"\n=== HS-A4: does sigma inflate off the training manifold? "
          f"(reference median {np.median([r['sig'] for r in ref_rows]):.2f} m) ===")
    ref_med = float(np.median([r["sig"] for r in ref_rows]))
    res = {"reference_median": ref_med}
    probes = []

    merged = events_with_rf(data.SEED)
    for name in ("cv-kf-rf", "horizonnet-rf"):
        log = loop.run_tracker(REGISTRY[name](), loop.subset(merged, "bearing"))
        sigs = _sigma_list(sh.HorizonNetSigma(), log)
        probes.append((f"{name}, bearing-only", sigs))

    spans = episode_stream_stats(data.SEED)["unwatched_spans"]
    log_ep = loop.run_tracker(sh.HorizonNetSigma(), events_with_episodes(data.SEED))
    probes.append((
        "horizonnet, episodic silences",
        _sigma_list(sh.HorizonNetSigma(), log_ep,
                    pred=lambda t: _in_spans(t, spans))))
    probes.append((
        "horizonnet, episodic watched",
        _sigma_list(sh.HorizonNetSigma(), log_ep,
                    pred=lambda t: not _in_spans(t, spans))))

    flagged = []
    for label, sigs in probes:
        if not sigs:
            continue
        med = float(np.median(sigs))
        fac = med / ref_med
        res[label.split(",")[0].replace(" ", "_") + "_detail"] = dict(
            label=label, n=len(sigs), median=med,
            p90=float(np.percentile(sigs, 90)), factor=fac)
        mark = " <-- inflated" if fac > INFLATE_FLAG else ""
        if fac > INFLATE_FLAG:
            flagged.append(label)
        print(f"  {label:<34} n={len(sigs):>4}  median {med:6.2f} m "
              f"(p90 {np.percentile(sigs, 90):7.2f})  x{fac:.2f}{mark}")
    if flagged:
        print("verdict HS-A4: sigma INFLATES off-manifold where flagged — "
              "a usable distribution-shift flag, with the caveat that it was "
              "never tested against FALSE alarms on this run.")
    else:
        print("verdict HS-A4: quiet head off-manifold — learned scatter does "
              "not know it left its training support; stated as the honest "
              "limitation of the third channel.")
    return res


# --------------------------------------------------------------------- main
def main(skip_gates=False, check_train=False):
    if not skip_gates:
        lines, bad, mf, head, parent = check_gates(check_train)
        print("\n".join(lines))
        if bad:
            raise SystemExit("GATE FAILURE:\n  " + "\n  ".join(bad))
    else:
        mf, head = _loaded()
        parent = sh.load_parent()

    a1 = hs_a1(head, parent)
    rows = _trust_events(sh.HorizonNetSigma())
    a23 = hs_a23(rows)
    a4 = hs_a4(rows)

    OUT_PATH.write_text(json.dumps(dict(
        manifest={k: v for k, v in mf.items() if k != "state_dict"},
        hs_a1=a1, hs_a23=a23, hs_a4=a4, trust_rows=rows), indent=1))
    print(f"\nblocks + raw per-event records -> {OUT_PATH}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--skip-gates", action="store_true",
                    help="jump straight to the report (development use)")
    ap.add_argument("--check-train", action="store_true",
                    help="refit the head and require identical tensors")
    args = ap.parse_args()
    main(skip_gates=args.skip_gates, check_train=args.check_train)

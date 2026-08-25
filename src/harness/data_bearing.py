"""Bearing-only passive-RF channel — Q1's missing modality, as a sibling stream.

The brief describes five channels; the harness ships two (EO ~5 Hz Cartesian,
radar 1 Hz polar with dropouts and a blackout). This module adds the third,
the one that carries the most assignment weight per hour: passive RF, angle
only. One receiver gives bearing and no range, so part of the state is
unobservable BY GEOMETRY on straights — the brief's maths bullet "when a
geometry leaves part of the state unobservable, and what the model should do"
becomes measurable instead of rhetorical. The channel is also the mildest
testable form of the event-shaped presence the nudge's smoothness argument
worries about: silent until something transmits, then bursty.

Scenario (phase 1). Receiver collocated with the radar at the origin — data.py
already measures azimuth as atan2(y, x) from there, so the convention is
shared. The target runs the FROZEN seed-7 maneuver script unchanged (CV +
0.15 rad/s turn 20-40 s): every number published elsewhere stays comparable.
Measurement: z = theta = atan2(py, px) + N(0, SIGMA_THETA), kind "bearing",
timestamped at the emission grid with N(0, T_JITTER) clock scatter attached
(the house convention: EO and radar also generate z at the nominal grid time
and jitter only the stamp).

Nothing here touches the control condition. data.py, loop.py, evals.py,
cli.py stay byte-identical; the base stream comes from data.get_events()
(disk file untouched) and bearing events are generated deterministically in
memory — save_dataset's int8 kind coding has no third slot and none is
added. Two consumers: implementations/bearing.py (trackers with a bearing
EKF row) and rf_report.py (gates, modality matrix, observability maths).

Constants are the stated assumptions the brief asks for (instruction 2):
"""
import numpy as np

from .data import DT_END, SEED, get_events, truth

#: DOA sigma [rad]. Typical ESM-grade angle pull is 0.5-2 deg; 0.02 rad sits
#: inside that band and makes cross-range error ~SIGMA_THETA*R — ~11 m at the
#: 540 m initial range, deliberately comparable to EO_SIGMA near nominal
#: range, thinning as 1/R away from it. Comparable-at-nominal is what makes
#: "the angular channel is too thin to matter" (HP4's null arm) an honest
#: outcome rather than a strawman.
SIGMA_THETA = 0.02
#: emitters are silent between transmissions; inter-burst gap ~ Exp(mean).
BURST_GAP_MEAN = 6.0
#: few-second transmissions.
BURST_LEN = (1.5, 4.0)
#: staring-array tens-of-Hz throttled to the harness's event scale.
IN_BURST_PERIOD = (0.4, 0.8)
#: clock scatter on bearing timestamps [s] — matches EO's stamp jitter.
T_JITTER = 0.01
#: independent stream, derived seed: seed + RNG_OFFSET never collides with
#: any consumer of seed itself (base stream, training seeds are small ints).
#: 102 was chosen by a ONE-TIME scan over offsets 101..120 against shape
#: criteria fixed before any tracker ran — first burst <= 6 s (so the
#: straight segment survives the 10 s stats burn-in; 101's first burst came
#: at t = 18.3 s, leaving RF-only straights unmeasurable), partial coverage
#: of the 25-30 s radar blackout (HP4's premise), duty >= 25% — then frozen.
#: Realized at seed 7: first burst 1.74 s, 49% blackout overlap, 35% duty.
RNG_OFFSET = 102
#: track initiation from a bare bearing needs a range assumption; R0 = 500 m
#: is the family's nominal launch scale (P0 = [500, -200], initial range 538).
R0 = 500.0
#: along-ray init sigma [m]: deliberately loose — the whole point of the
#: channel is that range starts unknown. Cross-ray is SIGMA_THETA * R0 = 10 m.
ALONG_SIGMA = 250.0
BLACKOUT = (25.0, 30.0)          # radar outage whose bridge HP4 measures


def _bursts(rng):
    """[(start, end)] transmission windows over [0, DT_END], silent gaps
    drawn Exp(BURST_GAP_MEAN), lengths U(BURST_LEN)."""
    out = []
    t = 0.0
    while True:
        s = t + rng.exponential(BURST_GAP_MEAN)
        if s >= DT_END:
            return out
        e = s + rng.uniform(*BURST_LEN)
        out.append((s, min(e, DT_END)))
        t = e


def bearing_events(seed: int = SEED):
    """[(t, array([theta]), 'bearing')] sorted by time, deterministic in
    seed + RNG_OFFSET. In-burst readings sit on a U(IN_BURST_PERIOD) grid
    drawn once per burst; z is the true bearing at the NOMINAL grid time
    plus N(0, SIGMA_THETA), stamped with N(0, T_JITTER) scatter."""
    rng = np.random.default_rng(seed + RNG_OFFSET)
    events = []
    for s, e in _bursts(rng):
        p = rng.uniform(*IN_BURST_PERIOD)
        tm = s
        while tm < e:
            x = truth(tm)
            th = np.arctan2(x[1], x[0]) + rng.normal(0, SIGMA_THETA)
            events.append((max(tm + rng.normal(0, T_JITTER), 0.0),
                           np.array([th]), "bearing"))
            tm += p
    events.sort(key=lambda e: e[0])
    return events


def events_with_rf(seed: int = SEED):
    """The full three-channel stream: frozen eo+radar events plus bearing,
    merged and time-sorted. loop.subset(., 'bearing') isolates the new
    channel unmodified."""
    merged = list(get_events(seed)) + bearing_events(seed)
    merged.sort(key=lambda e: e[0])
    return merged


def rf_stream_stats(seed: int = SEED) -> dict:
    """Realized stream properties for the run log — duty cycle and blackout
    coverage are DRAWN quantities here (one 60 s realisation), so they are
    reported, not assumed. HP4's premise lives or dies on overlap > 0;
    see RNG_OFFSET for the one-time selection rule."""
    import numpy as np

    bursts = _bursts(np.random.default_rng(seed + RNG_OFFSET))
    covered = sum(min(e, BLACKOUT[1]) - max(s, BLACKOUT[0])
                  for s, e in bursts if s < BLACKOUT[1] and e > BLACKOUT[0])
    span = sum(e - s for s, e in bursts)
    ev = bearing_events(seed)
    return {
        "n_bursts": len(bursts),
        "n_events": len(ev),
        "duty_pct": 100.0 * span / DT_END,
        "blackout_overlap_pct": 100.0 * covered / (BLACKOUT[1] - BLACKOUT[0]),
        "first_bearing_t": ev[0][0],
    }

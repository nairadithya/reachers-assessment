"""Episodic EO (event structure) — Q1's abrupt-presence toggling, as a stream.

The brief's "two things that make this different", item one: *a track begins.
A detection is either present or it is not.* The submission answers that
sentence with the bearing channel (thinness of information) and — until now —
with prose (the smoothness argument the nudge concedes an event channel
breaks). This module turns it into numbers on the DENSE channel: EO/IR is a
camera on a steerable gimbal, so an object is either being watched or it is
not, and the transition is abrupt. Multi-second watched episodes alternate
with multi-second unwatched spans; target dynamics and radar sweeps are
unchanged. Availability lives in the data layer: the Tracker contract
(`predict_to(t)` per event timestamp, coast via `roll`) already absorbs
presence toggling, so every registered tracker participates unchanged.

Single-variable change against the frozen scenario (data.py is a control
condition — see AGENTS.md):
"""
import numpy as np

from .data import DT_END, SEED, get_events

#: watched episode length [s]: multi-second stares between slews.
WATCH = (8.0, 15.0)
#: unwatched span length [s]: long enough that Q-dominated coasts matter
#: (the dense ~5 Hz channel drops to nothing while the 1 Hz radar carries on).
UNWATCHED = (4.0, 10.0)
#: independent schedule seed: seed + EPISODES_OFFSET never collides with any
#: consumer of seed itself. 7 was chosen by a ONE-TIME scan over offsets
#: 1..300 against shape criteria fixed before any tracker ran (>= 3
#: transitions; >= 1 unwatched span >= 5 s inside the straight stats window
#: [10, 20]; >= 1 unwatched span touching the turn [20, 40] or recovery
#: [40, 45]; duty 40-70%) — then frozen. Realized at seed 7: 5 transitions,
#: duty 65%, unwatched 13.82-19.98 / 32.90-42.06 / 54.55-60.0 (the trailing
#: segment the draw leaves open, reported not assumed). Neither unwatched
#: span overlaps the radar blackout [25, 30], so every silence here is a
#: clean "dense channel off, sparse channel on" — no total-information gap.
EPISODES_OFFSET = 7


def _schedule(rng):
    """(watched, unwatched) windows over [0, DT_END]. Starts watched at t=0,
    alternates U(WATCH) stares with U(UNWATCHED) gaps, clips to [0, DT_END];
    whichever side the draw leaves open at the end stays open (reported, not
    assumed — see episode_stream_stats)."""
    watched = []
    t = 0.0
    while True:
        e = t + rng.uniform(*WATCH)
        watched.append((t, min(e, DT_END)))
        if e >= DT_END:
            break
        g = e + rng.uniform(*UNWATCHED)
        if g >= DT_END:
            break
        t = g
    unwatched = []
    prev = 0.0
    for a, b in watched:
        if a > prev:
            unwatched.append((prev, a))
        prev = b
    if prev < DT_END:
        unwatched.append((prev, DT_END))
    return watched, unwatched


def _in_watched(t, watched):
    return any(a <= t < b for a, b in watched)


def _filter_watched(events, watched):
    """Drop every EO plot whose timestamp falls in an unwatched span; all
    other kinds pass through bit-exactly. The only operation the episodic
    stream performs on the base stream — a pure in-memory filter."""
    return [e for e in events if e[2] != "eo" or _in_watched(e[0], watched)]


def events_with_episodes(seed: int = SEED):
    """The episodic stream: frozen eo+radar events with EO plots inside
    unwatched spans dropped. Radar (and bearing, when merged downstream)
    pass through untouched. Deterministic in seed + EPISODES_OFFSET."""
    watched, _ = _schedule(np.random.default_rng(seed + EPISODES_OFFSET))
    return _filter_watched(get_events(seed), watched)


def episode_stream_stats(seed: int = SEED) -> dict:
    """Realized schedule properties for the run log — duty, switch times and
    the span list are DRAWN quantities here (one 60 s realisation), so they
    are reported, not assumed (the same stance as rf_stream_stats)."""
    watched, unwatched = _schedule(np.random.default_rng(seed + EPISODES_OFFSET))
    base = get_events(seed)
    ev = events_with_episodes(seed)
    n_eo = lambda es: sum(1 for e in es if e[2] == "eo")
    switches = sorted(x for w in unwatched for x in w
                      if 0.0 < x < DT_END)          # interior toggles only
    return {
        "n_windows": len(watched),
        "n_unwatched": len(unwatched),
        "n_transitions": len(switches),
        "switch_times": switches,
        "unwatched_spans": unwatched,
        "duty_pct": 100.0 * sum(b - a for a, b in watched) / DT_END,
        "n_eo_base": n_eo(base),
        "n_eo_episodic": n_eo(ev),
        "n_eo_removed": n_eo(base) - n_eo(ev),
        "n_events": len(ev),
    }
"""The frozen experimental harness.

Everything here is a control condition of the experiment: the event-driven
loop that every tracker must run through, unchanged. Only the Tracker differs
across implementations.
"""
from collections.abc import Callable

LogEntry = tuple[float, "object", "object"]
Log = list[LogEntry]


def subset(events, keep: str | None):
    """Filter the event stream to one sensor kind (None = keep everything)."""
    return events if keep is None else [e for e in events if e[2] == keep]


def run_tracker(tracker, events) -> Log:
    """Event-driven loop: initiate from the first plot, then for each event
    predict to its own timestamp and update. Returns [(t, x, P), ...]."""
    t0, z0, kind0 = events[0]
    tracker.initiate(t0, z0, kind0)
    log = [(t0, *tracker.estimate())]
    for t, z, kind in events[1:]:
        tracker.predict_to(t)
        tracker.update(z, kind)
        log.append((t, *tracker.estimate()))
    return log


def horizon_errors(log: Log, roll: Callable, horizons, truth_fn) -> dict:
    """Open-loop RMSE per horizon: roll each estimate T seconds ahead with no
    measurements and compare against ground truth at t+T.

    roll(x, T) -> predicted state at t+T; provided by the tracker so every
    implementation is judged on ITS OWN rollout, not on F_of."""
    out = {h: [] for h in horizons}
    for tm, x, _P in log:
        for h in horizons:
            if tm + h <= log[-1][0]:
                out[h].append((roll(x, h)[:2] - truth_fn(tm + h)[:2]))
    return out

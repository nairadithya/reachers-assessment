"""Scenario definition and dataset persistence.

Single source of truth for the experiment: scenario constants, analytic ground
truth, and the two-sensor event stream. The generated dataset is cached to disk
so every implementation is validated against byte-identical data.
"""
from pathlib import Path

import numpy as np

# ----------------------------------------------------------------- scenario
SEED = 7
DT_END = 60.0
TURN_START, TURN_END = 20.0, 40.0
OMEGA = 0.15                                   # rad/s turn rate -> 3 m/s^2 lateral
P0 = np.array([500.0, -200.0])                 # start position [m]
V0 = np.array([20.0, 0.0])                     # start velocity [m/s]
SIGMA_A = 0.5                                  # process-noise intensity [m/s^2]

RADAR_PERIOD, RADAR_MISS, RADAR_BLACKOUT = 1.0, 0.20, (25.0, 30.0)
RADAR_SIGMA = np.array([12.0, 0.007])          # range [m], azimuth [rad]
EO_RATE, EO_SIGMA = 0.2, 10.0                  # mean period [s], position noise [m]

KIND_EO, KIND_RADAR = 0, 1                     # encoding used in dataset files
KIND_NAME = {KIND_EO: "eo", KIND_RADAR: "radar"}

# ------------------------------------------------------------- evaluation
CHI2_LO, CHI2_HI = 0.484, 11.143               # 95% band, chi^2 with 4 dof
BURN_IN = 10.0                                 # skip track-init transient in stats
RECOVER = 5.0                                  # post-turn recovery window
SEGMENTS = ("straight", "turn", "recovery")

DATA_DIR = Path(__file__).resolve().parents[2] / "data"


def dataset_path(seed: int) -> Path:
    return DATA_DIR / f"events_seed{seed}.npz"


# -------------------------------------------------------------- ground truth
def _straight(x, dt):
    F = np.eye(4)
    F[0, 2] = F[1, 3] = dt
    return F @ x


def _turn(x, dt):
    a = OMEGA * dt
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    c = x[:2] + np.array([-x[3], x[2]]) / OMEGA    # turn centre, left of velocity
    return np.concatenate([c + R @ (x[:2] - c), R @ x[2:]])


def truth(t):
    """Exact state [px, py, vx, vy] at time t, by segment-wise integration."""
    x = np.concatenate([P0, V0]).astype(float)
    t0 = 0.0
    for t1, step in ((TURN_START, _straight), (TURN_END, _turn), (np.inf, _straight)):
        x = step(x, min(t, t1) - t0)
        t0 = t1
        if t <= t1:
            return x


# ------------------------------------------------------------- event stream
def make_events(seed: int = SEED) -> list[tuple[float, np.ndarray, str]]:
    """(timestamp, measurement, kind) tuples, sorted by time."""
    rng = np.random.default_rng(seed)
    events = []
    t = 0.0
    while t < DT_END:                                          # EO/IR, aperiodic
        tm = max(t + rng.normal(0, 0.01), 0.0)
        events.append((tm, truth(t)[:2] + rng.normal(0, EO_SIGMA, 2), "eo"))
        t += EO_RATE * rng.uniform(0.7, 1.3)
    for k in range(1, int(DT_END / RADAR_PERIOD)):             # radar, near 1 Hz
        t = k * RADAR_PERIOD
        if rng.random() < RADAR_MISS or RADAR_BLACKOUT[0] <= t < RADAR_BLACKOUT[1]:
            continue                                           # missed sweep
        x = truth(t)
        z = np.array([np.hypot(x[0], x[1]), np.arctan2(x[1], x[0])]) + rng.normal(0, RADAR_SIGMA)
        events.append((t + rng.normal(0, 0.02), z, "radar"))
    events.sort(key=lambda e: e[0])
    return events


# --------------------------------------------------------------- persistence
def save_dataset(events, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    kind_code = {"eo": KIND_EO, "radar": KIND_RADAR}
    np.savez(
        path,
        times=np.array([e[0] for e in events]),
        kinds=np.array([kind_code[e[2]] for e in events], dtype=np.int8),
        measurements=np.stack([e[1] for e in events]).astype(np.float64),
        seed=np.array(path.stem.split("seed")[-1], dtype=int),
    )


def load_dataset(path: Path) -> list[tuple[float, np.ndarray, str]]:
    d = np.load(path)
    return [
        (float(t), z.copy(), KIND_NAME[int(k)])
        for t, k, z in zip(d["times"], d["kinds"], d["measurements"], strict=True)
    ]


def get_events(seed: int = SEED, refresh: bool = False) -> list[tuple[float, np.ndarray, str]]:
    """Load the frozen dataset for `seed`, generating and caching it if absent."""
    path = dataset_path(seed)
    if refresh or not path.exists():
        save_dataset(make_events(seed), path)
    return load_dataset(path)

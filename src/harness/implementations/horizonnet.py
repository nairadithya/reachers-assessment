"""HorizonNet: the learned predict step — one network f(s, T) for any horizon.

The assignment's offered direction, taken up in the harness's own terms:
train a single network f(s, T) that maps the observable state to the state T
seconds later in one forward pass, with T a continuous conditioning input,
supervised against ground truth over a ladder of horizons closed under
halving. True dynamics compose, so f(s, T) and f(f(s, T/2), T/2) should agree
where the model is reliable; their disagreement is a trust signal with no
labels, no calibration set, and no second network. Chapters 9 and 10 learned
the update side (mode mixture, residual gain); this module finally learns
the predict side, which is where cv-kf's coast metric and turn failure
actually live.

Architecture. The flow is an exact coordinated-turn transition whose rate is
the network's only output,

    f(s, T) = CT(s, T, omega(s, T)),   omega = W_MAX . tanh(g_theta(s, T)),

with the rate bounded to W_MAX = 0.25 rad/s — the scripted family's turn
menu as a bound instead of a bank. Three properties are bought by this
choice, each one a failure of an earlier residual-on-CV variant that was
trained, measured, and discarded:

+ *Zero-init is the baseline.* g's output layer starts at zero, so omega = 0,
  CT = F_cv bit-exactly, and the untrained tracker reproduces cv-kf's golden
  numbers to the last digit. Any regression below the baseline is a bug.
+ *Small-step recursion is a rotation.* A learned residual on the CV step
  needs a constant bound at T = 8 s, which leaves ~0.5 m/s of velocity
  residual available at the 0.2 s steps the event loop actually takes; the
  filter compounds that per-step bias three hundred times into a velocity
  random walk (measured: velocity 20 -> 0 m/s over 80 steps, straight RMSE
  70 m). The rate form cannot change speed at all: chained small steps
  integrate a rate field, exactly what an ODE does.
+ *T = 0 is the identity, structurally.* CT with a zero interval is the
  identity for any rate; no gate, no epsilon.

What the state knows. The family fixes P0 and V0, so (p, v) pins down where
in the schedule the target sits: a velocity rotated CCW from V0 with a
matching position says "left turn on (or just ended)" and the flow curves
accordingly; a post-turn state says "straight ahead". The rate the net
should report is the schedule-average over the next T seconds — hence T is
an input to omega, not just to the transition: the average rate over 2 s of
a turn ending in 1 s is half the instantaneous one. Input corruption is
rung-aware (sigma . min(1, T/1 s), plus a velocity-rotation jitter): the
rotation a rung teaches must stay above the scatter it is buried in, or the
small-T rate is unidentifiable (see NOISE_SIGMA / ROT_JITTER_MAX — each
documents the measured failure it fixes). Training pairs come from two
sources with disjoint jobs:

+ *True states + rung-aware scatter + velocity-rotation jitter, every rung*
  — the physical flow, plus the catch-up semantics: rate = omega - dtheta/T
  on a mis-aimed velocity, so the field rotates a lagging or overshooting
  estimate back toward the truth (saturated at the bound, hence bounded).
  This is what predict_to consumes at the 0.1-1 s event gaps.
+ *cv-kf filtered states from fresh family streams (all three modality
  regimes), rungs T >= 2 s only* — the flow as roll() sees it: conditioned
  on a *stale* estimate, the best rotation must both catch up (the
  estimate's velocity lags the truth by delta-theta) and curve. The rate
  form makes this supervision safe where the residual form was not: a
  stale state's bias is an O(1)-in-T displacement that no rotation can
  express, so estimate-conditioned pairs are withheld below T = 2 s, where
  the catch-up rate delta-theta/T would saturate the bound anyway. The
  first trained model, supervised on true states alone, reported
  omega ~ 0.02 rad/s on the filter's own mid-turn states (truth: 0.15) —
  the estimate error distribution is 20-40 m / 5-20 m/s stale, far outside
  any zero-mean scatter, and the field simply had no support there.

Tracker. The EKF keeps everything classical: predict_to propagates the mean
through f and P through the CT transition Jacobian at the *frozen* learned
rate plus the baseline's own WNA Q (the full autograd Jacobian, which
includes the d(omega)/ds feedback, was measured to put -0.12 on the v_y
diagonal at turn start — the rate field's steepness is epistemic schedule
uncertainty, not physical dynamics, and propagating P through it collapses
the velocity covariance geometrically until the filter ignores its
measurements: turn RMSE 90 m, NEES 10^4); update is cv-kf's untouched (EO
linear, radar polar with wrapped azimuth). roll(x, T) *is* f — the
harness's coast metrics finally judge a learned flow. P stays nominal, so
turn NEES stays high: the claim does not know what the flow knows.

The trust signal. The composition gap

    gap(x, T) = | f(x, T)[:2] - f(f(x, T/2), T/2)[:2] |   [metres]

is a step-doubling (Richardson-style) estimate of the flow's local error.
Its semantics in the rate form: the direct branch integrates one average
rate over T, the composed branch chains two half-horizon averages — they
agree exactly when the effective rate is stationary over the interval, and
disagree where it is changing. That is precisely where open-loop prediction
is unreliable: the turn's start and end, off-script dynamics, horizons past
the ladder. It is deliberately NOT in the training loss: penalising it
keeps accuracy but degrades the channel itself (measured: straight-segment
gap/error correlation 0.57 -> 0.36 with the consistency term on) — a trust
signal you have optimised away is not a trust signal.

One limit of the one-rate form, measured: the schedule-average rate is only
a clean function of T near the state it was trained for. Holding a mid-turn
state fixed and sweeping T, rate*T rises to 0.94 at T = 5.5 s, dips to 0.52
at T = 7 s, then climbs — non-monotonic though t+T is still inside the
turn. The "any horizon in one pass" promise holds to ~5-6 s and the gap
grows exactly as it breaks (14.7 m at T = 8 s). The gap is the meter for
that cost.

Training: `uv run python -m harness.implementations.horizonnet` writes
data/horizonnet.pt (minutes, CPU). Trajectories are integrated exactly on
the 0.125 s ladder grid from the same maneuver family as kalmannet's (rate,
sign, timing, duration randomised; the frozen seed-7 file is never read),
supervised from the two pair sources above. Each rung's loss is normalised
by that rung's own CV-baseline error scale, so the 8 s coasts cannot drown
the 0.125 s steps.

Tuning surface: HIDDEN, EPOCHS/PATIENCE/LR, LADDER, W_MAX, NOISE_SIGMA /
NOISE_T_REF, ROT_JITTER_P / ROT_JITTER_MAX, TRAJ_PER_EPOCH /
PAIRS_PER_TRAJ, and the maneuver ranges below.
"""
import argparse

import numpy as np
import torch
from torch import nn

from ..data import (DATA_DIR, DT_END, EO_RATE, EO_SIGMA, P0, RADAR_MISS,
                    RADAR_PERIOD, RADAR_SIGMA, V0)
from .base import Tracker
from .cv_kf import CvKf, Q_of, radar_H
from .registry import register

WEIGHTS_PATH = DATA_DIR / "horizonnet.pt"
HIDDEN = 64
EPOCHS = 300
PATIENCE = 50
LR = 1e-3
LR_MIN = 1e-5
GRAD_CLIP = 2.0
TRAIN_SEED = 23
VAL_SEED = 999
#: horizon ladder, closed under halving down to the 0.125 s grid: every rung
#: but the floor has T/2 in the ladder, so the composition check is evaluable
#: at every rung the harness's coast metrics use (and far beyond them). The
#: fine rungs are not composition bookkeeping — they ARE the predict step:
#: retraining without them (smallest rung 0.5 s) leaves the rate field
#: untrained at the event loop's 0.1-1 s step sizes and the turn collapses
#: toward cv-kf (RMSE 20 vs 11.6, coast 36.9 vs 21.0; ablated, measured).
LADDER = (0.125, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0)
GRID_DT = 0.125
#: learned-rate bound [rad/s]: the scripted family's menu plus headroom.
W_MAX = 0.25
#: input normalisation scales and horizon-embedding frequencies.
S_SCALE = np.array([500.0, 500.0, 20.0, 20.0])
T_FREQS = (0.25, 0.5, 1.0, 2.0)
#: loss normalisation per state component [m, m, m/s, m/s].
LOSS_SCALE = np.array([20.0, 20.0, 2.0, 2.0])
#: input scatter matched to a post-burn-in estimate error [m, m, m/s, m/s]:
#: the states roll() and predict_to() actually see. Scaled by min(1, T/T_REF)
#: per rung: the rotation a rung teaches must stay above the scatter it is
#: buried in. At T = 0.125 s the signal is 0.05 m / 0.375 m/s — under the
#: full scatter the small-T rate is unidentifiable, and the first trained
#: model's omega(s, 0.2) field was pure noise exactly where the event loop
#: lives (~0 rad/s mid-turn, rising to 0.05 rad/s on post-turn straights,
#: both wrong), while its identifiable omega(s, 2) slice tracked the true
#: rate. Small rungs therefore train near-clean on the instantaneous rate.
NOISE_SIGMA = np.array([8.0, 8.0, 2.0, 2.0])
NOISE_T_REF = 1.0
#: rotation jitter on source-A input velocities: with probability P, the
#: input velocity is rotated by U(-cap, +cap) rad (targets untouched),
#: where cap = min(MAX, W_MAX . T) — the corruption must itself be
#: expressible as a catch-up rotation at that horizon (rate = dtheta/T
#: inside the bound), else the labels saturate at +-W_MAX and poison the
#: field around every regime boundary (measured: at T = 0.125 s an
#: un-capped +-0.35 rad jitter makes omega(s, 0.2) report -0.22 rad/s —
#: nearly saturated the WRONG way — on true states 2 s into the turn).
#: The jitter teaches the catch-up semantics rate = omega - dtheta/T: a
#: filter's velocity estimate is mis-aimed by dtheta and the best rotation
#: partly undoes it. Without it, no training pair ever contained an
#: over-rotated velocity (source A is near-clean, cv-kf only lags), so the
#: small-T field's response to over-rotation was untrained extrapolation —
#: measured on the live run: +0.2 rad over-rotation moved omega(s, 0.2) the
#: WRONG way (0.03 -> 0.07 rad/s) while the estimate's velocity walked away
#: at 6 m/s on post-turn straights.
ROT_JITTER_P = 0.5
ROT_JITTER_MAX = 0.35
#: true+scatter trajectories per epoch, and (state, rung) pairs per traj.
TRAJ_PER_EPOCH = 48
PAIRS_PER_TRAJ = 512
#: estimate-conditioned streams per epoch (cv-kf unrolls), per modality
#: regime, and the rungs they supervise (catch-up is representable only
#: when delta-theta/T stays inside the rate bound — hence T >= 2 s).
STREAM_TRACKS = (("both", 54), ("eo", 18), ("radar", 18))
STREAM_RUNGS = (2.0, 4.0, 8.0)
VAL_TRAJ = 32
VAL_STREAMS = (("both", 12), ("eo", 4), ("radar", 4))
#: maneuver family shown to the network (test trajectory: 0.15 rad/s, 20-40 s)
TURN_RATE_LO, TURN_RATE_HI = 0.08, 0.22
TURN_START_LO, TURN_START_HI = 10.0, 30.0
TURN_DUR_LO, TURN_DUR_HI = 12.0, 28.0
STRAIGHT_FRACTION = 0.4
BLACKOUT_LEN = 5.0

H_EO = np.zeros((2, 4))
H_EO[0, 0] = H_EO[1, 1] = 1.0
_S_SCALE_T = torch.tensor(S_SCALE, dtype=torch.float64)
_LOSS_SCALE_T = torch.tensor(LOSS_SCALE, dtype=torch.float64)
_N_STEPS = int(round(DT_END / GRID_DT))
_LADDER_STEPS = tuple(int(round(T / GRID_DT)) for T in LADDER)


# ----------------------------------------------------------- training data
def _segments(rng, n):
    """Per-trajectory [(t_start, t_end, turn_rate)] covering [0, DT_END]."""
    segs = []
    for _ in range(n):
        if rng.random() < STRAIGHT_FRACTION:
            segs.append([(0.0, np.inf, 0.0)])
            continue
        w = rng.uniform(TURN_RATE_LO, TURN_RATE_HI) * rng.choice((-1.0, 1.0))
        t0 = rng.uniform(TURN_START_LO, TURN_START_HI)
        t1 = min(t0 + rng.uniform(TURN_DUR_LO, TURN_DUR_HI), DT_END - 5.0)
        segs.append([(0.0, t0, 0.0), (t0, t1, w), (t1, np.inf, 0.0)])
    return segs


def _rate_arrays(segs, n):
    """(n, N_STEPS) rate at each grid step, from per-trajectory segments."""
    rates = np.zeros((n, _N_STEPS))
    for i, tr in enumerate(segs):
        for t0, t1, w in tr:
            k0 = int(t0 / GRID_DT)
            k1 = _N_STEPS if np.isinf(t1) else min(int(t1 / GRID_DT),
                                                   _N_STEPS)
            rates[i, k0:k1] = w
    return rates


def _truth_at(segs, t):
    """Exact state at time t for one trajectory's segment list."""
    x = np.concatenate([P0, V0]).astype(float)
    for t0, t1, w in segs:
        x = _ct_step(x, min(t, t1) - t0, w)
        if t <= t1:
            return x
    return x


def _sample_events(rng, modality="both"):
    """(events, segments) of one family member: (t, kind, z) tuples,
    time-sorted — the scenario's own clocks, dropouts and blackout."""
    segs = _segments(rng, 1)[0]
    events = []
    if modality != "radar":
        t = 0.0
        while t < DT_END:
            tm = max(t + rng.normal(0, 0.01), 0.0)
            events.append((tm, "eo",
                           _truth_at(segs, tm)[:2]
                           + rng.normal(0, EO_SIGMA, 2)))
            t += EO_RATE * rng.uniform(0.7, 1.3)
    if modality != "eo":
        b0 = rng.uniform(15.0, 35.0)
        for k in range(1, int(DT_END / RADAR_PERIOD)):
            t = k * RADAR_PERIOD
            if rng.random() < RADAR_MISS or b0 <= t < b0 + BLACKOUT_LEN:
                continue
            x = _truth_at(segs, t)
            z = np.array([np.hypot(x[0], x[1]),
                          np.arctan2(x[1], x[0])]) \
                + rng.normal(0, RADAR_SIGMA)
            events.append((t + rng.normal(0, 0.02), "radar", z))
    events.sort(key=lambda e: e[0])
    return events, segs


def _ct_step(x, dt, w):
    """Vectorised exact coordinated-turn step; w may be zero anywhere."""
    st = w * dt
    sc = np.sinc(st / np.pi)              # numpy sinc(x) = sin(pi x)/(pi x)
    a = dt * sc
    b = dt * (st / 2.0) * np.sinc(st / (2.0 * np.pi)) ** 2
    c, s = np.cos(st), np.sin(st)
    px = x[..., 0] + a * x[..., 2] - b * x[..., 3]
    py = x[..., 1] + b * x[..., 2] + a * x[..., 3]
    vx = c * x[..., 2] - s * x[..., 3]
    vy = s * x[..., 2] + c * x[..., 3]
    return np.stack([px, py, vx, vy], axis=-1)


def _trajectory_states(rng, n):
    """(n, N_STEPS+1, 4) exact family states on the 0.125 s grid."""
    rates = _rate_arrays(_segments(rng, n), n)
    x = np.tile(np.concatenate([P0, V0]).astype(float), (n, 1))
    states = np.zeros((n, _N_STEPS + 1, 4))
    states[:, 0] = x
    for k in range(_N_STEPS):
        x = _ct_step(x, GRID_DT, rates[:, k])
        states[:, k + 1] = x
    return states


def _build_pairs(rng, n_traj=TRAJ_PER_EPOCH, pairs_per_traj=PAIRS_PER_TRAJ,
                 stream_tracks=STREAM_TRACKS):
    """(inputs, rungs, targets) mixing the two supervision sources.

    Source A: true states + estimate-scale scatter, every ladder rung —
    the physical flow that predict_to consumes at event gaps.
    Source B: cv-kf filtered states from fresh family streams, long rungs
    only — the flow as roll() sees it, conditioned on stale estimates.
    """
    s_l, T_l, y_l = [], [], []

    states = _trajectory_states(rng, n_traj)                 # source A
    hi = _N_STEPS - max(_LADDER_STEPS)
    for j, kT in enumerate(_LADDER_STEPS):
        m = n_traj * pairs_per_traj
        i0 = rng.integers(0, hi + 1, m)
        i1 = i0 + kT
        tr = rng.integers(0, n_traj, m)
        src = states[tr, i0].copy()
        jit = rng.random(m) < ROT_JITTER_P                   # mis-aim the
        cap = min(ROT_JITTER_MAX, W_MAX * LADDER[j])         # velocity, but
        dth = rng.uniform(-cap, cap, m) * jit                # only by what a
        c, s = np.cos(dth), np.sin(dth)                      # catch-up rota-
        vx, vy = src[:, 2], src[:, 3]                        # tion at this
        src[:, 2] = c * vx - s * vy                          # rung can ex-
        src[:, 3] = s * vx + c * vy                          # press
        noise = NOISE_SIGMA * min(1.0, LADDER[j] / NOISE_T_REF)
        s_l.append(src + rng.normal(0, noise, src.shape))
        T_l.append(np.full(m, LADDER[j]))
        y_l.append(states[tr, i1])

    for mod, n in stream_tracks:                             # source B
        for _ in range(n):
            events, segs = _sample_events(rng, mod)
            trk = CvKf()
            t0, k0, z0 = events[0]
            trk.initiate(t0, z0, k0)
            est = [(t0, trk.estimate()[0])]
            for t, kind, z in events[1:]:
                trk.predict_to(t)
                trk.update(z, kind)
                est.append((t, trk.estimate()[0]))
            for t, xh in est:
                for T in STREAM_RUNGS:
                    if t + T <= DT_END:
                        s_l.append(xh[None, :])
                        T_l.append(np.array([T]))
                        y_l.append(_truth_at(segs, t + T)[None, :])

    s = np.concatenate(s_l)
    T = np.concatenate(T_l)
    y = np.concatenate(y_l)
    return (torch.tensor(s, dtype=torch.float64),
            torch.tensor(T, dtype=torch.float64),
            torch.tensor(y, dtype=torch.float64))


# ----------------------------------------------------------------- model
def _t_feats(T):
    """(B,) horizons -> (B, 3+2*len(T_FREQS)) fixed embedding: powers plus
    sin/cos — the rate a schedule averages to over T is built from sin(wT),
    (1-cos(wT)) pieces, so every ladder scale is representable."""
    u = (T / 8.0)[:, None]
    cols = [u, u * u, u * u * u]
    for w in T_FREQS:
        cols.append(torch.sin(w * T)[:, None])
        cols.append(torch.cos(w * T)[:, None])
    return torch.cat(cols, dim=1)


def _sinc(x):
    """sin(x)/x, stable and differentiable through the branch."""
    small = x.abs() < 1e-8
    safe = torch.where(small, torch.ones_like(x), x)
    return torch.where(small, 1.0 - x * x / 6.0, torch.sin(safe) / safe)


def _ct_flow(s, T, w):
    """Exact coordinated-turn transition of states s over T at rates w."""
    st = w * T
    a = T * _sinc(st)
    b = T * (st / 2.0) * _sinc(st / 2.0) ** 2
    c, sn = torch.cos(st), torch.sin(st)
    px = s[:, 0] + a * s[:, 2] - b * s[:, 3]
    py = s[:, 1] + b * s[:, 2] + a * s[:, 3]
    vx = c * s[:, 2] - sn * s[:, 3]
    vy = sn * s[:, 2] + c * s[:, 3]
    return torch.stack([px, py, vx, vy], dim=1)


def _ct_F(dt, w):
    """Numpy transition Jacobian of the coordinated turn at rate w (the CV
    matrix when w = 0). The rate is frozen at the operating point."""
    if abs(w) < 1e-9:
        F = np.eye(4)
        F[0, 2] = F[1, 3] = dt
        return F
    s, c = np.sin(w * dt), np.cos(w * dt)
    F = np.eye(4)
    F[0, 2], F[0, 3] = s / w, -(1 - c) / w
    F[1, 2], F[1, 3] = (1 - c) / w, s / w
    F[2, 2], F[2, 3] = c, -s
    F[3, 2], F[3, 3] = s, c
    return F


class FlowNet(nn.Module):
    """f(s, T) = CT(s, T, W_MAX tanh(g(s, T))): the whole learned world model
    is one bounded turn-rate field. Zero-init -> omega = 0 -> exactly CV."""

    def __init__(self):
        super().__init__()
        n_in = 4 + 3 + 2 * len(T_FREQS)
        self.net = nn.Sequential(
            nn.Linear(n_in, HIDDEN), nn.Tanh(),
            nn.Linear(HIDDEN, HIDDEN), nn.Tanh(),
            nn.Linear(HIDDEN, 1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def rate(self, s, T):
        """(B, 4), (B,) -> (B,) learned turn rate [rad/s]."""
        z = torch.cat([s / _S_SCALE_T, _t_feats(T)], dim=1)
        return W_MAX * torch.tanh(self.net(z))[:, 0]

    def forward(self, s, T):
        return _ct_flow(s, T, self.rate(s, T))


def _flow_loss(model, s, T, y):
    """Per-rung-normalised squared error: every ladder rung's contribution is
    scaled by that rung's own CV-baseline error scale, so the 8 s coasts
    (errors ~100 m) cannot drown the 0.125 s steps (errors ~0.1 m) — the
    steps the event loop applies three hundred times per run."""
    with torch.no_grad():
        base = s.clone()
        base[:, :2] = s[:, :2] + T[:, None] * s[:, 2:]
        be = (((base - y) / _LOSS_SCALE_T) ** 2).mean(dim=1)
        w = torch.ones_like(be)
        for Tv in LADDER:
            m = T == Tv
            if m.any():
                w[m] = 1.0 / be[m].mean().sqrt().clamp_min(1e-3)
    pred = model(s, T)
    e = (((pred - y) / _LOSS_SCALE_T) ** 2).mean(dim=1)
    return (w * e).mean()


def train(epochs=EPOCHS):
    torch.manual_seed(TRAIN_SEED)
    rng = np.random.default_rng(TRAIN_SEED)
    val = _build_pairs(np.random.default_rng(VAL_SEED), VAL_TRAJ, 128,
                       VAL_STREAMS)
    model = FlowNet().double()
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=epochs, eta_min=LR_MIN)
    best, patience = float("inf"), 0

    def val_loss():
        with torch.no_grad():
            return _flow_loss(model, *val).item()

    for epoch in range(epochs):
        model.train()
        s, T, y = _build_pairs(rng)                    # fresh family every
        tot, cnt = 0.0, 0                               # epoch: no reuse
        order = torch.randperm(len(T))
        for i in range(0, len(T), 8192):
            idx = order[i:i + 8192]
            opt.zero_grad()
            loss = _flow_loss(model, s[idx], T[idx], y[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            opt.step()
            tot += loss.item() * len(idx)
            cnt += len(idx)
        sched.step()
        vloss = val_loss()
        marker = ""
        if vloss < best - 1e-9:
            best, patience, marker = vloss, 0, " *"
            torch.save(model.state_dict(), WEIGHTS_PATH)
        else:
            patience += 1
        print(f"epoch {epoch + 1:3d}  train {tot / cnt:8.4f}  "
              f"val {vloss:8.4f}{marker}", flush=True)
        if patience >= PATIENCE:
            print(f"early stop (patience {PATIENCE})")
            break
    print(f"best val {best:.4f} -> {WEIGHTS_PATH}")


# --------------------------------------------------------------- tracker
@register
class HorizonNet(Tracker):
    name = "horizonnet"

    def __init__(self):
        if not WEIGHTS_PATH.exists():
            raise SystemExit(
                f"{WEIGHTS_PATH} missing — train first: "
                "uv run python -m harness.implementations.horizonnet")
        self.model = FlowNet().double()
        self.model.load_state_dict(
            torch.load(WEIGHTS_PATH, map_location="cpu"))
        self.model.eval()

    def _flow(self, x, T):
        """numpy (4,) + float T -> numpy (4,): one forward pass of f."""
        with torch.no_grad():
            s = torch.tensor(np.asarray(x, dtype=float))[None, :]
            t = torch.tensor([float(T)], dtype=torch.float64)
            return self.model(s, t)[0].numpy()

    def rate(self, x, T):
        """The learned turn rate at state x for horizon T [rad/s] — the
        model's one number, exposed for inspection (figures)."""
        with torch.no_grad():
            s = torch.tensor(np.asarray(x, dtype=float))[None, :]
            t = torch.tensor([float(T)], dtype=torch.float64)
            return float(self.model.rate(s, t)[0])

    def initiate(self, t, z, kind):
        if kind == "eo":
            x = np.array([z[0], z[1], 0.0, 0.0])
            P = np.diag([EO_SIGMA**2, EO_SIGMA**2, 400.0, 400.0])
        else:
            p = z[0] * np.array([np.cos(z[1]), np.sin(z[1])])
            x = np.array([p[0], p[1], 0.0, 0.0])
            P = np.diag([200.0, 200.0, 400.0, 400.0])
        self.x, self.P, self.t = x.astype(float), P.astype(float), float(t)

    def predict_to(self, t):
        dt = t - self.t
        if dt > 0.0:
            w = self.rate(self.x, dt)
            J = _ct_F(dt, w)                     # frozen-rate Jacobian: the
            self.x = self._flow(self.x, dt)      # rate is a parameter here,
            self.P = J @ self.P @ J.T + Q_of(dt) # not part of the linearisa-
        self.t = t                               # tion (see module docstring)

    def update(self, z, kind):
        if kind == "radar":
            r, th = np.hypot(self.x[0], self.x[1]), np.arctan2(self.x[1],
                                                                self.x[0])
            y = z - np.array([r, th])
            y[1] = (y[1] + np.pi) % (2 * np.pi) - np.pi
            H, R = radar_H(self.x), np.diag(RADAR_SIGMA**2)
        else:
            H, R = H_EO, EO_SIGMA**2 * np.eye(2)
            y = z - H @ self.x
        S = H @ self.P @ H.T + R
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        P = (np.eye(4) - K @ H) @ self.P
        self.P = 0.5 * (P + P.T)

    def estimate(self):
        return self.x.copy(), self.P.copy()

    def roll(self, x, T):
        return self._flow(x, T)

    def compose_gap(self, x, T):
        """Trust signal, metres: |f(x, T) - f(f(x, T/2), T/2)| on position.

        Not part of the Tracker contract; the composition check is a
        step-doubling error estimate of the learned flow, evaluated wherever
        an honesty channel is wanted (see the horizonnet chapter of the write-up).
        """
        half = self._flow(x, T / 2.0)
        composed = self._flow(half, T / 2.0)
        direct = self._flow(x, T)
        return float(np.linalg.norm(direct[:2] - composed[:2]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Train the horizonnet tracker.")
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    train(epochs=ap.parse_args().epochs)

"""SensorNet: the learned sensor-space world model — Chapter 12's experiment.

Chapters 9-11 learned pieces of the *state-space* pipeline: imm a mode
mixture on the update, kalmannet the Kalman gain, horizonnet the predict
flow. All three condition on the 4-vector x alone. This module asks the
question the pipeline never does:

    given everything the sensors have said so far, what will they say next?

and answers it with an internal representation deliberately richer than
[px, py, vx, vy]. The latent h = [x_hat(4); ctx(HIDDEN-4)] keeps the
physical state as its first four coordinates (so estimate()/roll() stay
grounded and comparable) while a GRU accumulates everything else the
sensor history carries: recent innovations, sensor identity, inter-event
timing. Formal hypotheses under test:

+ *H1 (representation beats bare state in turns).* A rate field
  conditioned on h, not bare x, should enter turns earlier than
  horizonnet — innovation residuals start bending before accumulated
  position error is visible. Target: turn RMSE below horizonnet's 11.6 m,
  ideally between it and imm's 5.2.
+ *H2 (surprise buys calibrated P).* The whitened innovation energy
  maha = e' S^-1 e is exactly "how surprised was the model by that
  sensor", measured against the covariance the filter CLAIMS. Feeding an
  EMA of it back as process-noise scaling Q <- q_mult . Q_of(dt) closes
  the loop horizonnet left open (mean knows the turn, P does not; turn
  NEES 36.6). Target: turn NEES materially below that, straight NEES kept
  near cv-kf's ~2.
+ *H3 (the coast survives).* roll() rides the same frozen-rate CT flow as
  horizonnet, so coast metrics should stay in its neighbourhood (~21 m
  turn @2 s, ~9 m recovery @2 s) unless the residual head poisons
  open-loop prediction.

Per-event architecture (deployment mirrors training op-for-op):

    predict_to(dt):  omega = W_MAX tanh(rate_head(h))      [exact CT flow]
                     x_hat <- CT(x_hat, dt, omega)
                     P <- J(dt, omega_frozen) P J' + q_mult Q(dt)
                     [q_mult = clip(1 + Q_GAIN tanh(s_ema - Q_CENTER),
                      1, Q_MAX); s_ema = EMA of past maha]
    update(z, kind): e  = z - g(x_hat)          g = KNOWN sensor map:
                     S  = H P H' + R                EO Cartesian position,
                     maha = e' S^-1 e               radar polar range/az
                     y_w = e / sqrt(diag S)     [kalmannet's whitening]
                     K  = P H' S^-1             [classical gain]
                     ctx <- GRU([y_w, kind, log1p(dt)])
                     x_hat <- x_post + RES_BOUND tanh(res_head(h', y_w))

Three inherited lessons are load-bearing (each one a measured failure in
a sibling):

+ *Additive, bounded, zero-init heads* (kalmannet's multiplicative-gain
  explosion; horizonnet's zero-init baseline): both heads pass through
  tanh with zero-initialised last layers, so the untrained tracker is
  cv-kf bit-exact and every deviation is earned. The residual head can
  nudge the posterior but never replace it.
+ *Whiten innovations by sqrt(diag S), not sensor sigma* (kalmannet):
  P dominates S, sigma-normalised azimuth features reach +-30 in turns
  and wreck the recurrent input. sqrt(diag S) is smooth and strictly
  positive (diag >= R > 0) — no eigh/detach gymnastics needed.
+ *All three modality regimes every epoch* (kalmannet/horizonnet):
  radar-only regresses otherwise.

The sensor-space prediction itself needs no new machinery — predicting
the next reading IS evaluating the known sensor map on the predicted
state, i.e. the innovation — but the training loss now supervises it
directly: every event contributes a whitened next-sensor prediction
error, so h is shaped by "what will the sensors say" and not only by
"where is the target". An auxiliary true-state term keeps x_hat honest
where sensors are sparse (radar along-track early in the run). Surprise
is centred at the chi-square-2 mean (Q_CENTER = 2): nominal tracking
leaves Q untouched and the untrained filter stays golden-adjacent.

Known risks going in — the experiment tests them rather than assuming
them away: the residual head double-counts information the Kalman gain
already used (mitigated: bounded, zero-init); context goes stale across
the radar blackout (nothing refreshes it for ~5 s); and if H2 fails the
likely mechanism is q_mult chasing its own tail — inflating Q raises S,
which deflates future maha, which deflates Q again (a thermostat that
self-cancels; watch whether s_ema ever leaves the band mid-turn).
Gradients are detached through J's rate and q_mult: P may inform
learning, but the flow's steepness must not leak into the covariance
(horizonnet's NEES 10^4 lesson).

Training: `uv run python -m harness.implementations.sensornet` writes
data/sensornet.pt (minutes on CPU). Fresh maneuver-family streams every
epoch (the frozen seed-7 file is never read), run through the exact
deployment recurrence, batched across streams by event index with
masking. Loss = mean whitened sensor NLL + STATE_W x scaled state error;
model selection on held-out validation streams.

Tuning surface: HIDDEN, EPOCHS/PATIENCE/LR, W_MAX, STATE_W, RES_BOUND,
Q_GAIN / Q_MAX / Q_CENTER / SURPRISE_TAU, stream counts, maneuver ranges.
"""
import argparse

import numpy as np
import torch
from torch import nn

from ..data import (DATA_DIR, DT_END, EO_RATE, EO_SIGMA, P0, RADAR_MISS,
                    RADAR_PERIOD, RADAR_SIGMA, V0)
from .base import Tracker
from .cv_kf import Q_of, radar_H
from .registry import register

WEIGHTS_PATH = DATA_DIR / "sensornet.pt"
#: total latent width; h[:4] is the physical state, h[4:] learned context.
HIDDEN = 48
EPOCHS = 300
PATIENCE = 50
LR = 1e-3
LR_MIN = 1e-5
GRAD_CLIP = 2.0
TRAIN_SEED = 31
VAL_SEED = 998
#: learned-rate bound [rad/s]: horizonnet's menu-plus-headroom, for a
#: like-for-like coast comparison (H3).
W_MAX = 0.25
#: state normalisation fed to the heads [m, m, m/s, m/s].
S_SCALE = np.array([500.0, 500.0, 20.0, 20.0])
#: auxiliary state-loss scale [m, m, m/s, m/s] (horizonnet convention).
LOSS_SCALE = np.array([20.0, 20.0, 2.0, 2.0])
#: weight of the true-state auxiliary term against the unit-weight whitened
#: sensor NLL. Pure sensor loss under-constrains radar-only along-track;
#: pure state loss would not shape the history channel at all.
STATE_W = 0.3
#: elementwise bound [m, m, m/s, m/s] on the additive posterior residual.
RES_BOUND = np.array([10.0, 10.0, 2.0, 2.0])
#: adaptive process noise: q_mult = clip(1 + Q_GAIN tanh(s_ema - Q_CENTER),
#: 1, Q_MAX). Centred at the chi-square-2 mean so nominal tracking leaves
#: Q alone; Q_GAIN sets how hard sustained surprise inflates Q.
Q_GAIN = 1.5
Q_MAX = 6.0
Q_CENTER = 2.0
SURPRISE_TAU = 2.0
#: fresh streams per epoch per modality regime.
STREAM_TRACKS = (("both", 54), ("eo", 18), ("radar", 18))
VAL_STREAMS = (("both", 12), ("eo", 4), ("radar", 4))
#: maneuver family shown to the network (matches horizonnet's family; the
#: test trajectory itself is 0.15 rad/s, turn 20-40 s).
TURN_RATE_LO, TURN_RATE_HI = 0.08, 0.22
TURN_START_LO, TURN_START_HI = 10.0, 30.0
TURN_DUR_LO, TURN_DUR_HI = 12.0, 28.0
STRAIGHT_FRACTION = 0.4
BLACKOUT_LEN = 5.0


# ----------------------------------------------------------- event streams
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


def _ct_step(x, dt, w):
    """Exact coordinated-turn step (numpy; w scalar or broadcastable)."""
    st = w * dt
    sc = np.sinc(st / np.pi)
    a = dt * sc
    b = dt * (st / 2.0) * np.sinc(st / (2.0 * np.pi)) ** 2
    c, s = np.cos(st), np.sin(st)
    px = x[..., 0] + a * x[..., 2] - b * x[..., 3]
    py = x[..., 1] + b * x[..., 2] + a * x[..., 3]
    vx = c * x[..., 2] - s * x[..., 3]
    vy = s * x[..., 2] + c * x[..., 3]
    return np.stack([px, py, vx, vy], axis=-1)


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


def _build_streams(rng, stream_tracks=STREAM_TRACKS):
    """List of per-stream dicts with plain-numpy event arrays."""
    out = []
    for mod, n in stream_tracks:
        for _ in range(n):
            events, segs = _sample_events(rng, mod)
            ts = np.array([e[0] for e in events])
            out.append({
                "mod": mod,
                "t": ts,
                "radar": np.array([e[1] == "radar" for e in events]),
                "z": np.stack([e[2] for e in events]),
                "truth": np.stack([_truth_at(segs, t) for t in ts]),
            })
    return out


def _pad(streams):
    """Stack variable-length streams -> (B, L, ...) float64 torch tensors
    plus a validity mask; padding is zero and masked out everywhere."""
    b = len(streams)
    lm = max(len(s["t"]) for s in streams)
    t = np.zeros((b, lm))
    radar = np.zeros((b, lm))
    z = np.zeros((b, lm, 2))
    truth = np.zeros((b, lm, 4))
    mask = np.zeros((b, lm))
    for i, s in enumerate(streams):
        n = len(s["t"])
        t[i, :n] = s["t"]
        radar[i, :n] = s["radar"]
        z[i, :n] = s["z"]
        truth[i, :n] = s["truth"]
        mask[i, :n] = 1.0
    tt = lambda a: torch.tensor(a, dtype=torch.float64)
    return tt(t), tt(radar), tt(z), tt(truth), tt(mask)


# ------------------------------------------------------------------ model
def _sinc(x):
    """sin(x)/x, stable and differentiable through the branch."""
    small = x.abs() < 1e-8
    safe = torch.where(small, torch.ones_like(x), x)
    return torch.where(small, 1.0 - x * x / 6.0, torch.sin(safe) / safe)


def _wrap(a):
    """Wrap angles to (-pi, pi]."""
    return (a + np.pi) % (2.0 * np.pi) - np.pi


def _ct_flow(x, dt, w):
    """Batched exact coordinated-turn flow (B,4),(B,),(B,) -> (B,4)."""
    st = w * dt
    a = dt * _sinc(st)
    b = dt * (st / 2.0) * _sinc(st / 2.0) ** 2
    c, sn = torch.cos(st), torch.sin(st)
    px = x[:, 0] + a * x[:, 2] - b * x[:, 3]
    py = x[:, 1] + b * x[:, 2] + a * x[:, 3]
    vx = c * x[:, 2] - sn * x[:, 3]
    vy = sn * x[:, 2] + c * x[:, 3]
    return torch.stack([px, py, vx, vy], dim=1)


def _ct_J_batch(dt, w):
    """Batched CT transition Jacobian at FROZEN rate (no grad through w:
    the rate is the operating point of the linearisation, not part of it)."""
    with torch.no_grad():
        st = w * dt
        a = dt * _sinc(st)
        b = dt * (st / 2.0) * _sinc(st / 2.0) ** 2
        c, sn = torch.cos(st), torch.sin(st)
        z, o = torch.zeros_like(a), torch.ones_like(a)
        rows = ((o, z, a, -b), (z, o, b, a), (z, z, c, -sn), (z, z, sn, c))
        return torch.stack([torch.stack(r, dim=-1) for r in rows], dim=-2)


def _q_batch(dt):
    """(B,) dts -> (B,4,4) white-noise-acceleration Q (cv_kf.Q_of batched)."""
    sa2 = 0.25
    blk = torch.eye(2, dtype=torch.float64)
    top = torch.cat([blk.unsqueeze(0) * (dt**3 / 3.0)[:, None, None],
                     blk.unsqueeze(0) * (dt**2 / 2.0)[:, None, None]], dim=2)
    bot = torch.cat([blk.unsqueeze(0) * (dt**2 / 2.0)[:, None, None],
                     blk.unsqueeze(0) * dt[:, None, None]], dim=2)
    return sa2 * torch.cat([top, bot], dim=1)


class FlowNet(nn.Module):
    """h = [x_hat(scaled); ctx]; two tanh-bounded zero-init heads off h."""

    def __init__(self):
        super().__init__()
        self.ctx_dim = HIDDEN - 4
        self.gru = nn.GRUCell(4, self.ctx_dim).double()
        self.rate_head = nn.Sequential(
            nn.Linear(HIDDEN, 64), nn.Tanh(), nn.Linear(64, 1)).double()
        self.res_head = nn.Sequential(
            nn.Linear(HIDDEN + 2, 64), nn.Tanh(),
            nn.Linear(64, 4)).double()
        nn.init.zeros_(self.rate_head[-1].weight)
        nn.init.zeros_(self.rate_head[-1].bias)
        nn.init.zeros_(self.res_head[-1].weight)
        nn.init.zeros_(self.res_head[-1].bias)
        self.register_buffer("s_scale", torch.tensor(S_SCALE))
        self.register_buffer("res_bound", torch.tensor(RES_BOUND))

    def new_h(self, x0, dev):
        """(B,4) physical states -> fresh latent (context zeroed)."""
        b = x0.shape[0]
        h = torch.zeros(b, HIDDEN, dtype=torch.float64, device=dev)
        h[:, :4] = x0 / self.s_scale
        return h

    def state(self, h):
        return h[:, :4] * self.s_scale

    def rate(self, h):
        return W_MAX * torch.tanh(self.rate_head(h))[:, 0]

    def context_step(self, h, y_w, radar, log_dt):
        """Consume one whitened innovation into the context block; the
        state block passes through untouched (the caller writes the
        posterior into it afterwards)."""
        u = torch.cat([y_w, radar[:, None], log_dt[:, None]], dim=1)
        new_ctx = self.gru(u, h[:, 4:])
        return torch.cat([h[:, :4], new_ctx], dim=1)

    def residual(self, h, y_w):
        z = torch.cat([h, y_w], dim=1)
        return self.res_bound * torch.tanh(self.res_head(z))


def _sensor_model(x, is_radar):
    """g and H per row: known sensor maps (EO linear, radar polar)."""
    b = x.shape[0]
    pred_eo = x[:, :2]
    rr = torch.hypot(x[:, 0], x[:, 1])
    pred_rad = torch.stack([rr, torch.atan2(x[:, 1], x[:, 0])], dim=1)
    pred = torch.where(is_radar[:, None], pred_rad, pred_eo)
    h_eo = torch.zeros(b, 2, 4, dtype=x.dtype, device=x.device)
    h_eo[:, 0, 0] = h_eo[:, 1, 1] = 1.0
    zr, zo = torch.zeros_like(rr), torch.zeros_like(rr)
    h_rad = torch.stack([
        torch.stack([x[:, 0] / rr, x[:, 1] / rr, zr, zo], dim=1),
        torch.stack([-x[:, 1] / rr**2, x[:, 0] / rr**2, zr, zo], dim=1),
    ], dim=1)
    hb = torch.where(is_radar[:, None, None], h_rad, h_eo)
    return pred, hb


def _run_pass(model, streams, optim=None):
    """Run the DEPLOYMENT recurrence over padded streams; return the mean
    combined loss. Every line has an exact counterpart in HorizonNetTracker
    below — training cannot drift from deployment."""
    train = optim is not None
    torch.set_grad_enabled(train)
    model.train(train)
    t, radar, z, truth, mask = _pad(streams)
    dev = t.device
    b = t.shape[0]
    x0 = torch.tensor(np.tile(np.concatenate([P0, V0]).astype(float), (b, 1)),
                      dtype=torch.float64, device=dev)
    h = model.new_h(x0, dev)
    p = torch.zeros(b, 4, 4, dtype=torch.float64, device=dev)
    p[:, 0, 0] = p[:, 1, 1] = EO_SIGMA**2
    p[:, 2, 2] = p[:, 3, 3] = 400.0
    s_ema = torch.full((b,), Q_CENTER, dtype=torch.float64, device=dev)
    r_eo = torch.eye(2, dtype=torch.float64, device=dev) * EO_SIGMA**2
    r_rad = torch.eye(2, dtype=torch.float64, device=dev) * RADAR_SIGMA**2
    eye4 = torch.eye(4, dtype=torch.float64, device=dev)

    prev_t = t[:, 0].clone()
    tot_sensor, tot_state, count = 0.0, 0.0, 0.0
    step_losses = []
    ls_t = torch.tensor(LOSS_SCALE, device=dev)
    for i in range(t.shape[1]):
        act = mask[:, i]
        dt = (t[:, i] - prev_t).clamp_min(0.0)
        prev_t = torch.where(act.bool(), t[:, i], prev_t)

        # ---------------- predict_to(dt)
        w = model.rate(h)
        x = _ct_flow(model.state(h), dt, w)
        J = _ct_J_batch(dt, w.detach())
        q_mult = (1.0 + Q_GAIN * torch.tanh(s_ema - Q_CENTER)) \
            .clamp(1.0, Q_MAX).detach()
        jp = torch.einsum("bij,bjk->bik", J, p)
        p = torch.einsum("bij,bkj->bik", jp, J) \
            + q_mult[:, None, None] * _q_batch(dt).to(dev)

        # ---------------- innovation: what should the sensor have said?
        is_r = radar[:, i]
        is_rb = is_r.bool()
        pred, hb = _sensor_model(x, is_rb)
        e = z[:, i] - pred
        az_wrap = _wrap(e[:, 1])
        e = torch.stack([e[:, 0],
                         torch.where(is_rb, az_wrap, e[:, 1])], dim=1)
        rb = torch.where(is_rb[:, None, None],
                         r_rad[None].expand(b, 2, 2),
                         r_eo[None].expand(b, 2, 2))
        s_mat = torch.einsum("bij,bjk,blk->bil", hb, p, hb) + rb
        s_inv = torch.linalg.inv(s_mat)
        maha = torch.einsum("bi,bij,bj->b", e, s_inv, e)
        sd = torch.sqrt(torch.diagonal(s_mat, dim1=1, dim2=2))
        y_w = e / sd

        l_sensor = 0.5 * maha

        # ---------------- surprise EMA drives the NEXT predict's Q
        lam = 1.0 - torch.exp(-dt / SURPRISE_TAU)
        s_ema = s_ema + act * lam * (maha.detach() - s_ema)

        # ---------------- update: classical gain, then learned residual
        kt = torch.einsum("bij,bjk->bik", p,
                          torch.transpose(hb, 1, 2))
        k = torch.einsum("bij,bjk->bik", kt, s_inv)
        x_post = x + torch.einsum("bij,bj->bi", k, e)
        kh = torch.einsum("bij,bjk->bik", k, hb)
        a_mat = eye4[None] - kh
        p = torch.einsum("bij,bjk,blk->bil",
                         a_mat, p, a_mat) \
            + torch.einsum("bij,bjk,blk->bil", k, rb, k)

        h_new = model.context_step(h, y_w, is_r, torch.log1p(dt))
        delta = model.residual(h_new, y_w)
        h_new = torch.cat([(x_post + delta) / model.s_scale,
                           h_new[:, 4:]], dim=1)
        gate = act.bool()[:, None].expand(b, HIDDEN)
        h = torch.where(gate, h_new, h)

        l_state = ((((h_new[:, :4] * model.s_scale - truth[:, i])
                     ) / ls_t) ** 2).sum(dim=1)

        tot_sensor += (l_sensor * act).sum().item()
        tot_state += (l_state * act).sum().item()
        count += act.sum().item()

        if train:
            step_losses.append(
                ((l_sensor + STATE_W * l_state) * act).sum() / act.sum())
    torch.set_grad_enabled(True)
    if train:
        loss = torch.stack(step_losses).sum()
        optim.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        optim.step()
    return (tot_sensor + STATE_W * tot_state) / max(count, 1.0)


def train(epochs=EPOCHS):
    torch.manual_seed(TRAIN_SEED)
    rng = np.random.default_rng(TRAIN_SEED)
    val_streams = _build_streams(np.random.default_rng(VAL_SEED),
                                 VAL_STREAMS)
    model = FlowNet()
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=epochs, eta_min=LR_MIN)
    best, patience = float("inf"), 0

    def val_loss():
        with torch.no_grad():
            return _run_pass(model, val_streams)

    for epoch in range(epochs):
        streams = _build_streams(rng)          # fresh family every epoch
        tl = _run_pass(model, streams, optim=opt)
        sched.step()
        vloss = val_loss()
        marker = ""
        if vloss < best - 1e-9:
            best, patience, marker = vloss, 0, " *"
            torch.save(model.state_dict(), WEIGHTS_PATH)
        else:
            patience += 1
        print(f"epoch {epoch + 1:3d}  train {tl:8.4f}  "
              f"val {vloss:8.4f}{marker}", flush=True)
        if patience >= PATIENCE:
            print(f"early stop (patience {PATIENCE})")
            break
    print(f"best val {best:.4f} -> {WEIGHTS_PATH}")


# ----------------------------------------------------------------- tracker
@register
class SensorNetTracker(Tracker):
    name = "sensornet"

    def __init__(self):
        if not WEIGHTS_PATH.exists():
            raise SystemExit(
                f"{WEIGHTS_PATH} missing — train first: "
                "uv run python -m harness.implementations.sensornet")
        self.model = FlowNet()
        self.model.load_state_dict(
            torch.load(WEIGHTS_PATH, map_location="cpu"))
        self.model.eval()
        self.beliefs = {}
        self.last_maha = None

    # ---- torch plumbing (single state, no grad)
    def _th(self, a):
        return torch.tensor(np.asarray(a, dtype=float))[None, :]

    def _rate(self, h):
        with torch.no_grad():
            return float(self.model.rate(h)[0])

    def _flow_h(self, h, dt):
        """Advance the FULL latent over dt: state rides the CT flow at the
        latent's own rate; context coasts unchanged between events."""
        with torch.no_grad():
            w = self.model.rate(h)
            x = _ct_flow(self.model.state(h),
                         torch.tensor([float(dt)]), w)
            h2 = h.clone()
            h2[:, :4] = x / self.model.s_scale
            return h2

    # ---- Tracker contract
    def initiate(self, t, z, kind):
        if kind == "eo":
            x = np.array([z[0], z[1], 0.0, 0.0])
            P = np.diag([EO_SIGMA**2, EO_SIGMA**2, 400.0, 400.0])
        else:
            pxy = z[0] * np.array([np.cos(z[1]), np.sin(z[1])])
            x = np.array([pxy[0], pxy[1], 0.0, 0.0])
            P = np.diag([200.0, 200.0, 400.0, 400.0])
        with torch.no_grad():
            h = self.model.new_h(self._th(x), "cpu")[0]
        self.h = h
        self.P = P.astype(float)
        self.t = float(t)
        self.s_ema = Q_CENTER
        self.last_maha = None
        self._gap_dt = 0.0
        self.beliefs = {}

    def predict_to(self, t):
        dt = t - self.t
        if dt > 0.0:
            w = self._rate(self.h[None, :])
            J = self._ct_F(dt, w)
            q = 1.0 + Q_GAIN * np.tanh(self.s_ema - Q_CENTER)
            q = float(np.clip(q, 1.0, Q_MAX))
            with torch.no_grad():
                x = _ct_flow(self.model.state(self.h[None, :]),
                             torch.tensor([float(dt)]),
                             torch.tensor([w]))[0].numpy()
            self.h = self.h.clone()
            self.h[:4] = torch.tensor(x / S_SCALE)
            self.P = J @ self.P @ J.T + q * Q_of(dt)
        self.t = t
        self._gap_dt = max(dt, 0.0)

    @staticmethod
    def _ct_F(dt, w):
        """Numpy CT Jacobian at frozen rate (cv-kf matrix when w = 0)."""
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

    def update(self, z, kind):
        is_r = kind == "radar"
        with torch.no_grad():
            x = self.model.state(self.h[None, :])[0].numpy()
            if is_r:
                pred = np.array([np.hypot(x[0], x[1]),
                                 np.arctan2(x[1], x[0])])
                H = radar_H(x)
                R = np.diag(RADAR_SIGMA**2)
            else:
                pred = x[:2].copy()
                H = np.zeros((2, 4))
                H[0, 0] = H[1, 1] = 1.0
                R = EO_SIGMA**2 * np.eye(2)
            e = np.asarray(z, dtype=float) - pred
            if is_r:
                e[1] = _wrap(e[1])
            S = H @ self.P @ H.T + R
            S_inv = np.linalg.inv(S)
            maha = float(e @ S_inv @ e)
            self.last_maha = maha
            lam = 1.0 - np.exp(-self._gap_dt / SURPRISE_TAU)
            self.s_ema += lam * (maha - self.s_ema)

            y_w = e / np.sqrt(np.diag(S))
            h_pre = self.h[None, :]
            h_ctx = self.model.context_step(
                h_pre,
                torch.tensor(y_w[None, :]),
                torch.tensor([float(is_r)]),
                torch.log1p(torch.tensor([float(self._gap_dt)])))[0]
            K = self.P @ H.T @ S_inv
            x_post = x + K @ e
            A = np.eye(4) - K @ H
            self.P = A @ self.P @ A.T + K @ R @ K.T
            delta = self.model.residual(
                h_ctx[None, :], torch.tensor(y_w[None, :]))[0].numpy()
            x_new = x_post + delta
            self.h = h_ctx.clone()
            self.h[:4] = torch.tensor(x_new / S_SCALE)

    def estimate(self):
        x = (self.h[:4] * self.model.s_scale).numpy().copy()
        self.beliefs[x.tobytes()] = self.h.clone()
        return x, self.P.copy()

    def rate(self, x, T=None):
        """The learned turn rate [rad/s] for inspection (guide figures).
        Uses the filed sensor history if x is one of this run's estimates,
        else evaluates with zero context (the geometry-only slice)."""
        h = self.beliefs.get(np.asarray(x, dtype=float).tobytes())
        if h is None:
            h = torch.zeros(HIDDEN, dtype=torch.float64)
            h[:4] = torch.tensor(np.asarray(x, dtype=float) / S_SCALE)
        with torch.no_grad():
            return float(self.model.rate(h[None, :])[0])

    def roll(self, x, T):
        h = self.beliefs.get(np.asarray(x, dtype=float).tobytes())
        if h is None:
            out = np.asarray(x, dtype=float).copy()
            out[:2] += T * out[2:]
            return out
        with torch.no_grad():
            w = self.model.rate(h[None, :])
            fut = _ct_flow(self.model.state(h[None, :]),
                           torch.tensor([float(T)]), w)
            return fut[0].numpy()

    def surprise(self):
        """Current EMA innovation energy — the trust channel exposed for
        inspection (guide figures), centred at 2 = chi-square-2 mean."""
        return float(self.s_ema)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Train the sensornet tracker.")
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    train(epochs=ap.parse_args().epochs)

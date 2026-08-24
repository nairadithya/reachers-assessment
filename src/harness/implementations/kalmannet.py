"""KalmanNet-style tracker: the classical loop with a learned residual gain.

Revach et al. (IEEE TSP 2022) keep the Kalman flow — predict, innovation,
update — and replace the gain with the output of a GRU fed by innovation
differences, trained end-to-end on labelled trajectories. The paper's premise
is unknown Q and R; ours is different. Here f, h, Q, R are all known from
the scenario (the same knowledge cv-kf spends), and the failure we target is
model *mismatch*: the scripted turn violates the CV motion model. So this
implementation learns a *residual* gain,

    K_t = K_t^nom + Delta_theta(features_t) S_t^(-1/2),

where K^nom = P^- H^T S^-1 is the gain of the EKF it extends, S is the
innovation covariance, and Delta_theta is zero-initialised and tanh-bounded.
The whitening matters: the residual acts in state-units per
measurement-sigma, so its scale is comparable across sensors (EO gains are
O(0.1) m/m, the radar azimuth gain is O(100) m/rad — a raw-additive or
multiplicative residual would be trivial for one and explosive for the
other). Untrained, Delta = 0: the tracker is exactly the baseline EKF.
Features per event: the innovation normalised by its own predicted std
(sqrt of diag S — not the sensor sigma, which the state uncertainty
dominates), its first and second differences, slow and fast exponential
moving averages of that normalised innovation (a signed drift detector:
sustained one-sided innovations are the turn's signature, white noise
averages away), the inter-event gap (the stream is asynchronous), and
one-hots for the current and previous sensor. Training covers all three
sensor regimes (both / eo-only / radar-only): the harness's ablations are
operating conditions, not surprises.

P is still propagated classically and updated in Joseph form with the *total*
gain — valid for any K, so the NEES audit keeps its meaning: when the learned
gain leans harder on a measurement than the nominal one would, P grows to
price that aggression.

roll(x, T) stays the nominal CV rollout: the learned component lives only in
the update, so horizon coasting is judged, as for cv-kf, on F alone.

Training: `uv run python -m harness.implementations.kalmannet` regenerates
data/kalmannet.pt (minutes, CPU). Trajectories are sampled from the
scenario's own geometry — same P0/V0/sensor models, constants imported from
data.py — with randomised maneuvers: turn rate U(0.08, 0.22) rad/s with
random sign or none, start U(10, 30) s, duration U(12, 28) s, radar blackout
window randomised. The network thus sees the *family* the frozen seed-7
trajectory belongs to, never the trajectory itself: the frozen file is never
read during training, and the knowledge budget matches imm's (rate menu
known, schedule not).

Tuning surface: HIDDEN, EPOCHS/PATIENCE/LR, the modality batch counts, and
the maneuver ranges below.
"""
import argparse

import numpy as np
import torch
from torch import nn

from ..data import (DATA_DIR, DT_END, EO_RATE, EO_SIGMA, P0, RADAR_MISS,
                    RADAR_PERIOD, RADAR_SIGMA, SIGMA_A, V0)
from .base import Tracker
from .cv_kf import F_of, radar_H
from .registry import register

WEIGHTS_PATH = DATA_DIR / "kalmannet.pt"
HIDDEN = 64
EPOCHS = 300
PATIENCE = 50
BATCH = 32
LR = 3e-4
LR_MIN = 1e-5
GRAD_CLIP = 2.0
DK_BOUND = 1.5           # whitened-residual bound: K = K_nom + D S^-1/2
EMA_TAU = (3.0, 8.0)     # drift-detector timescales [s] on normalised y
PRED_HORIZON = 2.0       # open-loop term: penalise |F(T)x - truth(t+T)|
W_PRED = 1.0             # weight of the horizon term vs filtered SQE
TRAIN_SEED = 11
#: training batches per modality — the harness's ablations (eo-only,
#: radar-only) are regimes the gain net must have seen
MODALITY_BATCHES = (("both", 6), ("eo", 2), ("radar", 2))
VAL_BATCHES = (("both", 2), ("eo", 1), ("radar", 1))
#: maneuver family the network is shown (test trajectory: 0.15 rad/s, 20-40 s)
TURN_RATE_LO, TURN_RATE_HI = 0.08, 0.22
TURN_START_LO, TURN_START_HI = 10.0, 30.0
TURN_DUR_LO, TURN_DUR_HI = 12.0, 28.0
STRAIGHT_FRACTION = 0.4
BLACKOUT_LEN = 5.0

I4 = np.eye(4)
H_EO = np.zeros((2, 4))
H_EO[0, 0] = H_EO[1, 1] = 1.0


def _wrap(a):
    return (a + np.pi) % (2.0 * np.pi) - np.pi


def _wrap_t(a):
    return (a + np.pi) % (2.0 * np.pi) - np.pi


# ----------------------------------------------------------- training data
def _step_truth(x, dt, w):
    if w == 0.0:
        xn = x.copy()
        xn[:2] += dt * xn[2:]
        return xn
    a = w * dt
    rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    c = x[:2] + np.array([-x[3], x[2]]) / w
    return np.concatenate([c + rot @ (x[:2] - c), rot @ x[2:]])


def _segments(rng):
    """[(t_start, t_end, turn_rate)] covering [0, DT_END]."""
    if rng.random() < STRAIGHT_FRACTION:
        return [(0.0, np.inf, 0.0)]
    w = rng.uniform(TURN_RATE_LO, TURN_RATE_HI) * rng.choice((-1.0, 1.0))
    t0 = rng.uniform(TURN_START_LO, TURN_START_HI)
    t1 = min(t0 + rng.uniform(TURN_DUR_LO, TURN_DUR_HI), DT_END - 5.0)
    return [(0.0, t0, 0.0), (t0, t1, w), (t1, np.inf, 0.0)]


def _truth_at(segs, t):
    x = np.concatenate([P0, V0]).astype(float)
    for t0, t1, w in segs:
        x = _step_truth(x, min(t, t1) - t0, w)
        if t <= t1:
            return x
    return x


def _sample_track(rng, modality="both"):
    """(t, kind, z, x_true, x_true_at_t_plus_pred) events, time-sorted."""
    segs = _segments(rng)
    events = []
    if modality != "radar":
        t = 0.0
        while t < DT_END:
            tm = max(t + rng.normal(0, 0.01), 0.0)
            events.append((tm, "eo",
                           _truth_at(segs, tm)[:2]
                           + rng.normal(0, EO_SIGMA, 2),
                           _truth_at(segs, tm),
                           _truth_at(segs, tm + PRED_HORIZON)[:2]))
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
            events.append((t + rng.normal(0, 0.02), "radar", z, x,
                           _truth_at(segs, t + PRED_HORIZON)[:2]))
    events.sort(key=lambda e: e[0])
    return events


def _build_batch(rng, n, modality="both"):
    tracks = [_sample_track(rng, modality) for _ in range(n)]
    L = max(len(tr) for tr in tracks)
    ts = np.zeros((n, L))
    kinds = np.zeros((n, L), dtype=np.int64)
    zs = np.zeros((n, L, 2))
    xt = np.zeros((n, L, 4))
    xp = np.zeros((n, L, 2))
    lens = np.array([len(tr) for tr in tracks])
    x0 = np.zeros((n, 4))
    P0s = np.zeros((n, 4, 4))
    for i, tr in enumerate(tracks):
        for k, (t, kind, z, x, xpred) in enumerate(tr):
            ts[i, k] = t
            kinds[i, k] = 0 if kind == "eo" else 1
            zs[i, k] = z
            xt[i, k] = x
            xp[i, k] = xpred
        _, kind0, z0, _, _ = tr[0]
        if kind0 == "eo":
            x0[i] = [z0[0], z0[1], 0.0, 0.0]
            P0s[i] = np.diag([EO_SIGMA**2, EO_SIGMA**2, 400.0, 400.0])
        else:
            p = z0[0] * np.array([np.cos(z0[1]), np.sin(z0[1])])
            x0[i] = [p[0], p[1], 0.0, 0.0]
            P0s[i] = np.diag([200.0, 200.0, 400.0, 400.0])
    return dict(ts=torch.tensor(ts), kinds=torch.tensor(kinds),
                zs=torch.tensor(zs), xt=torch.tensor(xt), xp=torch.tensor(xp),
                lens=torch.tensor(lens), x0=torch.tensor(x0),
                P0=torch.tensor(P0s))


# ----------------------------------------------------------------- model
class GainNet(nn.Module):
    """GRU over innovation features -> bounded whitened residual gain D (4x2).

    K = K_nom + D S^-1/2 with |D| <= DK_BOUND per entry. Untrained (zero
    weights) D = 0, i.e. the tracker is exactly the baseline EKF; the
    whitened bound keeps the residual's effect scaled to
    state-units-per-measurement-sigma for either sensor.
    """

    N_FEATURES = 15

    def __init__(self):
        super().__init__()
        self.gru = nn.GRU(self.N_FEATURES, HIDDEN, batch_first=True)
        self.out = nn.Linear(HIDDEN, 8)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, feats, h):
        _, h = self.gru(feats, h)
        return DK_BOUND * torch.tanh(self.out(h.squeeze(0))), h


def _onehot(kind_int):
    oh = torch.zeros(len(kind_int), 2, dtype=torch.float64)
    oh[kind_int >= 0, 0] = (kind_int[kind_int >= 0] == 0).double()
    oh[kind_int >= 0, 1] = (kind_int[kind_int >= 0] == 1).double()
    return oh


def _filter_loss(model, b):
    """Unroll the tracker over padded event batches; mean per-event SQE for
    the filtered state plus W_PRED times the open-loop horizon SQE
    |x[:2] + T x[2:] - truth(t+T)|^2 — the same quantity the harness's coast
    metrics judge via roll()."""
    ts, kinds, zs, xt, xp, lens = (b["ts"].double(), b["kinds"],
                                    b["zs"].double(), b["xt"].double(),
                                    b["xp"].double(), b["lens"])
    x, P = b["x0"].double().clone(), b["P0"].double().clone()
    B, L = ts.shape
    dev = x.device
    I = torch.eye(4, dtype=torch.float64, device=dev)
    h = torch.zeros(1, B, HIDDEN, dtype=torch.float64, device=dev)
    y1 = torch.zeros(B, 2, dtype=torch.float64, device=dev)
    y2 = torch.zeros(B, 2, dtype=torch.float64, device=dev)
    ema = [torch.zeros(B, 2, dtype=torch.float64, device=dev)
           for _ in EMA_TAU]
    prev_kind = torch.full((B,), -1, dtype=torch.long, device=dev)
    t_prev = ts[:, 0].clone()
    R_eo = torch.eye(2, dtype=torch.float64, device=dev) * EO_SIGMA**2
    R_rad = torch.diag(torch.tensor(RADAR_SIGMA**2, dtype=torch.float64,
                                    device=dev))
    H_eo = torch.tensor(H_EO, dtype=torch.float64, device=dev)
    loss = torch.zeros((), dtype=torch.float64, device=dev)
    n_valid = 0.0
    for k in range(1, L):
        valid = k >= lens                        # lens: length -> last idx
        valid = ~valid
        m = valid.double()
        dt = torch.where(valid, ts[:, k] - t_prev, torch.zeros_like(t_prev))
        F = I.expand(B, 4, 4).clone()
        F[:, 0, 2] = dt
        F[:, 1, 3] = dt
        Q = torch.zeros(B, 4, 4, dtype=torch.float64, device=dev)
        Q[:, 0, 0] = Q[:, 1, 1] = SIGMA_A**2 * dt**3 / 3
        Q[:, 2, 2] = Q[:, 3, 3] = SIGMA_A**2 * dt
        Q[:, 0, 2] = Q[:, 1, 3] = SIGMA_A**2 * dt**2 / 2
        Q[:, 2, 0] = Q[:, 3, 1] = Q[:, 0, 2]
        xm = torch.matmul(F, x[:, :, None]).squeeze(-1)
        Pm = F @ P @ F.transpose(1, 2) + Q
        is_eo = kinds[:, k] == 0
        r = torch.linalg.norm(xm[:, :2], dim=1)
        H_rad = torch.zeros(B, 2, 4, dtype=torch.float64, device=dev)
        H_rad[:, 0, 0] = xm[:, 0] / r
        H_rad[:, 0, 1] = xm[:, 1] / r
        H_rad[:, 1, 0] = -xm[:, 1] / r**2
        H_rad[:, 1, 1] = xm[:, 0] / r**2
        H = torch.where(is_eo[:, None, None], H_eo, H_rad)
        y_lin = zs[:, k] - xm[:, :2]
        y_pol = zs[:, k] - torch.stack([r, torch.atan2(xm[:, 1], xm[:, 0])],
                                       dim=1)
        y_pol = torch.cat([y_pol[:, :1], _wrap_t(y_pol[:, 1:])], dim=1)
        y = torch.where(is_eo[:, None], y_lin, y_pol)
        R = torch.where(is_eo[:, None, None], R_eo, R_rad)
        S = H @ Pm @ H.transpose(1, 2) + R
        K_nom = Pm @ H.transpose(1, 2) @ torch.linalg.inv(S)
        with torch.no_grad():                       # eigh backward divides by
            lam, V = torch.linalg.eigh(S)           # eigenvalue gaps: NaN for
        W = V @ torch.diag_embed(lam.rsqrt()) @ V.transpose(1, 2)  # isotropic S
        with torch.no_grad():
            s = torch.stack([S[:, 0, 0].sqrt(), S[:, 1, 1].sqrt()], dim=1)
            dy = y - y1
            d2y = y - 2 * y1 + y2
            rad = ~is_eo
            dy = torch.cat([dy[:, :1],
                            torch.where(rad[:, None], _wrap_t(dy[:, 1:]),
                                        dy[:, 1:])], dim=1)
            d2y = torch.cat([d2y[:, :1],
                             torch.where(rad[:, None], _wrap_t(d2y[:, 1:]),
                                         d2y[:, 1:])], dim=1)
            yn = y / s
            emas = []
            for j, tau in enumerate(EMA_TAU):
                decay = torch.exp(-dt / tau)[:, None]
                upd = decay * ema[j] + (1 - decay) * yn
                ema[j] = torch.where(valid[:, None], upd, ema[j])
                emas.append(ema[j])
            feats = torch.cat([yn, dy / s, d2y / s, *emas,
                               (dt / 0.5)[:, None],
                               _onehot(kinds[:, k]),
                               _onehot(prev_kind)], dim=1)
            feats = torch.where(valid[:, None], feats,
                                torch.zeros_like(feats))
        dK, h = model(feats[:, None, :], h)
        K = K_nom + torch.matmul(dK.view(B, 4, 2), W)
        Ke = K * m[:, None, None]
        x = xm + torch.matmul(Ke, y[:, :, None]).squeeze(-1)
        IKH = I.expand(B, 4, 4) - torch.matmul(Ke, H)
        P = IKH @ Pm @ IKH.transpose(1, 2) + Ke @ R @ Ke.transpose(1, 2)
        P = 0.5 * (P + P.transpose(1, 2))
        err = x - xt[:, k]
        pred = x[:, :2] + PRED_HORIZON * x[:, 2:]
        errp = pred - xp[:, k]
        loss = loss + (m * ((err * err).sum(dim=1)
                            + W_PRED * (errp * errp).sum(dim=1))).sum()
        n_valid += m.sum().item()
        t_prev = torch.where(valid, ts[:, k], t_prev)
        y2 = torch.where(valid[:, None], y1, y2)
        y1 = torch.where(valid[:, None], y, y1)
        prev_kind = torch.where(valid, kinds[:, k], prev_kind)
    return loss, max(n_valid, 1.0)


def train(epochs=EPOCHS):
    torch.manual_seed(TRAIN_SEED)
    rng = np.random.default_rng(TRAIN_SEED)
    val = [_build_batch(rng, BATCH, mod) for mod, _ in VAL_BATCHES]
    train_batches = []
    for mod, nb in MODALITY_BATCHES:
        train_batches += [_build_batch(rng, BATCH, mod) for _ in range(nb)]
    model = GainNet().double()
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=epochs, eta_min=LR_MIN)
    best, patience = float("inf"), 0

    def val_loss():
        tot, cnt = 0.0, 0.0
        with torch.no_grad():
            for b in val:
                s, c = _filter_loss(model, b)
                tot += s.item()
                cnt += c
        return tot / cnt

    for epoch in range(epochs):
        model.train()
        order = np.random.default_rng(TRAIN_SEED * 1000 + epoch).permutation(
            len(train_batches))
        for bi in order:
            opt.zero_grad()
            loss, cnt = _filter_loss(model, train_batches[bi])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            opt.step()
            last_train = loss.item() / cnt
        sched.step()
        vloss = val_loss()
        marker = ""
        if vloss < best - 1e-9:
            best, patience, marker = vloss, 0, " *"
            torch.save(model.state_dict(), WEIGHTS_PATH)
        else:
            patience += 1
        print(f"epoch {epoch + 1:3d}  train {last_train:8.3f}  "
              f"val {vloss:8.3f}{marker}", flush=True)
        if patience >= PATIENCE:
            print(f"early stop (patience {PATIENCE})")
            break
    print(f"best val {best:.3f} -> {WEIGHTS_PATH}")


# --------------------------------------------------------------- tracker
@register
class KNet(Tracker):
    name = "kalmannet"

    def __init__(self):
        if not WEIGHTS_PATH.exists():
            raise SystemExit(
                f"{WEIGHTS_PATH} missing — train first: "
                "uv run python -m harness.implementations.kalmannet")
        self.model = GainNet().double()
        self.model.load_state_dict(
            torch.load(WEIGHTS_PATH, map_location="cpu"))
        self.model.eval()

    def initiate(self, t, z, kind):
        if kind == "eo":
            x = np.array([z[0], z[1], 0.0, 0.0])
            P = np.diag([EO_SIGMA**2, EO_SIGMA**2, 400.0, 400.0])
        else:
            p = z[0] * np.array([np.cos(z[1]), np.sin(z[1])])
            x = np.array([p[0], p[1], 0.0, 0.0])
            P = np.diag([200.0, 200.0, 400.0, 400.0])
        self.x, self.P, self.t = x, P, float(t)
        self.hidden = torch.zeros(1, 1, HIDDEN, dtype=torch.float64)
        self._y1 = self._y2 = None
        self._prev_kind = -1
        self._t_feat = float(t)
        self._ema = [np.zeros(2) for _ in EMA_TAU]

    def predict_to(self, t):
        dt = t - self.t
        F = F_of(dt)
        Q = SIGMA_A**2 * np.block([
            [dt**3 / 3 * np.eye(2), dt**2 / 2 * np.eye(2)],
            [dt**2 / 2 * np.eye(2), dt * np.eye(2)],
        ])
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q
        self.t = t

    def _features(self, y, kind_int, dt, yn, s):
        y1 = self._y1 if self._y1 is not None else np.zeros(2)
        y2 = self._y2 if self._y2 is not None else np.zeros(2)
        dy, d2y = y - y1, y - 2 * y1 + y2
        if kind_int == 1:
            dy[1] = _wrap(dy[1])
            d2y[1] = _wrap(d2y[1])
        oh_now = np.zeros(2)
        oh_now[kind_int] = 1.0
        oh_prev = np.zeros(2)
        if self._prev_kind >= 0:
            oh_prev[self._prev_kind] = 1.0
        return np.concatenate([yn, dy / s, d2y / s, *self._ema,
                               [dt / 0.5], oh_now, oh_prev])

    def update(self, z, kind):
        kind_int = 0 if kind == "eo" else 1
        if kind == "radar":
            r, th = np.hypot(self.x[0], self.x[1]), np.arctan2(self.x[1],
                                                               self.x[0])
            y = z - np.array([r, th])
            y[1] = _wrap(y[1])
            H, R = radar_H(self.x), np.diag(RADAR_SIGMA**2)
        else:
            H, R = H_EO, EO_SIGMA**2 * np.eye(2)
            y = z - H @ self.x
        S = H @ self.P @ H.T + R
        K_nom = self.P @ H.T @ np.linalg.inv(S)
        dt = self.t - self._t_feat
        s = np.sqrt(np.diag(S))
        yn = y / s
        for j, tau in enumerate(EMA_TAU):
            decay = np.exp(-dt / tau)
            self._ema[j] = decay * self._ema[j] + (1 - decay) * yn
        feats = torch.tensor(self._features(y.copy(), kind_int, dt, yn,
                                            s))[None, None, :]
        with torch.no_grad():
            dK, self.hidden = self.model(feats.double(), self.hidden)
        lam, V = np.linalg.eigh(S)
        W = V @ np.diag(lam**-0.5) @ V.T
        K = K_nom + dK.numpy().reshape(4, 2) @ W
        self.x = self.x + K @ y
        IKH = np.eye(4) - K @ H
        self.P = IKH @ self.P @ IKH.T + K @ R @ K.T
        self.P = 0.5 * (self.P + self.P.T)
        self._y2, self._y1 = self._y1, y
        self._prev_kind = kind_int
        self._t_feat = self.t

    def estimate(self):
        return self.x.copy(), self.P.copy()

    def roll(self, x, T):
        return F_of(T) @ x


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Train the kalmannet tracker.")
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    train(epochs=ap.parse_args().epochs)

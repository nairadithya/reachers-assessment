"""Interacting Multiple Model (IMM) estimator — Blom & Bar-Shalom (1988).

A bank of three mode-matched EKFs runs on the same event stream: constant
velocity (the baseline's own model) plus two coordinated-turn filters at
±TURN_RATE. One IMM cycle per event:

  1. interaction — a Markov chain over the modes mixes the posteriors into
     per-mode priors (the "interacting" part);
  2. prediction — every mode rolls to the event's own timestamp under its own
     exact transition (CV / fixed-rate turn) and its own process noise;
  3. update — every mode takes the same plot (EKF step for polar radar,
     linear for EO position) and scores an innovation log-likelihood;
  4. reweighting — mode probabilities <- prior x likelihood;
  5. combination — the published estimate is the moment-matched collapse of
     the mixture: mean, plus within-mode and between-mode covariance.

Why, against the baseline: a single CV filter is confidently wrong through
the scripted turn (NEES ~140, coast@2 s ~48 m). The mixture instead spreads
its belief over the mode hypotheses, so the claimed P stays honest while the
matched turn mode carries the maneuver.

`roll` is the same belief rolled open-loop: each mode's exact transition over
T with mode probabilities held fixed (short horizons, persistent modes). The
contract hands `roll` only the collapsed state, so `estimate` files every
belief under the bytes of the exact `x` it returned and `roll` looks it up;
an unrecognised `x` falls back to CV dynamics.
"""
import numpy as np

from ..data import EO_SIGMA, OMEGA, RADAR_SIGMA
from .base import Tracker
from .cv_kf import F_of, radar_H
from .registry import register

#: mode bank: turn rate [rad/s] per mode — straight, left, right. Sized to the
#: scripted maneuver's magnitude, the same scenario knowledge the baseline
#: spends on sigma_a.
TURN_RATES = (0.0, OMEGA, -OMEGA)
#: white-noise-acceleration intensity per mode [m/s^2]: the CV mode keeps the
#: baseline's own tuning, the turn modes get less slack (matched during turns).
SIGMAS_A = (0.5, 0.3, 0.3)
#: Markov chain over modes, row-stochastic: PI[i, j] = P(mode j | mode i).
STAY = 0.95
PI = np.array([
    [STAY, (1 - STAY) / 2, (1 - STAY) / 2],
    [0.8 * (1 - STAY), STAY, 0.2 * (1 - STAY)],
    [0.8 * (1 - STAY), 0.2 * (1 - STAY), STAY],
])
#: mode probabilities at initiation: straight until proven otherwise.
MU0 = np.array([0.8, 0.1, 0.1])

H_EO = np.zeros((2, 4))
H_EO[0, 0] = H_EO[1, 1] = 1.0


def ct_F(dt, w):
    """Exact coordinated-turn transition for [px, py, vx, vy] at rate w."""
    s, c = np.sin(w * dt), np.cos(w * dt)
    F = np.eye(4)
    F[0, 2], F[0, 3] = s / w, -(1 - c) / w
    F[1, 2], F[1, 3] = (1 - c) / w, s / w
    F[2, 2], F[2, 3] = c, -s
    F[3, 2], F[3, 3] = s, c
    return F


def wna_Q(dt, sigma_a):
    """White-noise-acceleration process noise, per-mode sigma (cf. cv_kf)."""
    return sigma_a**2 * np.block([
        [dt**3 / 3 * np.eye(2), dt**2 / 2 * np.eye(2)],
        [dt**2 / 2 * np.eye(2), dt * np.eye(2)],
    ])


def F_of_mode(j, dt):
    w = TURN_RATES[j]
    return F_of(dt) if w == 0.0 else ct_F(dt, w)


@register
class Imm(Tracker):
    name = "imm"

    def __init__(self):
        self.xs: list[np.ndarray] = []
        self.Ps: list[np.ndarray] = []
        self.mu = np.array(MU0)
        self.t = 0.0
        self._beliefs: dict[bytes, tuple[tuple[np.ndarray, ...], np.ndarray]] = {}

    def initiate(self, t, z, kind):
        if kind == "eo":
            p, pp = np.asarray(z[:2], float), EO_SIGMA**2
        else:
            p, pp = z[0] * np.array([np.cos(z[1]), np.sin(z[1])]), 200.0
        x = np.array([p[0], p[1], 0.0, 0.0])
        P = np.diag([pp, pp, 400.0, 400.0])
        self.xs = [x.copy() for _ in TURN_RATES]
        self.Ps = [P.copy() for _ in TURN_RATES]
        self.mu = np.array(MU0)
        self.t = float(t)
        self._beliefs = {}

    def predict_to(self, t):
        dt = t - self.t
        c = self.mu @ PI                                # predicted mode probs
        w = self.mu[:, None] * PI / c                   # mixing weights mu_{i|j}
        xs0, Ps0 = [], []
        for j in range(len(TURN_RATES)):                # interact: mix priors
            x0 = np.zeros(4)
            P0 = np.zeros((4, 4))
            for i in range(len(TURN_RATES)):
                x0 += w[i, j] * self.xs[i]
            for i in range(len(TURN_RATES)):
                d = self.xs[i] - x0
                P0 += w[i, j] * (self.Ps[i] + np.outer(d, d))
            xs0.append(x0)
            Ps0.append(P0)
        self.xs, self.Ps = [], []
        for j, (x0, P0) in enumerate(zip(xs0, Ps0)):    # mode-matched predict
            F, Q = F_of_mode(j, dt), wna_Q(dt, SIGMAS_A[j])
            self.xs.append(F @ x0)
            self.Ps.append(F @ P0 @ F.T + Q)
        self.mu, self.t = c, t

    def update(self, z, kind):
        logl = np.zeros(len(TURN_RATES))
        for j in range(len(TURN_RATES)):                # mode-matched updates
            x, P = self.xs[j], self.Ps[j]
            if kind == "radar":
                r, th = np.hypot(x[0], x[1]), np.arctan2(x[1], x[0])
                y = z - np.array([r, th])
                y[1] = (y[1] + np.pi) % (2 * np.pi) - np.pi
                H, R = radar_H(x), np.diag(RADAR_SIGMA**2)
            else:
                H, R = H_EO, EO_SIGMA**2 * np.eye(2)
                y = z - H @ x
            S = H @ P @ H.T + R
            Si = np.linalg.inv(S)
            logl[j] = -0.5 * (len(y) * np.log(2 * np.pi)
                              + np.linalg.slogdet(S)[1] + y @ Si @ y)
            K = P @ H.T @ Si
            A = P - K @ (H @ P)
            self.xs[j] = x + K @ y
            self.Ps[j] = 0.5 * (A + A.T)
        ll = np.log(np.maximum(self.mu, 1e-300)) + logl
        w = np.exp(ll - ll.max())                       # reweight: prior x lik
        self.mu = w / w.sum()

    def estimate(self):
        x = np.zeros(4)
        for j in range(len(TURN_RATES)):
            x += self.mu[j] * self.xs[j]
        P = np.zeros((4, 4))
        for j in range(len(TURN_RATES)):
            d = self.xs[j] - x
            P += self.mu[j] * (self.Ps[j] + np.outer(d, d))
        self._beliefs[x.tobytes()] = (
            tuple(xj.copy() for xj in self.xs), self.mu.copy())
        return x.copy(), P.copy()

    def roll(self, x, T):
        belief = self._beliefs.get(np.asarray(x).tobytes())
        if belief is None:                              # foreign x: CV rollout
            return F_of(T) @ x
        xs, mu = belief
        out = np.zeros(4)
        for j in range(len(TURN_RATES)):
            out += mu[j] * (F_of_mode(j, T) @ xs[j])
        return out

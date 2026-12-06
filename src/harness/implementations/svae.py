"""Paper-faithful LDS-SVAE control for the asynchronous harness.

This is the first, deliberately conservative transfer of Zhao & Linderman's
LDS-SVAE.  The latent state is the four-dimensional observable tracking state
[px, py, vx, vy].  Each event contributes a local Gaussian conjugate potential;
the prior and all potentials are combined in information form, which is the
same Gaussian message-passing operation as a Kalman update.

The important boundary is explicit: this module is NOT evidence that an
unsupervised SVAE discovers physical coordinates.  The harness has only a
single low-dimensional target and known sensor geometry, so the recognition
potential is analytic rather than learned.  It is a paper-faithful structured
inference control and a safe first stage before adding an unsupervised neural
potential/emission model.  It also does not claim arbitrary nonlinear
maneuver dynamics: its evaluated prior is constant velocity, as in the
paper's LDS-SVAE assumption.

The implementation differs from cv-kf only in organisation: prediction is an
LDS prior message and each measurement is converted to a Gaussian potential,
then prior precision plus potential precision is solved as one Gaussian.  The
radar potential uses a local linearisation, because range/azimuth is
nonlinear.  Covariance is returned in physical coordinates so the frozen
harness can score NEES honestly.
"""

import argparse

import numpy as np
import torch

from ..data import DATA_DIR, EO_SIGMA, RADAR_SIGMA, SIGMA_A
from .horizonnet import _sample_events
from .base import Tracker
from .cv_kf import F_of, Q_of, radar_H
from .registry import register


PARAMS_PATH = DATA_DIR / "svae_lds.pt"
TRAIN_SEED = 43
DEFAULT_PARAMS = {"q_scale": 1.0, "eo_scale": 1.0,
                  "radar_range_scale": 1.0, "radar_az_scale": 1.0}

I4 = np.eye(4)
H_EO = np.zeros((2, 4))
H_EO[0, 0] = H_EO[1, 1] = 1.0


def _wrap(a):
    return (a + np.pi) % (2.0 * np.pi) - np.pi


def _sensor_factor(x, P, z, kind, params=DEFAULT_PARAMS):
    """Return a local Gaussian potential H x ~= b with covariance R.

    The factor is expressed around the current predicted state.  For radar,
    b = z - h(x) + Hx is the usual EKF affine measurement form, so the
    resulting product remains conjugate Gaussian in the latent state.
    """
    if kind == "eo":
        H = H_EO
        b = np.asarray(z, dtype=float)
        R = (EO_SIGMA * params["eo_scale"])**2 * np.eye(2)
    else:
        H = radar_H(x)
        predicted = np.array([np.hypot(x[0], x[1]),
                              np.arctan2(x[1], x[0])])
        innovation = np.asarray(z, dtype=float) - predicted
        innovation[1] = _wrap(innovation[1])
        b = innovation + H @ x
        R = np.diag((RADAR_SIGMA * np.array([
            params["radar_range_scale"], params["radar_az_scale"]])) ** 2)
    return H, b, R


def _gaussian_product(x_prior, P_prior, H, b, R):
    """Multiply N(x; x_prior, P_prior) by N(Hx; b, R).

    This is the information-form Gaussian message product used by the
    structured posterior.  Joseph-form covariance is algebraically
    equivalent, but the information form makes the SVAE operation explicit.
    """
    prior_precision = np.linalg.inv(P_prior)
    obs_precision = np.linalg.inv(R)
    precision = prior_precision + H.T @ obs_precision @ H
    rhs = prior_precision @ x_prior + H.T @ obs_precision @ b
    P = np.linalg.inv(precision)
    x = P @ rhs
    return x, 0.5 * (P + P.T)


@register
class SvaeLds(Tracker):
    """Analytic-potential LDS-SVAE control.

    Name is intentionally distinct from ``cv-kf`` so its result appears in
    the harness comparison table while the latter remains the golden control.
    """

    name = "svae-lds"

    def __init__(self):
        self.params = DEFAULT_PARAMS.copy()
        if PARAMS_PATH.exists():
            saved = torch.load(PARAMS_PATH, map_location="cpu")
            self.params.update({k: float(saved[k]) for k in DEFAULT_PARAMS})

    def initiate(self, t, z, kind):
        if kind == "eo":
            x = np.array([z[0], z[1], 0.0, 0.0], dtype=float)
            P = np.diag([EO_SIGMA**2, EO_SIGMA**2, 400.0, 400.0])
        else:
            p = z[0] * np.array([np.cos(z[1]), np.sin(z[1])])
            x = np.array([p[0], p[1], 0.0, 0.0], dtype=float)
            P = np.diag([200.0, 200.0, 400.0, 400.0])
        self.x, self.P, self.t = x, P.astype(float), float(t)
        self._latent_history = []

    def predict_to(self, t):
        dt = float(t) - self.t
        if dt < 0.0:
            raise ValueError("SVAE tracker received out-of-order event")
        F = F_of(dt)
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + self.params["q_scale"] * Q_of(dt)
        self.t = float(t)

    def update(self, z, kind):
        H, b, R = _sensor_factor(self.x, self.P, z, kind, self.params)
        self.x, self.P = _gaussian_product(self.x, self.P, H, b, R)

    def estimate(self):
        # In this first transfer the latent coordinates are the observable
        # state coordinates.  A later unsupervised SVAE experiment must expose
        # a separate latent-to-state probe instead of making this identity by
        # construction.
        self._latent_history.append((self.t, self.x.copy(), self.P.copy()))
        return self.x.copy(), self.P.copy()

    def roll(self, x, T):
        return F_of(float(T)) @ np.asarray(x, dtype=float)

    def latent_history(self):
        """Return filtered latent marginals for an external probe/report."""
        return [(t, x.copy(), P.copy()) for t, x, P in self._latent_history]


# ---------------------------------------------------------- unsupervised fit
# This is a small maximum-likelihood fit of the Gaussian prior/measurement
# scales.  It intentionally uses only timestamped measurements: truth is used
# by _sample_events to generate observations, but never enters the loss.
def _torch_sensor(x, z, kind, p):
    if kind == "eo":
        H = torch.zeros((2, 4), dtype=torch.float64)
        H[0, 0] = H[1, 1] = 1.0
        h = x[:2]
        R = torch.eye(2, dtype=torch.float64) * (EO_SIGMA * torch.exp(p[1])) ** 2
    else:
        rr = torch.hypot(x[0], x[1]).clamp_min(1e-6)
        h = torch.stack((rr, torch.atan2(x[1], x[0])))
        H = torch.zeros((2, 4), dtype=torch.float64)
        H[0, 0], H[0, 1] = x[0] / rr, x[1] / rr
        H[1, 0], H[1, 1] = -x[1] / rr**2, x[0] / rr**2
        R = torch.diag((torch.tensor(RADAR_SIGMA, dtype=torch.float64)
                        * torch.exp(p[2:4])) ** 2)
    y = torch.tensor(np.asarray(z, dtype=float), dtype=torch.float64) - h
    if kind == "radar":
        y = torch.stack((y[0], torch.remainder(y[1] + np.pi, 2 * np.pi) - np.pi))
    return H, y, R


def _nll_stream(events, p):
    t0, z0, k0 = events[0]
    if k0 == "eo":
        x = torch.tensor([z0[0], z0[1], 0.0, 0.0], dtype=torch.float64)
        P = torch.diag(torch.tensor([EO_SIGMA**2, EO_SIGMA**2, 400.0, 400.0],
                                    dtype=torch.float64))
    else:
        pos = z0[0] * np.array([np.cos(z0[1]), np.sin(z0[1])])
        x = torch.tensor([pos[0], pos[1], 0.0, 0.0], dtype=torch.float64)
        P = torch.diag(torch.tensor([200.0, 200.0, 400.0, 400.0],
                                    dtype=torch.float64))
    t_prev = float(t0)
    loss = torch.zeros((), dtype=torch.float64)
    for t, z, kind in events[1:]:
        dt = float(t) - t_prev
        F = torch.eye(4, dtype=torch.float64)
        F[0, 2] = F[1, 3] = dt
        Q = torch.tensor(Q_of(dt), dtype=torch.float64) * torch.exp(p[0])
        x = F @ x
        P = F @ P @ F.T + Q
        H, y, R = _torch_sensor(x, z, kind, p)
        S = H @ P @ H.T + R
        sign, logdet = torch.linalg.slogdet(S)
        loss = loss + 0.5 * (y @ torch.linalg.solve(S, y) + logdet
                             + 2.0 * np.log(2.0 * np.pi))
        K = P @ H.T @ torch.linalg.inv(S)
        x = x + K @ y
        A = torch.eye(4, dtype=torch.float64) - K @ H
        P = A @ P @ A.T + K @ R @ K.T
        P = 0.5 * (P + P.T)
        t_prev = float(t)
    return loss / max(len(events) - 1, 1)


def _make_training_streams(rng, n_each=2):
    streams = []
    for modality in ("both", "eo", "radar"):
        for _ in range(n_each):
            raw, _ = _sample_events(rng, modality)
            streams.append([(t, z, kind) for t, kind, z in raw])
    return streams


def train(epochs=80, streams_per_modality=2):
    """Fit prior/measurement scales by unsupervised predictive likelihood."""
    torch.manual_seed(TRAIN_SEED)
    rng = np.random.default_rng(TRAIN_SEED)
    validation = _make_training_streams(np.random.default_rng(1043),
                                        streams_per_modality)
    p = torch.nn.Parameter(torch.zeros(4, dtype=torch.float64))
    opt = torch.optim.Adam([p], lr=0.03)
    best, best_state, patience = float("inf"), None, 0
    for epoch in range(epochs):
        streams = _make_training_streams(rng, streams_per_modality)
        opt.zero_grad()
        train_loss = torch.stack([_nll_stream(s, p) for s in streams]).mean()
        train_loss.backward()
        torch.nn.utils.clip_grad_norm_([p], 2.0)
        opt.step()
        with torch.no_grad():
            val_loss = torch.stack([_nll_stream(s, p) for s in validation]).mean()
        marker = ""
        if val_loss.item() < best:
            best = val_loss.item()
            best_state = p.detach().clone()
            patience = 0
            marker = " *"
        else:
            patience += 1
        if epoch == 0 or (epoch + 1) % 10 == 0 or marker:
            print(f"epoch {epoch + 1:3d} train {train_loss.item():.4f} "
                  f"val {val_loss.item():.4f}{marker}", flush=True)
        if patience >= 15:
            break
    values = torch.exp(best_state).numpy()
    learned = {k: float(v) for k, v in zip(DEFAULT_PARAMS, values, strict=True)}
    torch.save(learned, PARAMS_PATH)
    print(f"best validation NLL {best:.4f}")
    print(f"learned parameters: {learned}")
    print(f"saved: {PARAMS_PATH}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Train the LDS-SVAE scales.")
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--streams-per-modality", type=int, default=2)
    args = ap.parse_args()
    train(args.epochs, args.streams_per_modality)

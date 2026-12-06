"""Constant-velocity Kalman filter — the baseline implementation.

State [px, py, vx, vy]. Event-driven: predict to each measurement's own
timestamp, then update (EKF step for polar radar, linear for EO position).
The maths is derived in Part I of the accompanying write-up.
"""
import numpy as np

from ..data import EO_SIGMA, RADAR_SIGMA
from .base import Tracker
from .registry import register


def F_of(dt):
    F = np.eye(4)
    F[0, 2] = F[1, 3] = dt
    return F


def Q_of(dt):
    """White-noise-acceleration process noise (derived in Part I of the accompanying write-up)."""
    sigma_a = 0.5
    return sigma_a**2 * np.block([
        [dt**3 / 3 * np.eye(2), dt**2 / 2 * np.eye(2)],
        [dt**2 / 2 * np.eye(2), dt * np.eye(2)],
    ])


def radar_H(x):
    px, py, r = x[0], x[1], np.hypot(x[0], x[1])
    return np.array([[px / r, py / r, 0, 0], [-py / r**2, px / r**2, 0, 0]])


def kalman_update(x, P, y, R, H):
    """y = innovation z - h(x): non-linear h for radar, H@x for the linear case."""
    S = H @ P @ H.T + R
    K = P @ H.T @ np.linalg.inv(S)
    x = x + K @ y
    P = (np.eye(4) - K @ H) @ P
    return x, 0.5 * (P + P.T)


@register
class CvKf(Tracker):
    name = "cv-kf"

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
        self.x = F_of(dt) @ self.x
        self.P = F_of(dt) @ self.P @ F_of(dt).T + Q_of(dt)
        self.t = t

    def update(self, z, kind):
        if kind == "radar":
            r, th = np.hypot(self.x[0], self.x[1]), np.arctan2(self.x[1], self.x[0])
            y = z - np.array([r, th])
            y[1] = (y[1] + np.pi) % (2 * np.pi) - np.pi      # wrap azimuth innovation
            self.x, self.P = kalman_update(self.x, self.P, y,
                                           np.diag(RADAR_SIGMA**2), radar_H(self.x))
        else:
            H = np.zeros((2, 4))
            H[0, 0] = H[1, 1] = 1.0
            self.x, self.P = kalman_update(self.x, self.P, z - H @ self.x,
                                           EO_SIGMA**2 * np.eye(2), H)

    def estimate(self):
        return self.x.copy(), self.P.copy()

    def roll(self, x, T):
        return F_of(T) @ x

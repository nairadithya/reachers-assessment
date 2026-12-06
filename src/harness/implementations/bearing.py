"""Bearing-only passive-RF trackers: `cv-kf-rf`, `horizonnet-rf`, `ens-hnet-rf`.

One receiver, angle only: z = atan2(py, px) + noise, kind "bearing". The
channel exercises exactly the modularity claim the architecture makes — the
learned predict step lives in state space and never sees measurements, so
adding a sensor touches only the update row. Each class here subclasses its
parent and overrides initiate/update ONLY, delegating every non-bearing kind
via super(): on the standard eo/radar streams the -rf trackers are their
parents BY CONSTRUCTION, and rf_report's bitwise gate proves it rather than
trusts it. predict_to/roll are inherited verbatim; no retraining anywhere.

The EKF row (same linearisation the radar azimuth already uses, one line of
radar_H): h(x) = atan2(py, px), H = [-py/R^2, px/R^2, 0, 0], R =
SIGMA_THETA^2, innovation wrapped to (-pi, pi].

Track initiation from a BARE bearing is the interesting part: position is
known on a ray, unknown along it. The honest prior is not an isotropic blob
but a ray-ALIGNED Gaussian — assume range R0 = 500 m (the family's nominal
launch scale), then put ALONG_SIGMA^2 = 250^2 on the along-ray axis
(deliberately loose: range is what the channel cannot see) and
(SIGMA_THETA R0)^2 = 10^2 cross-ray (the channel IS precise there), velocity
diag 400 as everywhere else. Mixed-stream initiation needs nothing new: the
first plot of the merged stream is EO in practice, so super() handles it.
Every bearing update stashes its normalised innovation energy in last_maha
(chi-square-1 if the filter is honest about a 1-D measurement) for the
runtime-detector audit — unobservability should be visible in published-P,
NOT in innovation-sized surprises, because absence of information is not
model error.

    Not ported (retraining required, prose in the write-up): kalmannet's gain GRU
eats fixed-width 2-D innovation features with two kind slots; sensornet /
ens-snet's context GRU eats [y_w(2), radar, log_dt]. A 1-D channel needs an
input-shape variant each, which crosses the handoff's cost line.
"""
import numpy as np

from ..data_bearing import ALONG_SIGMA, R0, SIGMA_THETA
from .cv_kf import CvKf, kalman_update, radar_H
from .ensnet import EnsHorizonNet
from .horizonnet import HorizonNet
from .registry import register


def _wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def _bearing_init(t, z):
    """Ray-aligned prior from one bare bearing: mean on the ray at R0,
    covariance diagonal in the (along, cross) frame — loose where the
    channel is blind, tight where it is sharp."""
    th = float(z[0])
    u = np.array([np.cos(th), np.sin(th)])          # along-ray unit vector
    Rm = np.vstack([u, [-u[1], u[0]]])              # rows = ray-frame axes
    x = np.array([R0 * u[0], R0 * u[1], 0.0, 0.0])
    P = np.zeros((4, 4))
    P[:2, :2] = Rm.T @ np.diag(
        [ALONG_SIGMA**2, (SIGMA_THETA * R0)**2]) @ Rm
    P[2:, 2:] = np.eye(2) * 400.0
    return x.astype(float), P.astype(float), float(t)


def _bearing_update(x, P, z):
    """Scalar EKF step on the bearing row; returns (x, P, maha) with the
    wrapped angular innovation."""
    th_hat = np.arctan2(x[1], x[0])
    y = np.array([_wrap(float(z[0]) - th_hat)])
    H = radar_H(x)[1:2, :]                          # [-py/R^2, px/R^2, 0, 0]
    R = np.array([[SIGMA_THETA**2]])
    S = float((H @ P @ H.T + R)[0, 0])
    maha = float(y[0] ** 2 / S)
    return y, H, R, maha


@register
class CvKfRf(CvKf):
    name = "cv-kf-rf"
    last_maha = None

    def initiate(self, t, z, kind):
        if kind == "bearing":
            self.x, self.P, self.t = _bearing_init(t, z)
        else:
            super().initiate(t, z, kind)

    def update(self, z, kind):
        if kind == "bearing":
            y, H, R, self.last_maha = _bearing_update(self.x, self.P, z)
            self.x, self.P = kalman_update(self.x, self.P, y, R, H)
        else:
            super().update(z, kind)


@register
class HorizonNetRf(HorizonNet):
    name = "horizonnet-rf"
    last_maha = None

    def initiate(self, t, z, kind):
        if kind == "bearing":
            self.x, self.P, self.t = _bearing_init(t, z)
        else:
            super().initiate(t, z, kind)

    def update(self, z, kind):
        if kind == "bearing":
            y, H, R, self.last_maha = _bearing_update(self.x, self.P, z)
            S = H @ self.P @ H.T + R
            K = self.P @ H.T @ np.linalg.inv(S)
            self.x = self.x + K @ y
            P = (np.eye(4) - K @ H) @ self.P
            self.P = 0.5 * (P + P.T)
        else:
            super().update(z, kind)


@register
class EnsHorizonNetRf(EnsHorizonNet):
    name = "ens-hnet-rf"
    last_maha = None

    def initiate(self, t, z, kind):
        if kind == "bearing":
            self.x, self.P, self.t = _bearing_init(t, z)
        else:
            super().initiate(t, z, kind)

    def update(self, z, kind):
        if kind == "bearing":
            y, H, R, self.last_maha = _bearing_update(self.x, self.P, z)
            S = H @ self.P @ H.T + R
            K = self.P @ H.T @ np.linalg.inv(S)
            self.x = self.x + K @ y
            P = (np.eye(4) - K @ H) @ self.P
            self.P = 0.5 * (P + P.T)
        else:
            super().update(z, kind)

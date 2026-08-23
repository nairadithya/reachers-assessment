"""The one component that varies: a Tracker.

Contract (the harness calls these, nothing else):

  initiate(t0, z0, kind)     track initiation from the first plot
  predict_to(t)              roll internal state to absolute time t
  update(z, kind)            incorporate one measurement ("eo" or "radar")
  estimate() -> (x, P)       current state and claimed covariance (copies)
  roll(x, T) -> x_future     PURE open-loop T-second rollout from state x;
                             no mutation. Horizon metrics are judged on this.

Everything else in the experiment -- data, event loop, metrics -- is frozen.
A new world model is a new file in this package that subclasses Tracker and
decorates itself with @register.
"""
import numpy as np


class Tracker:
    name = "?"
    #: which measurement kinds this tracker consumes, e.g. None = all
    uses = None

    def initiate(self, t: float, z: np.ndarray, kind: str) -> None:
        raise NotImplementedError

    def predict_to(self, t: float) -> None:
        raise NotImplementedError

    def update(self, z: np.ndarray, kind: str) -> None:
        raise NotImplementedError

    def estimate(self) -> tuple[np.ndarray, np.ndarray]:
        raise NotImplementedError

    def roll(self, x: np.ndarray, T: float) -> np.ndarray:
        raise NotImplementedError

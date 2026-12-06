"""Tracker implementations.

Importing this package makes every module here self-register, so the CLI can
enumerate and compare all of them:

    from harness.implementations import REGISTRY
"""
from .registry import REGISTRY, register  # noqa: F401

from . import cv_kf  # noqa: E402,F401  (registers itself)
from . import svae  # noqa: E402,F401  (registers itself)
from . import imm  # noqa: E402,F401  (registers itself)
from . import kalmannet  # noqa: E402,F401  (registers itself)
from . import horizonnet  # noqa: E402,F401  (registers itself)
from . import sensornet  # noqa: E402,F401  (registers itself)
from . import ensnet  # noqa: E402,F401  (registers itself)
from . import bearing  # noqa: E402,F401  (registers itself)

__all__ = ["REGISTRY", "register"]

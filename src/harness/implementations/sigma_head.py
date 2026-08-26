"""Sigma head: a learned per-prediction error claim `sigma(s, T)` for horizonnet.

    uv run python -m harness.implementations.sigma_head     # train (~minutes)
    uv run python -m harness.sigma_report                    # gates + HS blocks

Gap #3 (HANDOFF_SIGMA_SWEEP §A): the runtime-detector answer currently has
two channels — the composition gap (model self-consistency; blind to
coherent-but-wrong models) and the innovation maha (filter-vs-data conflict;
silent when measurements are absent). A model-native third channel completes
the set, each signal failing differently:

    compose gap   — self-consistency; no labels, no calibration set
    innovation
    maha          — needs honest R and P; quiet mid-silence
    sigma(s, T)   — the model's own error claim; available mid-silence and
                    off-script; risk: learns training scatter only

Design. `SigmaHead` is a small MLP on the SAME inputs the rate field sees —
concat(s / S_SCALE, _t_feats(T)) — with a ZERO-init output layer, so it starts
as log-variance 0, i.e. a harmless constant sigma = 1 m on each position axis.
Its two outputs are the log-variances of the x/y components of the frozen
flow's POSITION residual f(s, T)[:2] - truth[:2]. The parent is FROZEN:
data/horizonnet.pt is loaded into a plain FlowNet and never updated; the head
trains ONLY against Gaussian NLL on horizonnet's own pair sources
(`_build_pairs`, verbatim semantics including the T >= 2 s rule for
estimate-conditioned pairs), fixed seed, early stop on val NLL. The wrapper
`HorizonNetSigma(HorizonNet)` inherits everything and only ADDS `sigma(x, T)`;
the head never touches the flow, so its tracks are BITWISE horizonnet's
(proven in sigma_report's gates, rf_report pattern).

Deliberately NOT registered: this is instrumentation, not a tracker variant —
a registry entry would add duplicate rows for zero information (the -rf
variants earned theirs by changing behaviour). Constructed by the driver only.

Out of scope, stated up front: injecting sigma into published P. ensnet's
refutation is the boundary — injection moves NEES for reasons unrelated to
honesty. Shipping the signal first; P surgery would need its own
pre-registration.

Training-data caveat, pre-registered as HS-A4 rather than hidden: the head
learns the scatter the TRAINING pairs contain (source-A rung-aware noise +
source-B stale-manifold cv-kf states). On states whose posteriors leave that
manifold (bearing-only anisotropy, episode-gap covariance shapes) it is
extrapolating; sigma_report probes exactly those states, and either outcome
feeds the runtime-detector section.
"""
import argparse
import hashlib

import numpy as np
import torch
from torch import nn

from ..data import DATA_DIR
from . import horizonnet as hn
from .horizonnet import FlowNet, HorizonNet

WEIGHTS_PATH = DATA_DIR / "sigma_head.pt"
FORMAT = 1
#: head-training seed: chosen once, before running — nothing to select for,
#: only reproducibility matters (distinct from hn.TRAIN_SEED = 23).
TRAIN_SEED = 41
#: held-out family seed for the HS-A1 calibration audit (not 23/41/999).
VAL_HOLDOUT_SEED = 777
HIDDEN = 64
LR = 1e-3
EPOCHS = 200
PATIENCE = 30
BATCH = 8192


def _sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ------------------------------------------------------------------- model
class SigmaHead(nn.Module):
    """(B, 4) states + (B,) horizons -> (B, 2) log-variances of the x/y
    components of the frozen flow's position residual. Zero-init final layer:
    the untrained head IS the constant-sigma baseline (sigma = 1 m)."""

    def __init__(self):
        super().__init__()
        n_in = 4 + 3 + 2 * len(hn.T_FREQS)
        self.net = nn.Sequential(
            nn.Linear(n_in, HIDDEN), nn.Tanh(),
            nn.Linear(HIDDEN, 2),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, s, T):
        z = torch.cat([s / hn._S_SCALE_T, hn._t_feats(T)], dim=1)
        return self.net(z)


def _nll(head, parent, s, T, y):
    """Gaussian NLL of the frozen flow's position residual under the head's
    per-axis variances; log 2pi constants dropped (they cancel in every
    comparison made here). No gradient flows into the parent."""
    logvar = head(s, T)
    with torch.no_grad():
        r = parent(s, T)[:, :2] - y[:, :2]
    return 0.5 * (logvar + r * r * torch.exp(-logvar)).sum(dim=1).mean()


def _constant_baseline_nll(r):
    """Best possible CONSTANT per-axis sigma on this pair set (MLE: the
    variance equals the mean square residual) — the ship-nothing bar."""
    var = (r * r).mean(dim=0)
    return float(0.5 * (torch.log(var).sum() + r.shape[1]))


def eval_pairs(head, parent, s, T, y):
    """(residuals, sigmas) on a pair set — shared by the ship-nothing guard
    and the HS-A1 calibration audit in sigma_report."""
    with torch.no_grad():
        r = (parent(s, T)[:, :2] - y[:, :2]).numpy()
        sig = np.sqrt(np.exp(head(s, T).numpy()))
    return r, sig


def val_pairs():
    return hn._build_pairs(np.random.default_rng(hn.VAL_SEED), hn.VAL_TRAJ,
                           128, hn.VAL_STREAMS)


def load_parent():
    parent = FlowNet().double()
    parent.load_state_dict(torch.load(hn.WEIGHTS_PATH, map_location="cpu"))
    parent.eval()
    for p in parent.parameters():
        p.requires_grad_(False)
    return parent


# ------------------------------------------------------------------ training
def fit(epochs=EPOCHS, verbose=True):
    """Train the head against the frozen parent; return (best_state_dict,
    info) WITHOUT touching disk — `train` persists, `sigma_report
    --check-train` calls this to verify rerun-determinism."""
    torch.manual_seed(TRAIN_SEED)
    rng = np.random.default_rng(TRAIN_SEED)
    parent = load_parent()
    val_s, val_T, val_y = val_pairs()
    head = SigmaHead().double()

    def val_nll():
        with torch.no_grad():
            return _nll(head, parent, val_s, val_T, val_y).item()

    opt = torch.optim.Adam(head.parameters(), lr=LR)
    best, best_sd, patience = float("inf"), None, 0
    for epoch in range(epochs):
        head.train()
        s, T, y = hn._build_pairs(rng)             # fresh family every epoch
        order = torch.randperm(len(T))
        for i in range(0, len(T), BATCH):
            idx = order[i:i + BATCH]
            opt.zero_grad()
            loss = _nll(head, parent, s[idx], T[idx], y[idx])
            loss.backward()
            opt.step()
        vloss = val_nll()
        marker = ""
        if vloss < best - 1e-9:
            best, patience, marker = vloss, 0, " *"
            best_sd = {k: v.clone() for k, v in head.state_dict().items()}
        else:
            patience += 1
        if verbose:
            print(f"epoch {epoch + 1:3d}  val nll {vloss:8.4f}{marker}",
                  flush=True)
        if patience >= PATIENCE:
            if verbose:
                print(f"early stop (patience {PATIENCE})")
            break

    with torch.no_grad():
        r_val = parent(val_s, val_T)[:, :2] - val_y[:, :2]
    base = _constant_baseline_nll(r_val)
    guard = "OK" if best < base else \
        "FAILED — head learned nothing; report Part A as a null result"
    print(f"best val nll {best:.4f} vs constant-sigma baseline {base:.4f}: "
          f"ship-nothing guard {guard}")
    return best_sd, dict(val_nll=best, baseline_nll=base, epochs_run=epoch + 1)


def train(epochs=EPOCHS):
    sha_before = _sha256(hn.WEIGHTS_PATH)
    best_sd, info = fit(epochs)
    if sha_before != _sha256(hn.WEIGHTS_PATH):
        raise SystemExit("parent weights changed during head training")
    manifest = dict(format=FORMAT, train_seed=TRAIN_SEED,
                    parent_sha256=sha_before, **info)
    torch.save({**manifest, "state_dict": best_sd}, WEIGHTS_PATH)
    print(f"wrote {WEIGHTS_PATH}")


# ------------------------------------------------------------------ tracker
class HorizonNetSigma(HorizonNet):
    """Instrumented horizonnet: identical tracks by construction (gated
    bitwise in sigma_report), plus the head's error claim. NOT registered —
    see module docstring."""

    def __init__(self):
        super().__init__()
        if not WEIGHTS_PATH.exists():
            raise SystemExit(
                f"{WEIGHTS_PATH} missing — train first: "
                "uv run python -m harness.implementations.sigma_head")
        mf = torch.load(WEIGHTS_PATH, map_location="cpu")
        self.head = SigmaHead().double()
        self.head.load_state_dict(mf["state_dict"])
        self.head.eval()

    def sigma(self, x, T):
        """numpy (4,), float -> numpy (2,): per-axis position-error sigmas
        [m] the model claims for ITS OWN f(x, T) prediction."""
        with torch.no_grad():
            s = torch.tensor(np.asarray(x, dtype=float))[None, :]
            t = torch.tensor([float(T)], dtype=torch.float64)
            return np.sqrt(np.exp(self.head(s, t)[0].numpy()))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Train the horizonnet sigma head.")
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    train(epochs=ap.parse_args().epochs)

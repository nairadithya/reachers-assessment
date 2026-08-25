"""Ensemble uncertainty for the learned trackers (`ens-hnet`, `ens-snet`).

The learned trackers are accurate but overconfident in turns: filtered turn
NEES is 36.6 (horizonnet) and 16.9 (sensornet) against an honest mean of 4
(chi-square, 4 dof). Their covariance P does not know what their learned
predict step knows. This module publishes what the models know as the
covariance they claim, the Deep Ensembles way (Lakshminarayanan et al. 2017)
with PETS' variance injection (Chua et al. 2018): train M members of the same
architecture with different seeds; their disagreement is a label-free
epistemic signal; inject it into P and let the frozen NEES audit grade the
result. Design and pre-registered hypotheses live in info/ensnet_plan.md:
H1 turn NEES drops >= 3x; H2 straight NEES bill <= +1 (the contrast with
sensornet's refuted thermostat, which paid 2.2 -> 6.8); H3 RMSE untouched.
Watched failure modes: correlated members agreeing mid-turn (R1), any spread
shrinking NEES without honesty (R2 — acceptance is the band, not the
direction), and PETS' variance collapse/explosion (R3 — hence floor/cap).

Two arms.

+ *ens-hnet*, flow-level and cheap: ONE filter state — exactly horizonnet's
  EKF — over M = 5 independently trained FlowNets; members differ only in the
  rate they assign. predict_to advances x by the mean-rate CT flow and
  propagates P through the FROZEN mean-rate Jacobian (the autograd Jacobian
  stays banned: horizonnet's NEES 10^4 lesson), then adds the member spread
  of the one-step predictions as a learned Q-correction:

      P <- J P J' + Q(dt) + Cov_m[ CT(x_pre, dt, w_m(x_pre, dt)) ]

  On straights every member outputs w ~ 0, so spread ~ 0 and P is unchanged.
  initiate/update/roll are horizonnet's verbatim (roll at the mean rate); the
  ensemble touches only the predict step.
+ *ens-snet*, deep ensemble of full trackers: M = 5 complete sensornets,
  each with its own latent h, filter P and surprise EMA. estimate() publishes
  the moment-matched collapse (the IMM's output formula):

      x_bar = mean_m x_m ;   P_pub = mean_m [ P_m + (x_m - x_bar)(.)' ]

  roll() receives exactly the x estimate() returned — x_bar, which no member
  owns — so estimate() files the member latents keyed by x_bar.tobytes(),
  roll looks them up and returns the mean of the member rollouts (imm's
  belief-filing pattern, CV fallback for foreign x).

Zero-init invariant, gated before any training: untrained members emit
rate/residual exactly 0, so ens-hnet reproduces cv-kf bit-exactly and
ens-snet's moment-match collapses to the shared filter. Both classes accept
injected members for exactly this check.

Side channel: `last_spread` (metres: sqrt of the published position spread)
is stashed per event for the trust-signal analysis — correlating it against
true coast error and the composition gap (0.81 off-script / 0.57 straight);
the harness ignores extra attributes.

Training: `uv run python -m harness.implementations.ensnet` writes ONE
stacked data/ensnet.pt with a manifest (member kind, seed, best epoch, val
loss), saved incrementally after each member. Members reuse each base
tracker's family pipeline and training recipe verbatim, differing ONLY in
TRAIN_SEED (+1 per member: init-only diversity; bootstrap/data-order is an
ablation arm, not shipped). The frozen seed-7 exam is never read.

Tuning surface: ENS_M, HNET_MEMBER_SEEDS / SNET_MEMBER_SEEDS, SPREAD_FLOOR /
SPREAD_CAP (the R3 guard; cap = EO_SIGMA^2 of position trace per step), plus
everything inherited from the two base modules.
"""
import argparse

import numpy as np
import torch

from ..data import DATA_DIR, EO_SIGMA, RADAR_SIGMA
from . import horizonnet as hn
from . import sensornet as sn
from .base import Tracker
from .cv_kf import Q_of, radar_H
from .registry import register

WEIGHTS_PATH = DATA_DIR / "ensnet.pt"
FORMAT = 1
ENS_M = 5
#: init-only diversity: base seed + m (horizonnet 23 -> 24..28, sensornet
#: 31 -> 32..36); Deep Ensembles found bagging unnecessary, sometimes harmful.
HNET_MEMBER_SEEDS = tuple(hn.TRAIN_SEED + 1 + m for m in range(ENS_M))
SNET_MEMBER_SEEDS = tuple(sn.TRAIN_SEED + 1 + m for m in range(ENS_M))
#: R3 guard on the injected spread, applied to its position trace [m^2]:
#: explosion capped at one EO-sigma worth per step, collapse floored at 0
#: (off by default; the cap-off ablation lives in a throwaway script).
SPREAD_FLOOR = 0.0
SPREAD_CAP = float(EO_SIGMA**2)


# --------------------------------------------------------------- training
def _train_hnet_member(seed, epochs):
    """One FlowNet member: horizonnet's recipe verbatim, member seed only."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    val = hn._build_pairs(np.random.default_rng(hn.VAL_SEED), hn.VAL_TRAJ,
                          128, hn.VAL_STREAMS)
    model = hn.FlowNet().double()
    opt = torch.optim.Adam(model.parameters(), lr=hn.LR)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=epochs, eta_min=hn.LR_MIN)
    best, best_sd, best_epoch, patience = float("inf"), None, 0, 0

    def val_loss():
        with torch.no_grad():
            return hn._flow_loss(model, *val).item()

    for epoch in range(epochs):
        model.train()
        s, T, y = hn._build_pairs(rng)
        tot, cnt = 0.0, 0
        order = torch.randperm(len(T))
        for i in range(0, len(T), 8192):
            idx = order[i:i + 8192]
            opt.zero_grad()
            loss = hn._flow_loss(model, s[idx], T[idx], y[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), hn.GRAD_CLIP)
            opt.step()
            tot += loss.item() * len(idx)
            cnt += len(idx)
        sched.step()
        vloss = val_loss()
        marker = ""
        if vloss < best - 1e-9:
            best, patience, marker = vloss, 0, " *"
            best_epoch = epoch + 1
            best_sd = {k: v.detach().clone()
                       for k, v in model.state_dict().items()}
        else:
            patience += 1
        print(f"  [hnet {seed}] epoch {epoch + 1:3d}  "
              f"train {tot / cnt:8.4f}  val {vloss:8.4f}{marker}", flush=True)
        if patience >= hn.PATIENCE:
            print(f"  [hnet {seed}] early stop (patience {hn.PATIENCE})",
                  flush=True)
            break
    return best_sd, {"seed": seed, "best_epoch": best_epoch,
                     "val_loss": round(best, 6)}


def _train_snet_member(seed, epochs):
    """One sensornet FlowNet member: sensornet's recipe verbatim."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    val_streams = sn._build_streams(np.random.default_rng(sn.VAL_SEED),
                                    sn.VAL_STREAMS)
    model = sn.FlowNet()
    opt = torch.optim.Adam(model.parameters(), lr=sn.LR)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=epochs, eta_min=sn.LR_MIN)
    best, best_sd, best_epoch, patience = float("inf"), None, 0, 0

    def val_loss():
        with torch.no_grad():
            return sn._run_pass(model, val_streams)

    for epoch in range(epochs):
        streams = sn._build_streams(rng)
        tl = sn._run_pass(model, streams, optim=opt)
        sched.step()
        vloss = val_loss()
        marker = ""
        if vloss < best - 1e-9:
            best, patience, marker = vloss, 0, " *"
            best_epoch = epoch + 1
            best_sd = {k: v.detach().clone()
                       for k, v in model.state_dict().items()}
        else:
            patience += 1
        print(f"  [snet {seed}] epoch {epoch + 1:3d}  "
              f"train {tl:8.4f}  val {vloss:8.4f}{marker}", flush=True)
        if patience >= sn.PATIENCE:
            print(f"  [snet {seed}] early stop (patience {sn.PATIENCE})",
                  flush=True)
            break
    return best_sd, {"seed": seed, "best_epoch": best_epoch,
                     "val_loss": round(best, 6)}


def train(force=False, epochs=None):
    """Train any missing members into data/ensnet.pt (incrementally)."""
    payload = {}
    if WEIGHTS_PATH.exists():
        payload = torch.load(WEIGHTS_PATH, map_location="cpu")
        if force:
            print(f"--force: retraining all members in {WEIGHTS_PATH}")
        else:
            print(f"loaded {WEIGHTS_PATH.name}: "
                  f"{len(payload.get('hnet', []))} hnet + "
                  f"{len(payload.get('snet', []))} snet member(s)")
    store = {k: list(payload.get(k, [])) for k in ("hnet", "snet")}
    manifest = {k: list(payload.get("manifest", {}).get(k, []))
                for k in ("hnet", "snet")}
    arms = (("hnet", HNET_MEMBER_SEEDS, _train_hnet_member,
             epochs or hn.EPOCHS),
            ("snet", SNET_MEMBER_SEEDS, _train_snet_member,
             epochs or sn.EPOCHS))
    if not force:
        arms = tuple((k, seeds[len(store[k]):], fn, ep)
                     for k, seeds, fn, ep in arms)
    for kind, seeds, fn, ep in arms:
        offset = len(store[kind]) if not force else 0
        if force:
            store[kind], manifest[kind] = [], []
        for i, seed in enumerate(seeds):
            sd, info = fn(seed, ep)
            store[kind].append(sd)
            manifest[kind].append(info)
            torch.save({"format": FORMAT, "manifest": manifest,
                        "hnet": store["hnet"], "snet": store["snet"]},
                       WEIGHTS_PATH)
            print(f"saved {kind} member {offset + i + 1}"
                  f"/{offset + len(seeds)} ({info})", flush=True)
    for kind, seeds, _, _ in arms:
        have = len(store[kind])
        if have < ENS_M:
            print(f"{kind}: {have}/{ENS_M} members present")
    print("done.")


def _load_members(kind, ctor):
    if not WEIGHTS_PATH.exists():
        raise SystemExit(
            f"{WEIGHTS_PATH} missing — train first: "
            "uv run python -m harness.implementations.ensnet")
    payload = torch.load(WEIGHTS_PATH, map_location="cpu")
    states = payload.get(kind, [])
    if len(states) < ENS_M:
        raise SystemExit(
            f"{WEIGHTS_PATH} has {len(states)} {kind} member(s), "
            f"need {ENS_M} — uv run python -m harness.implementations.ensnet")
    return [ctor(sd) for sd in states[:ENS_M]]


def _clip_spread(C):
    """Floor/cap an injected covariance on its position trace [m^2] — the
    R3/PETS guard. Returns C unchanged when the trace is already in band."""
    tr = float(C[0, 0] + C[1, 1])
    if tr <= 0.0:
        return C
    target = min(max(tr, SPREAD_FLOOR), SPREAD_CAP)
    return C if target == tr else C * (target / tr)


# ---------------------------------------------------------------- trackers
@register
class EnsHorizonNet(Tracker):
    name = "ens-hnet"

    def __init__(self, members=None):
        if members is None:
            members = _load_members(
                "hnet", lambda sd: _from_state(hn.FlowNet().double(), sd))
        self.members = members
        self.x = np.zeros(4)
        self.P = np.eye(4)
        self.t = 0.0
        self.last_spread = 0.0

    def _rates(self, x, T):
        s = torch.tensor(np.asarray(x, dtype=float))[None, :]
        t = torch.tensor([float(T)], dtype=torch.float64)
        with torch.no_grad():
            return np.array([float(m.rate(s, t)[0]) for m in self.members])

    def initiate(self, t, z, kind):
        if kind == "eo":
            x = np.array([z[0], z[1], 0.0, 0.0])
            P = np.diag([EO_SIGMA**2, EO_SIGMA**2, 400.0, 400.0])
        else:
            p = z[0] * np.array([np.cos(z[1]), np.sin(z[1])])
            x = np.array([p[0], p[1], 0.0, 0.0])
            P = np.diag([200.0, 200.0, 400.0, 400.0])
        self.x, self.P, self.t = x.astype(float), P.astype(float), float(t)
        self.last_spread = 0.0

    def predict_to(self, t):
        dt = t - self.t
        if dt > 0.0:
            ws = self._rates(self.x, dt)
            w = float(ws.mean())
            preds = np.stack([hn._ct_step(self.x, dt, wm) for wm in ws])
            if np.all(preds == preds[0]):        # exact agreement: no spread
                inj = np.zeros((4, 4))           # (mean-of-identical-rows
            else:                                # roundoff must not pass)
                diff = preds - preds.mean(axis=0)
                inj = _clip_spread(diff.T @ diff / len(ws))
            J = hn._ct_F(dt, w)                  # frozen MEAN-rate Jacobian
            self.x = hn._ct_step(self.x, dt, w)
            self.P = J @ self.P @ J.T + Q_of(dt) + inj
            self.last_spread = float(np.sqrt(inj[0, 0] + inj[1, 1]))
        self.t = t

    def update(self, z, kind):
        if kind == "radar":
            r, th = np.hypot(self.x[0], self.x[1]), np.arctan2(self.x[1],
                                                               self.x[0])
            y = z - np.array([r, th])
            y[1] = (y[1] + np.pi) % (2 * np.pi) - np.pi
            H, R = radar_H(self.x), np.diag(RADAR_SIGMA**2)
        else:
            H, R = hn.H_EO, EO_SIGMA**2 * np.eye(2)
            y = z - H @ self.x
        S = H @ self.P @ H.T + R
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        P = (np.eye(4) - K @ H) @ self.P
        self.P = 0.5 * (P + P.T)

    def estimate(self):
        return self.x.copy(), self.P.copy()

    def roll(self, x, T):
        return hn._ct_step(np.asarray(x, dtype=float), T,
                           float(self._rates(x, T).mean()))


def _from_state(model, sd):
    model.load_state_dict(sd)
    model.eval()
    return model


@register
class EnsSensorNet(Tracker):
    name = "ens-snet"

    def __init__(self, members=None):
        if members is None:
            members = _load_members("snet", lambda sd: _from_state(sn.FlowNet(),
                                                                  sd))
        self.members = members
        self.hats: list | None = None
        self.Ps: list | None = None
        self.emas: list | None = None
        self.t = 0.0
        self.gap = 0.0
        self.beliefs = {}
        self.last_spread = 0.0

    def initiate(self, t, z, kind):
        if kind == "eo":
            x = np.array([z[0], z[1], 0.0, 0.0])
            P = np.diag([EO_SIGMA**2, EO_SIGMA**2, 400.0, 400.0])
        else:
            pxy = z[0] * np.array([np.cos(z[1]), np.sin(z[1])])
            x = np.array([pxy[0], pxy[1], 0.0, 0.0])
            P = np.diag([200.0, 200.0, 400.0, 400.0])
        self.hats, self.Ps, self.emas = [], [], []
        with torch.no_grad():
            for m in self.members:
                self.hats.append(
                    m.new_h(torch.tensor(x.astype(float))[None, :], "cpu")[0])
                self.Ps.append(P.astype(float).copy())
                self.emas.append(float(sn.Q_CENTER))
        self.t = float(t)
        self.gap = 0.0
        self.beliefs = {}
        self.last_spread = 0.0

    def predict_to(self, t):
        dt = t - self.t
        if dt > 0.0:
            for i, m in enumerate(self.members):
                h = self.hats[i]
                with torch.no_grad():
                    w = float(m.rate(h[None, :])[0])
                    x = sn._ct_flow(m.state(h[None, :]),
                                    torch.tensor([float(dt)]),
                                    torch.tensor([w]))[0].numpy()
                J = hn._ct_F(dt, w)
                q = float(np.clip(
                    1.0 + sn.Q_GAIN * np.tanh(self.emas[i] - sn.Q_CENTER),
                    1.0, sn.Q_MAX))
                h2 = h.clone()
                h2[:4] = torch.tensor(x / sn.S_SCALE)
                self.hats[i] = h2
                self.Ps[i] = J @ self.Ps[i] @ J.T + q * Q_of(dt)
        self.gap = max(dt, 0.0)
        self.t = t

    def update(self, z, kind):
        is_r = kind == "radar"
        zf = np.asarray(z, dtype=float)
        for i, m in enumerate(self.members):
            h, P = self.hats[i], self.Ps[i]
            with torch.no_grad():
                x = m.state(h[None, :])[0].numpy()
                if is_r:
                    pred = np.array([np.hypot(x[0], x[1]),
                                     np.arctan2(x[1], x[0])])
                    H, R = radar_H(x), np.diag(RADAR_SIGMA**2)
                else:
                    pred = x[:2].copy()
                    H, R = hn.H_EO, EO_SIGMA**2 * np.eye(2)
                e = zf - pred
                if is_r:
                    e[1] = sn._wrap(e[1])
                S = H @ P @ H.T + R
                S_inv = np.linalg.inv(S)
                maha = float(e @ S_inv @ e)
                lam = 1.0 - np.exp(-self.gap / sn.SURPRISE_TAU)
                self.emas[i] += lam * (maha - self.emas[i])
                y_w = e / np.sqrt(np.diag(S))
                h_ctx = m.context_step(
                    h[None, :], torch.tensor(y_w[None, :]),
                    torch.tensor([float(is_r)]),
                    torch.log1p(torch.tensor([float(self.gap)])))[0]
                K = P @ H.T @ S_inv
                x_post = x + K @ e
                A = np.eye(4) - K @ H
                self.Ps[i] = A @ P @ A.T + K @ R @ K.T
                delta = m.residual(h_ctx[None, :],
                                   torch.tensor(y_w[None, :]))[0].numpy()
                x_new = x_post + delta
                h_new = h_ctx.clone()
                h_new[:4] = torch.tensor(x_new / sn.S_SCALE)
                self.hats[i] = h_new

    def estimate(self):
        xs = np.stack([(h[:4] * m.s_scale).numpy()
                       for h, m in zip(self.hats, self.members)])
        xbar = xs.mean(axis=0)
        P = np.zeros((4, 4))
        for xm, Pm in zip(xs, self.Ps):
            d = xm - xbar
            P += Pm + np.outer(d, d)
        P /= len(self.members)
        self.beliefs[xbar.tobytes()] = [h.clone() for h in self.hats]
        dpos = xs[:, :2] - xbar[:2]
        self.last_spread = float(np.sqrt((dpos**2).sum() / len(self.members)))
        return xbar.copy(), P

    def roll(self, x, T):
        hs = self.beliefs.get(np.asarray(x, dtype=float).tobytes())
        if hs is None:                               # foreign x: CV rollout
            out = np.asarray(x, dtype=float).copy()
            out[:2] += T * out[2:]
            return out
        outs = []
        with torch.no_grad():
            for h, m in zip(hs, self.members):
                w = m.rate(h[None, :])
                outs.append(sn._ct_flow(m.state(h[None, :]),
                                        torch.tensor([float(T)]), w)[0].numpy())
        return np.mean(outs, axis=0)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(
        description="Train the ensnet ensemble members (ens-hnet, ens-snet).")
    ap.add_argument("--epochs", type=int, default=None,
                    help="epoch budget override for both arms")
    ap.add_argument("--force", action="store_true",
                    help="retrain every member even if weights exist")
    args = ap.parse_args()
    train(force=args.force, epochs=args.epochs)

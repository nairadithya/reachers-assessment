# AGENTS.md

## Commands

    uv sync                          # install (python 3.13, numpy + matplotlib + torch-cpu)
    uv run harness --check-golden    # THE verification gate — run after any change
    uv run harness [tracker] [--modality both|eo|radar]
    typst compile info/guide.typ info/guide.pdf
    typst compile "info/Guide 2.typ" "info/Guide 2.pdf"   # learning guide (same frozen-run numbers)
    uv run python info/guide_figures.py                   # regenerate info/figures/*.png from live runs
    uv run python -m harness.implementations.kalmannet    # retrain (~50 min CPU)
    uv run python -m harness.implementations.horizonnet   # retrain (~25 min CPU)
    uv run python -m harness.implementations.sensornet    # retrain (~15 min CPU)
    uv run python -m harness.implementations.ensnet       # train ensemble members (~3.5 h CPU, incremental)
    uv run python -m harness.rf_report                    # passive-RF gates + modality matrix + Gramian/CRLB
    uv run python -m harness.rf_report --skip-gates       # same, skipping the 3 gate suites (dev)
    uv run python -m harness.episodes_report              # episodic-EO gates + modality matrix + edge diagnostics
    uv run python -m harness.episodes_report --skip-gates # same, skipping the 4 gate suites (dev)
    uv run python -m harness.family_sweep                 # 20 fresh family draws x every tracker; HB-1..3 verdicts
    uv run python -m harness.family_sweep --determinism-check  # + full two-pass sweep identity
    uv run python -m harness.implementations.sigma_head   # train the sigma(s,T) head (~5 min CPU)
    uv run python -m harness.sigma_report                 # sigma-head gates + HS-A1..A4 blocks
    uv run python -m harness.sigma_report --check-train   # same, + refit-and-compare determinism

No lint/typecheck/test suite. `--check-golden` asserts cv-kf's seed-7 numbers
against `GOLDEN` in `src/harness/evals.py`; it must pass after every change.
`data/{kalmannet,horizonnet,sensornet}.pt` hold the trained weights
(deterministic via TRAIN_SEED); `data/ensnet.pt` holds the 5+5 ensemble
members + manifest (one stacked file; retrains only missing members unless
`--force`); `data/sigma_head.pt` holds the sigma head + manifest (parent
sha256, val/baseline NLL — the report re-verifies all of it); the harness
fails with a clear message if any is missing.

## Non-negotiable: the harness is a control condition

Never edit `data.py`, `loop.py`, `evals.py`, or `cli.py` to make a model look
good. `data/events_seed7.npz` is the frozen dataset; every number in both
guides derives from it. Don't regenerate it casually (`--refresh` rewrites
it; only seed changes justify that).

## Adding a tracker

One file in `src/harness/implementations/`: subclass `Tracker` (base.py),
implement `initiate/predict_to/update/estimate/roll`, `@register` with a
unique `name`, import it in `implementations/__init__.py`. Contract
subtleties:

- `predict_to(t)` gets each measurement's own timestamp (asynchronous,
  ~0.2–1 s apart) — no fixed step size anywhere.
- `roll(x, T)` is PURE open-loop; coast metrics are judged on it. It receives
  exactly the `x` that `estimate()` returned; file extra rollout context
  keyed by `x.tobytes()` at `estimate()` time and look it up in `roll` (see
  `imm.py` — include a CV fallback for foreign `x`).
- Radar is polar (range/azimuth EKF step, wrap azimuth innovation); EO is
  linear Cartesian. `update(z, kind)` with `kind` ∈ {"eo","radar"}. Radar:
  20% dropouts plus a 25–30 s blackout; turn is 20–40 s.

## Known results — read before "fixing" them

cv-kf: honest on straights (RMSE 3.4 m, NEES ~2); turns break it (NEES ~140).
imm: turn/recovery NEES ~3–4 at RMSE ~5 m, but pays a structural
straight-coast premium (7.5 vs 4.5 m at T=2 s): ±0.15 rad/s modes curve
~6 cm per EO cycle vs 10 m noise, so modes are unidentifiable on straights
and μ idles at the chain's stationary mix.
kalmannet (residual-gain GRU): straight 3.1 best, turn 7.3 / NEES 8.3, coast
near cv-kf. Hard-won rules: the gain residual must be additive in whitened
units (K = K_nom + ΔS^(-1/2), tanh-bounded — multiplicative/unbounded
explodes, radar azimuth gains are O(100) m/rad); innovation features
normalised by sqrt(diag S), NOT sensor sigma; detach the whitening (eigh
NaNs on isotropic S); train all three modality regimes or radar-only
collapses.
horizonnet (learned predict step): f = CT(s, T, ω̂), ω̂ = W_MAX·tanh(net) —
a rate field, NOT a residual on CV (random-walks velocity: 70 m straights).
Turn coast 48→21 m, recovery coast 8.9 best of four, wins every
single-sensor row vs cv-kf; turn RMSE 11.6 / NEES ~37 (P doesn't know what
the flow knows). Hard-won rules: scatter scales with the rung; train on
cv-kf states (stale manifold, not a cloud) at T≥2 s only; rotation jitter
capped at W_MAX·T; P propagates through the FROZEN-rate Jacobian (autograd
Jacobian collapses P: NEES 10⁴). The composition gap is the trust signal —
keep it OUT of the loss (trust channel degrades 0.57→0.36); blind spots:
quiet mid-turn, coherent-but-wrong models.
sensornet (latent h = [x̂; ctx(44)]: rate head + bounded zero-init residual
head, surprise EMA scales Q): turn 7.3, best learned coasts, recovery 4.5
best of all five, radar-only turn 12.1 vs cv-kf 36.6. HONEST REFUTATION on
record: the surprise thermostat barely opens (EMA medians 1.76/1.90/2.12,
q_mult ≤ 1.30) — the NEES gain is the mean's improvement squared
((11.6/7.3)² = 2.5 ≈ observed 2.2), NOT covariance adaptation. Bill:
straight NEES 2.2→6.8 (suspect: residual head shifts the mean away from
where P lives). Untaken repairs: residual magnitude into P; surprise at
T≈2 s predicted readings.
ens-hnet / ens-snet (ensemble uncertainty, `info/ensnet_plan.md`): HONEST
REFUTATION of H1 on record. Init-only deep ensembles (M = 5 per arm, member
seeds base+1..+5) barely disagree — median member spread 0.01 m (ens-hnet,
rate std 0.007–0.022 rad/s across phases) / ~0.7 m but error-uncorrelated
(ens-snet) against 10–30 m errors: five seeds land in the same basin because
the family is identifiable enough that the schedule inference is unambiguous.
Published P therefore barely moves where it matters — turn NEES 36.6 → 33.6
(ens-hnet), 16.9 → 16.7 (ens-snet), out% still ~59 — and the spread carries
no trust signal (r(spread, true coast err @2 s) ≈ 0). Pre-registered bars:
H1 (turn NEES ≥3× down) refuted on both/eo for both arms; H2 passed only for
ens-snet (straight NEES 6.8 → 5.0 — moment-matching averages out residual-
head mean shifts, supporting the existing suspect line); ens-hnet paid +1.2
straight; H3 violated both ways by ens-hnet (straight RMSE +0.9, recovery
−1.3: the mean-rate flow is a new model draw, not an overlay). R1 confirmed
in extreme form: agreement is near-total mid-turn, not just at edges — the
NEES gain lands at turn exit/recovery (11.6 → 5.2 exit) and, in radar-only,
mid-turn (73.7 → 12.6): diversity scales with inference difficulty.
Side-channel arm isolates it: most of ens-hnet's radar turn drop
(46.9 → 25.7 without injection, → 20.2 with) is FLOW AVERAGING, not
covariance honesty — an accuracy effect (radar turn RMSE 22.7 → 10.0),
exactly what H3 says never to claim. Cap/floor non-binding except rare
radar moments (PETS gotcha not triggered); M=3 ≈ M=5. Bootstrap/data-order
diversity arm NOT run (~2 h more members; bounds nothing given the
mechanism). Gates hold: untrained ens-hnet bitwise == cv-kf on all three
modalities (guard: mean-of-identical-rows roundoff must be short-circuited
to zero spread or P picks up 1e-30 junk); untrained ens-snet == one
untrained sensornet to 5e-14 (the architecture's own cv-kf deviation is its
surprise-EMA q drift, ~75 NEES mid-turn).

bearing-only RF (cv-kf-rf / horizonnet-rf / ens-hnet-rf, `data_bearing.py`
+ `implementations/bearing.py` + `rf_report.py`): angle-only channel
(z = atan2(py,px), SIGMA_THETA=0.02 rad, bursty ~35% duty; RNG_OFFSET 102
chosen ONCE by shape criteria, frozen). Gates: golden intact, all -rf
variants bitwise == parents on both/eo/radar (super()-delegation), generator
deterministic, npz checksum unmoved. Results, honest: HP1 shape CONFIRMED
(cross 9.0 m ≈ σθ·R tight, along 277 m wanders; but Gramian λ_min spans 4
orders in BOTH segments — the best window is a post-turn straight: bearing
RATE, not turn label, is the driver); HP2 REFUTED strong-form (cv-kf-rf
range WORSENS in-turn 201→504 m — ~0.6 Hz thin beams can't cash improved
geometry in 20 s; horizonnet-rf converges only post-turn 263→~50 m and beats
cv-kf-rf every window); HP3 SEPARATION CONFIRMED (gap flat 1.0 m straight
vs 1.2 m turn, 93% innovations in chi²-1 band — unobservability visible
ONLY in published-P audit, NEES 54 straight rf-only); HP4 NULL over eo+radar
(σθ·R ≈ EO_SIGMA parity at 540 m, thinner beyond 1/R, 0.6 vs 5 Hz — needs
σθ ≲ 0.01 rad, not duty; radar-only helps only the matched-dynamics tracker,
hnet −3.0/−3.7 m, not cv +0.2/+6.8). kalmannet/sensornet/ens-snet NOT
ported (fixed-width GRU inputs → retraining; the predict-side modularity does
not extend to update-side learning). Guide 2 chapter 23. Stretch deferred:
moving observer, sensornet-rf, Doppler.
episodic EO (`data_episodes.py` + `episodes_report.py`, EPISODES_OFFSET 7
chosen ONCE by shape criteria, frozen): the dense channel as an operator
decision — EO in U(8,15) s watched episodes / U(4,10) s silences, radar
untouched; realized at seed 7: 65% duty, 5 switches, spans 13.82–19.98 /
32.90–42.06 / 54.55–60.0 (none overlapping the radar blackout). Gates:
golden intact, radar bit-exact + EO a subset + radar-only logs unchanged,
generator deterministic + checksum unmoved, all-watched == standard. No
tracker file touched — every registered tracker (incl. kalmannet/sensornet/
ens-snet, which RF could not port) faces a training-distribution shift for
free. Results, honest: HP-A no dense-channel coast premium on straights
(horizonnet 4.1 vs 5.0, 5.2 vs 4.4 m @2s, same window with EO present), a
+2.9 m (33%) premium only in the turn-exit silence (11.8 vs 8.9); the
aggregate vs-blackout form SEGMENT-confounded (blackout sits mid-turn, 31.4
m) — the silence cost lands where the maneuver changes, not the channel gap
(sensornet's trailing-straight +6.8 m = stale context-conditioned roll);
HP-B CONFIRMED — every learned tracker back in chi²-2 band within ~2 resumed
plots (horizonnet 7.1→3.5, sensornet 7.1→2.7) while cv-kf spikes 26 and
takes ~3; CMP sensornet re-acquires modestly faster (3.5 vs 4.3 first-two-
event) — surprise-EMA history shaves re-acquisition but small; HP-C
SEPARATION CONFIRMED at OFF->ON edges (gap 0.85 vs 0.79 m mid-watch) with an
honest caveat: ON->OFF p90 4.4 and mid-silence median 3.4 (n=4) hint the
flow's local error rises once silence persists, and the published-P audit
stays CALIBRATED through the silence (horizonnet NEES 6.6 unwatched vs 17.4
watched — nothing is unobservable while radar sweeps). Excluded: birth/death
existence machinery (prose), geometry-correlated watching (stretch §7).
Guide 2 chapter 24.
family sweep (`family_sweep.py`, SEED_BASE 300 + i frozen, chosen before
running with no criteria; draw guard turn-start >= 12 s is a DOCUMENTED
deviation from the handoff's literal has-a-turn spec, applied identically to
every tracker): 20 fresh generator draws x every REGISTRY entry x both/eo/
radar. Gates: golden intact; local drawn-boundary metrics == evals.metrics at
1e-12 on cv-kf AND horizonnet (sinc-form _truth_at vs rotation-form truth()
agree well inside that); streams regenerate bit-identically, all 10 trackers
bitwise-stable on rerun, full two-pass sweep identical (--determinism-check).
Verdicts, honest: HB-1 CONFIRMED 9/9 segment x modality RMSE cells within
+-1 sd (worst |z| 0.9, radar/straight: seed-7 12.6 vs family 15.8+-4.5);
HB-2 CONFIRMED 20/20 both-modality turn wins (eo 20/20, radar 19/20);
HB-3 CONFIRMED 20/20 in all three modalities; caveat clause NOT triggered in
turn RMSE. Honesty notes the sweep adds: cv-kf turn NEES family mean
140.5+-74.8 around seed-7's 139.9 — single-run NEES comparisons carry
factor-2 noise even for a systematic failure; horizonnet's straight bill is
draw-dependent (2.4-12.7 m across draws, seed-7's 3.7 sits lucky-side of its
distribution); recovery-cell sds (+-4-6 m) rival learned-tracker advantages,
so any recovery claim needs the distributional form. Tables + raw per-draw
records -> info/family_sweep.json. Guide chapters: guide.typ "One exam,
twenty siblings"; Guide 2 ch. 25 first half.
sigma head (`implementations/sigma_head.py` + `sigma_report.py`, TRAIN_SEED
41 + VAL_HOLDOUT_SEED 777 frozen; deliberately UNREGISTERED instrumentation;
parent horizonnet FROZEN, head trains on _build_pairs verbatim against NLL):
completes the three-signal runtime answer (compose gap / innovation maha /
sigma(s,T), each failing differently). Gates all green: golden, bitwise ==
horizonnet on both/eo/radar, parent sha256 vs manifest, ship-nothing guard
(val NLL 5.466 < best constant-sigma 6.989), full-retrain tensor identity.
Results, honest and MIXED: HS-A1 marginal FAIL by pre-registration (z std
1.03/1.01 in band, but 95% coverage 93.0/92.3% just under [93,97] — mildly
overconfident tails; no broken rung, rms-z 0.88-1.11); HS-A2 REFUTED overall
(corr(sigma, true 2 s coast err) +0.04 vs gap's +0.40) yet sigma BEATS the
gap ON STRAIGHTS (0.60 vs 0.57) — the claim is segment-blind scatter
(median sigma 20.2/23.0/22.4 m straight/turn/recovery vs true median errors
5.0/11.7/8.3 m): it reads state noise, not schedule position; HS-A3 CONFLICT
given the gap (partial r -0.35 overall / +0.35 straight-only) — channels
disagree mid-turn, so the runtime answer keeps the gap primary and assigns
sigma the mid-silence/straight watch; HS-A4 quiet off-manifold (x0.89-1.10
on bearing-only anisotropy and episodic silences — learned scatter does not
know it left its training support). sigma -> P injection stays OUT of scope
(ensnet boundary; would need its own pre-registration). Raw per-event
records -> info/sigma_report.json. Guide chapters: guide.typ "The model's
own error claim"; Guide 2 ch. 25 second half.
Dead ends (don't redo): CT process noise 0.05–3.0 (coast pinned at 7.5),
Markov chain asymmetries, CT(ω̂) estimated-rate bank (turn NEES 5–11, out%
~30), seed-diversity ensembles as a published-P honesty source
(ens-hnet/ens-snet entry above: an identifiable family gives members
nothing to disagree about — PETS-style ensembles need ambiguity,
trajectory sampling, bootstrap data and/or disagreement-seeking data
collection to have signal at all). Full stories: `info/guide.typ`
(KalmanNet / HorizonNet / SensorNet / ensnet chapters), mirrored in
Guide 2.
## Guide (typst) gotchas

- No markdown pipe tables — they silently render as `|`-text. Native
  `#table(...)` / `table.header(...)` in both guides.
- Multi-letter units/names in math must be quoted: `$0.15 "rad/s"$`,
  `$mu_("CT+")$`, `$6 "cm"$`.
- Lists: `+ *Bold.*` or `- *Bold*` — a `*` marker before bold text is a
  parse error.
- `E_q[x]` swallows the bracket into the subscript — write `E_q [x]`.
- A bare `tilde` in a table cell renders as the literal word — `$tilde$`.
- After changing constants/code/figures: rerun `guide_figures.py`, then
  recompile BOTH PDFs. Numbers live in both guides — re-derive custom cuts
  from the live log, never copy between documents (they have drifted).

## Style

- Implementations are self-contained numpy; the learned trackers (kalmannet,
  horizonnet, sensornet, ensnet) are the sanctioned torch exceptions.
  Module-level constants (TURN_RATES,
  SIGMAS_A, PI in imm.py; HIDDEN, EMA_TAU, DK_BOUND in kalmannet.py; LADDER,
W_MAX, ROT_JITTER_MAX in horizonnet.py; Q_GAIN, RES_BOUND, SURPRISE_TAU in
sensornet.py; ENS_M, HNET/SNET_MEMBER_SEEDS, SPREAD_FLOOR/SPREAD_CAP in
ensnet.py) are the tuning surface. Sweeps are throwaway scripts in /tmp
  — don't register sweep variants in the registry.
- Prose lives in `info/` (guide.typ chapters, Guide 2.typ — same results
  retold as a learning guide for a reader with no probability/ML background:
  every term glossed at first use, paper background before repo content,
  reading_list.org, ensnet_plan.md — approved design for the pending
  ensemble-uncertainty trackers, not yet implemented), not in code
  comments. Match the house voice: key/check
  boxes, `*Where it lives*` pointers into `src/harness/`, figures from the
  live run.

# Mosaic Assignment — Question 1

Learned world models for multi-modal sensor state, benchmarked against a
constant-velocity Kalman filter baseline. One target, two sensors that do not
share a clock (radar ~1 Hz polar with dropouts + a blackout; EO/IR ~5 Hz,
aperiodic Cartesian), a scripted turn as the failure boundary.

## Layout

    src/harness/            package `harness` — the code
      data.py               scenario constants, ground truth, frozen dataset file
      loop.py               the event-driven loop every tracker must run through
      evals.py              metrics (RMSE / NEES / horizon coasting), tables, golden pin
      implementations/      the ONE swappable component: Tracker subclasses
        base.py             Tracker contract (initiate/predict_to/update/estimate/roll)
        registry.py         @register
        cv_kf.py            constant-velocity KF — the baseline
        svae.py             paper-faithful analytic-potential LDS-SVAE control
        imm.py              interacting multiple model — CV + CT± bank
        kalmannet.py        learned residual gain (GRU) inside the EKF loop
        horizonnet.py       learned predict step: f(s, T) rate-field flow,
                             horizon ladder + composition-gap trust signal
        sensornet.py        sensor-space world model: latent h = [x; ctx],
                             rate + residual heads, surprise-scaled Q (Appendix B)
        sigma_head.py       frozen-parent head: runtime error-variance estimate
      cli.py                `uv run harness`
    data/events_seed7.npz   frozen dataset: every variant validates against this file
    data/svae_lds.pt        unsupervised LDS scale fit (retrain: python -m harness.implementations.svae)
    data/kalmannet.pt       trained kalmannet weights (retrain: python -m
                            harness.implementations.kalmannet, ~50 min CPU)
    data/horizonnet.pt      trained horizonnet weights (retrain: python -m
                             harness.implementations.horizonnet, ~25 min CPU)
    data/sensornet.pt       trained sensornet weights (retrain: python -m
                             harness.implementations.sensornet, ~15 min CPU)
    data/sigma_head.pt      trained sigma-head weights (retrain: python -m
                             harness.implementations.sigma_head)
    info/                   documentation
      guide.typ/.pdf        textbook: Part I concepts, Part II reading guide
      guide_figures.py      regenerates info/figures/*.png from the live demo run
      reading_list.org      the 13-paper reading list (links to info/papers/)
      papers/               reading list PDFs
      Advanced_Algorithms_Assignment.pdf

## Quickstart

    uv sync                          # install (python 3.13)
    uv run harness --check-golden # run all trackers on frozen data + assert pinned numbers

Other useful invocations:

    uv run harness                # every registered tracker, side by side
    uv run harness --modality radar
    uv run python -m harness.implementations.svae --epochs 80
    typst compile info/guide.typ info/guide.pdf
    python3 info/guide_figures.py    # rebuild figures from the current code

## Adding an implementation

The harness and metrics are control conditions — never edit them to make a
model look good. A new world model is:

1. `src/harness/implementations/my_model.py` — subclass `Tracker`, implement
   `initiate`, `predict_to`, `update`, `estimate`, `roll` (pure open-loop
   rollout; horizon metrics are judged on it).
2. Decorate the class with `@register`, give it a unique `name`.
3. Import it in `implementations/__init__.py`.

## Metrics contract

- **RMSE** filtered position error, split into straight / turn / recovery segments.
- **NEES** consistency: is the tracker's claimed covariance P honest? χ²₄ band
  [0.484, 11.143], target mean 4.0. High = confidently wrong.
- **Horizon coasting**: open-loop prediction RMSE at T ∈ {0.5, 1, 2} s via each
  tracker's own `roll`.
- **Golden pin**: seed-7 reference numbers for cv-kf live in `evals.py`;
  `--check-golden` fails if behaviour drifts.

# Experiment: Realized GARCH as a volatility forecaster

**Change.** `quant/realized_garch.py` implements the log-linear Realized GARCH of Hansen, Huang &
Shek (2012). Today's variance is learnt from the day's realised measure (Garman–Klass range plus
the overnight gap) as well as its return:

    r_t     = μ + √h_t·z_t
    log h_t = ω + β·log h_{t−1} + γ·log x_{t−1}
    log x_t = ξ + φ·log h_t + τ₁·z_t + τ₂·(z_t² − 1) + u_t

It is fitted by maximum likelihood on the joint density of returns and realised measures. In the
log-linear form, h is a linear filter of past log x, so for fixed (μ, ω, β, γ) the measurement
parameters follow by least squares and are profiled out; only four parameters are searched. It is
refitted every 20 sessions on the last ~10 years, warm-started, and `ModelSuite` records its
one-step forecast as `sig_rgarch`. It reaches the blend only through
`MetaConfig(vol_candidates=(…, "rgarch"))`. The default is unchanged, so the engine's forecasts are
bit-identical.

**Estimates on NIFTY (last fit, 2016–2026).**
- Persistence β + φγ = 0.956, half-life about 15 sessions.
- φ = 0.93: the range-based measure tracks the latent variance almost one for one.
- τ₂ = +0.21: large moves in either direction lift the measure.
- τ₁ = −0.04: down days lift it a little more.
- σ_u = 0.67: a single day's range is a noisy measure.

Across the 2016–2026 refits, persistence stayed between 0.95 and 0.99.

**Test.** `python -m scripts.realized_garch_check --csv-dir <data>` runs the 10-year walk-forward
(2,466 scored sessions, dev 2016-12 → 2021-12, holdout 2021-12 → 2026-12; 67 s). It compares QLIKE
against the next session's squared return; negative means better. p-values are from a 20-day
moving-block bootstrap.

| | dev | holdout |
|---|---:|---:|
| Realized GARCH alone vs GJR-GARCH-t alone | +0.019 (p = 0.31) | −0.048 (p = 0.21) |
| Realized GARCH alone vs HAR-RV-IV alone | +0.015 (p = 0.28) | +0.025 (p = 0.13) |
| Engine σ, Realized GARCH added as a 4th candidate | +0.0040 (p = 0.16) | +0.0012 (p = 0.65) |
| Engine σ, Realized GARCH replacing GJR-GARCH | **+0.0241 (p = 0.004)** | −0.0069 (p = 0.48) |
| 90% band coverage (base 90.5 / 88.9) | 90.7 / 90.8% | 88.6 / 88.3% |

**Decision: not adopted.** On its own, Realized GARCH sits between GJR-GARCH and HAR-RV-IV:
- It beats GJR-GARCH on the holdout but not on dev, and is worse than HAR-RV-IV in both halves.
- Adding it to the blend makes both halves slightly worse.
- Swapping it in for GJR-GARCH is significantly worse on dev.

The engine's HAR-RV-IV already uses the same range-based measure, plus implied variance from India
VIX, which Realized GARCH does not see. So the information it adds is largely there already.

**What ships.**
- The model, recorded every session.
- The opt-in switch.
- The vol desk's readout (persistence, φ, τ₁, τ₂ and a 22-session term structure). It says plainly
  that the forecast is shown for comparison only.

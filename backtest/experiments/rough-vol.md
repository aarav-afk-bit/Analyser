# Experiment: rough volatility (RFSV) as a volatility forecaster

**Change.** `quant/rough_vol.py` implements the rough fractional stochastic volatility forecaster of
Gatheral, Jaisson & Rosenbaum (2018), "Volatility is rough":

- **Hurst exponent.** The second moments of daily log-volatility increments are fitted as
  `m₂(Δ) = noise + ν²·Δ^{2H}`, Δ = 1…100 days. The engine only sees a noisy proxy (Garman–Klass range
  plus the overnight gap). Its noise adds the same constant at every lag, and a plain log-log slope
  mistakes that constant for extra roughness.
- **Forecast.** The RFSV forecast of next-day log variance is the power-law weighted average of the
  past, `(cos Hπ/π)·Δ^{H+½} ∫ log σ²_{t−u} / ((u+Δ)·u^{H+½}) du`. The kernel is integrated exactly
  for each of the last 500 days and renormalised.
- **Bias correction.** Like HAR, the forecast enters a regression for next-day log variance together
  with log implied variance from India VIX, fitted on the trailing 1,500 sessions and refitted every 20.

`ModelSuite` records this forecast as `sig_rough` for every session. `MetaConfig.vol_candidates`
decides whether it enters the inverse-QLIKE volatility blend. The default stays
`("garch", "har", "vix")`, so the engine's forecasts are bit-identical to before (checked: max
difference 0.0 on all meta-layer outputs).

**Roughness of NIFTY volatility.** Full sample 2007–2026: **H = 0.084** noise-corrected (naive slope
0.075), ν = 0.43. NIFTY volatility is rough, in line with the H ≈ 0.1 that GJR find across equity
indices. On simulated rough series of the same length (`tests/test_rough_vol.py`), one estimate is
uncertain by about ±0.05.

**Test.** `python -m scripts.rough_vol_check --csv-dir <data>` runs the 10-year walk-forward
(2,466 scored sessions, dev 2016-12 → 2021-12, holdout 2021-12 → 2026-12). It compares QLIKE against
the next session's squared return; negative means better. p-values are from a 20-day moving-block
bootstrap.

| | dev | holdout |
|---|---:|---:|
| Rough + VIX alone vs HAR-RV-IV alone | +0.0066 (p = 0.16) | −0.0039 (p = 0.17) |
| Engine σ, rough added as a 4th candidate | **+0.0044 (p = 0.053)** | −0.0072 (p = 0.15) |
| Engine σ, rough replacing HAR | +0.0012 (p = 0.34) | −0.0002 (p = 0.90) |
| 90% band coverage (base / added / replacing) | 90.5 / 90.9 / 90.7% | 88.9 / 88.8 / 88.9% |

Without VIX in its regression, the rough forecast is clearly worse than HAR-RV-IV: +0.088 on dev
(p = 0.04), +0.038 on holdout (p < 0.001).

**Decision: not adopted.** Under the protocol (choose on dev, confirm on holdout), no variant
improves the dev half: adding rough vol made the blend slightly worse there, borderline
significant. The holdout improvement is small and not significant. Read honestly, this says
HAR-RV-IV with implied variance already captures what the rough kernel captures at a one-day
horizon. That is expected: HAR's three averages are a known coarse approximation of long memory.

**What ships.**
- The forecaster itself, recorded every session.
- The opt-in switch `MetaConfig(vol_candidates=("garch", "har", "vix", "rough"))`.
- The vol desk's roughness readout (H and ν), which says plainly that the RFSV forecast is shown
  for comparison and not blended.

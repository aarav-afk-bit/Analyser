# Experiment: winsorised overnight cues for the gap and pre-open models

**Problem.** The overfitting audit (#29) found the opening-gap model forecasting gaps of ±10–12% in
March 2020. It is a linear regression on overnight cue returns, and that month the S&P 500 moved ±9% a
night. The actual gaps were mostly a third of that. The worst night forecast +11.2% against an actual −0.9%.

**Change.** `ModelSuite(cue_clip=q)` winsorises each cue at its q and 1 − q quantiles of the
regression's own trailing fit window (1,500 sessions), both when fitting and when predicting. The bounds
come only from past data. Both cue regressions (pre-open direction and opening gap) use the clipped
cues; after-close forecasts and volatility are unchanged (checked: bit-for-bit identical).

**Protocol.** Two candidates, q = 0.005 and 0.01. One is chosen on dev (2016-12 → 2021-12) by
opening-gap squared error, then checked once on holdout (2021-12 → 2026-12). p-values are 20-day
moving-block bootstrap. Real data with KOSPI, 10-year walk-forward, refit every 20 sessions.

| half | run | gap MSE (bp²) | gap MAE (bp) | gap corr. | largest gap forecast | pre-open Brier |
|---|---|---:|---:|---:|---:|---:|
| dev | current | 5,295 | 32.60 | 0.573 | 12.7% | 0.22323 |
| dev | q = 0.005 | 3,419 (p 0.29) | 30.96 (p 0.18) | 0.617 | 7.1% | 0.22265 (p 0.35) |
| dev | **q = 0.01** | **3,362** (p 0.29) | 30.96 (p 0.20) | 0.609 | 6.2% | 0.22234 (p 0.26) |
| holdout | current | 1,892 | 28.34 | 0.670 | 3.3% | 0.23185 |
| holdout | **q = 0.01** | 1,896 (p 0.96) | 28.02 (p 0.26) | 0.667 | 2.6% | 0.23120 (p 0.33) |

**Reading.**
- On dev, q = 0.01 has the lower gap error, so it is chosen.
- The dev gain is large, but almost all of it is March 2020, so it is **not significant**. Outside
  Feb–Apr 2020 the full-window gap MSE is 1,787 against 1,774 (0.7% worse).
- On the holdout, which had no crash night, nothing moves meaningfully. Squared error +0.2%; absolute error
  and pre-open Brier slightly better. None of it is significant.

**Decision: adopted, as a guardrail and not an accuracy claim.** The evidence does not show better
gap forecasts in normal markets, and it cannot: there is one crash in the window. What it shows is that
capping each cue at the range it has had over the last six years removes forecasts of gaps twice the
size of anything the model was fitted on, at no measurable cost on the holdout. That is extrapolation
the linear model has no basis for.

**Holdout ledger.** This is the 16th change judged on the same holdout half (see
`backtest/overfitting/NEW_ENGINES_AUDIT.md`, section 4, in #29), with 2 candidates. Its dev result
would not survive a multiple-testing correction either. The live ledger is the real test.

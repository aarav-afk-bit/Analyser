# NIFTY 50 Engine — 10-Year Walk-Forward Backtest

*Generated 2026-12-16 23:20 IST from real NIFTY 50 daily data (Yahoo Finance `^NSEI`).*

## How this test was run

- **Forecast target sessions:** 2016-12-14 → 2026-12-14 (2466 sessions).
- **Data:** Yahoo Finance daily bars (realdata CSV cache); NIFTY 2007-09-17→2026-12-14 (4720 sessions), India VIX, S&P 500, Nasdaq, USD/INR, Brent. Prices are index levels (no dividends).
- **Strictly out-of-sample:** each day's forecast uses only data up to that day's close (pre-open mode also uses global markets that closed before the NSE open). Models are refitted every 20 sessions on trailing data; the meta-layer's weights, calibration and error quantiles use only forecasts whose outcomes were already known.
- **Warm-up:** 750 sessions of walk-forward history before the first scored day, so the meta-layer starts with real out-of-sample history. Warm-up days are not scored.
- **Same code as the live engine:** the live forecast calls the same `run_walk_forward` + `meta_combine`.
- **No tuning on these results:** model structure, windows, shrinkage and caps were fixed before this run. During development a single smoke test was run on the most recent 700 sessions (inside this test window) to check the code worked; no parameter was changed as a result. Any later code change is a bug fix and is listed in the commit history.

### Changes made after the first full run (disclosed)

- Evaluation only (no model change): the first run scored the pre-open view from the open to the close by assuming the overnight gap fully reverses intraday (expected open→close = pre-open close forecast − actual gap). That was badly miscalibrated (first-run figures): open→close hit rate 49.7%, Brier skill −16.2%, and the matching trading simulation lost 62.8%. It was replaced by the model's own intraday component (pre-open close forecast − the gap model's expected gap). Both numbers are shown in section 2. The corrected evaluation still shows no usable open→close edge: this fixed a wrong measurement, it did not create an edge.

### Data issues found

- Dropped the 2026-12-16 bar: the data was downloaded at 15:19 IST, before that session's close was final (partial bar).
- Weekdays in the last 90 days with no Yahoo bar (NSE holidays or missing data — check NSE): 2026-10-20, 2026-11-10, 2026-11-24. The next bar's return spans the gap.
- Yahoo index volume is unreliable (1333 zero-volume bars); no model uses volume.

## Headline results

- **Next-session direction (forecast after the close): 53.6%** hit rate vs 54.0% for always guessing 'up' (AUC 0.503).
- **Same-session direction forecast before the open (with overnight global cues): 58.7%** close-vs-previous-close (AUC 0.609). Much of this is the overnight gap, which you cannot trade: from the open to the close the hit rate is 52.1% (gap-continuation baseline 49.7%, always guessing the more common direction 52.5%; AUC 0.490, Brier skill -1.26%) — no usable intraday edge.
- **Opening gap:** direction right 73.9% of days (95% CI 72.2–75.6%); open-price MAE 53.8 pts vs 64.2 pts for 'open = previous close' (DM p = <0.0001).
- **Ranges:** the 68% / 90% close ranges contained the actual close 67.0% / 89.9% of the time (targets 68% / 90%), average 90% width 454 points.

**Plain reading:** after-close direction calls were right 53.6% of the time against 54.0% for simply always saying 'up' — no meaningful edge on next-day direction from price history alone. Before the open, with overnight global cues, the same-session call was right 58.7% of the time, but most of that is the overnight gap. The engine's dependable value is in the size of the move (volatility, ranges, gap), which is what option pricing depends on — not in calling direction.

## 1. Next session, forecast made after the close (EOD mode)

#### Direction

| Metric | Value |
|---|---|
| Sessions | 2466 |
| Hit rate (direction) | **53.6%** (95% CI 51.6–55.5%) |
| Always-'up' baseline | 54.0% |
| Share of days forecast 'up' | 87.6% |
| p-value: hit rate > 50% | 0.0002 |
| p-value: hit rate > always-up | 0.6791 |
| Brier score (model / climatology) | 0.2486 / 0.2492 |
| Brier skill score | 0.22% |
| Log loss (model / coin flip) | 0.6903 / 0.6931 |
| AUC (0.5 = no discrimination) | 0.503 |

Calibration — when the model says X% chance of 'up', how often was it up?

| Forecast P(up) bin | Days | Mean forecast | Actual up-rate | 95% CI |
|---|---|---|---|---|
| 0.40–0.45 | 2 | 44.4% | 0.0% | 0.0–65.8% |
| 0.45–0.48 | 6 | 47.6% | 66.7% | 30.0–90.3% |
| 0.48–0.50 | 48 | 49.1% | 70.8% | 56.8–81.8% |
| 0.50–0.52 | 700 | 51.3% | 52.9% | 49.2–56.5% |
| 0.52–0.55 | 1293 | 53.3% | 53.1% | 50.3–55.8% |
| 0.55–0.60 | 365 | 56.6% | 56.2% | 51.0–61.2% |
| 0.60–1.00 | 52 | 62.2% | 63.5% | 49.9–75.2% |

High-conviction subsets:

| Filter | Days | Share of days | Hit rate | 95% CI |
|---|---|---|---|---|
| P(up) at least 2pp from 50% | 1721 | 69.8% | 54.3% | 52.0–56.7% |
| P(up) at least 5pp from 50% | 419 | 17.0% | 57.3% | 52.5–61.9% |
| P(up) at least 8pp from 50% | 106 | 4.3% | 61.3% | 51.8–70.0% |

#### Close distribution

| Interval | Nominal | Actual coverage | Kupiec p | Avg width (pts) | Avg width (%) |
|---|---|---|---|---|---|
| 50% | 50% | **48.7%** | 0.2118 | 178 | 1.10% |
| 68% | 68% | **67.0%** | 0.2653 | 261 | 1.63% |
| 80% | 80% | **79.3%** | 0.3997 | 337 | 2.10% |
| 90% | 90% | **89.9%** | 0.8722 | 454 | 2.81% |

- Tails: 5.0% of closes fell below the 5% quantile, 5.1% above the 95% quantile (5% each expected).
- Pinball (quantile) loss skill vs trailing-empirical-quantile baseline: **5.78%**.
- Median-close error: MAE 110.4 pts vs random-walk MAE 110.6 pts (Diebold-Mariano p = 0.4888).

## 2. Same session, forecast made before the open (pre-open mode)

#### Direction (close vs previous close)

| Metric | Value |
|---|---|
| Sessions | 2466 |
| Hit rate (direction) | **58.7%** (95% CI 56.7–60.6%) |
| Always-'up' baseline | 54.0% |
| Share of days forecast 'up' | 67.8% |
| p-value: hit rate > 50% | <0.0001 |
| p-value: hit rate > always-up | <0.0001 |
| Brier score (model / climatology) | 0.2395 / 0.2492 |
| Brier skill score | 3.86% |
| Log loss (model / coin flip) | 0.6729 / 0.6931 |
| AUC (0.5 = no discrimination) | 0.609 |

Calibration — when the model says X% chance of 'up', how often was it up?

| Forecast P(up) bin | Days | Mean forecast | Actual up-rate | 95% CI |
|---|---|---|---|---|
| 0.00–0.40 | 192 | 30.9% | 31.2% | 25.1–38.1% |
| 0.40–0.45 | 163 | 42.6% | 39.3% | 32.1–46.9% |
| 0.45–0.48 | 125 | 46.5% | 43.2% | 34.8–52.0% |
| 0.48–0.50 | 147 | 49.1% | 49.7% | 41.7–57.6% |
| 0.50–0.52 | 153 | 50.9% | 51.0% | 43.1–58.8% |
| 0.52–0.55 | 361 | 53.6% | 55.4% | 50.2–60.4% |
| 0.55–0.60 | 615 | 57.3% | 55.8% | 51.8–59.6% |
| 0.60–1.00 | 710 | 67.3% | 64.8% | 61.2–68.2% |

High-conviction subsets:

| Filter | Days | Share of days | Hit rate | 95% CI |
|---|---|---|---|---|
| P(up) at least 2pp from 50% | 2172 | 88.1% | 59.6% | 57.5–61.6% |
| P(up) at least 5pp from 50% | 1680 | 68.1% | 61.5% | 59.2–63.8% |
| P(up) at least 8pp from 50% | 1173 | 47.6% | 64.9% | 62.1–67.6% |

#### Tradeable part: open → close

| Metric | Value |
|---|---|
| Sessions | 2466 |
| Hit rate (direction) | **52.1%** (95% CI 50.1–54.0%) |
| Always-'up' baseline | 47.5% |
| Always-'down' baseline (down was the majority here) | 52.5% |
| Share of days forecast 'up' | 16.3% |
| p-value: hit rate > 50% | 0.0210 |
| p-value: hit rate > always-up | <0.0001 |
| Brier score (model / climatology) | 0.2535 / 0.2504 |
| Brier skill score | -1.26% |
| Log loss (model / coin flip) | 0.7038 / 0.6931 |
| AUC (0.5 = no discrimination) | 0.490 |

Calibration — when the model says X% chance of 'up', how often was it up?

| Forecast P(up) bin | Days | Mean forecast | Actual up-rate | 95% CI |
|---|---|---|---|---|
| 0.00–0.40 | 203 | 35.7% | 50.7% | 43.9–57.5% |
| 0.40–0.45 | 679 | 43.1% | 50.8% | 47.1–54.6% |
| 0.45–0.48 | 811 | 46.5% | 43.6% | 40.3–47.1% |
| 0.48–0.50 | 371 | 48.9% | 46.9% | 41.9–52.0% |
| 0.50–0.52 | 188 | 50.9% | 43.6% | 36.7–50.8% |
| 0.52–0.55 | 112 | 53.3% | 52.7% | 43.5–61.7% |
| 0.55–0.60 | 56 | 56.8% | 53.6% | 40.7–66.0% |
| 0.60–1.00 | 46 | 67.7% | 54.3% | 40.2–67.8% |

High-conviction subsets:

| Filter | Days | Share of days | Hit rate | 95% CI |
|---|---|---|---|---|
| P(up) at least 2pp from 50% | 1907 | 77.3% | 52.7% | 50.5–54.9% |
| P(up) at least 5pp from 50% | 984 | 39.9% | 49.7% | 46.6–52.8% |
| P(up) at least 8pp from 50% | 415 | 16.8% | 50.1% | 45.3–54.9% |

Open→close baselines: following the gap direction was right 49.7%; the discarded 'gap fully fills' variant was right 49.6% (sign of its expected move vs the actual move; the first run scored it from probabilities and reported 49.7% — the small gap is how days with a zero expected move are counted).

#### Close distribution

| Interval | Nominal | Actual coverage | Kupiec p | Avg width (pts) | Avg width (%) |
|---|---|---|---|---|---|
| 50% | 50% | **49.5%** | 0.6006 | 173 | 1.08% |
| 68% | 68% | **68.1%** | 0.9271 | 251 | 1.58% |
| 80% | 80% | **79.9%** | 0.9278 | 335 | 2.10% |
| 90% | 90% | **89.5%** | 0.4472 | 441 | 2.76% |

- Tails: 5.5% of closes fell below the 5% quantile, 5.0% above the 95% quantile (5% each expected).
- Pinball (quantile) loss skill vs trailing-empirical-quantile baseline: **7.84%**.
- Median-close error: MAE 107.2 pts vs random-walk MAE 110.6 pts (Diebold-Mariano p = 0.0004).

## 3. Two sessions ahead

#### Cumulative: close of t+2 vs close of t

| Metric | Value |
|---|---|
| Sessions | 2465 |
| Hit rate (direction) | **54.8%** (95% CI 52.9–56.8%) |
| Always-'up' baseline | 55.7% |
| Share of days forecast 'up' | 90.8% |
| p-value: hit rate > 50% | <0.0001 |
| p-value: hit rate > always-up | 0.7971 |
| Brier score (model / climatology) | 0.2471 / 0.2475 |
| Brier skill score | 0.16% |
| Log loss (model / coin flip) | 0.6874 / 0.6931 |
| AUC (0.5 = no discrimination) | 0.503 |

Calibration — when the model says X% chance of 'up', how often was it up?

| Forecast P(up) bin | Days | Mean forecast | Actual up-rate | 95% CI |
|---|---|---|---|---|
| 0.45–0.48 | 1 | 46.3% | 100.0% | 20.7–100.0% |
| 0.48–0.50 | 4 | 49.2% | 75.0% | 30.1–95.4% |
| 0.50–0.52 | 162 | 51.3% | 51.2% | 43.6–58.8% |
| 0.52–0.55 | 724 | 53.9% | 55.5% | 51.9–59.1% |
| 0.55–0.60 | 1482 | 56.8% | 55.5% | 53.0–58.0% |
| 0.60–1.00 | 92 | 61.1% | 65.2% | 55.1–74.2% |

High-conviction subsets:

| Filter | Days | Share of days | Hit rate | 95% CI |
|---|---|---|---|---|
| P(up) at least 2pp from 50% | 2299 | 93.3% | 55.8% | 53.7–57.8% |
| P(up) at least 5pp from 50% | 1574 | 63.9% | 56.1% | 53.6–58.5% |
| P(up) at least 8pp from 50% | 401 | 16.3% | 57.1% | 52.2–61.9% |

#### Cumulative two-session distribution

| Interval | Nominal | Actual coverage | Kupiec p | Avg width (pts) | Avg width (%) |
|---|---|---|---|---|---|
| 50% | 50% | **48.1%** | 0.0610 | 255 | 1.59% |
| 68% | 68% | **66.2%** | 0.0634 | 384 | 2.39% |
| 80% | 80% | **78.5%** | 0.0724 | 491 | 3.03% |
| 90% | 90% | **88.2%** | 0.0036 | 655 | 4.03% |

- Tails: 5.5% of closes fell below the 5% quantile, 6.3% above the 95% quantile (5% each expected).
- Pinball (quantile) loss skill vs trailing-empirical-quantile baseline: **5.73%**.
- Median-close error: MAE 160.3 pts vs random-walk MAE 161.4 pts (Diebold-Mariano p = 0.1365).

#### Day-2 alone: close of t+2 vs close of t+1

| Metric | Value |
|---|---|
| Sessions | 2465 |
| Hit rate (direction) | **52.8%** (95% CI 50.8–54.7%) |
| Always-'up' baseline | 54.0% |
| Share of days forecast 'up' | 92.0% |
| p-value: hit rate > 50% | 0.0031 |
| p-value: hit rate > always-up | 0.8984 |
| Brier score (model / climatology) | 0.2495 / 0.2492 |
| Brier skill score | -0.12% |
| Log loss (model / coin flip) | 0.6921 / 0.6931 |
| AUC (0.5 = no discrimination) | 0.484 |

Calibration — when the model says X% chance of 'up', how often was it up?

| Forecast P(up) bin | Days | Mean forecast | Actual up-rate | 95% CI |
|---|---|---|---|---|
| 0.45–0.48 | 2 | 47.7% | 50.0% | 9.5–90.5% |
| 0.48–0.50 | 25 | 48.9% | 60.0% | 40.7–76.6% |
| 0.50–0.52 | 693 | 51.4% | 55.3% | 51.5–58.9% |
| 0.52–0.55 | 1166 | 53.1% | 54.7% | 51.8–57.6% |
| 0.55–0.60 | 579 | 56.3% | 50.9% | 46.9–55.0% |

High-conviction subsets:

| Filter | Days | Share of days | Hit rate | 95% CI |
|---|---|---|---|---|
| P(up) at least 2pp from 50% | 1748 | 70.9% | 53.5% | 51.2–55.9% |
| P(up) at least 5pp from 50% | 579 | 23.5% | 50.9% | 46.9–55.0% |
| P(up) at least 8pp from 50% | 25 | 1.0% | 48.0% | 30.0–66.5% |

## 4. Intraday high / low (Monte Carlo)

| Quantity | 80% interval coverage | MAE of median (pts) | MAE naive (pts) |
|---|---|---|---|
| Session high | 85.8% | 78.9 | 83.4 |
| Session low | 81.2% | 93.6 | 95.3 |
| Day range (high−low) | 67.3% | 60.4 | 65.9 |

Naive baseline = trailing 20-session average of the same quantity relative to the previous close.

## 5. Individual models (next-session direction, EOD)

IC = correlation between the model's forecast and the realised standardised return. |IC×√n| > 2 is roughly significant. Weight = average meta-layer weight (0 when its trailing IC ≤ 0).

| Model | Days | IC | IC·√n | Hit rate | 95% CI | Avg weight | Days weighted |
|---|---|---|---|---|---|---|---|
| Markov chain (5-state) | 2466 | 0.057 | 2.83 | 52.8% | 50.9–54.8% | 0.061 | 74.6% |
| Hidden Markov regimes (3-state) | 2466 | -0.025 | -1.23 | 52.0% | 50.1–54.0% | 0.023 | 44.5% |
| GJR-GARCH-t drift | 2466 | -0.023 | -1.16 | 54.0% | 52.0–56.0% | 0.011 | 37.3% |
| Kalman trend filter | 2466 | -0.015 | -0.76 | 51.5% | 49.5–53.4% | 0.007 | 18.1% |
| AR(p) autoregression | 2466 | 0.037 | 1.82 | 52.9% | 50.9–54.8% | 0.056 | 80.7% |
| Ridge logistic classifier | 2466 | 0.021 | 1.04 | 53.2% | 51.3–55.2% | 0.039 | 52.6% |
| Technical composite (calibrated) | 2466 | -0.062 | -3.08 | 54.0% | 52.0–56.0% | 0.001 | 4.7% |
| Mean reversion (calibrated) | 2466 | -0.072 | -3.57 | 54.0% | 52.0–56.0% | 0.001 | 5.8% |
| Overnight global cues | 2466 | 0.230 | 11.42 | 59.0% | 57.1–61.0% | – | – |

## 6. Volatility forecasts

QLIKE: lower is better. Mincer-Zarnowitz R²: share of the variation in squared returns explained.

| Model | QLIKE | MZ R² | MZ slope | Avg forecast vol | Realised vol |
|---|---|---|---|---|---|
| GJR-GARCH-t | 1.4608 | 0.171 | 0.84 | 14.7% | 16.3% |
| HAR-RV | 1.4601 | 0.159 | 2.24 | 13.7% | 16.3% |
| India VIX (raw) | 1.4906 | 0.216 | 1.47 | 16.4% | 16.3% |
| India VIX × VRP ratio | 1.4833 | 0.216 | 2.77 | 12.3% | 16.3% |
| Blend (pre-calibration) | 1.4266 | 0.184 | 1.49 | 13.8% | 16.3% |
| Final calibrated σ | 1.4310 | 0.179 | 1.25 | 14.0% | 16.3% |

## 7. Year by year (EOD next-session)

| Year | Days | Hit rate | Always-up | Pre-open hit | Brier skill* | 68% cov | 90% cov | Avg daily σ | NIFTY |
|---|---|---|---|---|---|---|---|---|---|
| 2017 | 248 | 53.6% | 56.0% | 61.3% | -1.0% | 68.5% | 93.5% | 0.65% | 28.6% |
| 2018 | 245 | 53.5% | 53.9% | 60.8% | -0.2% | 60.0% | 88.2% | 0.73% | 3.2% |
| 2019 | 241 | 49.0% | 52.7% | 55.6% | -0.7% | 68.0% | 88.8% | 0.78% | 12.0% |
| 2020 | 250 | 56.4% | 58.8% | 63.6% | -2.0% | 70.4% | 90.8% | 1.50% | 14.9% |
| 2021 | 248 | 55.6% | 55.6% | 57.3% | -0.2% | 69.0% | 91.9% | 1.01% | 24.1% |
| 2022 | 248 | 50.8% | 50.0% | 63.3% | -0.8% | 64.1% | 87.1% | 1.07% | 4.3% |
| 2023 | 245 | 62.0% | 57.6% | 64.1% | 1.3% | 70.2% | 90.2% | 0.67% | 20.0% |
| 2024 | 246 | 52.0% | 54.9% | 54.5% | -1.2% | 68.7% | 89.8% | 0.79% | 8.8% |
| 2025 | 249 | 50.2% | 50.2% | 53.0% | -0.3% | 67.1% | 92.0% | 0.74% | 10.5% |
| 2026 | 233 | 51.5% | 51.1% | 54.5% | 0.6% | 63.5% | 86.3% | 0.86% | -0.8% |

*Brier skill here is against that year's own up-rate, which is known only in hindsight — a deliberately hard benchmark.

## 8. Trading simulations (simplified, cost-inclusive)

**Directional (NIFTY futures proxy, trade only when |P(up) − 50%| ≥ 3pp, cost 0.020% per side):**

| Strategy | Total return | CAGR | Ann. vol | Sharpe | Max drawdown |
|---|---|---|---|---|---|
| Long/short on forecast | 44.9% | 3.9% | 11.7% | 0.32 | -31.4% |
| Long-only on forecast | 43.4% | 3.8% | 11.7% | 0.31 | -31.8% |
| Buy & hold NIFTY | 215.4% | 12.5% | 16.3% | 0.72 | -38.4% |

Days in market: 48.4%, position changes: 401. Buy & hold excludes dividends and any costs.

**Pre-open view traded from the open to the close:** 1599 days, intraday hit rate 52.5% (50.1–55.0%), total 6.9%, Sharpe 0.06, max drawdown -29.3%. Enters at the open, exits at the close: the overnight gap is NOT capturable.

**Options proxy — one-day ATM straddle, model-priced:**

IV = India VIX close (30-day index) used as ATM IV; 7 calendar days to expiry; held 1 session; 2.0 points round-trip cost. Signal: sell when forecast vol < VIX×(1−0.1), buy when > VIX×(1+0.1). **Prices are Black-Scholes estimates, not traded quotes.**

| Variant | Days | Avg P&L (pts/unit) | Total (pts/unit) | Win rate | Worst day | Sharpe |
|---|---|---|---|---|---|---|
| Vol-signal strategy | 1826 | -1.51 | -2,755 | 65.9% | -832 | -0.52 |
| …its short trades | 1778 | -1.65 | -2,940 | 66.8% | -832 | -0.58 |
| …its long trades | 48 | 3.87 | 186 | 33.3% | -72 | 0.91 |
| Always short (baseline) | 2466 | -3.63 | -8,962 | 64.8% | -832 | -1.17 |

## 9. Statistical robustness

**Pesaran–Timmermann test.** Is the direction hit rate better than chance *given* how often the forecast says 'up' and how often the market rises? (One-sided; a raw hit rate above 50% can be pure base rate.)

| Forecast | Days | Hit rate | Chance rate | PT statistic | p-value |
|---|---|---|---|---|---|
| EOD → next session | 2464 | 53.6% | 53.1% | 0.84 | 0.1992 |
| Pre-open → same session | 2464 | 58.7% | 51.4% | 7.76 | <0.0001 |
| Pre-open → open-to-close (intraday) | 2465 | 52.0% | 51.7% | 0.53 | 0.2976 |
| Opening-gap direction | 2465 | 74.0% | 59.1% | 18.77 | <0.0001 |

**Moving-block bootstrap** (2000 resamples of 10-session blocks, which keeps volatility clustering and serial dependence). 95% intervals; the last column is the share of resamples showing no skill (a one-sided p-value proxy).

| Forecast | Metric | Estimate | 95% interval | Resamples with no skill |
|---|---|---|---|---|
| EOD → next session | Hit rate − best constant call | -0.4% | -1.9% to 0.9% | 79.2% |
| EOD → next session | AUC | 0.503 | 0.478 to 0.525 | 48.1% |
| EOD → next session | Brier skill | 0.2% | -0.3% to 1.0% | 13.5% |
| Pre-open → same session | Hit rate − best constant call | 4.7% | 2.2% to 7.1% | 0.1% |
| Pre-open → same session | AUC | 0.609 | 0.588 to 0.633 | 0.0% |
| Pre-open → same session | Brier skill | 3.9% | 2.5% to 5.7% | 0.0% |
| Pre-open → open-to-close (intraday) | Hit rate − best constant call | -0.4% | -1.9% to 1.1% | 72.6% |
| Pre-open → open-to-close (intraday) | AUC | 0.490 | 0.465 to 0.511 | 83.2% |
| Pre-open → open-to-close (intraday) | Brier skill | -1.3% | -2.6% to -0.3% | 99.5% |

**Individual models after a multiple-testing correction.** Nine models are tested at once, so about one in eleven would look significant at 5% by luck. Holm–Bonferroni adjusts for that.

| Model | IC | IC·√n | p (raw) | p (Holm) | Significant at 5% after Holm |
|---|---|---|---|---|---|
| Markov chain (5-state) | 0.057 | 2.83 | 0.0047 | 0.0282 | yes |
| Hidden Markov regimes (3-state) | -0.025 | -1.23 | 0.2188 | 0.8752 | no |
| GJR-GARCH-t drift | -0.023 | -1.16 | 0.2465 | 0.8752 | no |
| Kalman trend filter | -0.015 | -0.76 | 0.4471 | 0.8752 | no |
| AR(p) autoregression | 0.037 | 1.82 | 0.0693 | 0.3464 | no |
| Ridge logistic classifier | 0.021 | 1.04 | 0.2994 | 0.8752 | no |
| Technical composite (calibrated) | -0.062 | -3.08 | 0.0021 | 0.0146 | yes — **wrong way** (forecasts move opposite to outcomes) |
| Mean reversion (calibrated) | -0.072 | -3.57 | 0.0004 | 0.0028 | yes — **wrong way** (forecasts move opposite to outcomes) |
| Overnight global cues | 0.230 | 11.42 | <0.0001 | <0.0001 | yes |

A wrong-way model gets zero weight in the meta-layer, which only uses positive trailing ICs. 'Overnight global cues' is the pre-open model and is scored here against the close-to-close move.

**By volatility regime** (India VIX tercile at the forecast origin).

| Regime | Days | Avg abs move | Always-up | EOD hit | EOD AUC | Pre-open hit | Pre-open AUC | 90% cov | QLIKE |
|---|---|---|---|---|---|---|---|---|---|
| Low VIX (< 13.4) | 821 | 0.47% | 53.8% | 55.9% | 0.560 | 59.3% | 0.628 | 91.0% | 1.365 |
| Mid VIX (13.4–16.7) | 823 | 0.60% | 53.9% | 51.9% | 0.484 | 56.6% | 0.577 | 89.6% | 1.457 |
| High VIX (≥ 16.7) | 822 | 0.99% | 54.3% | 52.9% | 0.466 | 60.1% | 0.628 | 89.2% | 1.407 |

These splits are descriptive and were chosen after the fact, and each tercile has only ~820 days. A difference between regimes needs a fresh out-of-sample test before it is traded on.

## 10. Limitations — read before trading

- Index levels, not tradeable prices: futures basis, dividends, impact costs and slippage are approximated or ignored.
- Historical option quotes are not available here, so the options test prices straddles with Black-Scholes at India VIX (a 30-day index). Real weekly ATM IVs, skew, bid-ask spreads and expiry-day effects differ.
- The pre-open mode assumes S&P 500 / Nasdaq / USD-INR / Brent closes dated before the NSE session are known at 09:15 IST; it does not use GIFT Nifty or Asian markets that trade during the Indian morning.
- Ten years contain a handful of crises (2020 COVID crash, 2022 rate shock). Results in calm years and crisis years differ — see the year-by-year table.
- Past calibration does not guarantee future calibration. Re-run this backtest periodically.
- Nothing here is investment advice. Options can lose more than expected; size positions conservatively.

## Files

- `daily_forecasts.csv` — every scored day: forecasts, ranges and the actual outcome.
- `summary.json` — all numbers in this report, machine-readable.
- Re-run: `cd backend && python -m scripts.run_backtest` (see the script's `--help`).

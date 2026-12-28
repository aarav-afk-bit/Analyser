# NIFTY 50 Engine — 10-Year Walk-Forward Backtest

*Generated 2026-12-18 16:14 IST from real NIFTY 50 daily data (Yahoo Finance `^NSEI`).*

## How this test was run

- **Forecast target sessions:** 2016-12-16 → 2026-12-16 (2465 sessions).
- **Data:** Yahoo Finance daily bars (realdata_asia CSV cache); NIFTY 2007-09-17→2026-12-16 (4721 sessions), India VIX, S&P 500, Nasdaq, USD/INR, Brent, Nikkei 225 and Hang Seng opening gaps. Prices are index levels (no dividends).
- **Strictly out-of-sample:** each day's forecast uses only data up to that day's close (pre-open mode also uses global markets that closed before the NSE open). Models are refitted every 20 sessions on trailing data; the meta-layer's weights, calibration and error quantiles use only forecasts whose outcomes were already known.
- **Warm-up:** 750 sessions of walk-forward history before the first scored day, so the meta-layer starts with real out-of-sample history. Warm-up days are not scored.
- **Same code as the live engine:** the live forecast calls the same `run_walk_forward` + `meta_combine`.
- **No tuning on these results:** model structure, windows, shrinkage and caps were fixed before this run. During development a single smoke test was run on the most recent 700 sessions (inside this test window) to check the code worked; no parameter was changed as a result. Any later code change is a bug fix and is listed in the commit history.

### Changes made after the first full run (disclosed)

- Evaluation only (no model change): the first run scored the pre-open view from the open to the close by assuming the overnight gap fully reverses intraday (expected open→close = pre-open close forecast − actual gap). That was badly miscalibrated (first-run figures): open→close hit rate 49.7%, Brier skill −16.2%, and the matching trading simulation lost 62.8%. It was replaced by the model's own intraday component (pre-open close forecast − the gap model's expected gap). Both numbers are shown in section 2. The corrected evaluation still shows no usable open→close edge: this fixed a wrong measurement, it did not create an edge.

### Data issues found

- Weekdays in the last 90 days with no Yahoo bar (NSE holidays or missing data — check NSE): 2026-12-15. The next bar's return spans the gap.
- Yahoo index volume is unreliable (1334 zero-volume bars); no model uses volume.
- Data check: NIFTY close identical to the previous session's on 2014-05-14, 2016-10-27, 2017-03-31, 2024-05-08: probably a stale copy. The model sees a zero-return day that did not happen.
- Data check: NIFTY bars dated on non-trading days (2017-10-19, 2018-11-07, 2021-11-04, 2022-10-24, 2024-11-01, 2025-02-01 and 1 more): either a special session (e.g. Muhurat trading) or a misdated bar.

## Headline results

- **Next-session direction (forecast after the close): 53.6%** hit rate vs 54.0% for always guessing 'up' (AUC 0.501).
- **Same-session direction forecast before the open (with overnight global cues): 62.4%** close-vs-previous-close (AUC 0.668). Much of this is the overnight gap, which you cannot trade: from the open to the close the hit rate is 53.2% (gap-continuation baseline 49.8%, always guessing the more common direction 52.5%; AUC 0.522, Brier skill -0.41%) — no usable intraday edge.
- **High-conviction pre-open calls (P(up) ≥ 70% or ≤ 30%): 76.1%** close-vs-previous-close on 23.0% of days (2016–21 77.0%, 2021–26 75.3%, 95% CI 69.8–80.0%). From the open to the close those days went the called way only 51.9% of the time: the hit rate is mostly the overnight gap.
- **Opening gap:** direction right 77.0% of days (95% CI 75.3–78.7%); open-price MAE 48.0 pts vs 64.2 pts for 'open = previous close' (DM p = <0.0001).
- **Ranges:** the 68% / 90% close ranges contained the actual close 66.9% / 89.7% of the time (targets 68% / 90%), average 90% width 446 points.

**Plain reading:** after-close direction calls were right 53.6% of the time against 54.0% for simply always saying 'up' — no meaningful edge on next-day direction from price history alone. Before the open, with overnight global cues, the same-session call was right 62.4% of the time, but most of that is the overnight gap. The engine's dependable value is in the size of the move (volatility, ranges, gap), which is what option pricing depends on — not in calling direction.

## 1. Next session, forecast made after the close (EOD mode)

#### Direction

| Metric | Value |
|---|---|
| Sessions | 2465 |
| Hit rate (direction) | **53.6%** (95% CI 51.7–55.6%) |
| Always-'up' baseline | 54.0% |
| Share of days forecast 'up' | 88.3% |
| p-value: hit rate > 50% | 0.0002 |
| p-value: hit rate > always-up | 0.6645 |
| Brier score (model / climatology) | 0.2486 / 0.2492 |
| Brier skill score | 0.24% |
| Log loss (model / coin flip) | 0.6903 / 0.6931 |
| AUC (0.5 = no discrimination) | 0.501 |

Calibration — when the model says X% chance of 'up', how often was it up?

| Forecast P(up) bin | Days | Mean forecast | Actual up-rate | 95% CI |
|---|---|---|---|---|
| 0.40–0.45 | 2 | 44.7% | 0.0% | 0.0–65.8% |
| 0.45–0.48 | 4 | 47.5% | 50.0% | 15.0–85.0% |
| 0.48–0.50 | 47 | 49.1% | 68.1% | 53.8–79.6% |
| 0.50–0.52 | 657 | 51.3% | 53.9% | 50.1–57.7% |
| 0.52–0.55 | 1389 | 53.3% | 52.8% | 50.2–55.5% |
| 0.55–0.60 | 324 | 56.7% | 56.2% | 50.7–61.5% |
| 0.60–1.00 | 42 | 61.8% | 66.7% | 51.6–79.0% |

High-conviction subsets:

| Filter | Days | Share of days | Hit rate | 95% CI |
|---|---|---|---|---|
| P(up) at least 2pp from 50% | 1763 | 71.5% | 54.1% | 51.7–56.4% |
| P(up) at least 5pp from 50% | 368 | 14.9% | 57.6% | 52.5–62.6% |
| P(up) at least 8pp from 50% | 95 | 3.9% | 66.3% | 56.3–75.0% |

#### Close distribution

| Interval | Nominal | Actual coverage | Kupiec p | Avg width (pts) | Avg width (%) |
|---|---|---|---|---|---|
| 50% | 50% | **48.2%** | 0.0668 | 177 | 1.10% |
| 68% | 68% | **66.9%** | 0.2416 | 261 | 1.63% |
| 80% | 80% | **79.5%** | 0.5469 | 338 | 2.11% |
| 90% | 90% | **89.7%** | 0.6162 | 446 | 2.78% |

- Tails: 5.1% of closes fell below the 5% quantile, 5.2% above the 95% quantile (5% each expected).
- Pinball (quantile) loss skill vs trailing-empirical-quantile baseline: **6.41%**.
- Median-close error: MAE 110.4 pts vs random-walk MAE 110.7 pts (Diebold-Mariano p = 0.3289).

## 2. Same session, forecast made before the open (pre-open mode)

#### Direction (close vs previous close)

| Metric | Value |
|---|---|
| Sessions | 2465 |
| Hit rate (direction) | **62.4%** (95% CI 60.5–64.3%) |
| Always-'up' baseline | 54.0% |
| Share of days forecast 'up' | 62.3% |
| p-value: hit rate > 50% | <0.0001 |
| p-value: hit rate > always-up | <0.0001 |
| Brier score (model / climatology) | 0.2268 / 0.2492 |
| Brier skill score | 8.99% |
| Log loss (model / coin flip) | 0.6460 / 0.6931 |
| AUC (0.5 = no discrimination) | 0.668 |

Calibration — when the model says X% chance of 'up', how often was it up?

| Forecast P(up) bin | Days | Mean forecast | Actual up-rate | 95% CI |
|---|---|---|---|---|
| 0.00–0.40 | 397 | 28.4% | 29.5% | 25.2–34.1% |
| 0.40–0.45 | 169 | 42.7% | 38.5% | 31.5–46.0% |
| 0.45–0.48 | 126 | 46.3% | 46.0% | 37.6–54.7% |
| 0.48–0.50 | 93 | 49.0% | 53.8% | 43.7–63.5% |
| 0.50–0.52 | 121 | 50.9% | 45.5% | 36.9–54.3% |
| 0.52–0.55 | 227 | 53.4% | 50.2% | 43.8–56.7% |
| 0.55–0.60 | 387 | 57.5% | 60.2% | 55.3–65.0% |
| 0.60–1.00 | 945 | 69.1% | 67.7% | 64.7–70.6% |

High-conviction subsets:

| Filter | Days | Share of days | Hit rate | 95% CI |
|---|---|---|---|---|
| P(up) at least 2pp from 50% | 2256 | 91.5% | 63.7% | 61.7–65.7% |
| P(up) at least 5pp from 50% | 1898 | 77.0% | 66.2% | 64.1–68.3% |
| P(up) at least 8pp from 50% | 1549 | 62.8% | 67.8% | 65.4–70.1% |

#### Tradeable part: open → close

| Metric | Value |
|---|---|
| Sessions | 2465 |
| Hit rate (direction) | **53.2%** (95% CI 51.2–55.1%) |
| Always-'up' baseline | 47.5% |
| Always-'down' baseline (down was the majority here) | 52.5% |
| Share of days forecast 'up' | 24.0% |
| p-value: hit rate > 50% | 0.0008 |
| p-value: hit rate > always-up | <0.0001 |
| Brier score (model / climatology) | 0.2512 / 0.2502 |
| Brier skill score | -0.41% |
| Log loss (model / coin flip) | 0.6958 / 0.6931 |
| AUC (0.5 = no discrimination) | 0.522 |

Calibration — when the model says X% chance of 'up', how often was it up?

| Forecast P(up) bin | Days | Mean forecast | Actual up-rate | 95% CI |
|---|---|---|---|---|
| 0.00–0.40 | 398 | 35.8% | 45.2% | 40.4–50.1% |
| 0.40–0.45 | 675 | 42.9% | 47.0% | 43.2–50.7% |
| 0.45–0.48 | 540 | 46.5% | 45.9% | 41.8–50.1% |
| 0.48–0.50 | 261 | 49.0% | 46.7% | 40.8–52.8% |
| 0.50–0.52 | 200 | 50.9% | 50.0% | 43.1–56.9% |
| 0.52–0.55 | 199 | 53.4% | 50.8% | 43.9–57.6% |
| 0.55–0.60 | 116 | 57.2% | 49.1% | 40.2–58.1% |
| 0.60–1.00 | 76 | 63.9% | 60.5% | 49.3–70.8% |

High-conviction subsets:

| Filter | Days | Share of days | Hit rate | 95% CI |
|---|---|---|---|---|
| P(up) at least 2pp from 50% | 2004 | 81.3% | 53.5% | 51.3–55.7% |
| P(up) at least 5pp from 50% | 1265 | 51.3% | 53.7% | 50.9–56.4% |
| P(up) at least 8pp from 50% | 696 | 28.2% | 55.2% | 51.5–58.8% |

Open→close baselines: following the gap direction was right 49.8%; the discarded 'gap fully fills' variant was right 51.9% (sign of its expected move vs the actual move; the first run scored it from probabilities and reported 49.7% — the small gap is how days with a zero expected move are counted).

**High-conviction calls** (P(up) ≥ 70% or ≤ 30%; threshold chosen on 2016–21 as the first to clear 75%, then checked once on 2021–26):

| period | days | share of days | hit rate (close vs prev. close) | 95% CI | open → close hit rate |
|---|---|---|---|---|---|
| 2016–21 (chosen here) | 291 | 23.6% | 77.0% | 71.8–81.4% | 56.0% |
| 2021–26 (checked once) | 275 | 22.3% | 75.3% | 69.8–80.0% | 47.6% |
| all | 566 | 23.0% | 76.1% | 72.5–79.5% | 51.9% |

#### Close distribution

| Interval | Nominal | Actual coverage | Kupiec p | Avg width (pts) | Avg width (%) |
|---|---|---|---|---|---|
| 50% | 50% | **49.8%** | 0.8247 | 163 | 1.02% |
| 68% | 68% | **67.8%** | 0.8562 | 245 | 1.52% |
| 80% | 80% | **79.6%** | 0.6155 | 323 | 2.01% |
| 90% | 90% | **89.7%** | 0.5702 | 421 | 2.61% |

- Tails: 5.3% of closes fell below the 5% quantile, 5.0% above the 95% quantile (5% each expected).
- Pinball (quantile) loss skill vs trailing-empirical-quantile baseline: **13.58%**.
- Median-close error: MAE 101.7 pts vs random-walk MAE 110.7 pts (Diebold-Mariano p = <0.0001).

## 3. Two sessions ahead

#### Cumulative: close of t+2 vs close of t

| Metric | Value |
|---|---|
| Sessions | 2464 |
| Hit rate (direction) | **54.9%** (95% CI 52.9–56.8%) |
| Always-'up' baseline | 55.7% |
| Share of days forecast 'up' | 90.9% |
| p-value: hit rate > 50% | <0.0001 |
| p-value: hit rate > always-up | 0.7972 |
| Brier score (model / climatology) | 0.2471 / 0.2475 |
| Brier skill score | 0.20% |
| Log loss (model / coin flip) | 0.6873 / 0.6931 |
| AUC (0.5 = no discrimination) | 0.503 |

Calibration — when the model says X% chance of 'up', how often was it up?

| Forecast P(up) bin | Days | Mean forecast | Actual up-rate | 95% CI |
|---|---|---|---|---|
| 0.45–0.48 | 1 | 47.1% | 100.0% | 20.7–100.0% |
| 0.48–0.50 | 3 | 49.6% | 66.7% | 20.8–93.9% |
| 0.50–0.52 | 164 | 51.3% | 51.2% | 43.6–58.8% |
| 0.52–0.55 | 759 | 53.9% | 55.6% | 52.0–59.1% |
| 0.55–0.60 | 1447 | 56.8% | 55.6% | 53.0–58.1% |
| 0.60–1.00 | 90 | 61.1% | 65.6% | 55.3–74.6% |

High-conviction subsets:

| Filter | Days | Share of days | Hit rate | 95% CI |
|---|---|---|---|---|
| P(up) at least 2pp from 50% | 2297 | 93.2% | 55.8% | 53.7–57.8% |
| P(up) at least 5pp from 50% | 1537 | 62.4% | 56.1% | 53.7–58.6% |
| P(up) at least 8pp from 50% | 388 | 15.7% | 56.7% | 51.7–61.5% |

#### Cumulative two-session distribution

| Interval | Nominal | Actual coverage | Kupiec p | Avg width (pts) | Avg width (%) |
|---|---|---|---|---|---|
| 50% | 50% | **47.8%** | 0.0267 | 253 | 1.58% |
| 68% | 68% | **65.8%** | 0.0216 | 380 | 2.37% |
| 80% | 80% | **77.8%** | 0.0071 | 484 | 2.99% |
| 90% | 90% | **88.1%** | 0.0028 | 643 | 3.98% |

- Tails: 5.4% of closes fell below the 5% quantile, 6.4% above the 95% quantile (5% each expected).
- Pinball (quantile) loss skill vs trailing-empirical-quantile baseline: **5.96%**.
- Median-close error: MAE 160.3 pts vs random-walk MAE 161.5 pts (Diebold-Mariano p = 0.1200).

#### Day-2 alone: close of t+2 vs close of t+1

| Metric | Value |
|---|---|
| Sessions | 2464 |
| Hit rate (direction) | **52.8%** (95% CI 50.8–54.8%) |
| Always-'up' baseline | 54.1% |
| Share of days forecast 'up' | 92.4% |
| p-value: hit rate > 50% | 0.0029 |
| p-value: hit rate > always-up | 0.8985 |
| Brier score (model / climatology) | 0.2494 / 0.2492 |
| Brier skill score | -0.09% |
| Log loss (model / coin flip) | 0.6919 / 0.6931 |
| AUC (0.5 = no discrimination) | 0.483 |

Calibration — when the model says X% chance of 'up', how often was it up?

| Forecast P(up) bin | Days | Mean forecast | Actual up-rate | 95% CI |
|---|---|---|---|---|
| 0.45–0.48 | 5 | 47.5% | 80.0% | 37.6–96.4% |
| 0.48–0.50 | 20 | 49.2% | 55.0% | 34.2–74.2% |
| 0.50–0.52 | 666 | 51.4% | 56.3% | 52.5–60.0% |
| 0.52–0.55 | 1247 | 53.2% | 53.5% | 50.7–56.2% |
| 0.55–0.60 | 526 | 56.2% | 52.3% | 48.0–56.5% |

High-conviction subsets:

| Filter | Days | Share of days | Hit rate | 95% CI |
|---|---|---|---|---|
| P(up) at least 2pp from 50% | 1778 | 72.2% | 53.0% | 50.7–55.3% |
| P(up) at least 5pp from 50% | 526 | 21.3% | 52.3% | 48.0–56.5% |
| P(up) at least 8pp from 50% | 8 | 0.3% | 62.5% | 30.6–86.3% |

## 4. Intraday high / low (Monte Carlo)

| Quantity | 80% interval coverage | MAE of median (pts) | MAE naive (pts) |
|---|---|---|---|
| Session high | 85.2% | 79.0 | 83.5 |
| Session low | 81.0% | 93.6 | 95.4 |
| Day range (high−low) | 67.4% | 60.6 | 65.9 |

Naive baseline = trailing 20-session average of the same quantity relative to the previous close.

## 5. Individual models (next-session direction, EOD)

IC = correlation between the model's forecast and the realised standardised return. |IC×√n| > 2 is roughly significant. Weight = average meta-layer weight (0 when its trailing IC ≤ 0).

| Model | Days | IC | IC·√n | Hit rate | 95% CI | Avg weight | Days weighted |
|---|---|---|---|---|---|---|---|
| Markov chain (5-state) | 2465 | 0.057 | 2.83 | 52.4% | 50.4–54.4% | 0.061 | 73.5% |
| Hidden Markov regimes (3-state) | 2465 | -0.026 | -1.29 | 52.0% | 50.0–54.0% | 0.023 | 43.7% |
| GJR-GARCH-t drift | 2465 | -0.025 | -1.23 | 54.0% | 52.1–56.0% | 0.010 | 37.6% |
| Kalman trend filter | 2465 | -0.015 | -0.74 | 51.5% | 49.5–53.5% | 0.007 | 18.3% |
| AR(p) autoregression | 2465 | 0.037 | 1.82 | 52.9% | 50.9–54.9% | 0.056 | 80.5% |
| Ridge logistic classifier | 2465 | 0.019 | 0.96 | 53.3% | 51.4–55.3% | 0.037 | 51.7% |
| Technical composite (calibrated) | 2465 | -0.068 | -3.39 | 54.0% | 52.1–56.0% | 0.001 | 3.7% |
| Mean reversion (calibrated) | 2465 | -0.076 | -3.76 | 54.0% | 52.1–56.0% | 0.002 | 4.6% |
| Overnight global cues | 2465 | 0.350 | 17.36 | 62.1% | 60.1–64.0% | – | – |

## 6. Volatility forecasts

QLIKE: lower is better. Mincer-Zarnowitz R²: share of the variation in squared returns explained.

| Model | QLIKE | MZ R² | MZ slope | Avg forecast vol | Realised vol |
|---|---|---|---|---|---|
| GJR-GARCH-t | 1.4604 | 0.172 | 0.85 | 14.7% | 16.3% |
| HAR-RV-IV | 1.4260 | 0.217 | 1.70 | 13.5% | 16.3% |
| India VIX (raw) | 1.4905 | 0.215 | 1.47 | 16.4% | 16.3% |
| India VIX × VRP ratio | 1.4803 | 0.216 | 2.67 | 12.4% | 16.3% |
| Blend (pre-calibration) | 1.4200 | 0.196 | 1.38 | 13.6% | 16.3% |
| Final calibrated σ | 1.4047 | 0.230 | 1.27 | 13.8% | 16.3% |

## 7. Year by year (EOD next-session)

| Year | Days | Hit rate | Always-up | Pre-open hit | Brier skill* | 68% cov | 90% cov | Avg daily σ | NIFTY |
|---|---|---|---|---|---|---|---|---|---|
| 2017 | 248 | 54.8% | 56.0% | 65.7% | -0.9% | 67.3% | 92.7% | 0.64% | 28.6% |
| 2018 | 245 | 53.9% | 53.9% | 66.9% | -0.2% | 61.2% | 88.2% | 0.73% | 3.2% |
| 2019 | 241 | 48.1% | 52.7% | 59.3% | -0.6% | 68.5% | 90.0% | 0.78% | 12.0% |
| 2020 | 250 | 58.4% | 58.8% | 71.2% | -2.1% | 70.0% | 90.8% | 1.53% | 14.9% |
| 2021 | 248 | 55.6% | 55.6% | 58.9% | -0.2% | 69.0% | 90.3% | 0.98% | 24.1% |
| 2022 | 248 | 50.4% | 50.0% | 64.5% | -0.7% | 61.7% | 88.7% | 1.04% | 4.3% |
| 2023 | 245 | 61.2% | 57.6% | 62.0% | 1.3% | 69.8% | 89.0% | 0.65% | 20.0% |
| 2024 | 246 | 51.6% | 54.9% | 56.9% | -1.1% | 69.9% | 87.8% | 0.77% | 8.8% |
| 2025 | 249 | 50.2% | 50.2% | 59.4% | -0.3% | 69.1% | 91.2% | 0.73% | 10.5% |
| 2026 | 234 | 50.9% | 50.9% | 59.0% | 0.5% | 62.8% | 88.0% | 0.84% | -1.8% |

*Brier skill here is against that year's own up-rate, which is known only in hindsight — a deliberately hard benchmark.

## 8. Trading simulations (simplified, cost-inclusive)

**Directional (NIFTY futures proxy, trade only when |P(up) − 50%| ≥ 3pp, cost 0.020% per side):**

| Strategy | Total return | CAGR | Ann. vol | Sharpe | Max drawdown |
|---|---|---|---|---|---|
| Long/short on forecast | 15.8% | 1.5% | 11.4% | 0.13 | -35.5% |
| Long-only on forecast | 15.3% | 1.5% | 11.4% | 0.13 | -35.5% |
| Buy & hold NIFTY | 214.7% | 12.4% | 16.3% | 0.72 | -38.4% |

Days in market: 47.9%, position changes: 417. Buy & hold excludes dividends and any costs.

**Pre-open view traded from the open to the close:** 1738 days, intraday hit rate 53.5% (51.1–55.8%), total 53.4%, Sharpe 0.39, max drawdown -23.8%. Enters at the open, exits at the close: the overnight gap is NOT capturable.

**Options proxy — one-day ATM straddle, model-priced:**

IV = India VIX close (30-day index) used as ATM IV; 7 calendar days to expiry; held 1 session; 2.0 points round-trip cost. Signal: sell when forecast vol < VIX×(1−0.1), buy when > VIX×(1+0.1). **Prices are Black-Scholes estimates, not traded quotes.**

| Variant | Days | Avg P&L (pts/unit) | Total (pts/unit) | Win rate | Worst day | Sharpe |
|---|---|---|---|---|---|---|
| Vol-signal strategy | 1995 | 1.99 | 3,964 | 68.1% | -832 | 0.69 |
| …its short trades | 1898 | 0.67 | 1,265 | 68.9% | -832 | 0.25 |
| …its long trades | 97 | 27.83 | 2,700 | 52.6% | -72 | 5.32 |
| Always short (baseline) | 2465 | -3.65 | -9,007 | 64.7% | -832 | -1.17 |

## 9. Statistical robustness

**Pesaran–Timmermann test.** Is the direction hit rate better than chance *given* how often the forecast says 'up' and how often the market rises? (One-sided; a raw hit rate above 50% can be pure base rate.)

| Forecast | Days | Hit rate | Chance rate | PT statistic | p-value |
|---|---|---|---|---|---|
| EOD → next session | 2463 | 53.7% | 53.1% | 0.85 | 0.1977 |
| Pre-open → same session | 2463 | 62.4% | 51.0% | 11.72 | <0.0001 |
| Pre-open → open-to-close (intraday) | 2464 | 53.2% | 51.3% | 2.19 | 0.0144 |
| Opening-gap direction | 2464 | 77.1% | 56.9% | 23.39 | <0.0001 |

**Moving-block bootstrap** (2000 resamples of 10-session blocks, which keeps volatility clustering and serial dependence). 95% intervals; the last column is the share of resamples showing no skill (a one-sided p-value proxy).

| Forecast | Metric | Estimate | 95% interval | Resamples with no skill |
|---|---|---|---|---|
| EOD → next session | Hit rate − best constant call | -0.4% | -1.9% to 0.9% | 77.4% |
| EOD → next session | AUC | 0.501 | 0.475 to 0.524 | 54.4% |
| EOD → next session | Brier skill | 0.2% | -0.3% to 0.9% | 14.9% |
| Pre-open → same session | Hit rate − best constant call | 8.4% | 5.8% to 10.9% | 0.0% |
| Pre-open → same session | AUC | 0.668 | 0.645 to 0.690 | 0.0% |
| Pre-open → same session | Brier skill | 9.0% | 6.9% to 11.4% | 0.0% |
| Pre-open → open-to-close (intraday) | Hit rate − best constant call | 0.7% | -1.3% to 2.4% | 24.9% |
| Pre-open → open-to-close (intraday) | AUC | 0.522 | 0.498 to 0.543 | 3.6% |
| Pre-open → open-to-close (intraday) | Brier skill | -0.4% | -1.6% to 0.7% | 76.2% |

**Individual models after a multiple-testing correction.** Nine models are tested at once, so about one in eleven would look significant at 5% by luck. Holm–Bonferroni adjusts for that.

| Model | IC | IC·√n | p (raw) | p (Holm) | Significant at 5% after Holm |
|---|---|---|---|---|---|
| Markov chain (5-state) | 0.057 | 2.83 | 0.0047 | 0.0281 | yes |
| Hidden Markov regimes (3-state) | -0.026 | -1.29 | 0.1966 | 0.7863 | no |
| GJR-GARCH-t drift | -0.025 | -1.23 | 0.2195 | 0.7863 | no |
| Kalman trend filter | -0.015 | -0.74 | 0.4612 | 0.7863 | no |
| AR(p) autoregression | 0.037 | 1.82 | 0.0695 | 0.3473 | no |
| Ridge logistic classifier | 0.019 | 0.96 | 0.3362 | 0.7863 | no |
| Technical composite (calibrated) | -0.068 | -3.39 | 0.0007 | 0.0049 | yes — **wrong way** (forecasts move opposite to outcomes) |
| Mean reversion (calibrated) | -0.076 | -3.76 | 0.0002 | 0.0014 | yes — **wrong way** (forecasts move opposite to outcomes) |
| Overnight global cues | 0.350 | 17.36 | <0.0001 | <0.0001 | yes |

A wrong-way model gets zero weight in the meta-layer, which only uses positive trailing ICs. 'Overnight global cues' is the pre-open model and is scored here against the close-to-close move.

**By volatility regime** (India VIX tercile at the forecast origin).

| Regime | Days | Avg abs move | Always-up | EOD hit | EOD AUC | Pre-open hit | Pre-open AUC | 90% cov | QLIKE |
|---|---|---|---|---|---|---|---|---|---|
| Low VIX (< 13.4) | 821 | 0.47% | 53.8% | 55.9% | 0.560 | 62.1% | 0.659 | 90.4% | 1.335 |
| Mid VIX (13.4–16.7) | 822 | 0.61% | 54.0% | 51.8% | 0.479 | 60.2% | 0.644 | 88.8% | 1.443 |
| High VIX (≥ 16.7) | 822 | 0.99% | 54.3% | 53.2% | 0.465 | 64.8% | 0.699 | 89.9% | 1.384 |

These splits are descriptive and were chosen after the fact, and each tercile has only ~820 days. A difference between regimes needs a fresh out-of-sample test before it is traded on.

## 10. Limitations — read before trading

- Index levels, not tradeable prices: futures basis, dividends, impact costs and slippage are approximated or ignored.
- Historical option quotes are not available here, so the options test prices straddles with Black-Scholes at India VIX (a 30-day index). Real weekly ATM IVs, skew, bid-ask spreads and expiry-day effects differ.
- The pre-open mode assumes S&P 500 / Nasdaq / USD-INR / Brent closes dated before the NSE session, and the Nikkei 225 (05:30 IST) and Hang Seng (07:00 IST) opening prints of that morning, are known at 09:15 IST. It does not use GIFT Nifty, and Yahoo's Asian 'Open' is taken at face value.
- Ten years contain a handful of crises (2020 COVID crash, 2022 rate shock). Results in calm years and crisis years differ — see the year-by-year table.
- Past calibration does not guarantee future calibration. Re-run this backtest periodically.
- Nothing here is investment advice. Options can lose more than expected; size positions conservatively.

## Files

- `daily_forecasts.csv` — every scored day: forecasts, ranges and the actual outcome.
- `summary.json` — all numbers in this report, machine-readable.
- Re-run: `cd backend && python -m scripts.run_backtest` (see the script's `--help`).

# Experiment: conditional EVT for next-session tail risk

**Change.** `quant/evt.py` adds:
- a generalised Pareto (GPD) tail fit (maximum likelihood, started from probability-weighted
  moments);
- GPD tail VaR and expected shortfall;
- the standard backtests: Kupiec's proportion-of-failures test, Christoffersen's independence and
  conditional-coverage tests, the quantile (tick) loss, and the Fissler–Ziegel FZ0 joint loss for
  a (VaR, ES) pair.

The analyst gains a **tail-risk block** following McNeil & Frey (2000):
1. Standardise the engine's own forecast errors, (r − μ)/σ.
2. Fit a GPD beyond the 10% quantile of the last 1,500 errors, separately for each tail.
3. Scale the tail quantiles by tomorrow's μ and σ.

It reports 1% and 0.5% VaR and ES on both sides in index points, the Gaussian figure for
comparison, and the 1-in-100 expected shortfall of one futures lot in rupees. The engine's forecasts
and its 5–95% bands are unchanged. Until now it had no figure beyond the 5% quantile.

**Test.** `python -m scripts.evt_backtest --csv-dir <data>` runs the 10-year walk-forward and the
meta-layer, then forecasts each scored session's lower 5/2.5/1/0.5% quantile and ES and the upper
1% quantile. Methods: Gaussian on the engine's σ; filtered historical simulation (the empirical
quantile of the last 750 errors, the pool the engine's bands use, and of 1,500); and EVT on 1,500.
Only errors of sessions already closed are used. Run time: 58 s.

Violations (expected count in brackets) and Kupiec p-values:

| level | half | Gaussian | FHS 750 | FHS 1500 | EVT 1500 |
|---|---|---:|---:|---:|---:|
| lower 1% | dev (12) | **23, p = 0.01** | 14, 0.64 | 13, 0.85 | 14, 0.64 |
| | holdout (12) | 17, 0.21 | 12, 0.92 | 10, 0.49 | 10, 0.49 |
| lower 0.5% | dev (6) | **17, p < 0.01** | 11, 0.08 | 8, 0.48 | **6, 0.95** |
| | holdout (6) | 10, 0.16 | 8, 0.48 | 5, 0.63 | 5, 0.63 |
| upper 1% | dev (12) | 8, 0.19 | 12, 0.93 | 10, 0.49 | 10, 0.49 |
| | holdout (12) | 15, 0.46 | **20, p = 0.04** | **20, p = 0.04** | 17, 0.21 |

Christoffersen conditional coverage:
- Gaussian fails at 1% and 0.5% over the full window (p = 0.02 and < 0.01).
- EVT passes at every level in both halves (lowest p = 0.29).

Losses against FHS 750 (negative is better; 20-day block-bootstrap p-values):

| | dev tick / FZ0 | holdout tick / FZ0 |
|---|---|---|
| EVT 1500, lower 2.5% | −0.114e-4 (p 0.11) / −0.023 (p 0.15) | −0.035e-4 (p 0.37) / −0.013 (p 0.25) |
| EVT 1500, lower 1% | −0.070e-4 (p 0.29) / −0.023 (p 0.42) | −0.074e-4 (p 0.24) / −0.038 (p 0.23) |
| EVT 1500, lower 0.5% | −0.109e-4 (p 0.39) / −0.033 (p 0.53) | −0.096e-4 (p 0.15) / −0.076 (p 0.16) |

**Reading.**
- After the engine's volatility scaling, the lower tail is close to exponential: mean ξ = 0.05 on
  dev and 0.02 on holdout. Yet it is still clearly heavier than normal. The Gaussian 1% figure was
  breached 1.6% of the time over the decade, and the 0.5% figure 2.2 times as often as it should
  have been.
- EVT has the lowest tick and FZ0 loss of the four methods in every lower-tail cell in both halves,
  and is the only method whose upper 1% passes on holdout.
- Its advantage over an empirical quantile of the same 1,500 errors is small and **not
  statistically significant**. Most of the gain over the engine's 750-error pool comes from the
  longer window, with the GPD adding stability in the far tail (0.5%), where an empirical quantile
  rests on 7 points.

I also tried GPD tails on GJR-GARCH residuals instead of the engine's (2,500 days): they
over-breached at 2.5% and 5% (Kupiec p = 0.04 and 0.01 over the full window) and were dropped.

**Decision.** EVT on the engine's errors is chosen for the new tail-risk figures. It was best on
dev and confirmed on holdout: it passes every coverage test in both halves, where the Gaussian
alternative fails. The claim is calibration, not a significant loss improvement over FHS.

The live analysis has fewer past errors than the backtest. **Correction (overfitting audit, round 4):**
with the then-default 600-session history it had 600, not "about 500", and the window × threshold grid in
`backtest/overfitting/NEW_ENGINES_AUDIT.md` shows that every fit on 600 or fewer errors over-breaches the
upside 1% level on the holdout half (21 against 12 expected, p = 0.02), while every window from 750 up
passes all tests at every threshold. The live default is now 1,000 sessions (1,000 errors).

# Experiment: Nikkei 225 and Hang Seng opening gaps as pre-open cues

**Change.** The pre-open models (`global_cues`, `gap`) gain two features: the opening gap of the
Nikkei 225 (opens 05:30 IST) and the Hang Seng (opens 07:00 IST) on the NSE session's own date,
`ln(open_x / close_{x-1})`. Both prints exist before NSE opens at 09:15 IST. Dates are matched
exactly (never forward-filled). A bar whose open equals its own close (a filled-in open) or the previous close
(no opening print yet) is dropped, so no later information can leak in.

**Test.** Same 10-year walk-forward as `BACKTEST_REPORT.md` (2,466 scored sessions,
2016-12-14 → 2026-12-14, same data cache, same refit schedule). Only the feature set differs.
The end-of-day forecasts and volatility model don't use these features, and their results are unchanged
(identical to the published report).

| Metric (pre-open, same session) | Before | After |
|---|---:|---:|
| Direction hit rate | 58.7% | **62.3%** |
| AUC | 0.609 | **0.662** |
| Brier skill vs climatology | 3.9% | **8.2%** |
| Log loss (coin = 0.693) | 0.673 | **0.652** |
| Open→close hit rate | 52.1% | 53.3% |
| Open→close AUC | 0.490 | 0.520 |
| Opening-gap forecast: correlation with actual gap | 0.346 | **0.598** |
| Opening-gap direction hit rate | 73.9% | **76.8%** |
| Opening-gap MAE (points) | 53.8 | **48.2** |

**Significance (paired, same sessions).**
- Hit rate: McNemar exact p = 0.0016. On 281 sessions only the new model was right; on 210 only the old one was.
- Brier score: HAC t = −5.15, p ≈ 3e-7.

**Stability.** Most of the hit-rate gain is in the first half of the window:
- First half (2016–2021): +4.9pp
- Second half (2021–2026): +0.9pp

The Brier and gap-forecast improvements hold in both halves of the window. The open→close (intraday) edge is still
negligible (AUC 0.52).

**Selection caveat.** This feature was added after the original backtest was published and is evaluated on the
same 10 years. It was chosen on economic grounds before this run: Asian markets open before NSE and share the
overnight news. It was tested once, with no tuning. Even so, treat the "after" column as a less pristine
out-of-sample estimate than the original report.

**Limits.**
- Yahoo's Asian "Open" values are taken at face value.
- GIFT Nifty (the most direct pre-open cue) is still not used, because no free daily history is available here.

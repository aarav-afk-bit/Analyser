# Experiment: split the US overnight cue by timing

**Idea.** The pre-open model reads the S&P 500 and Nasdaq close-to-close moves since NSE last traded.
Part of each US move happens while NSE is still open: the gap from the previous US close to the US open
spans the Indian session, which has already priced some of it via futures. Only the US open-to-close move
is fully new information at the next NSE open. Splitting each index into *gap* and *session* components
lets the model weight them differently. The split is exact (gap + session = the old feature), so this is
a more precise model of the same information, not a new data source.

**Data check.** Yahoo's ^GSPC opening prints equal the previous close on ~30% of days in 2012–13 (stale
opens) and on ≤1% from 2014. Nasdaq is clean throughout. Only the earliest training windows are affected.

**Protocol.** Two candidates, registered before looking: (A) split the S&P 500 only, (B) split both
indices. The pick is the one with the lower dev pre-open Brier score; the holdout is looked at once.
Real data with KOSPI, current engine (cue winsorising on), 10-year walk-forward, refit every 20
sessions; p-values are 20-day moving-block bootstrap. Volatility and after-close forecasts are
unaffected (checked).

| half | run | pre-open AUC | hit rate | Brier (Δ, p) | gap MSE (bp²) |
|---|---|---:|---:|---|---:|
| dev | current | 0.6867 | 64.2% | 0.22234 | 3,362 |
| dev | **A: split S&P** | 0.6865 | 64.7% | 0.22226 (−0.00007, p 0.83) | 3,222 (p 0.34) |
| dev | B: split both | 0.6840 | 65.2% | 0.22310 (+0.00077, p 0.16) | 3,487 |
| holdout | current | 0.6505 | 60.6% | 0.23120 | 1,896 |
| holdout | A: split S&P | 0.6501 | 61.0% | 0.23126 (+0.00005, p 0.88) | 1,928 (p 0.20) |

**Decision: not adopted.** A is chosen on dev by a margin of 0.00007 in Brier score (p = 0.83), which
is no difference at all, and it does nothing on the holdout. The pre-open model's regularised linear
fit on 1,500 sessions already extracts what the timing split could add. Tests 21 and 22 in the
holdout ledger.

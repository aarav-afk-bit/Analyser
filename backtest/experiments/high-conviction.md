# High-conviction pre-open calls

**Question.** The pre-open direction forecast is right 62.4% of the time over all 2,465 sessions. Is
there a subset of days, identifiable in advance, where it is right at least 75% of the time?

**Protocol.** No model changes: this only chooses which existing forecasts to label "high conviction".
Candidate thresholds |P(up) − 0.5| ≥ 0.10, 0.15, 0.20, 0.25, 0.30, 0.35 were scanned on the dev half
(2016-12 → 2021-12). The rule was fixed in advance: take the **lowest threshold whose dev hit rate
clears 75%** (to keep as many days as possible). The holdout half (2021-12 → 2026-12) was then checked once.

| P(up) at least / at most | dev hit rate | dev share of days | holdout hit rate | holdout share of days |
|---|---:|---:|---:|---:|
| 60% / 40% | 69.8% | 55.0% | 67.6% | 52.6% |
| 65% / 35% | 74.1% | 35.1% | 71.7% | 35.5% |
| **70% / 30% (chosen)** | **77.5%** | 23.5% | **75.5%** | 22.2% |
| 75% / 25% | 81.1% | 14.2% | 75.4% | 11.2% |
| 80% / 20% | 79.2% | 8.2% | 78.0% | 4.8% |

The scan above used the published `daily_forecasts.csv`, whose probabilities are rounded to six decimals.
P(up) moves in steps of 1/750, so some days sit exactly on 70%, and the rounding moves a few across the
line. The engine's own computation (`backtest.conviction_block`, in `summary.json`) is the figure the app
shows:

| period | days | share of days | hit rate | 95% CI | open → close hit rate |
|---|---:|---:|---:|---|---:|
| 2016–21 (chosen here) | 291 | 23.6% | 77.0% | 71.8–81.4% | 56.0% |
| 2021–26 (checked once) | 275 | 22.3% | **75.3%** | 69.8–80.0% | 47.6% |
| all | 566 | 23.0% | 76.1% | 72.5–79.5% | 51.9% |

Only the chosen row was read on the holdout for the decision; the other holdout cells in the first table
were computed in the same pass and are shown for completeness.

**The catch, stated plainly.** "Right" means the close ended on the called side of the *previous close*.
Most of that is the overnight gap, which has already happened when NSE opens. On the same high-conviction
days, the move from the **open to the close** went the called way only 51.9% of the time (56.0% in 2016–21, 47.6% in 2021–26) — a coin flip.
A position opened at 09:15 does not inherit the 75% hit rate. The label is useful for knowing which way
the day's close-vs-yesterday will most likely land (for example, for positions already held overnight, or
for reading the opening gap), not as a signal to buy direction at the open.

The after-close (end-of-day) forecast never reaches this kind of confidence: its probabilities stay within
about 40–60%, and it has no edge at any threshold.

**Decision.** Reported as a label (`session1.conviction` in pre-open mode, the /nifty forecast card and
the /backtest page), with the open→close figure shown next to it. Logged in the holdout ledger.

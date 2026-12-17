# Experiment: HAR-RV-IV (HAR with India VIX implied variance)

**Change.** The HAR realized-variance model regresses tomorrow's log range-based variance on:
- today's, the 5-day and the 22-day log variance;
- **log implied daily variance from India VIX** at today's close (new).

This is the standard HAR-RV-IV extension (Busch, Christensen & Nielsen, 2011). It was chosen from the literature, not from this data. It has no new tuning parameter. The VIX term is used only when at least 500 sessions of VIX history exist in the fitting window. Otherwise plain HAR-RV is used.

**Test.** Same 10-year walk-forward (2,466 sessions), same data, only this change.

| Model | QLIKE before | QLIKE after | MZ R² before | MZ R² after |
|---|---:|---:|---:|---:|
| HAR component | 1.4601 | **1.4262** | 0.159 | **0.210** |
| Blend (pre-calibration) | 1.4266 | **1.4203** | 0.184 | **0.193** |
| Final calibrated σ | 1.4310 | **1.4247** | 0.179 | **0.189** |

- HAR's Mincer–Zarnowitz slope moves from 2.24 to 1.64, closer to the ideal of 1, so its forecasts react better to volatility shifts.
- Final σ QLIKE improvement, paired: HAC t = −2.38, p = 0.017. It's similar in both halves of the window (−0.0068 and −0.0087 per session).
- Quantile pinball skill: 5.8% → 5.9%.
- Coverage (50/68/80/90%): 48.7/67.0/79.5/89.9%.
- High/low range 80% coverage: 67.3% → 68.2%.
- Direction results: unchanged (EOD AUC 0.503 → 0.502).

**Selection caveat.** The published report already showed that VIX had the highest Mincer–Zarnowitz R² of any single model.
That made using VIX inside HAR an obvious next step, so the idea wasn't fully blind to this window. The specification
is the textbook one and nothing was tuned.

**Bug fixed alongside.** When India VIX is unavailable, the engine is meant to fall back to realized volatility. Instead, the logistic
model's two VIX features left it with no complete training rows, and the whole run failed with "Singular matrix".
Features with no history in the fitting window are now left out. On the real data, where VIX exists, the backtest output is
byte-identical with and without this fix.

# Experiment: volatility multiplier by break length (weekends and holidays)

**Finding.** Before this change, the standardized next-session error `(r − μ)/σ` had a mean square of:
- 0.89 after a normal overnight, so σ was a little too wide;
- 1.37 after a weekend or one-day holiday;
- 1.71 after breaks of 4+ days.

So bands were too narrow exactly when news had piled up. The daily volatility models (GARCH, HAR, VIX) average across all sessions and can't see this.

**Change.** In the meta-layer, σ for the next session is multiplied by
`sqrt(mean e² for this break type / mean e² overall)`, estimated over the trailing 1,500 forecasts. It is shrunk
toward 1 with 30 pseudo-observations, so a rare break type (4+ days, about 3% of sessions) can't swing it, and it is clipped to [0.71, 1.73].
This is the QLIKE-optimal variance scaling and is fully causal. The break length of the next session is known from the
calendar in advance.

**Test.** Same 10-year walk-forward (2,466 sessions), same data, only this change.

| | Before | After |
|---|---:|---:|
| QLIKE, final σ (lower is better) | 1.4310 | **1.4112** |
| Mincer–Zarnowitz R² | 0.179 | **0.214** |
| Pinball skill of the quantiles vs trailing-empirical baseline | 5.8% | **6.2%** |
| 90% band coverage after a normal overnight (n = 1,867) | 91.8% | **90.1%** |
| 90% band coverage after a weekend / holiday (n = 534) | 85.0% | **90.1%** |
| 90% band coverage after a 4+ day break (n = 65) | 75.4% | **83.1%** |
| 68% band coverage: overnight / weekend / 4+ days | 69.9 / 59.0 / 47.7% | **67.0 / 65.9 / 61.5%** |
| Mean e²: overnight / weekend / 4+ days | 0.89 / 1.37 / 1.71 | **1.01 / 1.08 / 1.16** |

QLIKE improvement per session, paired: HAC t = −2.26, p = 0.024. It's the same in both halves of the window
(−0.0165 and −0.0150).

**Unchanged or negligible:**
- Overall coverage was already near nominal (50/68/80/90% → 48.3/66.6/79.4/90.0%). The gain is in *conditional* calibration.
- Direction results are unchanged to the third decimal.
- High/low 80% coverage moves slightly: high 85.8% → 85.2%, range 67.3% → 66.6%. The intraday path simulator still uses one gap share for all sessions.

**Still imperfect.** Sessions after 4+ day breaks remain under-covered at 83% against a 90% target. There are only 65 of them in ten years, so
the shrinkage deliberately holds that multiplier back.

**Selection caveat.** The effect was found by looking at the published backtest's residuals, then fixed and re-tested on
the same window. The mechanism is well documented (variance accrues over calendar time, not only trading time), it has one
structural parameter, and that parameter was not tuned. Even so, the "after" numbers are in-sample with respect to
the decision to add the feature.

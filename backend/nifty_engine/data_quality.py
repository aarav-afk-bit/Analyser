"""
Data-quality checks on the daily bars before they reach the models.

Free data feeds (Yahoo in particular) occasionally serve bars that are wrong rather than missing: a session
copied from the day before, a placeholder bar with open = high = low = close, a bar dated on a weekend or an
exchange holiday, a single bad print that reverses the next day, or a VIX / overseas series that stopped
updating. Each of these feeds straight into the volatility models, the Markov states and the technical
indicators, so the engine should say so instead of forecasting from them silently.

`audit_market` only reports; it never changes the data. Missing sessions are reported elsewhere
(`analyst.session_context`), because whether a missing day is a holiday depends on the forecast date.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .utils import TradingCalendar


@dataclass
class QualityIssue:
    kind: str          # flat_bar | repeated_close | non_trading_day | spike | vix_stale | vix_range | cue_stale
    severity: str      # "warn" (could move the forecast) or "info"
    message: str

    def __str__(self) -> str:
        return self.message


def _dates(idx) -> str:
    ds = [d.date().isoformat() for d in idx]
    return ", ".join(ds[:6]) + (f" and {len(ds) - 6} more" if len(ds) > 6 else "")


def audit_market(md, cal: TradingCalendar | None = None, lookback: int = 60,
                 spike_sigmas: float = 7.0, reversal_share: float = 0.6,
                 cue_stale_days: int = 5) -> list[QualityIssue]:
    """Check the last `lookback` NIFTY sessions (and the VIX / overseas series that go with them)."""
    cal = cal or TradingCalendar()
    issues: list[QualityIssue] = []
    px = md.nifty
    if px is None or len(px) < 3:
        return issues
    recent = px.iloc[-lookback:]

    # 1. placeholder bars: open = high = low = close on an index that moves every session
    flat = recent[(recent["High"] - recent["Low"]).abs() <= 1e-9 * recent["Close"]]
    if len(flat):
        issues.append(QualityIssue("flat_bar", "warn",
                                   f"NIFTY bars with open = high = low = close on {_dates(flat.index)}: usually a "
                                   f"placeholder from the data feed, not a real session. Range-based volatility "
                                   f"for those days reads zero."))

    # 2. a close copied from the previous session (an index close essentially never repeats to the paisa)
    c = px["Close"]
    rep = c[(c.diff() == 0)]
    rep = rep[rep.index >= recent.index[0]]
    if len(rep):
        issues.append(QualityIssue("repeated_close", "warn",
                                   f"NIFTY close identical to the previous session's on {_dates(rep.index)}: "
                                   f"probably a stale copy. The model sees a zero-return day that did not happen."))

    # 3. bars dated on a weekend or a listed exchange holiday
    ghost = [d for d in recent.index if not cal.is_trading_day(d.date())]
    if ghost:
        issues.append(QualityIssue("non_trading_day", "warn",
                                   f"NIFTY bars dated on non-trading days ({_dates(pd.DatetimeIndex(ghost))}): "
                                   f"either a special session (e.g. Muhurat trading) or a misdated bar."))

    # 4. single-day spikes that reverse: a bad print rather than a real move
    r = np.log(c).diff()
    med_abs = r.abs().rolling(60, min_periods=20).median().shift(1)
    scale = med_abs / 0.6745                        # robust σ from the trailing median absolute return
    z = r / scale
    undo = set()                                    # the session that undoes a bad print is not a second spike
    for d in z.index[-lookback:]:
        zd = z.get(d)
        if d in undo or zd is None or not np.isfinite(zd) or abs(zd) < spike_sigmas:
            continue
        pos = c.index.get_loc(d)
        nxt = r.iloc[pos + 1] if pos + 1 < len(r) else np.nan
        reverses = np.isfinite(nxt) and np.sign(nxt) != np.sign(r.loc[d]) and abs(nxt) >= reversal_share * abs(r.loc[d])
        if reverses:
            undo.add(c.index[pos + 1])
        what = ("and reversed the next session: likely a bad print" if reverses
                else "a real move is possible, but check it against NSE if it is unexpected")
        issues.append(QualityIssue("spike", "warn" if reverses else "info",
                                   f"NIFTY moved {r.loc[d] * 100:+.1f}% on {d.date()} ({abs(zd):.0f}× its usual "
                                   f"daily move) {what}."))

    # 5. India VIX: stopped updating, or outside any level it has ever traded at
    last = px.index[-1]
    if md.vix is not None and len(md.vix):
        v = md.vix
        lag = int(((px.index > v.index[-1]) & (px.index <= last)).sum())
        if lag >= 2:
            issues.append(QualityIssue("vix_stale", "warn",
                                       f"India VIX last updated {v.index[-1].date()}, {lag} NIFTY sessions ago; "
                                       f"the VIX-based volatility inputs are carried forward."))
        vr = v[v.index >= recent.index[0]]
        bad = vr[(vr < 5) | (vr > 100)]
        if len(bad):
            issues.append(QualityIssue("vix_range", "warn",
                                       f"India VIX outside 5–100 on {_dates(bad.index)}: almost certainly a bad "
                                       f"value from the feed."))

    # 6. overseas cues that stopped updating (their overnight moves drive the pre-open forecast)
    stale = []
    for name, s in (md.globals or {}).items():
        if s is None or not len(s):
            continue
        age = (last - s.index[-1]).days
        if age > cue_stale_days:
            stale.append(f"{name} (last {s.index[-1].date()})")
    if stale:
        issues.append(QualityIssue("cue_stale", "warn",
                                   "Overseas series not updated for more than "
                                   f"{cue_stale_days} days: {', '.join(stale)}. The pre-open forecast "
                                   f"is using an old or missing overnight move for them."))
    return issues

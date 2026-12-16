"""Small shared helpers: JSON cleaning, IST clock, NSE trading calendar."""

from __future__ import annotations

import datetime as dt
import math
from typing import Any, Iterable

import numpy as np
import pandas as pd

from .config import FIXED_DATE_HOLIDAYS, MarketConventions

IST = dt.timezone(dt.timedelta(hours=5, minutes=30), name="IST")


# ── JSON ────────────────────────────────────────────────────────────────────

def to_jsonable(obj: Any, digits: int | None = 6) -> Any:
    """Recursively convert numpy / pandas objects into JSON-safe Python values.

    NaN and ±inf become None so the frontend never receives invalid JSON.
    """
    if obj is None or isinstance(obj, (str, bool)):
        return obj
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        f = float(obj)
        if not math.isfinite(f):
            return None
        return round(f, digits) if digits is not None else f
    if isinstance(obj, (dt.datetime, pd.Timestamp)):
        return obj.isoformat()
    if isinstance(obj, dt.date):
        return obj.isoformat()
    if isinstance(obj, np.ndarray):
        return [to_jsonable(x, digits) for x in obj.tolist()]
    if isinstance(obj, pd.Series):
        return [to_jsonable(x, digits) for x in obj.tolist()]
    if isinstance(obj, pd.DataFrame):
        return [to_jsonable(r, digits) for r in obj.to_dict(orient="records")]
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v, digits) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [to_jsonable(x, digits) for x in obj]
    if hasattr(obj, "to_dict"):
        return to_jsonable(obj.to_dict(), digits)
    return str(obj)


def safe_float(x: Any, default: float = float("nan")) -> float:
    try:
        f = float(x)
        return f if math.isfinite(f) else default
    except (TypeError, ValueError):
        return default


def finite(x: Any) -> bool:
    try:
        return math.isfinite(float(x))
    except (TypeError, ValueError):
        return False


# ── Clock & calendar ────────────────────────────────────────────────────────

def ist_now() -> dt.datetime:
    return dt.datetime.now(IST)


def _parse_hhmm(s: str) -> dt.time:
    h, m = s.split(":")
    return dt.time(int(h), int(m))


class TradingCalendar:
    """NSE trading calendar: weekends + fixed-date holidays + configured extras."""

    def __init__(self, market: MarketConventions | None = None):
        self.market = market or MarketConventions()
        self.open_t = _parse_hhmm(self.market.session_open)
        self.close_t = _parse_hhmm(self.market.session_close)
        self._extra = set()
        for d in self.market.extra_holidays:
            try:
                self._extra.add(dt.date.fromisoformat(d))
            except ValueError:
                continue

    def is_holiday(self, d: dt.date) -> bool:
        return d.strftime("%m-%d") in FIXED_DATE_HOLIDAYS or d in self._extra

    def is_trading_day(self, d: dt.date) -> bool:
        return d.weekday() < 5 and not self.is_holiday(d)

    def next_trading_day(self, d: dt.date) -> dt.date:
        n = d + dt.timedelta(days=1)
        while not self.is_trading_day(n):
            n += dt.timedelta(days=1)
        return n

    def prev_trading_day(self, d: dt.date) -> dt.date:
        p = d - dt.timedelta(days=1)
        while not self.is_trading_day(p):
            p -= dt.timedelta(days=1)
        return p

    def trading_days_between(self, start: dt.date, end: dt.date) -> int:
        """Trading sessions in (start, end] — i.e. sessions that close after `start`."""
        n, d = 0, start
        while d < end:
            d += dt.timedelta(days=1)
            if self.is_trading_day(d):
                n += 1
        return n

    def weekly_expiries(self, from_date: dt.date, count: int = 4) -> list[dt.date]:
        """Weekly expiry dates on/after `from_date`. A holiday shifts expiry to the prior trading day."""
        out: list[dt.date] = []
        d = from_date
        wd = self.market.weekly_expiry_weekday
        d = d + dt.timedelta(days=(wd - d.weekday()) % 7)
        while len(out) < count:
            e = d
            while not self.is_trading_day(e):
                e -= dt.timedelta(days=1)
            if e >= from_date:
                out.append(e)
            d += dt.timedelta(days=7)
        return out

    def monthly_expiry(self, year: int, month: int) -> dt.date:
        """Last expiry-weekday of the month (holiday → previous trading day)."""
        nxt = dt.date(year + (month == 12), month % 12 + 1, 1)
        d = nxt - dt.timedelta(days=1)
        while d.weekday() != self.market.weekly_expiry_weekday:
            d -= dt.timedelta(days=1)
        while not self.is_trading_day(d):
            d -= dt.timedelta(days=1)
        return d

    def session_close_dt(self, d: dt.date) -> dt.datetime:
        return dt.datetime.combine(d, self.close_t, tzinfo=IST)

    def session_open_dt(self, d: dt.date) -> dt.datetime:
        return dt.datetime.combine(d, self.open_t, tzinfo=IST)

    def phase(self, now: dt.datetime) -> str:
        """'pre_open', 'live' or 'post_close' for the IST clock time `now`."""
        now = now.astimezone(IST)
        d = now.date()
        if not self.is_trading_day(d):
            return "post_close"
        if now.time() < self.open_t:
            return "pre_open"
        if now.time() < self.close_t:
            return "live"
        return "post_close"

    def fraction_remaining(self, now: dt.datetime) -> float:
        now = now.astimezone(IST)
        o = self.session_open_dt(now.date())
        c = self.session_close_dt(now.date())
        total = (c - o).total_seconds()
        left = (c - now).total_seconds()
        return float(min(1.0, max(0.0, left / total)))


def years_between(a: dt.datetime, b: dt.datetime) -> float:
    return max((b - a).total_seconds(), 0.0) / (365.0 * 86400.0)


def chunks(seq: Iterable, n: int):
    buf = []
    for x in seq:
        buf.append(x)
        if len(buf) == n:
            yield buf
            buf = []
    if buf:
        yield buf

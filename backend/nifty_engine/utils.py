"""Small shared helpers: JSON cleaning, IST clock, NSE trading calendar."""

from __future__ import annotations

import datetime as dt
import functools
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


@functools.lru_cache(maxsize=64)
def nse_holidays(year: int) -> dict:
    """NSE trading holidays for `year` as {date: name}, from the `holidays` package's XNSE calendar
    (compiled from NSE's annual holiday circulars). {} if the package is unavailable."""
    try:
        import holidays as _hol
        return {d: str(n) for d, n in _hol.financial_holidays("XNSE", years=year).items()}
    except Exception:  # package missing or calendar unavailable: fall back to fixed dates + extras
        return {}


@functools.lru_cache(maxsize=1)
def nse_confirmed_through() -> int | None:
    """Last year for which the bundled XNSE calendar is taken from NSE's published circulars (its
    confirmed Eid and Muharram dates end there). Later years are rule-based: lunar festival dates are
    estimates and some holidays may be missing until NSE publishes the year's list."""
    try:
        from holidays.financial.national_stock_exchange_of_india import (
            NationalStockExchangeOfIndiaIslamicHolidays as Isl)
        ends = []
        for name in ("ASHURA", "EID_AL_ADHA", "EID_AL_FITR"):
            rng = getattr(Isl, f"{name}_DATES_CONFIRMED_YEARS_CUSTOM_CALENDAR", None) or \
                getattr(Isl, f"{name}_DATES_CONFIRMED_YEARS", None)
            if rng:
                ends.append(int(rng[1]))
        return min(ends) if ends else None
    except Exception:
        return None


class TradingCalendar:
    """NSE trading calendar: weekends, NSE's published holidays (festivals included, via the
    `holidays` package), fixed-date national holidays, and configured extras (NIFTY_HOLIDAYS)."""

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
        return d.strftime("%m-%d") in FIXED_DATE_HOLIDAYS or d in self._extra or d in nse_holidays(d.year)

    def holiday_name(self, d: dt.date) -> str | None:
        if d in self._extra:
            return "configured holiday (NIFTY_HOLIDAYS)"
        name = nse_holidays(d.year).get(d)
        if name:
            return name
        return "national holiday" if d.strftime("%m-%d") in FIXED_DATE_HOLIDAYS else None

    def coverage_warning(self, d: dt.date) -> str | None:
        """A warning when `d` falls in a year whose NSE holiday list is not confirmed in the bundled
        calendar (festival holidays may then be missing or approximate), else None."""
        last = nse_confirmed_through()
        if last is None:
            return ("The NSE holiday calendar is unavailable (install the `holidays` package): only weekends and "
                    "fixed-date national holidays are known. Add festival holidays with NIFTY_HOLIDAYS.")
        if d.year > last:
            return (f"NSE's {d.year} holiday list is not in the bundled calendar yet (confirmed through {last}): "
                    f"festival holidays in {d.year} may be missing or estimated. Check NSE's circular and add any "
                    "missing dates with NIFTY_HOLIDAYS, or update the `holidays` package.")
        return None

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

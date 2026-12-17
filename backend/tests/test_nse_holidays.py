"""NSE trading calendar: festival holidays from the published NSE lists, plus fixed dates and extras."""
import datetime as dt

import pytest

from nifty_engine.config import MarketConventions
from nifty_engine.utils import TradingCalendar, nse_confirmed_through, nse_holidays

pytest.importorskip("holidays")
D = dt.date


def test_festival_holidays_are_not_trading_days():
    cal = TradingCalendar(MarketConventions())
    # 2026 NSE list (circular CMTR71775): Holi, Good Friday, Dussehra, Diwali Balipratipada, Guru Nanak Jayanti
    for d, word in ((D(2026, 3, 3), "Holi"), (D(2026, 4, 3), "Good Friday"), (D(2026, 10, 20), "Dussehra"),
                    (D(2026, 11, 10), "Diwali"), (D(2026, 11, 24), "Guru Nanak")):
        assert not cal.is_trading_day(d), d
        assert word in cal.holiday_name(d)
    assert cal.is_trading_day(D(2026, 3, 4))


def test_next_session_skips_a_festival():
    cal = TradingCalendar(MarketConventions())
    assert cal.next_trading_day(D(2026, 3, 2)) == D(2026, 3, 4)          # Holi on Tuesday 3 March
    assert cal.prev_trading_day(D(2026, 11, 11)) == D(2026, 11, 9)        # Diwali Balipratipada on the 10th


def test_weekly_expiry_moves_before_a_festival():
    cal = TradingCalendar(MarketConventions(weekly_expiry_weekday=1))
    # Tuesday 3 March 2026 is Holi: that week's expiry moves to Monday 2 March
    assert D(2026, 3, 2) in cal.weekly_expiries(D(2026, 2, 26), count=2)


def test_known_years_match_nse_counts():
    # weekday holidays NSE announced: 14 in 2025, 16 in 2026
    assert len([d for d in nse_holidays(2025) if d.weekday() < 5]) == 14
    assert len([d for d in nse_holidays(2026) if d.weekday() < 5]) == 16


def test_unconfirmed_year_is_flagged():
    cal = TradingCalendar(MarketConventions())
    last = nse_confirmed_through()
    assert last is not None and last >= 2026
    assert cal.coverage_warning(D(last, 6, 1)) is None
    w = cal.coverage_warning(D(last + 1, 1, 4))
    assert w and str(last + 1) in w and "NIFTY_HOLIDAYS" in w


def test_extra_and_fixed_holidays_still_apply():
    cal = TradingCalendar(MarketConventions(extra_holidays=("2026-12-29",)))
    assert not cal.is_trading_day(D(2026, 12, 29)) and "NIFTY_HOLIDAYS" in cal.holiday_name(D(2026, 12, 29))
    assert not cal.is_trading_day(D(2026, 12, 25))

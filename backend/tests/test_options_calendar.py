"""Option strategies, chain analytics, position sizing and the NSE calendar."""
import datetime as dt
import math

import numpy as np
import pandas as pd
import pytest

from nifty_engine.config import FIXED_DATE_HOLIDAYS, MarketConventions, RiskConfig
from nifty_engine.data import CHAIN_COLUMNS, OptionChain, parse_option_chain_csv
from nifty_engine.options import Leg, Strategy, chain_analytics, model_chain, size_position
from nifty_engine.utils import IST, TradingCalendar

MKT = MarketConventions(lot_size=65, strike_step=50, weekly_expiry_weekday=1, risk_free_rate=0.06,
                        dividend_yield=0.012, extra_holidays=())


# ── Strategies ──────────────────────────────────────────────────────────────

def test_bull_call_spread_payoff():
    st = Strategy("Bull call spread", "bullish",
                  [Leg("call", 25_000, +1, 150.0, 0.14), Leg("call", 25_200, -1, 70.0, 0.13)], "debit")
    assert st.net_premium == pytest.approx(80.0)
    S = np.array([24_000, 25_000, 25_080, 25_200, 27_000])
    assert st.payoff(S).tolist() == pytest.approx([-80, -80, 0, 120, 120])


def test_iron_condor_is_credit_with_capped_loss():
    legs = [Leg("put", 24_600, +1, 20, 0.16), Leg("put", 24_800, -1, 45, 0.15),
            Leg("call", 25_200, -1, 40, 0.13), Leg("call", 25_400, +1, 15, 0.13)]
    st = Strategy("Iron condor", "neutral", legs, "credit")
    assert st.net_premium == pytest.approx(-50.0)
    S = np.linspace(23_000, 27_000, 801)
    pay = st.payoff(S)
    assert pay.max() == pytest.approx(50.0)
    assert pay.min() == pytest.approx(-150.0)


def test_strategy_value_converges_to_payoff_at_expiry():
    st = Strategy("Long straddle", "long_vol",
                  [Leg("call", 25_000, 1, 200, 0.15), Leg("put", 25_000, 1, 190, 0.15)], "debit")
    S = np.array([24_500.0, 25_000.0, 25_600.0])
    v = st.value(S, 0.0, 0.06, 0.0)
    assert (v - st.net_premium) == pytest.approx(st.payoff(S), abs=1e-6)


# ── Chains ──────────────────────────────────────────────────────────────────

def test_model_chain_satisfies_put_call_parity():
    T = 5 / 365
    ch = model_chain(25_037.0, 0.14, T, MKT)
    t = ch.table
    lhs = t["ce_ltp"] - t["pe_ltp"]
    rhs = 25_037.0 * math.exp(-MKT.dividend_yield * T) - t["strike"] * math.exp(-MKT.risk_free_rate * T)
    assert np.allclose(lhs, rhs, atol=1e-6)
    assert ch.is_model and not ch.has_oi
    assert (t["strike"] % 50 == 0).all()


def test_max_pain_and_pcr_from_open_interest():
    strikes = np.arange(24_500, 25_550, 50)
    t = pd.DataFrame({c: np.nan for c in CHAIN_COLUMNS}, index=range(len(strikes)))
    t["strike"] = strikes
    # calls heavily written above 25,000, puts below: max pain should sit at 25,000
    t["ce_oi"] = np.where(strikes >= 25_000, 1_000_000 * np.exp(-(strikes - 25_000) / 300), 10_000)
    t["pe_oi"] = np.where(strikes <= 25_000, 1_000_000 * np.exp(-(25_000 - strikes) / 300), 10_000)
    t["ce_volume"] = t["pe_volume"] = 1.0
    t["ce_ltp"] = t["pe_ltp"] = 10.0
    t["ce_iv"] = t["pe_iv"] = 14.0
    ch = OptionChain(table=t, expiry=dt.date(2026, 12, 22), underlying=25_010, source="test")
    a = chain_analytics(ch, 25_010, 4 / 365, MKT)
    assert a["max_pain"] == 25_000
    assert a["pcr_oi"] == pytest.approx(1.0, rel=1e-9)
    assert a["atm_strike"] == 25_000


def test_parse_normalised_chain_csv():
    csv = "strike,ce_ltp,pe_ltp,ce_oi,pe_oi\n25000,120,110,5000,6000\n25050,95,135,4000,3000\n"
    ch = parse_option_chain_csv(csv, underlying=25_020)
    assert list(ch.table["strike"]) == [25_000, 25_050]
    assert ch.table["pe_oi"].sum() == 9000
    assert not ch.is_model


# ── Sizing ──────────────────────────────────────────────────────────────────

def _metrics(risk_pts, mean_pnl, sd=40.0, n=20_000, seed=0):
    rng = np.random.default_rng(seed)
    return {"risk_pts": risk_pts, "pnl_samples": rng.normal(mean_pnl, sd, n)}


def test_sizing_refuses_when_one_lot_exceeds_budget():
    out = size_position(_metrics(150, 10), RiskConfig(capital=500_000, risk_per_trade_pct=1.0), MKT)
    assert out["lots"] == 0
    assert out["risk_per_lot_rupees"] == pytest.approx(150 * 65)
    assert out["capital_needed_for_one_lot"] == pytest.approx(150 * 65 / 0.01)
    assert "Do not size up" in out["note"]


def test_sizing_respects_budget_kelly_and_max_lots():
    risk = RiskConfig(capital=5_000_000, risk_per_trade_pct=1.0, max_lots=3)
    out = size_position(_metrics(100, 30), risk, MKT)
    assert 0 < out["lots"] <= 3
    assert out["lots"] <= out["lots_by_risk_budget"] and out["lots"] <= out["lots_by_kelly"]
    assert out["max_loss_rupees"] <= risk.capital * risk.risk_per_trade_pct / 100


def test_sizing_gives_zero_for_negative_edge():
    out = size_position(_metrics(100, -5), RiskConfig(capital=5_000_000), MKT)
    assert out["lots"] == 0 and out["lots_by_kelly"] == 0
    assert "edge is too small" in out["note"]


# ── Calendar ────────────────────────────────────────────────────────────────

def test_weekly_expiry_is_tuesday_and_shifts_for_holidays():
    cal = TradingCalendar(MKT)
    ex = cal.weekly_expiries(dt.date(2026, 12, 16), count=3)
    assert ex[0] == dt.date(2026, 12, 22)
    assert all(e.weekday() == 1 for e in ex[:1])
    # 2026-12-29 is a Tuesday; declare it a holiday and the expiry moves to Monday the 28th
    cal_h = TradingCalendar(MarketConventions(weekly_expiry_weekday=1, extra_holidays=("2026-12-29",)))
    assert dt.date(2026, 12, 28) in cal_h.weekly_expiries(dt.date(2026, 12, 23), count=2)


def test_fixed_holidays_and_trading_day_navigation():
    cal = TradingCalendar(MKT)
    assert "12-25" in FIXED_DATE_HOLIDAYS
    assert not cal.is_trading_day(dt.date(2026, 12, 25))           # Christmas, a Friday
    assert cal.next_trading_day(dt.date(2026, 12, 24)) == dt.date(2026, 12, 28)
    assert cal.prev_trading_day(dt.date(2026, 12, 28)) == dt.date(2026, 12, 24)
    assert cal.monthly_expiry(2026, 12) == dt.date(2026, 12, 29)


def test_session_phase_and_fraction_remaining():
    cal = TradingCalendar(MKT)
    d = dt.date(2026, 12, 16)
    assert cal.phase(dt.datetime.combine(d, dt.time(8, 30), IST)) == "pre_open"
    assert cal.phase(dt.datetime.combine(d, dt.time(12, 0), IST)) == "live"
    assert cal.phase(dt.datetime.combine(d, dt.time(16, 0), IST)) == "post_close"
    f = cal.fraction_remaining(dt.datetime.combine(d, dt.time(12, 22, 30), IST))
    assert f == pytest.approx(0.5, abs=0.01)


def test_parse_nse_layout_chain_csv():
    csv = (",CALLS,,,,,,,,,,PUTS,\n"
           "OI,CHNG IN OI,VOLUME,IV,LTP,CHNG,BID QTY,BID,ASK,ASK QTY,STRIKE,BID QTY,BID,ASK,ASK QTY,CHNG,LTP,IV,"
           "VOLUME,CHNG IN OI,OI\n"
           '"1,200","100","5,000",14.2,120.5,-3,75,120,121,150,"25,000.00",75,110,111,150,4,110.5,15.1,"6,000",'
           '"200","2,400"\n')
    ch = parse_option_chain_csv(csv, underlying=25_010)
    row = ch.table.iloc[0]
    assert (row["strike"], row["ce_oi"], row["pe_oi"], row["ce_ltp"], row["pe_iv"]) == (25_000, 1200, 2400, 120.5, 15.1)

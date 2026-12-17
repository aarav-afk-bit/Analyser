"""Put-call-parity forward and the no-arbitrage quote filter."""
import math

import numpy as np
import pandas as pd

from nifty_engine.config import MarketConventions
from nifty_engine.data import CHAIN_COLUMNS, OptionChain
from nifty_engine.options import (arbitrage_filter, carry, chain_analytics, fill_chain_iv, fit_smile, model_iv,
                                  parity_forward)
from nifty_engine.quant.black_scholes import bs_price

MKT = MarketConventions()          # configured dividend yield 1.2%
SPOT, T = 24_000.0, 5 / 252
TRUE_Q = 0.045                     # the market prices a different carry (e.g. a dividend inside the expiry)


def _chain(half_spread=1.0, true_q=TRUE_Q, atm=0.13, skew=-0.18, curv=0.06):
    r = MKT.risk_free_rate
    F = SPOT * math.exp((r - true_q) * T)
    strikes = 24_000 + 50 * np.arange(-20, 21)
    iv = model_iv(strikes, F, atm, T, skew, curv)
    tbl = pd.DataFrame({c: np.nan for c in CHAIN_COLUMNS}, index=range(len(strikes)))
    tbl["strike"] = strikes
    for side, kind in (("ce", "call"), ("pe", "put")):
        p = bs_price(SPOT, strikes, T, r, iv, true_q, kind)
        tbl[f"{side}_bid"] = np.maximum(p - half_spread, 0.05)
        tbl[f"{side}_ask"] = p + half_spread
        tbl[f"{side}_ltp"] = p
        tbl[f"{side}_oi"] = 1000.0
        tbl[f"{side}_volume"] = 100.0
    return OptionChain(table=tbl, source="csv"), F, iv


def test_parity_forward_recovers_the_market_forward():
    ch, F, _ = _chain()
    pf = parity_forward(ch, SPOT, T, MKT)
    assert pf is not None and pf["from"] == "two-sided quotes"
    assert abs(pf["forward"] - F) < 0.5
    configured = SPOT * math.exp((MKT.risk_free_rate - MKT.dividend_yield) * T)
    assert abs(configured - F) > 10            # the configured carry would be off by more than 10 points


def test_calls_and_puts_agree_on_the_parity_forward():
    ch, F, iv = _chain()
    fill_chain_iv(ch, SPOT, T, MKT)
    t = ch.table
    near = (t["strike"] - F).abs() <= 300
    assert np.nanmax(np.abs(t.loc[near, "ce_iv"] - t.loc[near, "pe_iv"])) < 0.25       # vol points
    assert np.nanmax(np.abs(t.loc[near, "ce_iv"] / 100 - iv[near.to_numpy()])) < 0.003
    sm = fit_smile(ch, SPOT, T, MKT)
    assert abs(sm["atm_iv"] - 0.13) < 0.003 and abs(sm["skew"] + 0.18) < 0.03
    assert abs(sm["forward"] - F) < 0.5
    info = chain_analytics(ch, SPOT, T, MKT)
    assert abs(info["forward_basis_pts"] - (F - SPOT)) < 0.5
    assert any("put-call parity" in n for n in ch.notes)


def test_without_parity_the_basis_shows_up_as_call_put_disagreement():
    ch, F, _ = _chain()
    ch.table["ce_iv"] = np.nan
    # the old behaviour: IVs on the configured carry
    from nifty_engine.quant.black_scholes import implied_vol
    t = ch.table
    i = int((t["strike"] - 24_000).abs().idxmin())
    c = implied_vol(float((t.at[i, "ce_bid"] + t.at[i, "ce_ask"]) / 2), SPOT, 24_000, T, MKT.risk_free_rate,
                    MKT.dividend_yield, "call")
    p = implied_vol(float((t.at[i, "pe_bid"] + t.at[i, "pe_ask"]) / 2), SPOT, 24_000, T, MKT.risk_free_rate,
                    MKT.dividend_yield, "put")
    assert abs(c - p) * 100 > 1.0                 # more than a vol point apart at the money


def test_filter_drops_impossible_and_unusable_quotes():
    ch, F, _ = _chain()
    t = ch.table
    k = lambda s: int(t.index[t["strike"] == s][0])
    df = math.exp(-MKT.risk_free_rate * T)
    # a deep in-the-money call quoted below intrinsic value
    i1 = k(23_200)
    t.loc[i1, ["ce_bid", "ce_ask"]] = df * (F - 23_200) - 30, df * (F - 23_200) - 20
    # an out-of-the-money put with a useless spread
    i2 = k(23_500)
    mid = (t.at[i2, "pe_bid"] + t.at[i2, "pe_ask"]) / 2
    t.loc[i2, ["pe_bid", "pe_ask"]] = mid * 0.4, mid * 1.6
    # an illiquid call dearer than the strike below it
    i3 = k(24_600)
    t.loc[i3, ["ce_bid", "ce_ask"]] = t.at[k(24_550), "ce_ask"] + 5, t.at[k(24_550), "ce_ask"] + 7
    t.loc[i3, ["ce_oi", "ce_volume"]] = 1.0, 0.0
    fill_chain_iv(ch, SPOT, T, MKT)
    t = ch.table
    assert t.at[i1, "ce_bad"] and np.isnan(t.at[i1, "ce_iv"])
    assert t.at[i2, "pe_bad"] and np.isnan(t.at[i2, "pe_iv"])
    assert t.at[i3, "ce_bad"] and np.isnan(t.at[i3, "ce_iv"])
    assert not t.at[k(24_550), "ce_bad"]                     # the liquid neighbour is kept
    assert int(t["ce_bad"].sum() + t["pe_bad"].sum()) == 3
    assert any("Ignored 3 quote" in n for n in ch.notes)


def test_clean_chain_flags_nothing_and_model_chain_is_untouched():
    ch, _, _ = _chain()
    assert arbitrage_filter(ch, SPOT, T, MKT) == {}
    ch2, _, _ = _chain()
    ch2.is_model = True
    fill_chain_iv(ch2, SPOT, T, MKT)
    assert ch2.forward is None
    F2, q2 = carry(ch2, SPOT, T, MKT)
    assert q2 == MKT.dividend_yield


def test_last_prices_only_still_give_a_forward():
    ch, F, _ = _chain()
    ch.table[["ce_bid", "ce_ask", "pe_bid", "pe_ask"]] = np.nan
    pf = parity_forward(ch, SPOT, T, MKT)
    assert pf["from"] == "last prices" and abs(pf["forward"] - F) < 0.5

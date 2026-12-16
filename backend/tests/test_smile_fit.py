"""Smile fit on a supplied option chain."""
import math

import numpy as np
import pandas as pd

from nifty_engine.config import MarketConventions
from nifty_engine.data import CHAIN_COLUMNS, OptionChain
from nifty_engine.options import _price, chain_analytics, fill_chain_iv, fit_smile, model_chain, model_iv
from nifty_engine.quant.black_scholes import bs_price

MKT = MarketConventions()
SPOT, T = 24_000.0, 5 / 252


def _quoted_chain(atm=0.13, skew=-0.18, curv=0.06, drop=(), noise=0.0, seed=0):
    rng = np.random.default_rng(seed)
    F = SPOT * math.exp((MKT.risk_free_rate - MKT.dividend_yield) * T)
    strikes = 24_000 + 50 * np.arange(-24, 25)
    iv = model_iv(strikes, F, atm, T, skew, curv) + noise * rng.standard_normal(len(strikes))
    tbl = pd.DataFrame({c: np.nan for c in CHAIN_COLUMNS}, index=range(len(strikes)))
    tbl["strike"] = strikes
    tbl["ce_ltp"] = bs_price(SPOT, strikes, T, MKT.risk_free_rate, iv, MKT.dividend_yield, "call")
    tbl["pe_ltp"] = bs_price(SPOT, strikes, T, MKT.risk_free_rate, iv, MKT.dividend_yield, "put")
    tbl = tbl[~tbl["strike"].isin(drop)].reset_index(drop=True)
    ch = OptionChain(table=tbl, source="csv")
    fill_chain_iv(ch, SPOT, T, MKT)
    return ch, F


def test_recovers_known_smile():
    ch, _ = _quoted_chain()
    sm = fit_smile(ch, SPOT, T, MKT)
    assert sm is not None
    assert abs(sm["atm_iv"] - 0.13) < 0.003
    assert abs(sm["skew"] + 0.18) < 0.02 and abs(sm["curvature"] - 0.06) < 0.015
    assert sm["iv_down_1sd"] > sm["atm_iv"] > 0 and sm["rmse_vol_pts"] < 0.2


def test_robust_to_quote_noise():
    ch, _ = _quoted_chain(noise=0.004, seed=3)
    sm = fit_smile(ch, SPOT, T, MKT)
    assert abs(sm["atm_iv"] - 0.13) < 0.006 and sm["skew"] < -0.1


def test_missing_strike_priced_off_fitted_smile():
    K = 23_300.0                                        # a put wing strike with no quote
    ch, F = _quoted_chain(skew=-0.30, curv=0.08, drop=(K,))
    true_iv = float(model_iv(K, F, 0.13, T, -0.30, 0.08))
    _, iv_default = _price(ch, K, "put", SPOT, T, MKT, 0.13)    # before the fit: textbook skew
    ch.smile = fit_smile(ch, SPOT, T, MKT)
    p, iv_fit = _price(ch, K, "put", SPOT, T, MKT, 0.13)
    assert abs(iv_fit - true_iv) < 0.004
    assert abs(iv_fit - true_iv) < abs(iv_default - true_iv)
    assert p > 0
    assert "smile" in chain_analytics(ch, SPOT, T, MKT)


def test_no_fit_for_model_chain_or_thin_chain():
    assert fit_smile(model_chain(SPOT, 0.13, T, MKT), SPOT, T, MKT) is None
    ch, _ = _quoted_chain()
    ch.table = ch.table.iloc[22:26].reset_index(drop=True)     # four strikes only
    assert fit_smile(ch, SPOT, T, MKT) is None

"""Unquoted strikes are priced on the SVI fit, which extrapolates into the wings better than the
quadratic smile (backtest/overfitting/NEW_ENGINES_AUDIT.md, section 3)."""

import math

import numpy as np
import pandas as pd

from nifty_engine.config import MarketConventions
from nifty_engine.data import CHAIN_COLUMNS, OptionChain
from nifty_engine.options import fill_chain_iv, fit_smile, smile_iv
from nifty_engine.quant.black_scholes import bs_price, implied_vol
from nifty_engine.risk_neutral import fit_svi_chain

S, T = 25000.0, 7 / 365
W = np.array([0.72, 0.22, 0.06])                    # calm, nervous, crash: a smile neither model nests
VOLS = np.array([0.11, 0.19, 0.38])
FWD = S * np.exp(np.array([0.002, -0.006, -0.05]))
FWD *= S / float(W @ FWD)


def true_call(K):
    return sum(w * bs_price(f, K, T, 0.0, v) for w, f, v in zip(W, FWD, VOLS))


def true_iv(K):
    c = true_call(K)
    return np.array([implied_vol(c_ if k >= S else c_ - S + k, S, k, T, 0.0, 0.0, "call" if k >= S else "put")
                     for c_, k in zip(np.atleast_1d(c), np.atleast_1d(K))])


def quoted_chain(lo=24200, hi=25700):
    K = np.arange(lo, hi + 1, 50.0)
    c = true_call(K)
    p = c - S + K
    t = pd.DataFrame({col: np.nan for col in CHAIN_COLUMNS}, index=range(len(K)))
    t["strike"] = K
    for side, px in (("ce", c), ("pe", p)):
        t[f"{side}_bid"], t[f"{side}_ask"] = np.round(px - 0.5, 2), np.round(px + 0.5, 2)
        t[f"{side}_ltp"] = np.round(px, 2)
    return OptionChain(table=t, source="csv", underlying=S)


def test_svi_prices_unquoted_wings_closer_to_truth():
    mkt = MarketConventions(risk_free_rate=0.0, dividend_yield=0.0)
    chain = quoted_chain()
    fill_chain_iv(chain, S, T, mkt)
    chain.smile = fit_smile(chain, S, T, mkt)
    fit = fit_svi_chain(chain, S, T, mkt)
    assert chain.smile is not None and fit is not None and fit["butterfly"]["arbitrage_free"]
    wings = np.concatenate([np.arange(23400, 24150, 50.0), np.arange(25750, 26100, 50.0)])
    F = chain.forward or S
    quad = smile_iv(chain, wings, F, chain.smile["atm_iv"], T)
    chain.svi = fit
    sv = smile_iv(chain, wings, F, chain.smile["atm_iv"], T)
    truth = true_iv(wings)
    ok = np.isfinite(truth)
    err_q = np.sqrt(np.mean((quad[ok] - truth[ok]) ** 2))
    err_s = np.sqrt(np.mean((sv[ok] - truth[ok]) ** 2))
    assert err_s < err_q
    assert err_s < 0.01                               # within a vol point beyond the quoted range


def test_smile_iv_falls_back_without_svi():
    mkt = MarketConventions(risk_free_rate=0.0, dividend_yield=0.0)
    chain = quoted_chain()
    fill_chain_iv(chain, S, T, mkt)
    chain.smile = fit_smile(chain, S, T, mkt)
    assert chain.svi is None
    v = smile_iv(chain, np.array([24000.0, 26000.0]), S, 0.12, T)
    assert np.all(np.isfinite(v)) and np.all(v > 0.03)
    chain.smile = None
    v2 = smile_iv(chain, np.array([24000.0]), S, 0.12, T)
    assert math.isfinite(float(v2[0]))

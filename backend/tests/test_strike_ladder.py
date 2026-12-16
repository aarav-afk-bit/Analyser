"""Strike ladder: exact Brownian-bridge extremes and risk-neutral strike probabilities."""
import math

import numpy as np
from scipy.stats import norm

from nifty_engine.config import MarketConventions
from nifty_engine.options import market_prob_above, model_chain, strike_ladder
from nifty_engine.quant.monte_carlo import bridge_extremes, path_extremes

MKT = MarketConventions()


def test_bridge_max_matches_closed_form():
    rng = np.random.default_rng(0)
    n, sig, b, c = 200_000, 0.01, 0.004, 0.012
    a = np.zeros(n)
    hi, lo = bridge_extremes(a, np.full(n, b), sig, rng)
    # P(max of a bridge 0 -> b exceeds c) = exp(-2 c (c - b) / sigma^2)
    assert abs((hi > c).mean() - math.exp(-2 * c * (c - b) / sig ** 2)) < 0.005
    assert (hi >= np.maximum(a, b)).all() and (lo <= np.minimum(a, b)).all()


def test_market_probability_equals_n_d2_for_flat_vol():
    spot, T, iv = 24_000.0, 10 / 252, 0.14
    ch = model_chain(spot, iv, T, MKT)
    ch.table["ce_iv"] = ch.table["pe_iv"] = 100 * iv            # flat smile
    K = np.array([23_500.0, 24_000.0, 24_600.0])
    p = market_prob_above(ch, K, spot, T, MKT, iv)
    F = spot * math.exp((MKT.risk_free_rate - MKT.dividend_yield) * T)
    d2 = (np.log(F / K) - 0.5 * iv ** 2 * T) / (iv * math.sqrt(T))
    assert np.allclose(p, norm.cdf(d2), atol=0.003)


def test_skewed_probability_matches_breeden_litzenberger_identity():
    """With a smile, P(S_T > K) = N(d2(σ_K)) − e^{rT}·vega(σ_K)·∂σ/∂K (σ' < 0 for a put skew)."""
    from nifty_engine.options import model_iv
    from nifty_engine.quant.black_scholes import bs_greeks

    spot, T, atm = 24_000.0, 10 / 252, 0.14
    ch = model_chain(spot, atm, T, MKT)                          # stylised put skew
    r, q = MKT.risk_free_rate, MKT.dividend_yield
    F = spot * math.exp((r - q) * T)
    K = np.array([23_400.0, 23_800.0, 24_200.0, 24_700.0])
    p = market_prob_above(ch, K, spot, T, MKT, atm)
    assert np.all(np.diff(p) < 0) and np.all((p > 0) & (p < 1))
    sig = model_iv(K, F, atm, T)
    dsig = (model_iv(K + 25, F, atm, T) - model_iv(K - 25, F, atm, T)) / 50
    d2 = (np.log(F / K) - 0.5 * sig ** 2 * T) / (sig * math.sqrt(T))
    vega = bs_greeks(spot, K, T, r, sig, q, "call")["vega"] * 100   # per unit vol
    expected = norm.cdf(d2) - math.exp(r * T) * vega * dsig
    assert np.allclose(p, expected, atol=0.01)


def test_ladder_agrees_with_market_when_engine_uses_the_same_lognormal():
    rng = np.random.default_rng(1)
    spot, iv, days = 24_000.0, 0.14, 5
    T = days / 252
    ch = model_chain(spot, iv, T, MKT)
    ch.table["ce_iv"] = ch.table["pe_iv"] = 100 * iv
    n = 100_000
    sd = iv / math.sqrt(252)
    drift = (MKT.risk_free_rate - MKT.dividend_yield) / 252 - 0.5 * sd ** 2
    steps = np.exp(drift + sd * rng.standard_normal((n, days)))
    paths = spot * np.cumprod(steps, axis=1)
    sess = [{"high": np.maximum(spot, paths[:, 0]), "low": np.minimum(spot, paths[:, 0])}]
    hi, lo = path_extremes(sess, paths, np.full(days, sd), days)
    rows = strike_ladder(ch, spot, T, MKT, iv, paths[:, -1], hi, lo, move_sigma=spot * iv * math.sqrt(T))
    assert len(rows) == 11
    assert max(abs(r["edge_pp"]) for r in rows) < 1.5
    far = rows[-1]                                               # furthest strike above spot
    assert far["p_touch_engine"] >= far["p_above_engine"]
    assert abs(far["p_touch_engine"] - far["p_touch_market_approx"]) < 0.05

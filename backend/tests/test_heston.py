"""Heston stochastic-volatility engine: COS pricing accuracy, calibration, desk integration."""
import math

import numpy as np
import pandas as pd
import pytest

from nifty_engine.config import MarketConventions
from nifty_engine.data import CHAIN_COLUMNS, OptionChain
from nifty_engine.options import fill_chain_iv, fit_heston
from nifty_engine.quant.black_scholes import bs_price
from nifty_engine.quant import heston
from nifty_engine.quant.heston import HestonParams, calibrate, char_fn, density, price, prob_above


def test_reference_price_fang_oosterlee():
    # Fang & Oosterlee (2008), Heston test case: reference call value 5.785155450
    p = HestonParams(v0=0.0175, kappa=1.5768, theta=0.0398, sigma=0.5751, rho=-0.5711)
    assert abs(price(100, 100, 1.0, p, 0.0, 0.0, "call")[0] - 5.785155450) < 2e-6


def test_black_scholes_limit_and_parity():
    p = HestonParams(0.04, 2.0, 0.04, 1e-3, 0.0)                 # (almost) constant 20% vol
    K = np.array([80.0, 100.0, 120.0])
    np.testing.assert_allclose(price(100, K, 0.5, p, 0.05, 0.01), bs_price(100, K, 0.5, 0.05, 0.2, 0.01, "call"),
                               atol=1e-4)
    q = HestonParams(0.02, 3.0, 0.03, 0.9, -0.7)
    c, pu = price(100, K, 0.25, q, 0.05, 0.01, "call"), price(100, K, 0.25, q, 0.05, 0.01, "put")
    np.testing.assert_allclose(c - pu, 100 * math.exp(-0.01 * 0.25) - K * math.exp(-0.05 * 0.25), atol=1e-8)


def test_characteristic_function_basics():
    p = HestonParams(0.02, 3.0, 0.03, 0.9, -0.7)
    assert abs(char_fn(np.array([0.0]), 0.1, p)[0] - 1) < 1e-12
    # E[S_T/S_0] = e^{(r-q)T}: the characteristic function at u = -i
    assert abs(char_fn(np.array([-1j]), 0.5, p, 0.06, 0.01)[0].real - math.exp(0.05 * 0.5)) < 1e-10


def test_matches_monte_carlo_on_a_short_expiry():
    pn = HestonParams(0.018, 4.0, 0.025, 1.2, -0.7)
    S, T, r, q = 24_000.0, 5 / 252, 0.065, 0.012
    rng = np.random.default_rng(0)
    n, steps = 200_000, 60
    dt = T / steps
    x, v = np.zeros(n), np.full(n, pn.v0)
    for _ in range(steps):
        z1 = rng.standard_normal(n)
        z2 = pn.rho * z1 + math.sqrt(1 - pn.rho ** 2) * rng.standard_normal(n)
        vp = np.maximum(v, 0)
        x += (r - q - 0.5 * vp) * dt + np.sqrt(vp * dt) * z1
        v = v + pn.kappa * (pn.theta - vp) * dt + pn.sigma * np.sqrt(vp * dt) * z2
    ST = S * np.exp(x)
    K = np.array([23_400.0, 24_000.0, 24_600.0])
    mc = math.exp(-r * T) * np.maximum(K[None, :] - ST[:, None], 0).mean(0)
    np.testing.assert_allclose(price(S, K, T, pn, r, q, "put"), mc, rtol=0.02, atol=1.0)
    np.testing.assert_allclose(prob_above(S, K, T, pn, r, q), (ST[:, None] > K).mean(0), atol=0.005)
    xs, f = density(S, T, pn, r, q)
    assert abs(np.trapezoid(f, xs) - 1) < 0.005
    assert np.trapezoid(f[xs < S * 0.97], xs[xs < S * 0.97]) > np.trapezoid(f[xs > S * 1.03], xs[xs > S * 1.03])  # left skew


def _heston_chain(p, S=24_000.0, T=6 / 252, mkt=MarketConventions()):
    K = 24_000 + 50 * np.arange(-24, 25)
    tbl = pd.DataFrame({c: np.nan for c in CHAIN_COLUMNS}, index=range(len(K)))
    tbl["strike"] = K
    tbl["ce_ltp"] = price(S, K, T, p, mkt.risk_free_rate, mkt.dividend_yield, "call")
    tbl["pe_ltp"] = price(S, K, T, p, mkt.risk_free_rate, mkt.dividend_yield, "put")
    ch = OptionChain(table=tbl, source="csv")
    fill_chain_iv(ch, S, T, mkt)
    return ch, S, T, mkt


def test_calibration_recovers_parameters_from_a_heston_chain():
    true = HestonParams(0.02, 5.0, 0.028, 1.4, -0.72)
    ch, S, T, mkt = _heston_chain(true)
    fit = fit_heston(ch, S, T, mkt)
    assert fit is not None and fit["rmse_vol_pts"] < 0.05
    assert abs(fit["v0"] - true.v0) < 0.002 and abs(fit["rho"] - true.rho) < 0.08 and abs(fit["sigma"] - true.sigma) < 0.3
    assert "Heston fit" in fit["read"]


def test_calibrate_rejects_too_few_quotes_and_model_chains():
    assert calibrate(24_000, [24_000, 24_100], 0.02, [100, 60], [0.12, 0.12], "call") is None
    ch, S, T, mkt = _heston_chain(HestonParams(0.02, 5.0, 0.028, 1.4, -0.72))
    ch.is_model = True
    assert fit_heston(ch, S, T, mkt) is None


def test_expected_average_variance_and_bound_flags():
    p = heston.HestonParams(v0=0.01, kappa=4.0, theta=0.04, sigma=0.5, rho=-0.7)
    assert heston.expected_avg_variance(p, 1e-9) == pytest.approx(0.01)
    assert heston.expected_avg_variance(p, 50.0) == pytest.approx(0.04, rel=0.02)
    # Monte Carlo of the variance process: E[∫v dt]/T
    rng = np.random.default_rng(0)
    T, n, m = 0.5, 250, 20_000
    dt = T / n
    v = np.full(m, p.v0)
    acc = np.zeros(m)
    for _ in range(n):
        acc += v * dt
        v = np.abs(v + p.kappa * (p.theta - v) * dt + p.sigma * np.sqrt(v * dt) * rng.standard_normal(m))
    assert heston.expected_avg_variance(p, T) == pytest.approx(acc.mean() / T, rel=0.02)

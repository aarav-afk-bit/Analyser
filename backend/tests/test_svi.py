import math

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from nifty_engine.config import MarketConventions
from nifty_engine.data import CHAIN_COLUMNS, OptionChain
from nifty_engine.options import fill_chain_iv, model_chain
from nifty_engine.quant import svi
from nifty_engine.quant.black_scholes import bs_price
from nifty_engine.risk_neutral import compare, fit_svi_chain, risk_neutral_view

MKT = MarketConventions()
# Gatheral & Jacquier (2014)-style arbitrage-free smile, scaled to T = 0.25
GJ = svi.SVIParams(a=0.01, b=0.1, rho=-0.4, m=0.0, s=0.1)
# Axel Vogt's example: a valid-looking raw SVI with butterfly arbitrage (T = 1)
VOGT = svi.SVIParams(a=-0.0410, b=0.1331, rho=0.3060, m=0.3586, s=0.4153)


def test_flat_smile_is_lognormal():
    T, sig, F = 7 / 252, 0.14, 24_000.0
    p = svi.SVIParams(a=sig * sig * T, b=0.0, rho=0.0, m=0.0, s=0.1)
    K = np.array([23_000, 23_800, 24_000, 24_400, 25_000.0])
    k = np.log(K / F)
    sw = sig * math.sqrt(T)
    d2 = -k / sw - sw / 2
    assert np.allclose(svi.prob_above(K, F, p), norm.cdf(d2), atol=1e-12)
    dens = svi.density_k(k, p)
    assert np.allclose(dens, norm.pdf(k, loc=-sw * sw / 2, scale=sw), rtol=1e-10)


def test_arbitrage_free_density_is_a_martingale_density():
    F, T = 24_000.0, 0.25
    chk = svi.butterfly_check(GJ)
    assert chk["arbitrage_free"] and chk["min_g"] > 0
    d = svi.rn_distribution(F, T, GJ)
    assert d["mass"] == pytest.approx(1.0, abs=1e-6)
    assert d["mean_over_forward"] == pytest.approx(1.0, abs=1e-6)        # E[S_T] = F
    assert d["skew_log"] < 0                                              # negative ρ → left skew
    # P(S_T > K) in closed form equals −∂C/∂K from Black–Scholes prices on the SVI smile
    K = np.array([20_000, 22_500, 24_000, 25_500, 28_000.0])

    def call(x):
        return bs_price(F, x, T, 0.0, svi.implied_vol(np.log(x / F), T, GJ), 0.0, "call")

    numeric = -(call(K + 1.0) - call(K - 1.0)) / 2.0
    assert np.allclose(svi.prob_above(K, F, GJ), numeric, atol=1e-6)
    # quantile inverts the CDF
    med = svi.quantile(d, F, 0.5)
    assert float(svi.prob_above(med, F, GJ)) == pytest.approx(0.5, abs=2e-3)


def test_detects_and_repairs_butterfly_arbitrage():
    chk = svi.butterfly_check(VOGT)
    assert not chk["arbitrage_free"] and chk["min_g"] < 0
    k = np.linspace(-1, 1, 25)
    fit = svi.calibrate(k, svi.implied_vol(k, 1.0, VOGT), 1.0)
    assert fit["repaired"]
    assert fit["butterfly"]["arbitrage_free"]
    assert fit["rmse_vol_pts"] < 1.0                                       # close to the quotes, arbitrage removed


def test_calibration_recovers_parameters_and_respects_lee_bound():
    T = 7 / 252
    true = svi.SVIParams(a=0.0006, b=0.02, rho=-0.6, m=0.01, s=0.03)
    k = np.linspace(-0.08, 0.05, 30)
    fit = svi.calibrate(k, svi.implied_vol(k, T, true), T)
    p = fit["params"]
    for name in ("a", "b", "rho", "m", "s"):
        assert getattr(p, name) == pytest.approx(getattr(true, name), rel=1e-3, abs=1e-6)
    assert fit["rmse_vol_pts"] < 1e-4 and not fit["repaired"]
    # wings far steeper than Lee allows: the fit caps the slopes at 2
    steep = svi.SVIParams(a=0.001, b=3.0, rho=-0.5, m=0.0, s=0.05)
    k = np.linspace(-0.3, 0.3, 25)
    fit = svi.calibrate(k, svi.implied_vol(k, 0.1, steep), 0.1)
    q = fit["params"]
    assert q.b * (1 + abs(q.rho)) <= svi.LEE_SLOPE + 1e-6
    assert svi.calibrate(k[:4], np.full(4, 0.2), 0.1) is None


def _svi_chain(spot, T, true):
    F = spot * math.exp((MKT.risk_free_rate - MKT.dividend_yield) * T)
    K = round(spot / 50) * 50 + 50 * np.arange(-30, 31)
    iv = svi.implied_vol(np.log(K / F), T, true)
    t = pd.DataFrame({c: np.nan for c in CHAIN_COLUMNS}, index=range(len(K)))
    t["strike"] = K
    t["ce_ltp"] = np.round(bs_price(spot, K, T, MKT.risk_free_rate, iv, MKT.dividend_yield, "call"), 2)
    t["pe_ltp"] = np.round(bs_price(spot, K, T, MKT.risk_free_rate, iv, MKT.dividend_yield, "put"), 2)
    return OptionChain(table=t, expiry=None, underlying=spot, source="test")


def test_chain_fit_and_comparison_with_engine():
    spot, T = 25_000.0, 5 / 252
    true = svi.SVIParams(a=0.0003, b=0.01, rho=-0.6, m=0.005, s=0.02)
    ch = _svi_chain(spot, T, true)
    fill_chain_iv(ch, spot, T, MKT)
    fit = fit_svi_chain(ch, spot, T, MKT)
    assert fit is not None and fit["rmse_vol_pts"] < 0.1 and fit["butterfly"]["arbitrage_free"]
    assert fit["params"].rho == pytest.approx(-0.6, abs=0.05)
    # an engine sample drawn from the same risk-neutral law lines up with it
    F = fit["forward"]
    d = svi.rn_distribution(F, T, fit["params"])
    u = np.random.default_rng(0).uniform(size=200_000)
    S_exp = F * np.exp(np.interp(u, d["cdf"], d["k"]))
    out = compare(fit, spot, T, S_exp)
    for q in out["quantiles"]:
        assert q["engine"] == pytest.approx(q["rn"], rel=2e-3)
    assert out["skew_engine"] == pytest.approx(out["skew_rn"], abs=0.1)
    t2 = out["tails"][1]
    assert t2["p_below_engine"] == pytest.approx(t2["p_below_rn"], abs=3e-3)
    assert sum(c["rn"] for c in out["curve"]) == pytest.approx(100, abs=1.0)
    assert "not by itself an edge" in out["read"]
    # model chains (no quotes) are skipped
    assert risk_neutral_view(model_chain(spot, 0.13, T, MKT), spot, T, MKT, S_exp) is None

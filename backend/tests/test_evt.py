"""Conditional EVT: GPD fit, tail VaR/ES, the VaR/ES backtests and the analyst's tail-risk block."""
import math

import numpy as np
import pytest
from scipy import stats

from nifty_engine.analyst import run_nifty_analysis
from nifty_engine.quant import evt


def test_gpd_recovers_shape_and_scale():
    xs, bs = [], []
    for seed in range(10):
        y = stats.genpareto.rvs(0.25, scale=0.6, size=400, random_state=np.random.default_rng(seed))
        g = evt.fit_gpd(y)
        xs.append(g["xi"]), bs.append(g["beta"])
    assert np.mean(xs) == pytest.approx(0.25, abs=0.05)
    assert np.mean(bs) == pytest.approx(0.6, rel=0.1)
    with pytest.raises(ValueError):
        evt.fit_gpd(np.ones(10))


def test_tail_var_es_match_a_known_fat_tailed_law():
    """Student-t(4) residuals, unit variance: GPD tail beyond the 10% quantile gives the true 1% and
    0.5% quantile and expected shortfall to within a few percent on average."""
    nu, scale = 4, 1 / math.sqrt(2)
    v, e = [], []
    for seed in range(20):
        z = stats.t.rvs(nu, size=2500, random_state=np.random.default_rng(seed)) * scale
        g = evt.gpd_tail(-z, [0.01, 0.005])
        v.append(g["var"]), e.append(g["es"])
    v, e = np.mean(v, axis=0), np.mean(e, axis=0)
    for j, p in enumerate((0.01, 0.005)):
        q = stats.t.ppf(p, nu)
        true_var = -q * scale
        true_es = stats.t.pdf(q, nu) / p * (nu + q * q) / (nu - 1) * scale
        assert v[j] == pytest.approx(true_var, rel=0.04)
        assert e[j] == pytest.approx(true_es, rel=0.05)
        assert e[j] > v[j]


def test_kupiec_and_christoffersen():
    rng = np.random.default_rng(0)
    good = rng.random(2500) < 0.01
    assert evt.kupiec(good, 0.01)["p_value"] > 0.05
    bad = rng.random(2500) < 0.025                       # 1% VaR breached 2.5% of the time
    assert evt.kupiec(bad, 0.01)["p_value"] < 0.001
    clustered = np.zeros(2500, dtype=bool)
    for s in range(100, 2500, 250):                      # right count, but in pairs
        clustered[s:s + 3] = True
    c = evt.christoffersen(clustered, 0.012)
    assert evt.kupiec(clustered, 0.012)["p_value"] > 0.05 and c["p_ind"] < 0.001 and c["clustered_violations"] == 20


def test_fz0_and_tick_loss_prefer_the_true_forecast():
    rng = np.random.default_rng(1)
    y = rng.standard_normal(200_000) * 0.01
    p = 0.025
    q = stats.norm.ppf(p) * 0.01
    es = -stats.norm.pdf(stats.norm.ppf(p)) / p * 0.01
    true_fz = evt.fz0_loss(y, np.full_like(y, q), np.full_like(y, es), p).mean()
    for k in (0.7, 1.4):
        assert evt.fz0_loss(y, np.full_like(y, k * q), np.full_like(y, k * es), p).mean() > true_fz
        assert evt.tick_loss(y, np.full_like(y, k * q), p).mean() > evt.tick_loss(y, np.full_like(y, q), p).mean()


def test_analyst_reports_tail_risk():
    out = run_nifty_analysis("synthetic", history=500, refit_every=60, mc_paths=2000)
    tr = out["data"]["volatility"]["tail_risk"]
    assert tr is not None and tr["n_residuals"] >= 250
    l1, l05 = tr["levels"]
    assert 0 < l1["var_down_pts"] < l1["es_down_pts"]
    assert l1["var_down_pts"] < l05["var_down_pts"]              # rarer → larger
    assert 0 < l1["var_up_pts"] < l1["es_up_pts"]
    assert tr["es_down_rupees_per_futures_lot"] > 0
    assert "Tail risk:" in out["report_text"]

"""Realized GARCH (log-linear): likelihood, parameter recovery, forecasts and engine wiring."""
import math

import numpy as np
import pytest

from nifty_engine.data import synthetic_market
from nifty_engine.forecaster import MetaConfig
from nifty_engine.models import ModelSuite, build_frame
from nifty_engine.quant.realized_garch import _log_h_path, filter_log_h, fit_realized_garch

TRUE = dict(mu=0.0003, beta=0.55, gamma=0.41, xi=-0.18, phi=1.0, tau1=-0.07, tau2=0.07, sigma_u=0.38)


def _simulate(n=3000, seed=0):
    p = TRUE
    rng = np.random.default_rng(seed)
    lvar = math.log(1e-4)
    omega = lvar * (1 - p["beta"] - p["phi"] * p["gamma"]) - p["gamma"] * p["xi"]
    lh, lx, r = np.empty(n), np.empty(n), np.empty(n)
    lh[0] = lvar
    for t in range(n):
        if t:
            lh[t] = omega + p["beta"] * lh[t - 1] + p["gamma"] * lx[t - 1]
        z = rng.standard_normal()
        r[t] = p["mu"] + math.exp(lh[t] / 2) * z
        lx[t] = p["xi"] + p["phi"] * lh[t] + p["tau1"] * z + p["tau2"] * (z * z - 1) + p["sigma_u"] * rng.standard_normal()
    return r, np.exp(lx), lh, omega


def test_filter_matches_recursion():
    rng = np.random.default_rng(1)
    lx = rng.normal(-9, 0.5, 200)
    path = _log_h_path(lx, -0.3, 0.6, 0.35, -9.2)
    ref = [-9.2]
    for t in range(1, 200):
        ref.append(-0.3 + 0.6 * ref[-1] + 0.35 * lx[t - 1])
    assert np.allclose(path, ref)


def test_recovers_parameters_and_variance_path():
    r, x, lh_true, omega = _simulate()
    m = fit_realized_garch(r, x)
    for k in ("beta", "gamma", "phi", "tau1", "tau2", "sigma_u"):
        assert getattr(m, k) == pytest.approx(TRUE[k], abs=0.06), k
    assert m.persistence == pytest.approx(TRUE["beta"] + TRUE["phi"] * TRUE["gamma"], abs=0.01)
    assert m.last_log_h == pytest.approx(lh_true[-1], abs=0.15)
    # a warm start lands on the same optimum
    m2 = fit_realized_garch(r, x, start=m)
    assert m2.loglik == pytest.approx(m.loglik, abs=1e-3)


def test_forecasts():
    r, x, _, _ = _simulate(seed=2)
    m = fit_realized_garch(r, x)
    v = m.forecast_var(60)
    assert v[0] == pytest.approx(math.exp(m.omega + m.beta * m.last_log_h + m.gamma * math.log(x[-1])))
    # the term structure heads to the unconditional level of log h (plus its log-normal spread)
    lh_inf = (m.omega + m.gamma * m.xi) / (1 - m.persistence)
    var_lx = m.tau1 ** 2 + 2 * m.tau2 ** 2 + m.sigma_u ** 2
    v_inf = math.exp(lh_inf + 0.5 * m.gamma ** 2 * var_lx / (1 - m.persistence ** 2))
    assert abs(math.log(v[-1] / v_inf)) < abs(math.log(v[0] / v_inf)) or abs(math.log(v[0] / v_inf)) < 0.05
    # filtering forward one known day reproduces the one-step forecast's log variance
    lh_next = filter_log_h(m, x[-1:], m.last_log_h)[0]
    assert math.exp(lh_next) == pytest.approx(v[0])
    with pytest.raises(ValueError):
        fit_realized_garch(r[:100], x[:100])


def test_engine_records_realized_garch_but_does_not_blend_it():
    md = synthetic_market(n_days=1200, seed=4)
    F, _ = build_frame(md)
    suite = ModelSuite(seed=0)
    end = len(F) - 1
    fm = suite.fit(F, end)
    assert fm.rgarch is not None and 0.5 < fm.rgarch.persistence < 1.0
    p = suite.predict(F, end, fm)
    assert p["sig_rgarch"] == pytest.approx(math.sqrt(fm.rgarch.forecast_var(1)[0]))
    assert 0.001 < p["sig_rgarch"] < 0.05
    assert "rgarch" not in MetaConfig().vol_candidates

"""Leverage-augmented HAR (LHAR): off by default, and it picks up an asymmetric volatility response."""
import types

import numpy as np
import pandas as pd

from nifty_engine.data import synthetic_market
from nifty_engine.models import ModelSuite, build_frame


def test_default_is_plain_har():
    assert ModelSuite().har_leverage is False
    F, _ = build_frame(synthetic_market(n_days=900, seed=2))
    assert ModelSuite._fit_har(F, 800)["leverage"] is False


def _asymmetric_frame(n=2500, seed=0):
    """Daily variance rises after down days only."""
    rng = np.random.default_rng(seed)
    r, rv = np.zeros(n), np.zeros(n)
    v = 1e-4
    for t in range(1, n):
        v = 2e-5 + 0.75 * v + 0.6 * min(r[t - 1], 0.0) ** 2
        r[t] = np.sqrt(v) * rng.standard_normal()
        rv[t] = v * np.exp(0.3 * rng.standard_normal())
    F = pd.DataFrame({"r": r, "rv": rv, "vix": np.nan}, index=pd.bdate_range("2010-01-01", periods=n))
    return F


def test_leverage_terms_are_used_and_help_when_falls_raise_vol():
    F = _asymmetric_frame()
    lh = ModelSuite._fit_har(F, 2000, leverage=True)
    h = ModelSuite._fit_har(F, 2000, leverage=False)
    assert len(lh["coef"]) == len(h["coef"]) + 3
    assert lh["coef"][4] < 0          # a negative return (r⁻ < 0) raises next-day log variance
    ql = {}
    for lev, fm in ((True, lh), (False, h)):
        s = np.array([ModelSuite.har_next(F, t, types.SimpleNamespace(har=fm)) for t in range(2000, 2499)])
        y = F["r"].to_numpy()[2001:2500]
        ql[lev] = np.mean(np.log(s ** 2) + y ** 2 / s ** 2)
    assert ql[True] < ql[False]

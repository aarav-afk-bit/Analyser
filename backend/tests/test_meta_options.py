"""Experimental meta-layer options: adaptive conformal bands and combination weights (off by default)."""
import numpy as np
import pandas as pd

from nifty_engine.forecaster import QNAMES, MetaConfig, meta_combine
from nifty_engine.models import DIRECTION_MODELS


def _records(n=1500, seed=0, vol_jump=2.2):
    """Daily records whose true volatility jumps well past what the meta-layer's kappa clip can absorb."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2014-01-01", periods=n + 1)
    sd = np.where(np.arange(n) < n // 2, 0.01, 0.01 * vol_jump)
    r1 = rng.standard_t(5, n) / np.sqrt(5 / 3) * sd
    R = pd.DataFrame({m: rng.standard_normal(n) * 0.1 for m in DIRECTION_MODELS})
    R["markov"] = r1 / sd * 0.15 + rng.standard_normal(n)      # one model with a little real skill
    R["date"], R["date1"] = dates[:-1], dates[1:]
    R["r1"], R["r2"] = r1, np.append(r1[1:], np.nan)
    for c in ("sig_garch", "sig_garch2", "sig_har", "sig_vix"):
        R[c] = 0.01
    R["global_cues"] = np.nan
    return R


def _cov90(out, lo=900):
    o = out.iloc[lo:]
    return float(((o.r1 >= o.c1_q05) & (o.r1 <= o.c1_q95)).mean())


def test_defaults_match_explicit_zero_options():
    R = _records(n=700)
    a, _ = meta_combine(R)
    b, _ = meta_combine(R, MetaConfig(aci_gamma=0.0, weight_shrink=0.0, exclude_models=()))
    pd.testing.assert_frame_equal(a, b)


def test_aci_restores_coverage_after_a_volatility_jump():
    R = _records()
    plain = _cov90(meta_combine(R)[0])
    aci = _cov90(meta_combine(R, MetaConfig(aci_gamma=0.02))[0])
    assert plain < 0.86                          # the residual pool lags the jump
    assert abs(aci - 0.90) < abs(plain - 0.90)   # ACI moves coverage back toward nominal


def test_aci_quantiles_stay_ordered_and_causal():
    R = _records(n=900, seed=3)
    cfg = MetaConfig(aci_gamma=0.05)
    full, _ = meta_combine(R, cfg)
    q = full[[f"c1_{k}" for k in QNAMES]].dropna().to_numpy()
    assert (np.diff(q, axis=1) >= -1e-12).all()
    cut = 600
    part, _ = meta_combine(R.iloc[:cut].copy(), cfg)
    cols = [f"c1_{k}" for k in QNAMES] + [f"pre_{k}" for k in QNAMES]
    np.testing.assert_allclose(part[cols].to_numpy(), full.iloc[:cut][cols].to_numpy(), equal_nan=True)


def test_combination_weight_options():
    R = _records(n=800, seed=5)
    ex, _ = meta_combine(R, MetaConfig(exclude_models=("technical", "mean_reversion")))
    assert (ex["w_technical"] == 0).all() and (ex["w_mean_reversion"] == 0).all()
    eq, _ = meta_combine(R, MetaConfig(weight_shrink=1.0))
    w = eq[[f"w_{m}" for m in DIRECTION_MODELS]].iloc[300:].to_numpy()
    assert np.allclose(w, 1.0 / len(DIRECTION_MODELS))

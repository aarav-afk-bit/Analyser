"""Rough volatility: Hurst estimation under proxy noise, the RFSV forecast and its place in the engine."""
import numpy as np
import pandas as pd
import pytest

from nifty_engine.data import synthetic_market
from nifty_engine.forecaster import MetaConfig, meta_combine
from nifty_engine.models import ModelSuite, build_frame
from nifty_engine.quant import rough_vol


def _fgn(n: int, H: float, rng) -> np.ndarray:
    """Fractional Gaussian noise by circulant embedding (Davies–Harte)."""
    k = np.arange(n + 1)
    gam = 0.5 * (np.abs(k + 1) ** (2 * H) - 2 * np.abs(k) ** (2 * H) + np.abs(k - 1) ** (2 * H))
    c = np.concatenate([gam, gam[-2:0:-1]])
    lam = np.fft.fft(c).real
    assert lam.min() > -1e-8
    m = len(c)
    w = np.fft.fft(np.sqrt(np.maximum(lam, 0) / m) * (rng.standard_normal(m) + 1j * rng.standard_normal(m)))
    return w.real[:n]


@pytest.mark.parametrize("H", [0.1, 0.3])
def test_hurst_recovered_through_proxy_noise(H):
    """Daily proxies add i.i.d. noise to log-vol; the noise-corrected fit stays close to the true H
    on average where the naive log-log slope is badly biased down. One 19-year sample is uncertain
    by about ±0.05, so the check averages eight."""
    est, naive, noise = [], [], []
    for seed in range(8):
        rng = np.random.default_rng(seed)
        log_sig = 0.3 * np.cumsum(_fgn(4700, H, rng))
        e = rough_vol.estimate_hurst(log_sig + rng.normal(0, 0.35, len(log_sig)))
        est.append(e["H"]), naive.append(e["H_naive"]), noise.append(e["noise"])
    assert np.mean(est) == pytest.approx(H, abs=0.04)
    assert np.mean(naive) < H - 0.06
    # the noise term (true value 2·0.35² = 0.245) is picked up, though for very rough series it trades
    # off against ν: a flat Δ^{2H} is hard to tell from a constant
    assert 0.05 < np.mean(noise) < 0.4


def test_rfsv_weights_and_forecast():
    w = rough_vol.rfsv_weights(0.1, memory=300)
    assert w.sum() == pytest.approx(1.0) and np.all(np.diff(w) < 0)
    # smoother volatility (H → ½, a random walk in log-vol) leans on today; rougher spreads over the past
    assert rough_vol.rfsv_weights(0.45, 300)[0] > rough_vol.rfsv_weights(0.3, 300)[0] > rough_vol.rfsv_weights(0.05, 300)[0]
    x = np.full(800, -9.0)
    x[100] = np.nan                                               # a missing day is filled, not propagated
    f = rough_vol.rfsv_log_forecast(x, 0.1, memory=300)
    assert np.isnan(f[:299]).all() and np.allclose(f[299:], -9.0)
    # a shock decays slowly (power law), not within a few days
    y = np.zeros(900)
    y[600] = 1.0
    g = rough_vol.rfsv_log_forecast(y, 0.1, memory=300)
    assert g[600] > g[610] > g[700] > 0


def test_engine_records_rough_forecast_but_does_not_blend_it_by_default():
    md = synthetic_market(n_days=1200, seed=4)
    F, _ = build_frame(md)
    suite = ModelSuite(seed=0)
    fm = suite.fit(F, len(F) - 1)
    assert 0.0 < fm.rough["H"] < 0.5 and fm.rough["with_iv"]
    p = suite.predict(F, len(F) - 1, fm)
    assert np.isfinite(p["sig_rough"]) and 0.001 < p["sig_rough"] < 0.05
    assert "rough" not in MetaConfig().vol_candidates

    rng = np.random.default_rng(0)
    n = 400
    sig = 0.01 * np.exp(0.2 * rng.standard_normal(n))
    R = pd.DataFrame({m: rng.normal(0, 0.3, n) for m in __import__("nifty_engine.models", fromlist=["x"]).DIRECTION_MODELS})
    R["r1"] = sig * rng.standard_normal(n)
    R["r2"] = sig * rng.standard_normal(n)
    for k in ("sig_garch", "sig_garch2", "sig_har", "sig_vix"):
        R[k] = sig * np.exp(0.1 * rng.standard_normal(n))
    R["global_cues"] = np.nan
    R["date"] = pd.bdate_range("2020-01-01", periods=n)
    R["date1"] = R["date"] + pd.Timedelta(days=1)
    base, _ = meta_combine(R)
    R["sig_rough"] = sig
    same, _ = meta_combine(R)
    assert np.allclose(base["sigma1"], same["sigma1"], equal_nan=True)       # recorded, not used
    used, _ = meta_combine(R, MetaConfig(vol_candidates=("garch", "har", "vix", "rough")))
    assert used["w_rough"].iloc[-1] > 0.25                                   # the exact forecast earns weight
    assert not np.allclose(base["sigma1"], used["sigma1"], equal_nan=True)

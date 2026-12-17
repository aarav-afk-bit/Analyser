"""Break-length volatility multipliers in the meta-layer."""
import numpy as np
import pandas as pd

from nifty_engine.forecaster import break_bucket, meta_combine
from nifty_engine.models import DIRECTION_MODELS


def test_break_bucket():
    assert list(break_bucket([1, 2, 3, 4, 7, np.nan])) == [0, 1, 1, 2, 2, 0]


def _records(n=1400, weekend_scale=1.6, seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2015-01-01", periods=n + 1)
    gap_days = (dates[1:] - dates[:-1]).days
    sd = np.where(gap_days >= 3, 0.01 * weekend_scale, 0.01)
    r1 = rng.standard_normal(n) * sd
    R = pd.DataFrame({m: 0.0 for m in DIRECTION_MODELS}, index=range(n))
    R["date"], R["date1"] = dates[:-1], dates[1:]
    R["r1"] = r1
    R["r2"] = np.append(r1[1:], np.nan)
    for c in ("sig_garch", "sig_garch2", "sig_har", "sig_vix"):
        R[c] = 0.0105                    # a daily model that averages over all sessions
    R["global_cues"] = np.nan
    return R, gap_days


def test_weekend_sessions_get_wider_sigma_and_calibrated_errors():
    R, gap_days = _records()
    out, _ = meta_combine(R)
    late = out.iloc[600:]
    wk = (gap_days[600:] >= 3)
    ratio = late.loc[wk, "sigma1"].mean() / late.loc[~wk, "sigma1"].mean()
    assert 1.35 < ratio < 1.85                      # true ratio 1.6
    e2 = ((late["r1"] - late["mu1"]) / late["sigma1"]) ** 2
    assert 0.8 < e2[wk].mean() < 1.25 and 0.8 < e2[~wk].mean() < 1.25


def test_no_effect_when_breaks_do_not_matter():
    R, gap_days = _records(weekend_scale=1.0, seed=1)
    out, _ = meta_combine(R)
    kb = out["kappa_break"].iloc[600:]
    assert kb.between(0.85, 1.15).all()

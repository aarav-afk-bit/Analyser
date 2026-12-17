"""HAR-RV-IV: implied variance enters the HAR regression when VIX history exists."""
import numpy as np

from nifty_engine.data import synthetic_market
from nifty_engine.models import ModelSuite, build_frame


def _fit(md):
    F, _ = build_frame(md)
    suite = ModelSuite(seed=0)
    end = len(F) - 1
    fm = suite.fit(F, end)
    return F, fm, suite.predict(F, end, fm)


def test_har_uses_vix_when_available():
    F, fm, p = _fit(synthetic_market(n_days=1100, seed=2))
    assert fm.har["with_iv"] and len(fm.har["coef"]) == 5
    assert fm.har["coef"][4] > 0              # higher implied variance -> higher forecast
    assert np.isfinite(p["sig_har"]) and 0.001 < p["sig_har"] < 0.05


def test_har_falls_back_without_vix():
    md = synthetic_market(n_days=1100, seed=2)
    md.vix = None
    F, fm, p = _fit(md)
    assert not fm.har["with_iv"] and len(fm.har["coef"]) == 4
    assert np.isfinite(p["sig_har"])

"""Last-good-copy cache for Yahoo downloads."""
import datetime as dt
import os

import numpy as np
import pandas as pd
import pytest

import nifty_engine.data as data
from nifty_engine.data import YahooProvider, load_cached, save_cached


def _bars(n=30, end="2026-12-14"):
    idx = pd.bdate_range(end=end, periods=n)
    c = 25_000 + np.arange(n, dtype=float)
    return pd.DataFrame({"Open": c, "High": c + 50, "Low": c - 50, "Close": c, "Volume": 0.0}, index=idx)


@pytest.fixture
def fake_yahoo(monkeypatch):
    import yfinance

    state = {"fail": False}

    def download(symbol, **kw):
        if state["fail"]:
            raise ConnectionError("429 Too Many Requests")
        return _bars()

    monkeypatch.setattr(yfinance, "download", download)
    monkeypatch.setattr(data.time, "sleep", lambda s: None)
    return state


def test_success_writes_cache_and_failure_serves_it(tmp_path, fake_yahoo):
    prov = YahooProvider(attempts=2, cache_dir=tmp_path)
    df = prov._download("^NSEI")
    assert len(df) == 30 and not prov.stale
    assert (tmp_path / "NSEI.csv").exists()
    fake_yahoo["fail"] = True
    prov2 = YahooProvider(attempts=2, cache_dir=tmp_path)
    df2 = prov2._download("^NSEI")
    assert len(df2) == 30 and df2["Close"].iloc[-1] == df["Close"].iloc[-1]
    assert len(prov2.stale) == 1 and "429" in prov2.stale[0] and "2026-12-14" in prov2.stale[0]


def test_failure_without_cache_still_raises(tmp_path, fake_yahoo):
    fake_yahoo["fail"] = True
    with pytest.raises(RuntimeError):
        YahooProvider(attempts=1, cache_dir=tmp_path)._download("^NSEI")


def test_too_old_cache_is_not_used(tmp_path):
    save_cached(tmp_path, "^NSEI", _bars())
    old = (dt.datetime.now() - dt.timedelta(days=30)).timestamp()
    os.utime(tmp_path / "NSEI.csv", (old, old))
    assert load_cached(tmp_path, "^NSEI", max_age_days=10) is None
    assert load_cached(tmp_path, "^NSEI", max_age_days=40) is not None


def test_stale_warning_reaches_the_report():
    from nifty_engine.analyst import run_nifty_analysis
    from nifty_engine.data import synthetic_market

    md = synthetic_market(n_days=900, seed=5)
    md.stale = ["^NSEI: Yahoo download failed (test), so the copy saved 2026-12-15 18:00 IST is used."]
    out = run_nifty_analysis("synthetic", md=md, mode="eod")
    assert out["error"] is None
    assert "STALE DATA" in out["report_text"]
    assert out["data"]["data"]["stale"] == md.stale

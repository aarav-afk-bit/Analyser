import json

import numpy as np
import pandas as pd
import pytest

import fundamentals_store as fs


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.setattr(fs, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(fs, "REMOTE_URL", "http://127.0.0.1:9/none")
    monkeypatch.setitem(fs._remote, "at", 0.0)
    fs._mem.clear()
    yield
    fs._mem.clear()


def _hist(close=110.0, n=300):
    idx = pd.bdate_range("2025-01-01", periods=n)
    c = np.linspace(80, close, n)
    return pd.DataFrame({"Open": c, "High": c * 1.01, "Low": c * 0.99, "Close": c, "Volume": 1000.0}, index=idx)


GOOD = {"longName": "Test Co", "sector": "Tech", "trailingEps": 10.0, "bookValue": 50.0, "returnOnEquity": 0.2,
        "dividendRate": 2.2, "sharesOutstanding": 1e6, "trailingPE": 9.0, "marketCap": 9e7, "previousClose": 90.0}


def rate_limited():
    raise RuntimeError("Too Many Requests")


def test_live_success_is_cached_and_used_when_yahoo_fails(tmp_path):
    info, meta = fs.get_info("TEST.NS", lambda: dict(GOOD))
    assert meta["source"] == "live" and info["longName"] == "Test Co"
    fs._mem.clear()
    info2, meta2 = fs.get_info("TEST.NS", rate_limited)
    assert meta2["source"] == "disk" and info2["longName"] == "Test Co" and "Too Many" in meta2["error"]


def test_bundled_snapshot_covers_nifty50_and_is_used_as_last_resort():
    snap = json.loads(fs.BUNDLED.read_text())
    assert len(snap["tickers"]) >= 45 and all(fs.usable(v) for v in snap["tickers"].values())
    info, meta = fs.get_info("TCS.NS", rate_limited)
    assert meta["source"] == "bundled" and info.get("longName")
    assert fs.describe(meta) and "snapshot" in fs.describe(meta)


def test_unknown_ticker_with_no_copy_reports_none():
    info, meta = fs.get_info("NOPE.NS", rate_limited)
    assert info == {} and meta["source"] == "none" and "unavailable" in fs.describe(meta)


def test_stale_figures_are_repriced_from_history():
    info = fs.refresh_price_fields(dict(GOOD), _hist(close=110.0), {"source": "bundled"})
    assert info["trailingPE"] == pytest.approx(11.0) and info["priceToBook"] == pytest.approx(2.2)
    assert info["marketCap"] == pytest.approx(1.1e8) and info["dividendYield"] == pytest.approx(2.0)
    assert info["previousClose"] < 110 and info["fiftyTwoWeekHigh"] == pytest.approx(111.1)


def test_live_figures_are_kept_and_gaps_filled():
    live = {k: v for k, v in GOOD.items() if k != "marketCap"}
    info = fs.refresh_price_fields(live, _hist(close=110.0), {"source": "live"})
    assert info["trailingPE"] == 9.0 and info["previousClose"] == 90.0      # Yahoo's own values kept
    assert info["marketCap"] == pytest.approx(1.1e8)                        # missing → shares × price


def test_rate_limit_stub_is_not_usable():
    assert not fs.usable({"trailingPegRatio": None, "regularMarketPrice": 2500})

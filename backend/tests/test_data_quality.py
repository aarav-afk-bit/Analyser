"""Data-quality checks on daily bars."""
import numpy as np
import pandas as pd

from nifty_engine.data import MarketData, synthetic_market
from nifty_engine.data_quality import audit_market


def _md():
    md = synthetic_market(n_days=400, seed=3)
    md.nifty = md.nifty.copy()
    return md


def kinds(md, **kw):
    return {q.kind for q in audit_market(md, **kw)}


def test_clean_synthetic_market_has_no_issues():
    assert kinds(_md()) == set()


def test_flat_bar_and_repeated_close():
    md = _md()
    px = md.nifty
    d = px.index[-10]
    px.loc[d, ["Open", "High", "Low", "Close"]] = px["Close"].iloc[-11]
    k = kinds(md)
    assert {"flat_bar", "repeated_close"} <= k


def test_weekend_bar_flagged():
    md = _md()
    px = md.nifty
    sat = px.index[-1] + pd.offsets.Week(weekday=5)
    px.loc[sat] = px.iloc[-1] * 1.001
    md.nifty = px.sort_index()
    assert "non_trading_day" in kinds(md)


def test_reversing_spike_is_a_warning_and_a_lone_spike_is_info():
    md = _md()
    c = md.nifty["Close"].copy()
    i = len(c) - 8
    c.iloc[i] *= 1.12                       # a bad print that is gone the next day
    md.nifty["Close"] = c
    md.nifty["High"] = md.nifty[["Open", "High", "Close"]].max(axis=1)
    sp = [q for q in audit_market(md) if q.kind == "spike"]
    assert sp and all(q.severity == "warn" for q in sp)

    md2 = _md()
    c2 = md2.nifty["Close"].copy()
    c2.iloc[-8:] *= 0.88                    # a real crash that stays
    md2.nifty["Close"] = c2
    md2.nifty["Low"] = md2.nifty[["Open", "Low", "Close"]].min(axis=1)
    sp2 = [q for q in audit_market(md2) if q.kind == "spike"]
    assert sp2 and all(q.severity == "info" for q in sp2)


def test_stale_vix_and_cues():
    md = _md()
    md.vix = md.vix.iloc[:-4]
    md.vix.iloc[-20] = 400.0
    md.globals = dict(md.globals)
    name = next(iter(md.globals))
    md.globals[name] = md.globals[name].iloc[:-10]
    k = kinds(md)
    assert {"vix_stale", "vix_range", "cue_stale"} <= k


def test_tiny_frame_is_safe():
    md = MarketData(nifty=_md().nifty.iloc[:2])
    assert audit_market(md) == []

"""Asian opening-gap cues: correct dating, no forward-fill, no close leakage."""
import numpy as np
import pandas as pd

from nifty_engine.data import asia_open_gap, synthetic_market
from nifty_engine.forecaster import next_session_cues
from nifty_engine.models import GLOBAL_FEATURES, build_frame


def _asia(idx, seed=3):
    rng = np.random.default_rng(seed)
    close = pd.Series(20000 * np.exp(np.cumsum(rng.normal(0, 0.01, len(idx)))), index=idx)
    open_ = close.shift(1) * np.exp(rng.normal(0, 0.005, len(idx)))
    open_.iloc[0] = close.iloc[0]
    return open_, close


def test_gap_uses_previous_close_and_own_date():
    idx = pd.bdate_range("2024-01-01", periods=10)
    o, c = _asia(idx)
    g = asia_open_gap(o, c)
    d = idx[5]
    assert np.isclose(g.loc[d], np.log(o.loc[d] / c.loc[idx[4]]))
    assert idx[0] not in g.index                    # no previous close


def test_filled_open_is_dropped():
    idx = pd.bdate_range("2024-01-01", periods=10)
    o, c = _asia(idx)
    o.iloc[6] = c.iloc[6]                           # what clean_ohlcv does with a missing open
    o.iloc[7] = c.iloc[6]                           # open == previous close: no opening print
    g = asia_open_gap(o, c)
    assert idx[6] not in g.index and idx[7] not in g.index


def test_frame_matches_exact_dates_only():
    md = synthetic_market(n_days=400, seed=1)
    idx = md.nifty.index
    asia_idx = idx[::2]                              # Asian market "closed" on every other NSE day
    o, c = _asia(asia_idx)
    md.globals["nikkei"], md.global_opens["nikkei"] = c, o
    F, _ = build_frame(md)
    assert "a_nk" in GLOBAL_FEATURES and "a_hs" in GLOBAL_FEATURES
    g = asia_open_gap(o, c)
    assert F["a_nk"].notna().sum() == len(g)         # nothing forward-filled onto closed days
    assert F["a_nk"].isna().all() or np.allclose(F["a_nk"].dropna(), g.reindex(F["a_nk"].dropna().index))
    assert F["a_hs"].isna().all()                     # no Hang Seng data supplied


def test_next_session_cue_needs_that_mornings_print():
    md = synthetic_market(n_days=400, seed=1)
    idx = md.nifty.index
    o, c = _asia(idx)
    md.globals["nikkei"], md.global_opens["nikkei"] = c, o
    nxt = idx[-1] + pd.offsets.BDay(1)
    cues = next_session_cues(md, idx[-1], nxt)
    assert np.isnan(cues["a_nk"])                      # Tokyo has not opened yet for that date
    o2 = pd.concat([o, pd.Series([c.iloc[-1] * 1.01], index=[nxt])])
    c2 = pd.concat([c, pd.Series([c.iloc[-1] * 1.02], index=[nxt])])
    md.globals["nikkei"], md.global_opens["nikkei"] = c2, o2
    cues = next_session_cues(md, idx[-1], nxt)
    assert np.isclose(cues["a_nk"], np.log(1.01))


def test_kospi_open_is_a_cue():
    from nifty_engine.data import ASIA_OPEN_CUES, GLOBAL_SYMBOLS
    assert GLOBAL_SYMBOLS["kospi"] == "^KS11" and ASIA_OPEN_CUES["kospi"] == "a_ks" and "a_ks" in GLOBAL_FEATURES
    md = synthetic_market(n_days=400, seed=2)
    o, c = _asia(md.nifty.index)
    md.globals["kospi"], md.global_opens["kospi"] = c, o
    F, _ = build_frame(md)
    g = asia_open_gap(o, c)
    assert F["a_ks"].notna().sum() == len(g) and F["a_nk"].isna().all()

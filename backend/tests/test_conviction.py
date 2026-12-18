import numpy as np
import pandas as pd

from nifty_engine.analyst import conviction_flag
from nifty_engine.backtest import CONVICTION_THRESHOLD, conviction_block


def _records(n=400, seed=0):
    rng = np.random.default_rng(seed)
    p = rng.uniform(0.1, 0.9, n)
    r1 = np.where(rng.random(n) < np.where(np.abs(p - 0.5) >= 0.2, 0.8, 0.55), 1, -1) * np.sign(p - 0.5) * 0.01
    open1 = 100 * np.exp(r1 * 0.9)
    close1 = 100 * np.exp(r1)
    return pd.DataFrame({"p_up_pre": p, "r1": r1, "open1": open1, "close1": close1})


def test_conviction_block_counts_only_confident_days():
    R = _records()
    b = conviction_block(R)
    assert b["threshold"] == CONVICTION_THRESHOLD
    conf = np.abs(R.p_up_pre - 0.5) >= 0.2
    assert b["all"]["days"] == int(conf.sum())
    assert 0.7 < b["all"]["hit_rate"] <= 0.9
    assert b["dev"]["days"] + b["holdout"]["days"] == b["all"]["days"]


def test_flag_reads_high_and_carries_the_open_to_close_caveat():
    bt = {"results": {"pre_open_same_session": {"conviction": conviction_block(_records())}}}
    hi = conviction_flag(0.78, bt)
    assert hi["high"] and "High-conviction" in hi["read"] and "open to the close" in hi["read"]
    lo = conviction_flag(0.6, bt)
    assert not lo["high"] and "Not a high-conviction" in lo["read"]
    assert conviction_flag(0.2, None)["high"]

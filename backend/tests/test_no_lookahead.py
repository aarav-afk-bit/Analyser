"""Causality guard: a forecast made at origin t may only depend on data up to t.

Runs the walk-forward and the meta-layer on a synthetic market twice, once with the full history
and once with everything after a cut date removed, and requires every forecast made before the
cut to be bit-for-bit identical. Any feature, fit or calibration that peeks at later rows (a
full-sample normalisation, a backfill, a centred window, an off-by-one target) breaks this."""
import numpy as np
import pandas as pd

from nifty_engine.data import MarketData, synthetic_market
from nifty_engine.forecaster import PRED_KEYS, meta_combine, run_walk_forward
from nifty_engine.models import ModelSuite, build_frame


def _cut(md: MarketData, d) -> MarketData:
    return MarketData(nifty=md.nifty[md.nifty.index <= d], vix=md.vix[md.vix.index <= d],
                      globals={k: s[s.index <= d] for k, s in md.globals.items()},
                      global_opens={k: s[s.index <= d] for k, s in md.global_opens.items()}, source="cut")


def test_forecasts_do_not_change_when_the_future_is_removed():
    md = synthetic_market(n_days=640, seed=3)
    F_full, _ = build_frame(md)
    start, cut = 420, 560
    R_full, _ = run_walk_forward(F_full, start, len(F_full) - 2, ModelSuite(seed=0), refit_every=30)
    F_cut, _ = build_frame(_cut(md, F_full.index[cut]))
    R_cut, _ = run_walk_forward(F_cut, start, len(F_cut) - 2, ModelSuite(seed=0), refit_every=30)

    a = R_full[R_full["pos"] < cut].reset_index(drop=True)
    b = R_cut[R_cut["pos"] < cut].reset_index(drop=True)
    assert len(a) == len(b) == cut - start
    cols = [c for c in PRED_KEYS + ["r1", "gap1"] if c in a]
    pd.testing.assert_frame_equal(a[cols], b[cols], check_exact=True)

    ma, _ = meta_combine(R_full)
    mb, _ = meta_combine(R_cut)
    out = ["p_up1", "p_up2", "p_up_pre", "p_up_cum2", "mu1", "sigma1", "c1_q05", "c1_q95", "pre_q05", "pre_q95"]
    pd.testing.assert_frame_equal(ma.loc[: len(a) - 1, out], mb.loc[: len(a) - 1, out], check_exact=True)


def test_future_shock_does_not_leak_backwards():
    """Same idea with the future replaced by a crash: earlier forecasts must not anticipate it."""
    md = synthetic_market(n_days=600, seed=5)
    F, _ = build_frame(md)
    cut = 540
    shocked = md.nifty.copy()
    shocked.iloc[cut + 1:, :4] *= 0.7                     # a 30% gap down after the cut
    md2 = MarketData(nifty=shocked, vix=md.vix, globals=md.globals, source="shock")
    F2, _ = build_frame(md2)
    R1, _ = run_walk_forward(F, 420, len(F) - 2, ModelSuite(seed=0), refit_every=30)
    R2, _ = run_walk_forward(F2, 420, len(F2) - 2, ModelSuite(seed=0), refit_every=30)
    m1, _ = meta_combine(R1)
    m2, _ = meta_combine(R2)
    keep = m1["pos"] < cut
    for c in ["p_up1", "sigma1", "c1_q05", "p_up_pre"]:
        assert np.array_equal(m1.loc[keep, c].to_numpy(), m2.loc[keep, c].to_numpy(), equal_nan=True), c

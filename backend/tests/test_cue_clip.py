import numpy as np

from nifty_engine.data import synthetic_market
from nifty_engine.models import ModelSuite, build_frame, clip_cues


def test_clip_cues_bounds_and_nan():
    gc = {"clip_lo": np.array([-0.02, -0.01]), "clip_hi": np.array([0.02, 0.01])}
    x = clip_cues(gc, [0.09, np.nan])
    assert np.allclose(x, [0.02, 0.0])
    assert np.allclose(clip_cues({}, [0.09, np.nan]), [0.09, 0.0])


def test_extreme_cue_night_cannot_produce_an_extreme_gap_forecast():
    md = synthetic_market(n_days=1300, seed=5)
    F, _ = build_frame(md)
    t = len(F) - 3
    suite = ModelSuite()
    fm = suite.fit(F, t)
    gcols = fm.global_cues["cols"]
    if not gcols:                                     # the synthetic market may carry no cues
        return
    base = suite.predict(F, t, fm)["gap"]
    F.loc[F.index[t + 1], gcols] = 0.09               # a 9% night on every cue
    clipped = suite.predict(F, t, fm)["gap"]
    raw = ModelSuite(cue_clip=0.0)
    fr = raw.fit(F, t)
    unclipped = raw.predict(F, t, fr)["gap"]
    assert abs(clipped - base) < abs(unclipped - base)

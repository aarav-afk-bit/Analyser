"""Robustness statistics for the backtest."""
import numpy as np
import pandas as pd

from nifty_engine.backtest_stats import block_bootstrap, holm, pesaran_timmermann, render_rigour, rigour_block


def test_pesaran_timmermann_no_skill_from_base_rate_alone():
    rng = np.random.default_rng(0)
    actual = rng.random(3000) < 0.54
    pred = rng.random(3000) < 0.9                     # says "up" 90% of the time, independent of outcome
    r = pesaran_timmermann(pred, actual)
    assert r["p_value"] > 0.01 and abs(r["hit_rate"] - r["chance_rate"]) < 0.03


def test_pesaran_timmermann_detects_real_skill():
    rng = np.random.default_rng(1)
    actual = rng.random(3000) < 0.5
    pred = np.where(rng.random(3000) < 0.58, actual, ~actual)
    assert pesaran_timmermann(pred, actual)["p_value"] < 1e-4


def test_holm_matches_textbook_example():
    adj = holm([0.01, 0.04, 0.03, 0.005])
    assert np.allclose(adj, [0.03, 0.06, 0.06, 0.02])
    assert np.isnan(holm([0.01, float("nan")])[1])


def test_block_bootstrap_intervals_cover_truth():
    rng = np.random.default_rng(2)
    n = 2000
    signal = rng.standard_normal(n)
    y = 0.2 * signal + rng.standard_normal(n)
    p = 1 / (1 + np.exp(-0.4 * signal))
    out = block_bootstrap(p, signal, y, reps=400)
    assert out["auc"]["ci95"][0] > 0.5 and out["auc"]["share_at_or_below_no_skill"] < 0.01
    noise = block_bootstrap(np.full(n, 0.5) + 0.01 * rng.standard_normal(n), rng.standard_normal(n), y, reps=400)
    lo, hi = noise["auc"]["ci95"]
    assert lo < 0.5 < hi


def test_rigour_block_runs_and_renders():
    rng = np.random.default_rng(3)
    n = 900
    r1 = rng.standard_normal(n) * 0.01
    R = pd.DataFrame({"r1": r1, "p_up1": 0.5 + 0.02 * rng.standard_normal(n), "mu1": 0.001 * rng.standard_normal(n),
                      "sigma1": 0.01, "c1_q05": -0.0165, "c1_q95": 0.0165,
                      "sig_vix_raw": np.abs(0.01 + 0.003 * rng.standard_normal(n)),
                      "gap": rng.standard_normal(n), "gap1": rng.standard_normal(n) * 0.004})
    models = [{"model": "A", "ic": 0.06, "ic_t": 3.0}, {"model": "B", "ic": -0.07, "ic_t": -3.5},
              {"model": "C", "ic": 0.01, "ic_t": 0.3}]
    rg = rigour_block(R, models, reps=200)
    assert set(rg["pesaran_timmermann"]) == {"eod_next_session", "opening_gap"}
    assert [m["significant_5pct_after_holm"] for m in rg["models_holm"]] == [True, True, False]
    assert len(rg["vix_regimes"]["rows"]) == 3
    md = "\n".join(render_rigour(rg, 9))
    assert "wrong way" in md and "Pesaran" in md
    for line in md.splitlines():
        if line.startswith("| Regime"):
            assert line.count("|") == 11                   # no stray pipes in the header

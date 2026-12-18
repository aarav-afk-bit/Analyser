"""
Does the rough-volatility (RFSV) forecaster improve next-day volatility forecasts?

    python -m scripts.rough_vol_check --csv-dir ./mydata

Runs the walk-forward over the 10-year test window (refit every 20 sessions; the rough forecaster is
refitted on the same schedule and recorded as sig_rough), then compares QLIKE against the next session's
squared return:

* the rough forecast alone (with India VIX in its regression) against the engine's HAR-RV-IV;
* the engine's final blended σ with rough vol added as a fourth candidate, and with rough vol replacing HAR,
  against the blend as it is;

on the dev half (2016-21) and the holdout half (2021-26), with 20-day moving-block bootstrap p-values. A
variant is adopted only if it wins on dev and the holdout confirms it; otherwise MetaConfig.vol_candidates
stays ("garch", "har", "vix").
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nifty_engine.forecaster import MetaConfig, meta_combine, run_walk_forward  # noqa: E402
from nifty_engine.models import ModelSuite, build_frame  # noqa: E402
from nifty_engine.quant.rough_vol import estimate_hurst  # noqa: E402
from scripts.run_backtest import load_csv_dir  # noqa: E402

VARIANTS = {"blend as is": ("garch", "har", "vix"),
            "+ rough": ("garch", "har", "vix", "rough"),
            "rough for HAR": ("garch", "rough", "vix")}


def qlike(s: np.ndarray, r: np.ndarray) -> np.ndarray:
    return np.log(s ** 2) + r ** 2 / s ** 2


def block_p(d: np.ndarray, block: int = 20, reps: int = 4000, seed: int = 0) -> float:
    d = d[np.isfinite(d)]
    rng = np.random.default_rng(seed)
    n, m = len(d), d.mean()
    starts = rng.integers(0, n - block, (reps, int(np.ceil(n / block))))
    means = np.array([np.concatenate([d[a:a + block] for a in row])[:n].mean() for row in starts]) - m
    return float(np.mean(np.abs(means) >= abs(m)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv-dir", type=Path, required=True)
    args = ap.parse_args()
    md = load_csv_dir(args.csv_dir)
    F, _ = build_frame(md)
    h_all = estimate_hurst(0.5 * np.log(F["rv"].clip(lower=1e-10)).to_numpy())
    print(f"Hurst exponent of daily log-vol, full sample: H = {h_all['H']:.3f} noise-corrected "
          f"(naive log-log slope {h_all['H_naive']:.3f}); vol-of-vol ν = {h_all['nu']:.3f}")
    eval_start = F.index[-1] - pd.Timedelta(days=int(10 * 365.25))
    ft = int(np.searchsorted(F.index.values, np.datetime64(eval_start), side="left"))
    start = max(400, ft - 1 - 750)
    R, _ = run_walk_forward(F, start, len(F) - 2, ModelSuite(), refit_every=20)
    meta = {k: meta_combine(R, MetaConfig(vol_candidates=c))[0] for k, c in VARIANTS.items()}
    r1 = R["r1"].to_numpy()
    idx = np.where((pd.to_datetime(R["date1"]) >= F.index[ft]).to_numpy() & np.isfinite(r1))[0]
    h = len(idx) // 2
    base = meta["blend as is"]["sigma1"].to_numpy()
    print("QLIKE difference (negative = better)")
    for name, ii in (("dev", idx[:h]), ("holdout", idx[h:])):
        y = r1[ii]
        d = qlike(R["sig_rough"].to_numpy()[ii], y) - qlike(R["sig_har"].to_numpy()[ii], y)
        print(f"  {name:<8} rough alone − HAR-RV-IV alone {np.nanmean(d):+.4f} (p={block_p(d):.3f})")
        for k in ("+ rough", "rough for HAR"):
            T = meta[k].iloc[ii]
            d = qlike(T["sigma1"].to_numpy(), y) - qlike(base[ii], y)
            cov = float(((T["r1"] >= T["c1_q05"]) & (T["r1"] <= T["c1_q95"])).mean())
            print(f"           engine σ, {k:<14} {np.nanmean(d):+.4f} (p={block_p(d):.3f})  "
                  f"90% coverage {100 * cov:.1f}%  rough weight {np.nanmean(T['w_rough']):.2f}")


if __name__ == "__main__":
    main()

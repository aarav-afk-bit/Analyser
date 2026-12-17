"""
Does the leverage-augmented HAR (LHAR, Corsi & Renò 2012) improve next-day volatility forecasts?

    python -m scripts.har_leverage_check --csv-dir ./mydata

Refits HAR-RV-IV with and without the leverage terms every 20 sessions over the 10-year test window (the
same schedule as the walk-forward), then compares QLIKE for the HAR forecast alone and for the engine's final
blended σ, on the dev half (2016-21) and the holdout half (2021-26), with moving-block bootstrap p-values.
LHAR stays off by default (ModelSuite(har_leverage=False)) unless it wins on both halves.
"""

from __future__ import annotations

import argparse
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nifty_engine.forecaster import meta_combine, run_walk_forward  # noqa: E402
from nifty_engine.models import ModelSuite, build_frame  # noqa: E402
from scripts.run_backtest import load_csv_dir  # noqa: E402


def har_path(F: pd.DataFrame, pos: np.ndarray, leverage: bool, refit_every: int = 20) -> np.ndarray:
    out, end, har = np.full(len(pos), np.nan), None, None
    for j, t in enumerate(pos):
        if end is None or t - end >= refit_every:
            har, end = ModelSuite._fit_har(F, int(t), leverage=leverage), t
        out[j] = ModelSuite.har_next(F, int(t), types.SimpleNamespace(har=har))
    return out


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
    eval_start = F.index[-1] - pd.Timedelta(days=int(10 * 365.25))
    ft = int(np.searchsorted(F.index.values, np.datetime64(eval_start), side="left"))
    start = max(400, ft - 1 - 750)
    R, _ = run_walk_forward(F, start, len(F) - 2, ModelSuite(), refit_every=20)
    pos = R["pos"].to_numpy()
    sig = {lev: har_path(F, pos, lev) for lev in (False, True)}
    meta = {}
    for lev, s in sig.items():
        R2 = R.copy()
        R2["sig_har"] = s
        meta[lev] = meta_combine(R2)[0]["sigma1"].to_numpy()
    r1 = R["r1"].to_numpy()
    idx = np.where((pd.to_datetime(R["date1"]) >= F.index[ft]).to_numpy() & np.isfinite(r1))[0]
    h = len(idx) // 2
    print("QLIKE difference LHAR − HAR (negative = LHAR better)")
    for name, ii in (("dev", idx[:h]), ("holdout", idx[h:])):
        dh = qlike(sig[True][ii], r1[ii]) - qlike(sig[False][ii], r1[ii])
        dm = qlike(meta[True][ii], r1[ii]) - qlike(meta[False][ii], r1[ii])
        print(f"  {name:<8} HAR alone {np.nanmean(dh):+.4f} (p={block_p(dh):.3f})   "
              f"engine σ {np.nanmean(dm):+.4f} (p={block_p(dm):.3f})")


if __name__ == "__main__":
    main()

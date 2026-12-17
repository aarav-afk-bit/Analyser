"""
Backtest of next-session tail risk: conditional EVT against the alternatives.

    python -m scripts.evt_backtest --csv-dir ./mydata

Runs the 10-year walk-forward and the meta-layer, then for every scored session forecasts the lower 5%,
2.5%, 1% and 0.5% quantile (VaR) and expected shortfall of the next session's return, and the upper 1%
quantile, with:

* gauss        μ + σ·Φ⁻¹(p) on the engine's σ;
* fhs750       empirical quantile of the engine's last 750 standardised errors (filtered historical
               simulation; the engine's own conformal bands use this pool);
* fhs1500      the same on 1,500 errors;
* evt1500      a generalised Pareto tail fitted beyond the 10% quantile of the last 1,500 errors
               (McNeil & Frey 2000), the method the analyst now reports.

Every method uses only errors of sessions already closed. Reported per half (dev 2016-21, holdout 2021-26):
violation rate, Kupiec and Christoffersen conditional-coverage p-values, and the average tick loss and
FZ0 joint (VaR, ES) loss against fhs750 with 20-day moving-block bootstrap p-values.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nifty_engine.forecaster import meta_combine, run_walk_forward  # noqa: E402
from nifty_engine.models import ModelSuite, build_frame  # noqa: E402
from nifty_engine.quant import evt  # noqa: E402
from scripts.run_backtest import load_csv_dir  # noqa: E402

PROBS = (0.05, 0.025, 0.01, 0.005)
METHODS = ("gauss", "fhs750", "fhs1500", "evt1500")


def block_p(d: np.ndarray, block: int = 20, reps: int = 3000, seed: int = 0) -> float:
    d = d[np.isfinite(d)]
    rng = np.random.default_rng(seed)
    n, m = len(d), d.mean()
    starts = rng.integers(0, n - block, (reps, int(np.ceil(n / block))))
    means = np.array([np.concatenate([d[a:a + block] for a in row])[:n].mean() for row in starts]) - m
    return float(np.mean(np.abs(means) >= abs(m)))


def forecasts(M: pd.DataFrame, idx: np.ndarray):
    r1, mu, sg = (M[c].to_numpy(dtype=float) for c in ("r1", "mu1", "sigma1"))
    e = (r1 - mu) / sg
    n = len(M)
    Q = {m: {p: np.full(n, np.nan) for p in PROBS} for m in METHODS}
    E = {m: {p: np.full(n, np.nan) for p in PROBS} for m in METHODS}
    U = {m: np.full(n, np.nan) for m in METHODS}
    xi = np.full(n, np.nan)
    for i in idx:
        for p in PROBS:
            z = norm.ppf(p)
            Q["gauss"][p][i], E["gauss"][p][i] = mu[i] + sg[i] * z, mu[i] - sg[i] * norm.pdf(z) / p
        U["gauss"][i] = mu[i] + sg[i] * norm.ppf(0.99)
        for name, w in (("fhs750", 750), ("fhs1500", 1500)):
            x = e[max(0, i - w):i]
            x = x[np.isfinite(x)]
            for p in PROBS:
                q = np.quantile(x, p)
                Q[name][p][i], E[name][p][i] = mu[i] + sg[i] * q, mu[i] + sg[i] * x[x <= q].mean()
            U[name][i] = mu[i] + sg[i] * np.quantile(x, 0.99)
        x = e[max(0, i - 1500):i]
        x = x[np.isfinite(x)]
        lo, hi = evt.gpd_tail(-x, PROBS), evt.gpd_tail(x, [0.01])
        for j, p in enumerate(PROBS):
            Q["evt1500"][p][i], E["evt1500"][p][i] = mu[i] - sg[i] * lo["var"][j], mu[i] - sg[i] * lo["es"][j]
        U["evt1500"][i] = mu[i] + sg[i] * hi["var"][0]
        xi[i] = lo["xi"]
    return Q, E, U, xi


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv-dir", type=Path, required=True)
    args = ap.parse_args()
    F, _ = build_frame(load_csv_dir(args.csv_dir))
    eval_start = F.index[-1] - pd.Timedelta(days=int(10 * 365.25))
    ft = int(np.searchsorted(F.index.values, np.datetime64(eval_start), side="left"))
    start = max(400, ft - 1 - 750)
    R, _ = run_walk_forward(F, start, len(F) - 2, ModelSuite(), refit_every=20)
    M = meta_combine(R)[0]
    r1 = M["r1"].to_numpy(dtype=float)
    idx = np.where((pd.to_datetime(M["date1"]) >= F.index[ft]).to_numpy() & np.isfinite(r1))[0]
    Q, E, U, xi = forecasts(M, idx)
    h = len(idx) // 2
    for name, ii in (("dev", idx[:h]), ("holdout", idx[h:]), ("all", idx)):
        y = r1[ii]
        print(f"\n{name}: {len(ii)} sessions, {M['date1'].iloc[ii[0]]:%Y-%m-%d} → {M['date1'].iloc[ii[-1]]:%Y-%m-%d}; "
              f"mean lower-tail ξ {np.nanmean(xi[ii]):.3f}")
        for p in PROBS:
            print(f"  lower {100 * p:.1f}% (expect {p * len(ii):.0f} violations)")
            bt = evt.tick_loss(y, Q["fhs750"][p][ii], p)
            bf = evt.fz0_loss(y, Q["fhs750"][p][ii], E["fhs750"][p][ii], p)
            for m in METHODS:
                hit = y <= Q[m][p][ii]
                k, c = evt.kupiec(hit, p), evt.christoffersen(hit, p)
                line = (f"    {m:<8} {hit.sum():>3} ({100 * hit.mean():.2f}%)  Kupiec p {k['p_value']:.2f}  "
                        f"Christoffersen CC p {c['p_cc']:.2f}")
                if m != "fhs750":
                    dt = evt.tick_loss(y, Q[m][p][ii], p) - bt
                    df = evt.fz0_loss(y, Q[m][p][ii], E[m][p][ii], p) - bf
                    line += (f"  tick vs fhs750 {1e4 * np.mean(dt):+.3f}e-4 (p {block_p(dt):.2f})  "
                             f"FZ0 {np.mean(df):+.4f} (p {block_p(df):.2f})")
                print(line)
        print("  upper 1.0%")
        for m in METHODS:
            hit = y >= U[m][ii]
            k = evt.kupiec(hit, 0.01)
            print(f"    {m:<8} {hit.sum():>3} ({100 * hit.mean():.2f}%)  Kupiec p {k['p_value']:.2f}")


if __name__ == "__main__":
    main()

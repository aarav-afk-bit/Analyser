"""
Does Realized GARCH (Hansen, Huang & Shek 2012) improve next-day volatility forecasts?

    python -m scripts.realized_garch_check --csv-dir ./mydata

Runs the walk-forward over the 10-year test window (Realized GARCH refitted every 20 sessions on the last
~10 years, warm-started, and recorded as sig_rgarch), then compares QLIKE against the next session's
squared return:

* Realized GARCH alone against GJR-GARCH-t alone and against HAR-RV-IV alone;
* the engine's blended σ with Realized GARCH added as a fourth candidate, and replacing GJR-GARCH,
  against the blend as it is;

on the dev half (2016-21) and the holdout half (2021-26), with 20-day moving-block bootstrap p-values.
Adopted only if it wins on dev and the holdout confirms it.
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
from scripts.rough_vol_check import block_p, qlike  # noqa: E402
from scripts.run_backtest import load_csv_dir  # noqa: E402

VARIANTS = {"blend as is": ("garch", "har", "vix"),
            "+ rgarch": ("garch", "har", "vix", "rgarch"),
            "rgarch for GARCH": ("rgarch", "har", "vix")}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv-dir", type=Path, required=True)
    args = ap.parse_args()
    F, _ = build_frame(load_csv_dir(args.csv_dir))
    eval_start = F.index[-1] - pd.Timedelta(days=int(10 * 365.25))
    ft = int(np.searchsorted(F.index.values, np.datetime64(eval_start), side="left"))
    start = max(400, ft - 1 - 750)
    R, fm = run_walk_forward(F, start, len(F) - 2, ModelSuite(), refit_every=20)
    m = fm.rgarch
    print(f"Last fit: β {m.beta:.3f}, γ {m.gamma:.3f}, φ {m.phi:.3f}, τ₁ {m.tau1:+.3f}, τ₂ {m.tau2:+.3f}, "
          f"σ_u {m.sigma_u:.3f}, persistence {m.persistence:.3f} (half-life {m.half_life:.0f} sessions)")
    meta = {k: meta_combine(R, MetaConfig(vol_candidates=c))[0] for k, c in VARIANTS.items()}
    r1 = R["r1"].to_numpy()
    idx = np.where((pd.to_datetime(R["date1"]) >= F.index[ft]).to_numpy() & np.isfinite(r1))[0]
    h = len(idx) // 2
    base = meta["blend as is"]["sigma1"].to_numpy()
    rg = R["sig_rgarch"].to_numpy()
    print("QLIKE difference (negative = better)")
    for name, ii in (("dev", idx[:h]), ("holdout", idx[h:])):
        y = r1[ii]
        for ref, label in (("sig_garch", "GJR-GARCH"), ("sig_har", "HAR-RV-IV")):
            d = qlike(rg[ii], y) - qlike(R[ref].to_numpy()[ii], y)
            print(f"  {name:<8} Realized GARCH alone − {label:<9} alone {np.nanmean(d):+.4f} (p={block_p(d):.3f})")
        for k in ("+ rgarch", "rgarch for GARCH"):
            T = meta[k].iloc[ii]
            d = qlike(T["sigma1"].to_numpy(), y) - qlike(base[ii], y)
            cov = float(((T["r1"] >= T["c1_q05"]) & (T["r1"] <= T["c1_q95"])).mean())
            print(f"           engine σ, {k:<17} {np.nanmean(d):+.4f} (p={block_p(d):.3f})  "
                  f"90% coverage {100 * cov:.1f}%  weight {np.nanmean(T['w_rgarch']):.2f}")


if __name__ == "__main__":
    main()

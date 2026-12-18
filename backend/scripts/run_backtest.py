"""
Walk-forward backtest of the NIFTY engine on real data.

    cd backend
    python -m scripts.run_backtest                      # fetch from Yahoo, last 10 years
    python -m scripts.run_backtest --csv-dir ./mydata   # nifty.csv, vix.csv, sp500.csv, … (Yahoo CSV layout)

Writes ../backtest/BACKTEST_REPORT.md, summary.json and daily_forecasts.csv.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nifty_engine.backtest import full_evaluation, wilson  # noqa: E402
from nifty_engine.backtest_report import render_markdown  # noqa: E402
from nifty_engine.data import (ASIA_OPEN_CUES, GLOBAL_SYMBOLS, MarketData, YahooProvider, _clean_series,  # noqa: E402
                               clean_ohlcv)
from nifty_engine.data_quality import audit_market  # noqa: E402
from nifty_engine.forecaster import MetaConfig, meta_combine, run_walk_forward  # noqa: E402
from nifty_engine.models import ModelSuite, build_frame  # noqa: E402
from nifty_engine.quant.monte_carlo import SessionSpec, simulate_sessions  # noqa: E402
from nifty_engine.utils import TradingCalendar, ist_now, to_jsonable  # noqa: E402


def load_csv_dir(d: Path) -> MarketData:
    def rd(name):
        df = pd.read_csv(d / f"{name}.csv", index_col=0, parse_dates=True)
        df = df.drop(columns=[c for c in df.columns if c.lower().startswith("adj")])
        return clean_ohlcv(df)

    nifty = rd("nifty")
    vix = _clean_series(rd("vix")["Close"]) if (d / "vix.csv").exists() else None
    glob = {k: _clean_series(rd(k)["Close"]) for k in GLOBAL_SYMBOLS if (d / f"{k}.csv").exists()}
    opens = {k: _clean_series(rd(k)["Open"]) for k in ASIA_OPEN_CUES if (d / f"{k}.csv").exists()}
    return MarketData(nifty=nifty, vix=vix, globals=glob, global_opens=opens, source=f"Yahoo Finance daily bars ({d.name} CSV cache)")


def high_low_eval(R: pd.DataFrame, F: pd.DataFrame, paths: int = 2000) -> dict:
    pos_arr = R["pos"].to_numpy()
    e1 = ((R["r1"] - R["mu1"]) / R["sigma1"]).to_numpy()
    g2 = (F["gap"] ** 2).to_numpy()
    r2 = (F["r"] ** 2).to_numpy()
    up = np.log(F["high"] / F["close"].shift(1)).to_numpy()
    dn = np.log(F["low"] / F["close"].shift(1)).to_numpy()
    rg = np.log(F["high"] / F["low"]).to_numpy()
    rows = []
    for i in range(len(R)):
        if not np.isfinite(R["r1"].iat[i]) or not np.isfinite(R["mu1"].iat[i]):
            continue
        pos = pos_arr[i]
        pool = e1[max(0, i - 750):i]
        pool = pool[np.isfinite(pool)]
        if len(pool) < 200:
            continue
        pool = (pool - pool.mean()) / pool.std()
        gs = float(np.clip(np.nansum(g2[max(1, pos - 500):pos + 1]) / max(np.nansum(r2[max(1, pos - 500):pos + 1]), 1e-12), 0.05, 0.8))
        c0 = R["close0"].iat[i]
        sim = simulate_sessions(c0, [SessionSpec(mu=R["mu1"].iat[i], sigma=R["sigma1"].iat[i], gap_share=gs)],
                                pool=pool, n_paths=paths, steps=75, seed=int(pos))[0]
        hq = np.quantile(sim["high"], [0.1, 0.5, 0.9])
        lq = np.quantile(sim["low"], [0.1, 0.5, 0.9])
        rq = np.quantile(sim["high"] - sim["low"], [0.1, 0.5, 0.9])
        h1, l1 = R["high1"].iat[i], R["low1"].iat[i]
        nu = np.nanmean(up[max(1, pos - 19):pos + 1])
        nd = np.nanmean(dn[max(1, pos - 19):pos + 1])
        nr = np.nanmean(rg[max(1, pos - 19):pos + 1])
        rows.append({"h_in": hq[0] <= h1 <= hq[2], "l_in": lq[0] <= l1 <= lq[2], "r_in": rq[0] <= h1 - l1 <= rq[2],
                     "h_err": hq[1] - h1, "l_err": lq[1] - l1, "r_err": rq[1] - (h1 - l1),
                     "h_naive": c0 * np.exp(nu) - h1, "l_naive": c0 * np.exp(nd) - l1,
                     "r_naive": c0 * (np.exp(nr) - 1) - (h1 - l1)})
    D = pd.DataFrame(rows)
    if D.empty:
        return {}
    return {"n": len(D), "high_cov80": D["h_in"].mean(), "low_cov80": D["l_in"].mean(), "range_cov80": D["r_in"].mean(),
            "high_mae": D["h_err"].abs().mean(), "low_mae": D["l_err"].abs().mean(), "range_mae": D["r_err"].abs().mean(),
            "high_mae_naive": D["h_naive"].abs().mean(), "low_mae_naive": D["l_naive"].abs().mean(),
            "range_mae_naive": D["r_naive"].abs().mean()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv-dir", type=Path, default=None)
    ap.add_argument("--eval-years", type=float, default=10.0)
    ap.add_argument("--refit-every", type=int, default=20)
    ap.add_argument("--warmup", type=int, default=750)
    ap.add_argument("--hilo-paths", type=int, default=2000)
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[2] / "backtest")
    args = ap.parse_args()

    t_start = time.time()
    md = load_csv_dir(args.csv_dir) if args.csv_dir else YahooProvider(years=20).fetch()
    cal = TradingCalendar()
    issues = []
    now = ist_now()
    # A bar is partial if the data was downloaded before that session closed. For a CSV cache that is the
    # file's modification time, not the time this script runs.
    asof = (dt.datetime.fromtimestamp((args.csv_dir / "nifty.csv").stat().st_mtime, tz=dt.timezone.utc)
            .astimezone(now.tzinfo) if args.csv_dir else now)
    last = md.nifty.index[-1].date()
    if last == asof.date() and asof.time() < dt.time(15, 45):
        issues.append(f"Dropped the {last} bar: the data was downloaded at {asof:%H:%M} IST, before that session's "
                      f"close was final (partial bar).")
        md.nifty = md.nifty.iloc[:-1]
    recent = md.nifty.index[md.nifty.index >= md.nifty.index[-1] - pd.Timedelta(days=90)]
    expected = [d.date() for d in pd.bdate_range(recent[0], recent[-1]) if cal.is_trading_day(d.date())]
    missing = sorted(set(expected) - set(recent.date))
    if missing:
        issues.append("Weekdays in the last 90 days with no Yahoo bar (NSE holidays or missing data — check NSE): "
                      + ", ".join(str(m) for m in missing) + ". The next bar's return spans the gap.")
    vol0 = int((md.nifty["Volume"] == 0).sum())
    issues.append(f"Yahoo index volume is unreliable ({vol0} zero-volume bars); no model uses volume.")
    issues += [f"Data check: {q}" for q in audit_market(md, cal, lookback=len(md.nifty)) if q.severity == "warn"]

    F, _ = build_frame(md)
    eval_start = md.nifty.index[-1] - pd.Timedelta(days=int(args.eval_years * 365.25))
    first_target = int(np.searchsorted(F.index.values, np.datetime64(eval_start), side="left"))
    start = max(400, first_target - 1 - args.warmup)
    end = len(F) - 2                                   # last origin with a realised next session
    print(f"data {F.index[0].date()}→{F.index[-1].date()} ({len(F)} sessions); origins {F.index[start].date()}→"
          f"{F.index[end].date()}; scored targets from {F.index[first_target].date()}", flush=True)

    def prog(k, n):
        print(f"  walk-forward {k}/{n}  ({time.time() - t_start:.0f}s)", flush=True)

    R, _ = run_walk_forward(F, start, end, ModelSuite(), refit_every=args.refit_every, progress=prog)
    R, _ = meta_combine(R, MetaConfig())
    S = R[pd.to_datetime(R["date1"]) >= F.index[first_target]].reset_index(drop=True)
    print(f"scoring {len(S)} sessions …", flush=True)
    ev = full_evaluation(S, F)
    ev["high_low"] = high_low_eval(S, F, args.hilo_paths) if args.hilo_paths else {}

    e = ev["eod_next_session"]["direction"]
    pre = ev.get("pre_open_same_session", {}).get("direction", {})
    meta = {
        "generated_at": now.strftime("%Y-%m-%d %H:%M IST"),
        "refit_every": args.refit_every, "warmup": args.warmup,
        "data_note": f"{md.source}; NIFTY {F.index[0].date()}→{F.index[-1].date()} ({len(F)} sessions), India VIX, "
                     "S&P 500, Nasdaq, USD/INR, Brent, Nikkei 225 and Hang Seng opening gaps. Prices are index levels "
                     "(no dividends).",
        "data_issues": issues,
        "post_hoc_changes": [
            "Evaluation only (no model change): the first run scored the pre-open view from the open to the close by "
            "assuming the overnight gap fully reverses intraday (expected open→close = pre-open close forecast − actual "
            "gap). That was badly miscalibrated (first-run figures): open→close hit rate 49.7%, Brier skill −16.2%, and the matching "
            "trading simulation lost 62.8%. It was replaced by the model's own intraday component (pre-open close "
            "forecast − the gap model's expected gap). Both numbers are shown in section 2. The corrected evaluation still "
            "shows no usable open→close edge: this fixed a wrong measurement, it did not create an edge.",
        ],
        "tuning_note": ("model structure, windows, shrinkage and caps were fixed before this run. During development a "
                        "single smoke test was run on the most recent 700 sessions (inside this test window) to check "
                        "the code worked; no parameter was changed as a result. Any later code change is a bug fix and "
                        "is listed in the commit history."),
        "verdict": (f"after-close direction calls were right {e['hit_rate'] * 100:.1f}% of the time against "
                    f"{e['always_up_rate'] * 100:.1f}% for simply always saying 'up' — "
                    + ("no meaningful edge on next-day direction from price history alone. "
                       if e['p_value_vs_always_up'] > 0.05 else "a statistically detectable but small edge. ")
                    + (f"Before the open, with overnight global cues, the same-session call was right "
                       f"{pre['hit_rate'] * 100:.1f}% of the time, but most of that is the overnight gap. "
                       if pre else "")
                    + "The engine's dependable value is in the size of the move (volatility, ranges, gap), "
                      "which is what option pricing depends on — not in calling direction."),
        "limitations": [
            "Index levels, not tradeable prices: futures basis, dividends, impact costs and slippage are approximated or ignored.",
            "Historical option quotes are not available here, so the options test prices straddles with Black-Scholes "
            "at India VIX (a 30-day index). Real weekly ATM IVs, skew, bid-ask spreads and expiry-day effects differ.",
            "The pre-open mode assumes S&P 500 / Nasdaq / USD-INR / Brent closes dated before the NSE session, and "
            "the Nikkei 225 (05:30 IST) and Hang Seng (07:00 IST) opening prints of that morning, are known at "
            "09:15 IST. It does not use GIFT Nifty, and Yahoo's Asian 'Open' is taken at face value.",
            "Ten years contain a handful of crises (2020 COVID crash, 2022 rate shock). Results in calm years and "
            "crisis years differ — see the year-by-year table.",
            "Past calibration does not guarantee future calibration. Re-run this backtest periodically.",
            "Nothing here is investment advice. Options can lose more than expected; size positions conservatively.",
        ],
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "BACKTEST_REPORT.md").write_text(render_markdown(ev, meta))
    (args.out / "summary.json").write_text(json.dumps(to_jsonable({"meta": meta, "results": ev}), indent=1))
    keep = ["date", "date1", "close0", "close1", "open1", "high1", "low1", "r1", "mu1", "sigma1", "p_up1",
            "c1_q05", "c1_q16", "c1_q50", "c1_q84", "c1_q95", "mu_pre", "p_up_pre", "pre_q05", "pre_q95",
            "gap", "gap1", "p_up_cum2", "close2", "comb", "markov_state"]
    out = S[[c for c in keep if c in S.columns]].copy()
    for q in ("c1_q05", "c1_q16", "c1_q50", "c1_q84", "c1_q95", "pre_q05", "pre_q95"):
        if q in out:
            out[q.replace("c1_", "close_").replace("pre_", "preopen_close_")] = (np.exp(out[q]) * out["close0"]).round(1)
            out = out.drop(columns=q)
    out["expected_gap_pts"] = (np.exp(S["gap"] * S["sig_garch"]) - 1) * S["close0"]
    out["actual_up"] = (S["r1"] > 0).astype(int)
    out = out.rename(columns={"date": "forecast_made_after_close_of", "date1": "target_session", "gap": "gap_model_z"})
    out.round(6).to_csv(args.out / "daily_forecasts.csv", index=False)
    print(f"done in {time.time() - t_start:.0f}s → {args.out}", flush=True)
    print(json.dumps(to_jsonable({"eod": {k: e[k] for k in ('n', 'hit_rate', 'always_up_rate', 'auc', 'brier_skill')}}), indent=1))


if __name__ == "__main__":
    main()

"""
Forecast evaluation — every number needed to judge the engine honestly.

Direction:   hit rate (Wilson 95% CI), always-up baseline, binomial tests,
             Brier score & skill vs causal climatology, log loss, AUC,
             reliability (calibration) table, high-conviction subset.
Distribution: central-interval coverage (50/68/80/90%) with Kupiec tests,
             pinball-loss skill vs a trailing-empirical-quantile baseline.
Point:       MAE of the median close vs random walk, Diebold-Mariano test.
Volatility:  QLIKE and Mincer-Zarnowitz R² for each vol model.
Per model:   information coefficient, hit rate, average meta-weight.
Trading:     simple, cost-inclusive simulations — reported with baselines.
Robustness:  Pesaran–Timmermann, block bootstrap, Holm-adjusted model tests,
             VIX regimes (backtest_stats.py).
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy import stats

from .backtest_stats import rigour_block
from .forecaster import QNAMES, QS
from .models import DIRECTION_MODELS, MODEL_LABELS
from .quant.black_scholes import bs_price

INTERVALS = {"50%": ("q25", "q75", 0.50), "68%": ("q16", "q84", 0.68), "80%": ("q10", "q90", 0.80),
             "90%": ("q05", "q95", 0.90)}


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def kupiec(viol: int, n: int, p: float) -> float:
    """Kupiec proportion-of-failures LR test p-value (H0: violation rate = p)."""
    if n == 0:
        return float("nan")
    x = viol
    phat = x / n
    if phat in (0.0, 1.0):
        ll1 = 0.0
    else:
        ll1 = x * math.log(phat) + (n - x) * math.log(1 - phat)
    ll0 = x * math.log(p) + (n - x) * math.log(1 - p)
    lr = -2 * (ll0 - ll1)
    return float(stats.chi2.sf(lr, 1))


def auc(score: np.ndarray, label: np.ndarray) -> float:
    ok = np.isfinite(score) & np.isfinite(label)
    s, y = score[ok], label[ok].astype(bool)
    if y.sum() == 0 or (~y).sum() == 0:
        return float("nan")
    ranks = stats.rankdata(s)
    return float((ranks[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum()))


def diebold_mariano(e1: np.ndarray, e2: np.ndarray) -> tuple[float, float]:
    """DM test on absolute errors (model e1 vs benchmark e2). Negative stat = model better."""
    d = np.abs(e1) - np.abs(e2)
    d = d[np.isfinite(d)]
    if len(d) < 30:
        return float("nan"), float("nan")
    n = len(d)
    lag = int(n ** (1 / 3))
    g0 = np.var(d)
    lrv = g0 + 2 * sum((1 - k / (lag + 1)) * np.cov(d[k:], d[:-k])[0, 1] for k in range(1, lag + 1))
    stat = d.mean() / math.sqrt(max(lrv, 1e-18) / n)
    return float(stat), float(2 * stats.norm.sf(abs(stat)))


def pinball(qpred: np.ndarray, y: np.ndarray, qs=QS) -> float:
    diff = y[:, None] - qpred
    loss = np.maximum(qs[None, :] * diff, (qs[None, :] - 1) * diff)
    return float(np.nanmean(loss))


def direction_block(p_up: np.ndarray, mu: np.ndarray, realized: np.ndarray, dates: pd.Series) -> dict:
    ok = np.isfinite(p_up) & np.isfinite(realized)
    p, m, y, d = p_up[ok], mu[ok], realized[ok], dates[ok].reset_index(drop=True)
    up = (y > 0).astype(float)
    pred_up = np.where(np.isfinite(m) & (m != 0), m > 0, p >= 0.5)
    hits = (pred_up == (y > 0))
    n = int(len(y))
    k = int(hits.sum())
    base = float(up.mean())
    # causal climatology: expanding up-rate known before each day
    clim = pd.Series(up).expanding().mean().shift(1).fillna(0.5).clip(0.01, 0.99).to_numpy()
    brier = float(np.mean((p - up) ** 2))
    brier_clim = float(np.mean((clim - up) ** 2))
    pc = np.clip(p, 1e-4, 1 - 1e-4)
    logloss = float(-np.mean(up * np.log(pc) + (1 - up) * np.log(1 - pc)))
    bins = [0, 0.40, 0.45, 0.48, 0.50, 0.52, 0.55, 0.60, 1.0]
    cal = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        sel = (p >= lo) & (p < hi)
        if sel.sum() == 0:
            continue
        kk = int(up[sel].sum())
        nn = int(sel.sum())
        cal.append({"bin": f"{lo:.2f}–{hi:.2f}", "n": nn, "mean_pred": float(p[sel].mean()),
                    "actual_up": kk / nn, "ci95": wilson(kk, nn)})
    conv = []
    for thr in (0.02, 0.05, 0.08):
        sel = np.abs(p - 0.5) >= thr
        nn = int(sel.sum())
        kk = int(hits[sel].sum())
        conv.append({"threshold": f"P(up) at least {thr * 100:.0f}pp from 50%", "n": nn,
                     "share_of_days": nn / n if n else float("nan"),
                     "hit_rate": kk / nn if nn else float("nan"), "ci95": wilson(kk, nn)})
    pred_up_n = int(pred_up.sum())
    return {
        "n": n, "hits": k, "hit_rate": k / n if n else float("nan"), "hit_ci95": wilson(k, n),
        "always_up_rate": base,
        "p_value_vs_50": float(stats.binomtest(k, n, 0.5, alternative="greater").pvalue) if n else float("nan"),
        "p_value_vs_always_up": float(stats.binomtest(k, n, base, alternative="greater").pvalue) if n else float("nan"),
        "predicted_up_share": pred_up_n / n if n else float("nan"),
        "hit_rate_when_pred_up": float(hits[pred_up].mean()) if pred_up_n else float("nan"),
        "hit_rate_when_pred_down": float(hits[~pred_up].mean()) if n - pred_up_n else float("nan"),
        "brier": brier, "brier_climatology": brier_clim, "brier_skill": 1 - brier / brier_clim,
        "log_loss": logloss, "log_loss_coin": math.log(2), "auc": auc(p, up),
        "calibration": cal, "conviction": conv,
    }


def interval_block(qframe: pd.DataFrame, realized: np.ndarray, close0: np.ndarray, baseline_q: np.ndarray) -> dict:
    ok = np.isfinite(realized) & qframe.notna().all(axis=1).to_numpy()
    y = realized[ok]
    q = qframe[ok]
    cov = {}
    for name, (lo, hi, nom) in INTERVALS.items():
        inside = (y >= q[lo].to_numpy()) & (y <= q[hi].to_numpy())
        n = len(y)
        viol = int(n - inside.sum())
        width_pts = float(np.mean((np.exp(q[hi].to_numpy()) - np.exp(q[lo].to_numpy())) * close0[ok]))
        cov[name] = {"nominal": nom, "actual": float(inside.mean()), "n": n, "kupiec_p": kupiec(viol, n, 1 - nom),
                     "avg_width_points": width_pts,
                     "avg_width_pct": float(np.mean(np.exp(q[hi].to_numpy()) - np.exp(q[lo].to_numpy())) * 100)}
    tails = {"below_q05": float((y < q["q05"]).mean()), "above_q95": float((y > q["q95"]).mean())}
    qp = q[QNAMES].to_numpy()
    pin = pinball(qp, y)
    bq = baseline_q[ok]
    okb = np.all(np.isfinite(bq), axis=1)
    pin_b = pinball(bq[okb], y[okb])
    pin_m = pinball(qp[okb], y[okb])
    med_close = np.exp(q["q50"].to_numpy()) * close0[ok]
    actual_close = np.exp(y) * close0[ok]
    err_m = med_close - actual_close
    err_rw = close0[ok] - actual_close
    dm, dm_p = diebold_mariano(err_m, err_rw)
    return {"coverage": cov, "tails": tails, "pinball": pin, "pinball_baseline": pin_b,
            "pinball_skill_vs_baseline": 1 - pin_m / pin_b if pin_b > 0 else float("nan"),
            "mae_points_median": float(np.mean(np.abs(err_m))), "mae_points_random_walk": float(np.mean(np.abs(err_rw))),
            "rmse_points_median": float(np.sqrt(np.mean(err_m ** 2))),
            "rmse_points_random_walk": float(np.sqrt(np.mean(err_rw ** 2))),
            "dm_stat_vs_random_walk": dm, "dm_p_value": dm_p}


def trailing_quantile_baseline(F_r: pd.Series, R: pd.DataFrame, horizon: int = 1, window: int = 750) -> np.ndarray:
    """Causal benchmark: empirical quantiles of the last `window` h-day returns."""
    r = F_r.to_numpy()
    if horizon == 2:
        r = r + np.roll(r, -1)
    out = np.full((len(R), len(QS)), np.nan)
    for i, pos in enumerate(R["pos"].to_numpy()):
        hist = r[max(1, pos - window - horizon + 2):pos - horizon + 2]
        hist = hist[np.isfinite(hist)]
        if len(hist) > 100:
            out[i] = np.quantile(hist, QS)
    return out


def vol_block(R: pd.DataFrame) -> list[dict]:
    rows = []
    r = R["r1"].to_numpy()
    for col, label in (("sig_garch", "GJR-GARCH-t"), ("sig_har", "HAR-RV-IV"), ("sig_vix_raw", "India VIX (raw)"),
                       ("sig_vix", "India VIX × VRP ratio"), ("sigma_raw", "Blend (pre-calibration)"),
                       ("sigma1", "Final calibrated σ")):
        if col not in R:
            continue
        s = R[col].to_numpy()
        ok = np.isfinite(s) & np.isfinite(r) & (s > 0)
        if ok.sum() < 50:
            continue
        h = s[ok] ** 2
        r2 = r[ok] ** 2
        ql = float(np.mean(np.maximum(r2, 1e-10) / h - np.log(np.maximum(r2, 1e-10) / h) - 1))
        slope, intercept, rval, _, _ = stats.linregress(h, r2)
        rows.append({"model": label, "n": int(ok.sum()), "qlike": ql, "mz_r2": float(rval ** 2),
                     "mz_slope": float(slope), "avg_ann_vol_pct": float(np.mean(s[ok]) * math.sqrt(252) * 100),
                     "realised_ann_vol_pct": float(np.std(r[ok]) * math.sqrt(252) * 100),
                     "abs_z_mean": float(np.mean(np.abs(r[ok]) / s[ok]))})
    return rows


def model_block(R: pd.DataFrame) -> list[dict]:
    out = []
    y = (R["r1"] / R["sig_garch"]).to_numpy()
    for m in DIRECTION_MODELS + ["global_cues"]:
        x = R[m].to_numpy()
        ok = np.isfinite(x) & np.isfinite(y)
        if ok.sum() < 50:
            continue
        ic = float(np.corrcoef(x[ok], y[ok])[0, 1]) if np.std(x[ok]) > 0 else float("nan")
        nz = ok & (x != 0)
        hits = np.sign(x[nz]) == np.sign(y[nz])
        n = int(ok.sum())
        out.append({"model": MODEL_LABELS.get(m, m), "key": m, "n": n, "ic": ic,
                    "ic_t": ic * math.sqrt(n) if np.isfinite(ic) else float("nan"),
                    "hit_rate": float(hits.mean()) if nz.sum() else float("nan"),
                    "hit_ci95": wilson(int(hits.sum()), int(nz.sum())),
                    "avg_weight": float(R.get(f"w_{m}", pd.Series(np.nan)).mean()) if f"w_{m}" in R else None,
                    "share_weighted": float((R[f"w_{m}"] > 0).mean()) if f"w_{m}" in R else None})
    return out


def gap_block(R: pd.DataFrame) -> dict:
    if "gap" not in R or R["gap"].notna().sum() < 50:
        return {}
    pred = (R["gap"] * R["sig_garch"]).to_numpy()
    act = R["gap1"].to_numpy()
    ok = np.isfinite(pred) & np.isfinite(act)
    p, a = pred[ok], act[ok]
    c0 = R["close0"].to_numpy()[ok]
    hits = np.sign(p) == np.sign(a)
    err_m = (np.exp(p) - np.exp(a)) * c0
    err_n = (1 - np.exp(a)) * c0
    dm, dmp = diebold_mariano(err_m, err_n)
    return {"n": int(ok.sum()), "corr": float(np.corrcoef(p, a)[0, 1]), "r2": float(np.corrcoef(p, a)[0, 1] ** 2),
            "direction_hit_rate": float(hits.mean()), "hit_ci95": wilson(int(hits.sum()), int(ok.sum())),
            "mae_open_points": float(np.mean(np.abs(err_m))), "mae_open_naive_points": float(np.mean(np.abs(err_n))),
            "dm_stat": dm, "dm_p_value": dmp}


def yearly_block(R: pd.DataFrame) -> list[dict]:
    out = []
    yrs = pd.to_datetime(R["date1"]).dt.year
    for y in sorted(yrs.dropna().unique()):
        S = R[yrs == y]
        ok = S["r1"].notna() & S["p_up1"].notna()
        S = S[ok]
        if len(S) < 20:
            continue
        up = (S["r1"] > 0).to_numpy()
        pred_up = np.where(S["mu1"] != 0, S["mu1"] > 0, S["p_up1"] >= 0.5)
        hits = pred_up == up
        brier = np.mean((S["p_up1"] - up) ** 2)
        brier_c = np.mean((up.mean() - up) ** 2)
        inside90 = ((S["r1"] >= S["c1_q05"]) & (S["r1"] <= S["c1_q95"])).mean()
        inside68 = ((S["r1"] >= S["c1_q16"]) & (S["r1"] <= S["c1_q84"])).mean()
        row = {"year": int(y), "n": int(len(S)), "hit_rate": float(hits.mean()), "always_up": float(up.mean()),
               "brier_skill_vs_in_year_base_rate": float(1 - brier / brier_c) if brier_c > 0 else float("nan"),
               "coverage68": float(inside68), "coverage90": float(inside90),
               "avg_sigma_pct": float(S["sigma1"].mean() * 100),
               "nifty_return_pct": float((np.exp(S["r1"].sum()) - 1) * 100)}
        if S["p_up_pre"].notna().sum() > 20:
            P = S[S["p_up_pre"].notna()]
            pu = np.where(P["mu_pre"] != 0, P["mu_pre"] > 0, P["p_up_pre"] >= 0.5)
            row["pre_open_hit_rate"] = float((pu == (P["r1"] > 0)).mean())
        out.append(row)
    return out


# ── Trading simulations (transparent, simplified) ───────────────────────────

def _perf(daily: np.ndarray) -> dict:
    d = np.nan_to_num(daily)
    eq = np.exp(np.cumsum(d))
    years = len(d) / 252
    peak = np.maximum.accumulate(eq)
    dd = (eq / peak - 1).min()
    sd = d.std() * math.sqrt(252)
    return {"total_return_pct": float((eq[-1] - 1) * 100), "cagr_pct": float((eq[-1] ** (1 / years) - 1) * 100) if years > 0 else float("nan"),
            "ann_vol_pct": float(sd * 100), "sharpe": float(d.mean() * 252 / sd) if sd > 0 else float("nan"),
            "max_drawdown_pct": float(dd * 100)}


def directional_sim(R: pd.DataFrame, threshold: float = 0.03, cost_per_side: float = 0.0002) -> dict:
    """Trade NIFTY futures (proxy: index returns) on the eod forecast. Costs per side as a fraction."""
    S = R[R["r1"].notna() & R["p_up1"].notna()].reset_index(drop=True)
    r = S["r1"].to_numpy()
    p = S["p_up1"].to_numpy()
    pos = np.where(p >= 0.5 + threshold, 1.0, np.where(p <= 0.5 - threshold, -1.0, 0.0))
    turns = np.abs(np.diff(np.concatenate([[0.0], pos])))
    strat = pos * r - turns * cost_per_side
    long_only = np.where(pos > 0, 1.0, 0.0)
    lturn = np.abs(np.diff(np.concatenate([[0.0], long_only])))
    out = {"threshold_pp": threshold * 100, "cost_per_side_pct": cost_per_side * 100,
           "days_in_market_pct": float((pos != 0).mean() * 100), "trades": int((turns > 0).sum()),
           "strategy_long_short": _perf(strat), "strategy_long_only": _perf(long_only * r - lturn * cost_per_side),
           "buy_and_hold": _perf(r)}
    if "p_intra" in S and S["p_intra"].notna().sum() > 100:
        # pre-open forecasts can only be traded from the open: score them on open→close returns
        intr = np.log(S["close1"] / S["open1"]).to_numpy()
        pp = S["p_intra"].to_numpy()
        ok = np.isfinite(pp)
        posp = np.where(pp >= 0.5 + threshold, 1.0, np.where(pp <= 0.5 - threshold, -1.0, 0.0))
        posp[~ok] = 0.0
        strat_p = posp * intr - (posp != 0) * 2 * cost_per_side
        hits = (np.sign(posp) == np.sign(intr))[posp != 0]
        out["pre_open_intraday"] = {**_perf(strat_p), "days_traded": int((posp != 0).sum()),
                                    "intraday_hit_rate": float(hits.mean()) if len(hits) else float("nan"),
                                    "hit_ci95": wilson(int(hits.sum()), int(len(hits))),
                                    "note": "Enters at the open, exits at the close: the overnight gap is NOT capturable."}
    return out


def straddle_sim(R: pd.DataFrame, days_to_expiry: int = 7, r_free: float = 0.06, edge: float = 0.10,
                 cost_pts: float = 2.0) -> dict:
    """Model-priced ATM straddle, held one session. Premiums use India VIX as the IV
    (VIX is a 30-day index, so real weekly ATM IVs differ) — a proxy, not real fills."""
    S = R[R["r1"].notna() & R["sig_vix_raw"].notna() & R["sigma1"].notna()].reset_index(drop=True)
    if len(S) < 100:
        return {}
    vix0 = S["sig_vix_raw"].to_numpy() * math.sqrt(252)
    vix1 = np.roll(vix0, -1)
    vix1[-1] = vix0[-1]
    s0 = S["close0"].to_numpy()
    s1 = S["close1"].to_numpy()
    K = np.round(s0 / 50) * 50
    T0 = days_to_expiry / 365
    T1 = (days_to_expiry - 1) / 365
    entry = bs_price(s0, K, T0, r_free, vix0, 0.0, "call") + bs_price(s0, K, T0, r_free, vix0, 0.0, "put")
    exit_ = bs_price(s1, K, T1, r_free, vix1, 0.0, "call") + bs_price(s1, K, T1, r_free, vix1, 0.0, "put")
    long_pnl = exit_ - entry
    fc = S["sigma1"].to_numpy() * math.sqrt(252)
    ratio = fc / vix0
    signal = np.where(ratio < 1 - edge, -1.0, np.where(ratio > 1 + edge, 1.0, 0.0))
    strat = signal * long_pnl - np.abs(signal) * cost_pts
    always_short = -long_pnl - cost_pts

    def summ(x, active):
        x = x[active]
        return {"days": int(active.sum()), "total_points": float(x.sum()), "avg_points": float(x.mean()) if len(x) else float("nan"),
                "win_rate": float((x > 0).mean()) if len(x) else float("nan"),
                "worst_day_points": float(x.min()) if len(x) else float("nan"),
                "points_sharpe": float(x.mean() / x.std() * math.sqrt(252)) if len(x) > 1 and x.std() > 0 else float("nan")}

    return {"assumptions": {"iv_source": "India VIX close (30-day index) used as ATM IV", "days_to_expiry": days_to_expiry,
                            "holding": "1 session", "cost_points_round_trip": cost_pts, "edge_threshold": edge},
            "vol_signal_strategy": summ(strat, signal != 0),
            "short_when_signal_says_short": summ(-long_pnl - cost_pts, signal < 0),
            "long_when_signal_says_long": summ(long_pnl - cost_pts, signal > 0),
            "always_short_baseline": summ(always_short, np.ones(len(S), bool))}


def full_evaluation(R: pd.DataFrame, F: pd.DataFrame) -> dict:
    R = R.copy()
    ok1 = R["r1"].notna()
    # The pre-open view's own intraday component: expected close move minus the model's expected gap.
    # (A first version used mu_pre − *actual* gap, i.e. assumed the gap fully fills; that was badly
    # miscalibrated and is kept below only as a disclosed variant.)
    exp_gap = R["gap"] * R["sig_garch"]
    R["mu_intra"] = R["mu_pre"] - exp_gap
    R["p_intra"] = stats.norm.cdf(R["mu_intra"] / (0.8 * R["sigma1"]))
    R["mu_intra_gapfill"] = R["mu_pre"] - R["gap1"]
    c1 = R[[f"c1_{q}" for q in QNAMES]].copy()
    c1.columns = QNAMES
    c2 = R[[f"c2_{q}" for q in QNAMES]].copy()
    c2.columns = QNAMES
    pre = R[[f"pre_{q}" for q in QNAMES]].copy()
    pre.columns = QNAMES
    base1 = trailing_quantile_baseline(F["r"], R, 1)
    base2 = trailing_quantile_baseline(F["r"], R, 2)
    cum2 = (R["r1"] + R["r2"]).to_numpy()
    res = {
        "period": {"first_forecast_for": str(pd.to_datetime(R.loc[ok1, "date1"]).min().date()),
                   "last_forecast_for": str(pd.to_datetime(R.loc[ok1, "date1"]).max().date()),
                   "sessions": int(ok1.sum())},
        "eod_next_session": {
            "direction": direction_block(R["p_up1"].to_numpy(), R["mu1"].to_numpy(), R["r1"].to_numpy(), R["date1"]),
            "distribution": interval_block(c1, R["r1"].to_numpy(), R["close0"].to_numpy(), base1)},
        "eod_two_sessions_cumulative": {
            "direction": direction_block(R["p_up_cum2"].to_numpy(), (R["mu1"] + R["mu2"]).to_numpy(), cum2, R["date1"]),
            "distribution": interval_block(c2, cum2, R["close0"].to_numpy(), base2)},
        "eod_day2_alone": {
            "direction": direction_block(R["p_up2"].to_numpy(), R["mu2"].to_numpy(), R["r2"].to_numpy(), R["date1"])},
        "models": model_block(R),
        "volatility": vol_block(R),
        "gap_model": gap_block(R),
        "yearly": yearly_block(R),
        "trading": {"directional": directional_sim(R), "straddle_proxy": straddle_sim(R)},
    }
    if R["p_up_pre"].notna().sum() > 100:
        res["pre_open_same_session"] = {
            "direction": direction_block(R["p_up_pre"].to_numpy(), R["mu_pre"].to_numpy(), R["r1"].to_numpy(), R["date1"]),
            "distribution": interval_block(pre, R["r1"].to_numpy(), R["close0"].to_numpy(), base1)}
        intr = np.log(R["close1"] / R["open1"]).to_numpy()
        # the tradeable part: does the pre-open view beat the gap-continuation baseline intraday?
        gap_dir = np.sign(R["gap1"].to_numpy())
        okp = np.isfinite(R["p_up_pre"].to_numpy()) & np.isfinite(intr)
        res["pre_open_same_session"]["intraday_open_to_close"] = direction_block(
            R["p_intra"].to_numpy(), R["mu_intra"].to_numpy(), intr, R["date1"])
        res["pre_open_same_session"]["gap_follow_baseline_hit_rate"] = float(
            (gap_dir[okp] == np.sign(intr[okp])).mean())
        gf = R["mu_intra_gapfill"].to_numpy()
        okg = okp & np.isfinite(gf)
        res["pre_open_same_session"]["gap_fill_variant_hit_rate"] = float(
            (np.sign(gf[okg]) == np.sign(intr[okg])).mean())
    if "pre_open_same_session" in res:
        res["pre_open_same_session"]["conviction"] = conviction_block(R)
    res["robustness"] = rigour_block(R[ok1].reset_index(drop=True), res["models"])
    return res


# Pre-open calls this confident or more are "high conviction". 0.70 was the first threshold whose hit rate
# cleared 75% on the dev half (2016–21); the holdout half (2021–26) was checked once afterwards
# (backtest/experiments/high-conviction.md).
CONVICTION_THRESHOLD = 0.70


def conviction_block(R: pd.DataFrame, threshold: float = CONVICTION_THRESHOLD) -> dict:
    """Pre-open direction hit rate on the days the engine is confident (P(up) ≥ threshold or ≤ 1 − threshold),
    per half of the window, with the open→close hit rate on those same days: the part a trade placed at the
    open could capture."""
    p = R["p_up_pre"].to_numpy(dtype=float)
    r1 = R["r1"].to_numpy(dtype=float)
    oc = np.log(R["close1"] / R["open1"]).to_numpy(dtype=float)
    ok = np.isfinite(p) & np.isfinite(r1)
    idx = np.where(ok)[0]
    h = len(idx) // 2
    out = {"threshold": threshold}
    for name, ii in (("all", idx), ("dev", idx[:h]), ("holdout", idx[h:])):
        sel = ii[np.abs(p[ii] - 0.5) >= threshold - 0.5]
        n = len(sel)
        k = int(((p[sel] > 0.5) == (r1[sel] > 0)).sum()) if n else 0
        ko = int(((p[sel] > 0.5) == (oc[sel] > 0)).sum()) if n else 0
        out[name] = {"days": n, "share_of_days": n / len(ii) if len(ii) else float("nan"),
                     "hit_rate": k / n if n else float("nan"), "hit_ci95": wilson(k, n),
                     "open_to_close_hit_rate": ko / n if n else float("nan")}
    return out

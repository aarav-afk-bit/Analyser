"""
NIFTY 50 analyst — the orchestrator.

`run_nifty_analysis()` runs the whole desk and writes the note an analyst would hand a trader:

  1. Data & clock — loads NIFTY, India VIX and global markets; works out whether we are before the
     open (pre-open forecast with overnight cues), in the session (live: conditions on today's open,
     high, low and price) or after the close (end-of-day forecast for the next two sessions).
  2. Forecast — the walk-forward model stack (Markov chain, HMM, GJR-GARCH, Kalman, AR, logistic,
     technical, mean reversion, global cues) combined by trailing skill, with calibrated quantiles.
  3. Monte Carlo — filtered-historical-simulation paths for the next two sessions (open/high/low/close),
     touch probabilities for key levels, and daily paths to option expiry.
  4. Regimes, volatility desk, technicals, levels.
  5. Options desk — chain analytics, strategy lab evaluated under the forecast distribution, sizing,
     exit plan, or an explicit "stand aside".
  6. Fundamentals (index valuation, optional constituent scan).
  7. Track record — out-of-sample statistics from the same walk-forward, plus the 10-year backtest.

Everything returned is JSON-safe. Nothing here is investment advice.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

from .backtest import CONVICTION_THRESHOLD, direction_block
from .config import EngineConfig
from .data import MarketData, OptionChain, fetch_nse_option_chain, load_market, parse_option_chain_csv
from .data_quality import audit_market
from .forecaster import LIVE_HISTORY, QNAMES, QS, live_forecast
from .fundamental import constituent_analysis, index_valuation
from .models import DIRECTION_MODELS, MODEL_LABELS
from .options import (build_candidates, carry, chain_analytics, evaluate_strategy, fill_chain_iv, fit_smile, model_chain,
                      payoff_curve, recommend)
from .quant.monte_carlo import (SessionSpec, calibrate_merton, histogram, simulate_daily_to_horizon,
                                simulate_sessions, standardise_pool, summarize, touch_probabilities)
from .quant.volatility import garch_forecast, iv_rank, realized_vol_table, vol_cone
from .options import strike_ladder
from .risk_neutral import fit_svi_chain, risk_neutral_view
from .quant.monte_carlo import path_extremes
from .quant import evt
from .technical import candlestick_patterns, chart_frame, key_levels, technical_snapshot
from .utils import IST, TradingCalendar, finite, ist_now, safe_float, to_jsonable
from .options import fit_heston
from .quant import heston as heston_model

BACKTEST_SUMMARY = Path(__file__).resolve().parents[2] / "backtest" / "summary.json"
TD = 252

DISCLAIMER = ("Research tool, not investment advice. Forecasts are probabilistic; the 10-year walk-forward "
              "backtest shows no reliable edge in next-day direction from end-of-day data, a modest edge "
              "once overnight global cues are known, and well-calibrated ranges. Options can lose 100% of "
              "premium and short options can lose more than the credit received.")


# ── 1. Clock & session context ──────────────────────────────────────────────

def session_context(md: MarketData, now: dt.datetime, cal: TradingCalendar, spot: float | None = None,
                    mode: str | None = None) -> dict:
    """Decide the forecast mode and which sessions are being forecast."""
    now = now.astimezone(IST)
    today = now.date()
    df = md.nifty
    last = df.index[-1].date()
    warnings: list[str] = []
    partial = None
    md_fit = md
    phase = "post_close" if md.is_synthetic else cal.phase(now)

    if md.is_synthetic:
        auto = "eod"
        s1 = cal.next_trading_day(last)
    elif last == today and phase in ("pre_open", "live"):
        # the provider already has a (partial) bar for today: the session is running
        bar = df.iloc[-1]
        partial = {"open": float(bar["Open"]), "high": float(bar["High"]), "low": float(bar["Low"]),
                   "last": float(bar["Close"])}
        md_fit = dataclasses.replace(md, nifty=df.iloc[:-1])
        auto, s1 = "live", today
    elif cal.is_trading_day(today) and phase in ("pre_open", "live"):
        auto, s1 = ("live" if (phase == "live" and spot) else "pre_open"), today
        if phase == "live" and not spot:
            warnings.append("The session is open but the data source has no intraday bar yet: showing the "
                            "pre-open forecast. Pass the current NIFTY price (spot) to condition on it.")
    else:
        auto = "eod"
        s1 = cal.next_trading_day(today if today >= last else last)
    use_mode = mode or auto
    if use_mode == "live" and auto != "live":
        warnings.append("Live mode requested outside a running session — using the automatic mode instead.")
        use_mode = auto
    if use_mode == "pre_open" and auto == "live":
        use_mode = "live"

    fit_last = md_fit.nifty.index[-1].date()
    if not md.is_synthetic:
        expected = today if (cal.is_trading_day(today) and phase == "post_close") else cal.prev_trading_day(today)
        if fit_last < expected:
            missing = []
            d = cal.next_trading_day(fit_last)
            while d <= expected and len(missing) < 10:
                missing.append(d.isoformat())
                d = cal.next_trading_day(d)
            warnings.append(f"The data source has no bar for {', '.join(missing)} (an exchange holiday the "
                            f"engine's calendar does not know, or a provider delay). The forecast starts from the "
                            f"{fit_last} close.")
        # holes inside the recent history (a missing day makes two sessions look like one move)
        recent = [d.date() for d in md_fit.nifty.index[-6:]]
        have = set(recent)
        holes = []
        d = cal.next_trading_day(recent[0])
        while d < fit_last:
            if d not in have:
                holes.append(d.isoformat())
            d = cal.next_trading_day(d)
        if holes:
            warnings.append(f"The data source has no bar for {', '.join(holes[:10])} inside the last five sessions "
                            f"(an exchange holiday the engine's calendar does not know, or a provider gap). The "
                            f"move across that gap is counted as one session, which overstates that day's move "
                            f"in the Markov state and the technical indicators.")
    s2 = cal.next_trading_day(s1)
    # exchange holidays between the last bar and the sessions being forecast (shown in the note)
    skipped = []
    d = fit_last + dt.timedelta(days=1)
    while d < s2 and len(skipped) < 10:
        if d.weekday() < 5 and cal.is_holiday(d):
            skipped.append({"date": d.isoformat(), "name": cal.holiday_name(d)})
        d += dt.timedelta(days=1)
    if not md.is_synthetic:
        cw = cal.coverage_warning(s2)
        if cw:
            warnings.append(cw)
    prev_close = float(md_fit.nifty["Close"].iloc[-1])
    frac = cal.fraction_remaining(now) if use_mode == "live" else 1.0
    if use_mode == "live":
        cur = float(spot) if spot else (partial["last"] if partial else prev_close)
    else:
        cur = float(spot) if spot else prev_close
    return {"mode": use_mode, "auto_mode": auto, "phase": phase, "now": now, "today": today,
            "last_bar": last, "origin_date": fit_last, "session1": s1, "session2": s2, "holidays_skipped": skipped,
            "partial": partial, "md_fit": md_fit, "prev_close": prev_close, "spot": cur,
            "frac_remaining": frac, "warnings": warnings}


# ── 2. Forecast tables ──────────────────────────────────────────────────────

def _qprices(row: pd.Series, prefix: str, base: float) -> dict | None:
    vals = [row.get(f"{prefix}_{q}") for q in QNAMES]
    if not all(finite(v) for v in vals):
        return None
    return {q.replace("q", "p"): base * math.exp(float(v)) for q, v in zip(QNAMES, vals)}


def _mc_quantiles(x: np.ndarray) -> dict:
    return {q.replace("q", "p"): float(v) for q, v in zip(QNAMES, np.quantile(x, QS))}


def _session_block(label: str, date: dt.date, method: str, ref: float, quant: dict, p_up: float,
                   mean_ret: float, sigma: float, sim: dict, spot: float, call_vs_spot: bool = False) -> dict:
    hi, lo, cl = sim["high"], sim["low"], sim["close"]
    p_spot = float((cl > spot).mean())
    p_call = p_spot if call_vs_spot else p_up
    return {
        "label": label, "date": date, "method": method, "reference_close": ref,
        "median": quant["p50"], "mean_return_pct": 100 * mean_ret, "sigma_pct": 100 * sigma,
        "p_up": p_up, "p_up_vs_spot": p_spot, "call_reference": "current price" if call_vs_spot else "previous close",
        "quantiles": quant,
        "range_50": [quant["p25"], quant["p75"]], "range_80": [quant["p10"], quant["p90"]],
        "range_90": [quant["p05"], quant["p95"]],
        "open": _mc_quantiles(sim["open"]), "high": _mc_quantiles(hi), "low": _mc_quantiles(lo),
        "expected_range_pts": float(np.median(hi - lo)),
        "histogram": histogram(cl, bins=40),
        "direction_call": ("Up" if p_call >= 0.55 else "Down" if p_call <= 0.45 else "No edge (≈ coin-flip)")
        + (" from the current price" if call_vs_spot else ""),
    }


def conviction_flag(p_up: float, backtest: dict | None, threshold: float = CONVICTION_THRESHOLD) -> dict:
    """Is today's pre-open call a high-conviction one, and how did such calls do in the 10-year backtest?"""
    high = abs(p_up - 0.5) >= threshold - 0.5
    bt = ((backtest or {}).get("results", {}).get("pre_open_same_session", {}) or {}).get("conviction")
    out = {"high": bool(high), "threshold": threshold, "p_up": p_up, "backtest": bt}
    side = "up" if p_up > 0.5 else "down"
    if bt and bt.get("all", {}).get("days"):
        a, d, h = bt["all"], bt["dev"], bt["holdout"]
        stats = (f"in the 10-year backtest such calls were right {100 * a['hit_rate']:.0f}% of the time "
                 f"({100 * d['hit_rate']:.0f}% in 2016–21, {100 * h['hit_rate']:.0f}% in 2021–26), on about "
                 f"{100 * a['share_of_days']:.0f}% of days")
        caveat = (f"Most of that is the overnight gap: from the open to the close such days went the called way only "
                  f"{100 * a['open_to_close_hit_rate']:.0f}% of the time, so a position opened at 09:15 does not "
                  "inherit this hit rate.")
    else:
        stats, caveat = "the backtest summary is unavailable", ""
    if high:
        out["read"] = (f"High-conviction pre-open call: {side} (P(up) {100 * p_up:.0f}%, beyond the "
                       f"{100 * threshold:.0f}/{100 * (1 - threshold):.0f}% threshold); {stats}. {caveat}").strip()
    else:
        out["read"] = (f"Not a high-conviction day (P(up) {100 * p_up:.0f}%, inside {100 * (1 - threshold):.0f}–"
                       f"{100 * threshold:.0f}%). High-conviction calls: {stats}.")
    return out


def forecast_and_simulate(wf, ctx: dict, cfg: EngineConfig, seed: int) -> dict:
    R, fm, F = wf.records, wf.fitted, wf.frame
    L = R.iloc[-1]
    mode = ctx["mode"]
    c0 = ctx["prev_close"]
    gs = float(fm.gap_share)
    notes = []

    s1, s1_sigma = float(L["mu1"]), float(L["sigma1"])
    have_pre = mode in ("pre_open", "live") and finite(L.get("mu_pre"))
    if mode in ("pre_open", "live") and not have_pre:
        notes.append("Overnight global cues were unavailable, so the end-of-day forecast is shown.")
    gap_pred = float(L["gap"] * L["sig_garch"]) if finite(L.get("gap")) else float("nan")

    pool_key = "pool_pre" if have_pre else "pool1"
    pool = wf.meta_state.get(pool_key)
    pool = standardise_pool(pool) if pool is not None and len(pool) >= 200 else None

    if mode == "live":
        p = ctx["partial"] or {"open": ctx["spot"], "high": ctx["spot"], "low": ctx["spot"]}
        g_act = math.log(p["open"] / c0)
        spec1 = SessionSpec(mu=g_act, sigma=s1_sigma, gap_share=gs, gap_mean=g_act, known_open=p["open"],
                            known_high=p["high"] if ctx["partial"] else None,
                            known_low=p["low"] if ctx["partial"] else None,
                            current_price=ctx["spot"], frac_remaining=ctx["frac_remaining"])
        notes.append("Live: today's open, high and low are known; the rest of the session is simulated from the "
                     "current price with no intraday drift (the backtest found no intraday directional edge).")
    elif have_pre:
        mu_pre, sig_pre = float(L["mu_pre"]), float(L["sigma_pre"])
        spec1 = SessionSpec(mu=mu_pre, sigma=sig_pre, gap_share=gs,
                            gap_mean=gap_pred if finite(gap_pred) else 0.0)
    else:
        spec1 = SessionSpec(mu=s1, sigma=s1_sigma, gap_share=gs, gap_mean=0.0)
    spec2 = SessionSpec(mu=float(L["mu2"]), sigma=float(L["sigma2"]), gap_share=gs)
    sims = simulate_sessions(c0, [spec1, spec2], pool=pool, n_paths=cfg.model.mc_paths,
                             steps=cfg.model.intraday_steps, seed=seed, garch=fm.garch,
                             base_sigma2=s1_sigma ** 2)

    # session 1
    if mode == "live":
        q1 = _mc_quantiles(sims[0]["close"])
        p1 = float((sims[0]["close"] > c0).mean())
        m1, sg1, meth1 = float(np.mean(np.log(sims[0]["close"] / c0))), float(np.std(np.log(sims[0]["close"] / c0))), \
            "Monte Carlo conditioned on today's open/high/low and current price"
    elif have_pre:
        q1 = _qprices(L, "pre", c0)
        p1, m1, sg1 = float(L["p_up_pre"]), float(L["mu_pre"]), float(L["sigma_pre"])
        meth1 = "Pre-open model (EOD stack + overnight global cues), conformal quantiles"
    else:
        q1 = _qprices(L, "c1", c0)
        p1, m1, sg1 = float(L["p_up1"]), s1, s1_sigma
        meth1 = "End-of-day model stack, conformal quantiles"
    if q1 is None:
        q1 = _mc_quantiles(sims[0]["close"])
        meth1 += " (MC quantiles: not enough out-of-sample history for conformal ones)"

    # session 2 (close-to-close from session 1) and the cumulative two-session view
    if mode == "eod":
        q2 = _qprices(L, "c2", c0) or _mc_quantiles(sims[1]["close"])
        p2c = float(L["p_up_cum2"]) if finite(L.get("p_up_cum2")) else float((sims[1]["close"] > c0).mean())
        meth2 = "Two-session cumulative conformal quantiles"
    else:
        q2 = _mc_quantiles(sims[1]["close"])
        p2c = float((sims[1]["close"] > c0).mean())
        meth2 = "Monte Carlo (session 1 conditioned as above, then GARCH path-wise variance)"
    p2 = float(L["p_up2"]) if finite(L.get("p_up2")) else float((sims[1]["close"] > sims[0]["close"]).mean())

    spot = ctx["spot"]
    sess1 = _session_block("Session 1", ctx["session1"], meth1, c0, q1, p1, m1, sg1, sims[0], spot,
                           call_vs_spot=(mode == "live"))
    sess2 = _session_block("Session 2", ctx["session2"], meth2, c0, q2, p2c, float(L["mu1"] + L["mu2"]),
                           float(math.sqrt(L["sigma1"] ** 2 + L["sigma2"] ** 2)), sims[1], spot)
    if have_pre and mode == "pre_open":
        sess1["conviction"] = conviction_flag(float(L["p_up_pre"]), load_backtest_summary())
    sess2["p_up_session_only"] = p2
    sess2["direction_call_session_only"] = ("Up" if p2 >= 0.55 else "Down" if p2 <= 0.45 else "No edge (≈ coin-flip)")
    # path-wise extremes over both sessions
    two_hi = np.maximum(sims[0]["high"], sims[1]["high"])
    two_lo = np.minimum(sims[0]["low"], sims[1]["low"])
    sess2["two_session_high"] = _mc_quantiles(two_hi)
    sess2["two_session_low"] = _mc_quantiles(two_lo)

    gap = None
    if mode != "live" and finite(gap_pred):
        gap = {"expected_gap_pct": 100 * gap_pred, "expected_open": c0 * math.exp(gap_pred),
               "open_range_80": [float(np.quantile(sims[0]["open"], 0.1)), float(np.quantile(sims[0]["open"], 0.9))],
               "p_gap_up": float((sims[0]["open"] > c0).mean()),
               "cues": wf.meta_state.get("cues")}
    elif mode == "live" and ctx["partial"]:
        gap = {"actual_gap_pct": 100 * math.log(ctx["partial"]["open"] / c0), "open": ctx["partial"]["open"]}

    return {"session1": sess1, "session2": sess2, "gap": gap, "notes": notes, "sims": sims, "pool": pool,
            "row": L}


# ── 3. Levels, regimes, volatility ─────────────────────────────────────────

def level_map(df: pd.DataFrame, fc: dict, chain_info: dict | None, spot: float) -> dict:
    kl = key_levels(df)
    piv = kl["pivots"]
    lv: dict[str, float] = {
        "R2 (classic)": piv["classic"]["R2"], "R1 (classic)": piv["classic"]["R1"], "Pivot": piv["classic"]["P"],
        "S1 (classic)": piv["classic"]["S1"], "S2 (classic)": piv["classic"]["S2"],
        "CPR top": piv["cpr"]["TC"], "CPR bottom": piv["cpr"]["BC"],
        "Prev. day high": kl["prev_day"]["high"], "Prev. day low": kl["prev_day"]["low"],
        "Prev. week high": kl["prev_week"]["high"], "Prev. week low": kl["prev_week"]["low"],
        "Round number above": kl["round_numbers"]["above"], "Round number below": kl["round_numbers"]["below"],
    }
    for i, s in enumerate(kl["swing_supports"][:2]):
        lv[f"Swing support {i + 1} ({s['touches']}×)"] = s["price"]
    for i, s in enumerate(kl["swing_resistances"][:2]):
        lv[f"Swing resistance {i + 1} ({s['touches']}×)"] = s["price"]
    if chain_info and chain_info.get("call_walls"):
        lv["Call OI wall"] = float(chain_info["call_walls"][0]["strike"])
    if chain_info and chain_info.get("put_walls"):
        lv["Put OI wall"] = float(chain_info["put_walls"][0]["strike"])
    # keep levels within reach (±4σ of two sessions)
    s2 = fc["sims"][1]
    lo_b, hi_b = float(np.quantile(s2["low"], 0.001)), float(np.quantile(s2["high"], 0.999))
    lv = {k: v for k, v in lv.items() if finite(v) and lo_b * 0.995 <= v <= hi_b * 1.005}
    s1 = fc["sims"][0]
    touch1 = touch_probabilities(s1["high"], s1["low"], s1["close"], lv, spot)
    two_hi = np.maximum(s1["high"], s2["high"])
    two_lo = np.minimum(s1["low"], s2["low"])
    touch2 = {r["level"]: r for r in touch_probabilities(two_hi, two_lo, s2["close"], lv, spot)}
    for r in touch1:
        t2 = touch2.get(r["level"])
        r["p_touch_2_sessions"] = t2["p_touch"] if t2 else None
    return {"pivots": piv, "cpr_width_percentile": kl["cpr_width_percentile"], "prev_day": kl["prev_day"],
            "prev_week": kl["prev_week"], "swing_supports": kl["swing_supports"],
            "swing_resistances": kl["swing_resistances"], "touch": touch1,
            "nearest_support": (kl["swing_supports"][0]["price"] if kl["swing_supports"] else piv["classic"]["S1"]),
            "nearest_resistance": (kl["swing_resistances"][0]["price"] if kl["swing_resistances"]
                                   else piv["classic"]["R1"]),
            "cpr_read": ("Narrow CPR — trending/expansion day more likely" if kl["cpr_width_percentile"] < 25 else
                         "Wide CPR — range-bound day more likely" if kl["cpr_width_percentile"] > 75 else
                         "Average CPR width")}


def regimes(wf) -> dict:
    fm, F = wf.fitted, wf.frame
    T = len(F) - 1
    z = F["z"].to_numpy()
    mk_state = fm.markov.state_of(z[T])
    mk_pred1 = fm.markov.predict(mk_state)
    mk_pred2 = fm.markov.predict(mk_state, steps=2)
    mk = fm.markov.summary()
    mk.update(current_state=mk_state, current_label=fm.markov.labels[mk_state],
              next_probs=mk_pred1["probs"].tolist(), next_p_up=mk_pred1["p_up"],
              two_step_probs=mk_pred2["probs"].tolist(), today_z=float(z[T]),
              unconditional_p_up=float(np.dot(fm.markov.stationary, fm.markov.state_up)))
    r = F["r"].to_numpy()
    hm = fm.hmm.summary(r[max(1, T - 250):T + 1])
    hm["current_label"] = hm["labels"][hm["current_regime"]]
    hm["history"] = [{"date": d, "regime": int(k)} for d, k in
                     zip(F.index[max(1, T - 250):T + 1].strftime("%Y-%m-%d"), fm.hmm.viterbi(r[max(1, T - 250):T + 1]))]
    return {"markov": mk, "hmm": hm,
            "note": ("The Markov chain is the only price model whose 10-year out-of-sample information coefficient is "
                     "statistically significant (and it is small). Regime labels describe volatility well; their "
                     "directional content is weak.")}


def tail_risk(wf, fc: dict, lot_size: int, window: int = 1500, min_resid: int = 250) -> dict | None:
    """Conditional EVT (McNeil & Frey 2000) for the next session: a generalised Pareto tail fitted to the
    engine's own standardised forecast errors (r − μ)/σ beyond their 10% quantiles, scaled by tomorrow's
    μ and σ. Gives 1% and 0.5% Value-at-Risk and Expected Shortfall on both sides. The 10-year test
    (backtest/experiments/evt-tail-risk.md) found Gaussian 1% VaR breached too often; this passed."""
    R = wf.records
    need = {"r1", "mu1", "sigma1"}
    if not need.issubset(R.columns):
        return None
    e = ((R["r1"] - R["mu1"]) / R["sigma1"]).to_numpy(dtype=float)
    e = e[np.isfinite(e)][-window:]
    if len(e) < min_resid:
        return None
    L = R.iloc[-1]
    mu, sig = float(L["mu1"]), float(L["sigma1"])
    ref = float(fc["session1"]["reference_close"])
    probs = [0.01, 0.005]
    lo = evt.gpd_tail(-e, probs)
    hi = evt.gpd_tail(e, probs)

    def pts(z):                                     # standardised move → index points from the reference close
        return ref * (math.exp(mu + sig * z) - 1)

    levels = []
    for j, p in enumerate(probs):
        zg = float(norm.ppf(p))
        levels.append({"prob": p,
                       "var_down_pts": -pts(-lo["var"][j]), "es_down_pts": -pts(-lo["es"][j]),
                       "var_up_pts": pts(hi["var"][j]), "es_up_pts": pts(hi["es"][j]),
                       "gauss_var_down_pts": -pts(zg), "gauss_var_up_pts": pts(-zg)})
    l1 = levels[0]
    out = {"n_residuals": int(len(e)), "window": window, "reference_close": ref,
           "xi_down": float(lo["xi"]), "xi_down_se": float(lo["xi_se"]), "xi_up": float(hi["xi"]),
           "xi_up_se": float(hi["xi_se"]), "levels": levels,
           "es_down_rupees_per_futures_lot": l1["es_down_pts"] * lot_size,
           "es_up_rupees_per_futures_lot": l1["es_up_pts"] * lot_size}
    shape = ("significantly above zero: a power-law tail even after volatility scaling"
             if lo["xi"] > 2 * lo["xi_se"] else
             "significantly below zero: so far the largest errors have been bounded, a thinner tail than "
             "exponential" if lo["xi"] < -2 * lo["xi_se"] else
             "not significantly different from zero: an exponential-type tail after volatility scaling")
    out["read"] = (
        f"1-in-100 session (EVT, {len(e)} past forecast errors): a fall of {l1['var_down_pts']:.0f} points or more, "
        f"averaging {l1['es_down_pts']:.0f} when it happens (a normal distribution would say "
        f"{l1['gauss_var_down_pts']:.0f}); upside {l1['var_up_pts']:.0f} / {l1['es_up_pts']:.0f}. "
        f"Lower-tail index ξ = {lo['xi']:.2f} ± {lo['xi_se']:.2f}"
        + f" ({shape}). "
        + f"Expected shortfall of one futures lot on a 1-in-100 down day: ₹{out['es_down_rupees_per_futures_lot']:,.0f}.")
    if len(e) < 750:
        out["read"] += (f" Fitted on only {len(e)} errors: in the 10-year backtest, fits on fewer than 750 errors "
                        "breached the upside 1% level almost twice as often as they should "
                        "(backtest/overfitting/NEW_ENGINES_AUDIT.md), so treat these figures as too narrow.")
    elif len(e) < window:
        out["read"] += (f" Fitted on {len(e)} errors (the backtest used {window}; every window from 750 up "
                        "passed its coverage tests); the 0.5% figures rest on few points.")
    return out


def vol_desk(wf, md: MarketData, fc: dict) -> dict:
    fm, F = wf.fitted, wf.frame
    df = wf.indicators[["Open", "High", "Low", "Close"]]
    L = fc["row"]
    g = fm.garch
    vix = md.vix.reindex(df.index).ffill() if md.vix is not None else None
    vix_now = float(vix.dropna().iloc[-1]) if vix is not None and len(vix.dropna()) else None
    r = F["r"].dropna().to_numpy()
    term = garch_forecast(g, r[-2500:], horizon=22)
    kappa = float(L.get("kappa1", 1.0)) if finite(L.get("kappa1")) else 1.0
    blend_ann = float(L["sigma1"] * math.sqrt(TD))
    out = {
        "forecast_next_session_ann_pct": 100 * blend_ann,
        "forecast_next_session_daily_pct": 100 * float(L["sigma1"]),
        "expected_daily_move_pts": float(fc["session1"]["reference_close"] * L["sigma1"] * math.sqrt(2 / math.pi)),
        "blend_weights": {"garch": safe_float(L.get("w_garch")), "har": safe_float(L.get("w_har")),
                          "vix": safe_float(L.get("w_vix"))},
        "calibration_kappa": kappa,
        "break_multiplier": safe_float(L.get("kappa_break")),
        "components_ann_pct": {"GJR-GARCH-t": 100 * safe_float(L.get("sig_garch")) * math.sqrt(TD),
                               "HAR-RV-IV": 100 * safe_float(L.get("sig_har")) * math.sqrt(TD),
                               "India VIX × VRP": 100 * safe_float(L.get("sig_vix")) * math.sqrt(TD),
                               "India VIX (raw)": 100 * safe_float(L.get("sig_vix_raw")) * math.sqrt(TD),
                               "Rough vol (RFSV)": 100 * safe_float(L.get("sig_rough")) * math.sqrt(TD),
                               "Realized GARCH": 100 * safe_float(L.get("sig_rgarch")) * math.sqrt(TD)},
        "garch": {**g.params(), "persistence": g.persistence, "half_life_days": g.half_life,
                  "long_run_vol_ann_pct": 100 * g.unconditional_vol,
                  "term_structure_ann_pct": [100 * s * math.sqrt(TD) * kappa for s in term]},
        "realized": realized_vol_table(df),
        "cone": vol_cone(F["r"]),
        "vix": {"current": vix_now, **(iv_rank(md.vix) if md.vix is not None else {}),
                "vrp_ratio": safe_float(fm.vrp)},
        "jumps": calibrate_merton(r[-1500:]),
    }
    if vix_now:
        ratio = blend_ann / (vix_now / 100)
        out["forecast_vs_vix"] = ratio
        out["read"] = ("Forecast vol well below India VIX — option premium looks rich (but see the backtest note)"
                       if ratio < 0.85 else "Forecast vol above India VIX — option premium looks cheap"
                       if ratio > 1.1 else "Forecast vol close to India VIX — premium roughly fair")
    rf = getattr(fm, "rough", None)
    if rf:
        from .forecaster import MetaConfig
        in_blend = "rough" in MetaConfig().vol_candidates
        out["rough"] = {
            "H": float(rf["H"]), "H_naive": float(rf["H_naive"]), "nu": float(rf["nu"]), "in_blend": in_blend,
            "forecast_ann_pct": 100 * safe_float(L.get("sig_rough")) * math.sqrt(TD),
            "read": ((f"Volatility is rough: log-volatility increments scale with a Hurst exponent H ≈ {rf['H']:.2f} "
                      "(0.50 would be ordinary Brownian motion; from daily ranges the estimate is uncertain by about "
                      "±0.05), so volatility shocks fade as a power law rather than exponentially as in GARCH. ")
                     if rf["H"] < 0.25 else
                     (f"Log-volatility has a Hurst exponent H ≈ {rf['H']:.2f}, not especially rough by the usual "
                      "standard (about 0.1 in equity indices). ")
                     + ("The RFSV forecast is one of the blended candidates."
                        if in_blend else "The RFSV forecast is shown for comparison only: in the 10-year test it did "
                        "not beat HAR-RV-IV on the dev half, so it is not in the blend."))}
    rg = getattr(fm, "rgarch", None)
    if rg is not None:
        from .forecaster import MetaConfig
        in_blend = "rgarch" in MetaConfig().vol_candidates
        out["realized_garch"] = {
            **{k: float(v) for k, v in rg.as_dict().items() if k in ("beta", "gamma", "phi", "tau1", "tau2",
                                                                     "sigma_u", "persistence", "half_life_days")},
            "in_blend": in_blend,
            "forecast_ann_pct": 100 * safe_float(L.get("sig_rgarch")) * math.sqrt(TD),
            "term_structure_ann_pct": [100 * math.sqrt(v * TD) for v in rg.forecast_var(22)],
            "read": (f"Realized GARCH learns from the day's range as well as its return: persistence "
                     f"{rg.persistence:.3f} (half-life {rg.half_life:.0f} sessions); the range tracks the latent "
                     f"variance with φ = {rg.phi:.2f}; large moves either way lift it (τ₂ = {rg.tau2:+.3f})"
                     + (f" and down days more than up days (τ₁ = {rg.tau1:+.3f}). " if rg.tau1 < -0.01 else
                        f" and up days more than down days (τ₁ = {rg.tau1:+.3f}). " if rg.tau1 > 0.01 else
                        f", with little asymmetry (τ₁ = {rg.tau1:+.3f}). ")
                     + ("It is one of the blended candidates." if in_blend else
                        "Shown for comparison only: in the 10-year test it did not beat the current blend on the "
                        "dev half, so it is not blended."))}
    return out


# ── 4. Options desk ─────────────────────────────────────────────────────────

def _iv_beta(F: pd.DataFrame) -> float:
    x = F["r"].to_numpy()[-500:]
    y = F["vix_chg"].to_numpy()[-500:] if "vix_chg" in F else np.full_like(x, np.nan)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 100:
        return -4.0
    return float(np.clip(np.cov(x[ok], y[ok])[0, 1] / np.var(x[ok]), -8.0, 0.0))


def options_desk(wf, md: MarketData, ctx: dict, fc: dict, cfg: EngineConfig, cal: TradingCalendar,
                 levels: dict, vol: dict, chain: OptionChain | None, backtest: dict | None, seed: int) -> dict:
    mkt = cfg.market
    spot = ctx["spot"]
    s1 = ctx["session1"]
    exps = cal.weekly_expiries(s1, count=3)
    expiry = next((e for e in exps if e > s1), exps[-1])     # skip a same-day (0-DTE) expiry
    notes = []
    if chain is not None and chain.expiry:
        expiry = chain.expiry
    sessions_to_exp = max(cal.trading_days_between(s1, expiry), 0)     # sessions after s1 up to expiry
    if ctx["mode"] == "live":
        T = (ctx["frac_remaining"] + sessions_to_exp) / TD
        dt_session = ctx["frac_remaining"] / TD
    else:
        T = (1 + sessions_to_exp) / TD
        dt_session = 1 / TD
    T = max(T, 0.25 / TD)
    vix_now = vol["vix"].get("current") or 15.0
    if chain is None:
        chain = model_chain(spot, vix_now / 100, T, mkt, expiry=expiry)
    else:
        fill_chain_iv(chain, spot, T, mkt)
        if chain.forward:
            # price everything on the parity forward, so a strategy's value at entry equals its quoted cost
            mkt = dataclasses.replace(mkt, dividend_yield=carry(chain, spot, T, mkt)[1])
        chain.smile = fit_smile(chain, spot, T, mkt)
        try:
            fit = fit_svi_chain(chain, spot, T, mkt)
            if fit is not None and fit["butterfly"]["arbitrage_free"]:
                chain.svi = fit
        except Exception:                               # the quadratic smile remains the fallback
            chain.svi = None
        if chain.smile is None and chain.svi is None:
            notes.append("Too few usable out-of-the-money quotes to fit the smile; strikes without a quote are "
                         "priced with a typical NIFTY put skew.")
    info = chain_analytics(chain, spot, T, mkt)
    atm_iv = info["atm_iv"] if finite(info.get("atm_iv")) else vix_now / 100

    # paths to expiry: the two simulated sessions, then daily steps with the GARCH term structure
    n_days = 1 + sessions_to_exp
    sims = fc["sims"]
    L = fc["row"]
    term = np.array(vol["garch"]["term_structure_ann_pct"]) / 100 / math.sqrt(TD)
    sig = np.array([term[min(i, len(term) - 1)] for i in range(max(n_days, 2))])
    mus = np.zeros(max(n_days, 2))
    closes = np.column_stack([sims[0]["close"], sims[1]["close"]])
    paths = None
    if n_days <= 1:
        S_exp = sims[0]["close"]
    elif n_days == 2:
        S_exp = sims[1]["close"]
    else:
        paths = simulate_daily_to_horizon(ctx["prev_close"], mus[:n_days], sig[:n_days], pool=fc["pool"],
                                          n_paths=len(sims[0]["close"]), seed=seed + 1, first_closes=closes)
        S_exp = paths[:, -1]
    path_high, path_low = path_extremes(sims, paths, sig, n_days, seed=seed + 2)
    S_sess = sims[0]["close"]
    move_sigma = float(spot * np.std(np.log(S_exp / spot)))
    fc_vol_ann = float(np.std(np.log(S_exp / spot)) / math.sqrt(T))
    vol_ratio = fc_vol_ann / atm_iv if atm_iv > 0 else 1.0

    ladder = strike_ladder(chain, spot, T, mkt, atm_iv, S_exp, path_high, path_low, move_sigma)
    hes = None
    if not chain.is_model:
        try:
            hes = fit_heston(chain, spot, T, mkt)
        except Exception as e:  # a failed fit must never take the desk down
            notes.append(f"Heston calibration failed ({e}).")
    if hes:
        pk = hes.pop("_params")
        p_h = heston_model.prob_above(spot, [row["strike"] for row in ladder], T, pk, mkt.risk_free_rate,
                                      mkt.dividend_yield)
        for row, ph in zip(ladder, p_h):
            row["p_above_heston"] = float(ph)
        info["heston"] = hes
    strategies = build_candidates(chain, spot, T, atm_iv, mkt, move_sigma)
    beta = _iv_beta(wf.frame)
    for st in strategies:
        evaluate_strategy(st, spot, T, dt_session, S_sess, S_exp, beta, mkt, cfg.costs)
    p_view = fc["session1"]["p_up_vs_spot"] if ctx["mode"] == "live" else fc["session1"]["p_up"]
    lv = {"support": levels.get("nearest_support"), "resistance": levels.get("nearest_resistance")}
    rec = recommend(strategies, p_view, vol_ratio, cfg.risk, mkt, spot, lv, vol["vix"].get("percentile"))
    by_name = {s.name: s for s in strategies}
    for pick in rec["recommendations"]:
        pick["payoff"] = payoff_curve(by_name[pick["name"]], spot, T, dt_session, mkt)
    rn = None
    if not chain.is_model:
        try:
            rn = risk_neutral_view(chain, spot, T, mkt, S_exp)
            if rn is None:
                notes.append("Too few out-of-the-money quotes for an SVI fit; the risk-neutral comparison is skipped.")
        except Exception as e:                                  # diagnostics must never break the desk
            notes.append(f"SVI fit failed ({type(e).__name__}); the risk-neutral comparison is skipped.")
    if chain.is_model:
        notes.append("No live option chain was supplied, so premiums are Black-Scholes estimates from India VIX "
                     "with a typical put skew. The 'edge' below is only the gap between the engine's forecast "
                     "distribution and those model prices — upload the NSE option-chain CSV for real quotes.")
    st_bt = (backtest or {}).get("results", {}).get("trading", {}).get("straddle_proxy")
    if st_bt:
        always = st_bt.get("always_short_baseline", {})
        sig_s = st_bt.get("vol_signal_strategy", {})
        notes.append("10-year backtest check: always selling a 7-day ATM straddle priced at India VIX and holding one "
                     f"session averaged {safe_float(always.get('avg_points')):+.2f} points per trade after a 2-point "
                     f"cost (it wins {_p(always.get('win_rate'))} of days but the losing days are large); trading the "
                     f"engine's vol signal averaged {safe_float(sig_s.get('avg_points')):+.2f}. Rich-looking premium has "
                     "not reliably paid in this proxy test, and any gain from the vol signal rests on few trades — keep "
                     "premium-selling trades small and defined-risk.")
    if ctx["mode"] != "live":
        notes.append("Entry is assumed near the current price at the open of session 1; the overnight gap is part "
                     "of the simulated P&L.")
    return {"expiry": expiry, "sessions_to_expiry": sessions_to_exp + 1, "T_years": T,
            "dt_session_years": dt_session, "chain_source": chain.source, "chain_is_model": chain.is_model,
            "chain_notes": chain.notes, "analytics": info, "atm_iv": atm_iv,
            "forecast_vol_to_expiry_ann": fc_vol_ann, "vol_ratio": vol_ratio, "spot_vol_beta": beta,
            "expected_move_to_expiry_pts": move_sigma,
            "expiry_distribution": summarize(S_exp, ref=spot),
            "risk_neutral": rn,
            "strike_ladder": ladder,
            "lot_size": mkt.lot_size, "capital": cfg.risk.capital, "risk_per_trade_pct": cfg.risk.risk_per_trade_pct,
            **rec, "notes": notes + rec.get("notes", []),
            "chain_preview": chain.table[(chain.table["strike"] - spot).abs() <= 12 * mkt.strike_step]
            .sort_values("strike")}


# ── 5. Models & track record ────────────────────────────────────────────────

def model_table(fc: dict) -> dict:
    L = fc["row"]
    w = np.array([safe_float(L.get(f"w_{m}"), 0.0) for m in DIRECTION_MODELS])
    wn = w / w.sum() if w.sum() > 0 else w
    rows = []
    for i, m in enumerate(DIRECTION_MODELS):
        z = safe_float(L.get(m))
        rows.append({"key": m, "model": MODEL_LABELS[m], "signal_z": z,
                     "view": "up" if z > 0.02 else "down" if z < -0.02 else "flat",
                     "trailing_ic": safe_float(L.get(f"ic_{m}")), "weight": float(wn[i])})
    g = safe_float(L.get("global_cues"))
    if finite(g):
        rows.append({"key": "global_cues", "model": MODEL_LABELS["global_cues"], "signal_z": g,
                     "view": "up" if g > 0.02 else "down" if g < -0.02 else "flat", "trailing_ic": None,
                     "weight": None})
    return {"rows": rows, "combined_signal": safe_float(L.get("comb")), "calibration_slope": safe_float(L.get("b1")),
            "calibration_intercept": safe_float(L.get("a1")), "final_z": safe_float(L.get("z1")),
            "markov_state": L.get("markov_state"),
            "note": ("Weights = each model's trailing 250-session out-of-sample correlation with the next day's "
                     "standardised return (negative skill → zero weight). The combination is then shrunk by a "
                     "trailing regression and capped at ±0.35σ, so the engine never claims more than it has shown.")}


def track_record(wf) -> dict:
    R = wf.records
    ok = R["r1"].notna() & R["p_up1"].notna()
    R = R[ok].iloc[120:]
    out = {"window_sessions": int(len(R))}
    if len(R) < 60:
        out["note"] = "Not enough out-of-sample history in this run."
        return out
    d = direction_block(R["p_up1"].to_numpy(), R["mu1"].to_numpy(), R["r1"].to_numpy(), R["date1"])
    out["eod"] = {k: d[k] for k in ("n", "hit_rate", "hit_ci95", "always_up_rate", "brier_skill", "auc")}
    y = R["r1"].to_numpy()
    for lo, hi, name in (("c1_q10", "c1_q90", "cov80"), ("c1_q05", "c1_q95", "cov90")):
        out["eod"][name] = float(((y >= R[lo]) & (y <= R[hi])).mean())
    P = R[R["p_up_pre"].notna()]
    if len(P) >= 60:
        d2 = direction_block(P["p_up_pre"].to_numpy(), P["mu_pre"].to_numpy(), P["r1"].to_numpy(), P["date1"])
        out["pre_open"] = {k: d2[k] for k in ("n", "hit_rate", "hit_ci95", "always_up_rate", "brier_skill", "auc")}
        yp = P["r1"].to_numpy()
        out["pre_open"]["cov80"] = float(((yp >= P["pre_q10"]) & (yp <= P["pre_q90"])).mean())
    out["recent"] = [{"date": r.date1, "p_up": r.p_up1, "realized_pct": 100 * r.r1,
                      "hit": bool((r.mu1 > 0) == (r.r1 > 0))} for r in R.tail(10).itertuples()]
    out["note"] = ("Computed on the out-of-sample forecasts of this run's own walk-forward (most recent sessions). "
                   "See backtest/BACKTEST_REPORT.md for the full 10-year test.")
    return out


def load_backtest_summary() -> dict | None:
    try:
        return json.loads(BACKTEST_SUMMARY.read_text())
    except (OSError, ValueError):
        return None


def backtest_headline(bt: dict | None) -> dict | None:
    if not bt:
        return None
    res = bt.get("results", {})
    e, p = res.get("eod_next_session", {}), res.get("pre_open_same_session", {})
    g = res.get("gap_model", {})
    d, pd_ = e.get("direction", {}), p.get("direction", {})
    iv, ivp = e.get("distribution", {}), p.get("distribution", {})
    return {"period": res.get("period"), "generated_at": bt.get("meta", {}).get("generated_at"),
            "eod_hit_rate": d.get("hit_rate"), "eod_always_up": d.get("always_up_rate"),
            "eod_auc": d.get("auc"), "eod_brier_skill": d.get("brier_skill"),
            "pre_open_hit_rate": pd_.get("hit_rate"), "pre_open_auc": pd_.get("auc"),
            "pre_open_brier_skill": pd_.get("brier_skill"),
            "eod_coverage": {k: v.get("actual") for k, v in (iv.get("coverage") or {}).items()},
            "pre_open_coverage": {k: v.get("actual") for k, v in (ivp.get("coverage") or {}).items()},
            "gap_direction_hit_rate": g.get("direction_hit_rate"),
            "verdict": bt.get("meta", {}).get("verdict")}


# ── 6. The note ─────────────────────────────────────────────────────────────

def _f(x, nd=0, pct=False, sign=False):
    if x is None or not finite(x):
        return "—"
    x = float(x)
    s = f"{x:+,.{nd}f}" if sign else f"{x:,.{nd}f}"
    return s + ("%" if pct else "")


def _p(x):
    if x is None or not finite(x):
        return "—"
    x = float(x)
    return "<1%" if 0 < x < 0.005 or x == 0 else ">99%" if x > 0.995 else f"{100 * x:.0f}%"


def write_note(d: dict) -> str:
    ctx, s1, s2 = d["context"], d["forecast"]["session1"], d["forecast"]["session2"]
    vol, opt, lv, tech = d["volatility"], d["options"], d["levels"], d["technical"]
    mode_txt = {"eod": "End-of-day (after the close)", "pre_open": "Pre-open (overnight global cues included)",
                "live": "Live session (conditioned on today's price action)"}[ctx["mode"]]
    md = [f"# NIFTY 50 — analyst note for {ctx['session1']}", ""]
    md.append(f"**Mode:** {mode_txt} · **Data to:** {ctx['origin_date']} close {_f(ctx['prev_close'], 2)}"
              f" · **Spot used:** {_f(ctx['spot'], 2)} · **Generated:** {ctx['generated_at'][:16].replace('T', ' ')} IST")
    if ctx.get("holidays_skipped"):
        md.append("**Exchange holidays before the forecast sessions:** "
                  + ", ".join(f"{h['date']} ({h['name']})" for h in ctx["holidays_skipped"]))
    if d["data"]["is_synthetic"]:
        md += ["", "> **SYNTHETIC DEMO DATA** — these are simulated prices, not the real NIFTY 50."]
    for w in ctx["warnings"]:
        md += ["", f"> ⚠ {w}"]
    md += ["", "## Bottom line", ""]
    md += [f"- {x}" for x in d["bottom_line"]]

    md += ["", "## Forecast", "", "| | Session 1 | Session 2 (cumulative) |", "|---|---|---|",
           f"| Date | {s1['date']} | {s2['date']} |",
           f"| Median close | {_f(s1['median'])} | {_f(s2['median'])} |",
           f"| P(close above {_f(ctx['prev_close'])}) | {_p(s1['p_up'])} | {_p(s2['p_up'])} |",
           *([f"| P(close above current {_f(ctx['spot'])}) | {_p(s1['p_up_vs_spot'])} | {_p(s2['p_up_vs_spot'])} |"]
             if ctx["mode"] == "live" else []),
           f"| 50% range | {_f(s1['range_50'][0])} – {_f(s1['range_50'][1])} | {_f(s2['range_50'][0])} – {_f(s2['range_50'][1])} |",
           f"| 80% range | {_f(s1['range_80'][0])} – {_f(s1['range_80'][1])} | {_f(s2['range_80'][0])} – {_f(s2['range_80'][1])} |",
           f"| 90% range | {_f(s1['range_90'][0])} – {_f(s1['range_90'][1])} | {_f(s2['range_90'][0])} – {_f(s2['range_90'][1])} |",
           f"| Median high / low | {_f(s1['high']['p50'])} / {_f(s1['low']['p50'])} | {_f(s2['high']['p50'])} / {_f(s2['low']['p50'])} |",
           f"| Expected high–low range | {_f(s1['expected_range_pts'])} pts | {_f(s2['expected_range_pts'])} pts |",
           f"| Direction call | {s1['direction_call']} | {s2['direction_call_session_only']} (session 2 alone, P(up) {_p(s2['p_up_session_only'])}) |",
           "", f"_Session 1: {s1['method']}. Session 2: {s2['method']}._"]
    gap = d["forecast"].get("gap")
    if gap and gap.get("expected_open"):
        md += ["", f"**Opening gap:** expected open {_f(gap['expected_open'])} ({_f(gap['expected_gap_pct'], 2, True, True)}), "
                   f"80% range {_f(gap['open_range_80'][0])} – {_f(gap['open_range_80'][1])}, P(gap up) {_p(gap['p_gap_up'])}."]
        cues = gap.get("cues") or {}
        if cues:
            names = {"g_sp": "S&P 500", "g_nq": "Nasdaq", "g_fx": "USD/INR", "g_oil": "Brent",
                     "a_nk": "Nikkei open", "a_hs": "Hang Seng open", "a_ks": "KOSPI open"}
            md.append("Overnight cues: " + ", ".join(f"{names.get(k, k)} {100 * v:+.2f}%" for k, v in cues.items()
                                                       if v is not None and finite(v)) + ".")
    elif gap and gap.get("actual_gap_pct") is not None:
        md += ["", f"**Today's open:** {_f(gap['open'])} ({_f(gap['actual_gap_pct'], 2, True, True)} gap)."]

    md += ["", "## Key levels (touch probabilities from the Monte Carlo)", "",
           "| Level | Price | Side | P(touch) session 1 | P(close beyond) | P(touch) within 2 sessions |", "|---|---|---|---|---|---|"]
    for r in lv["touch"]:
        md.append(f"| {r['level']} | {_f(r['price'])} | {r['side']} | {_p(r['p_touch'])} | {_p(r['p_close_beyond'])} | "
                  f"{_p(r.get('p_touch_2_sessions'))} |")
    md += ["", f"CPR: {lv['cpr_read']} (width percentile {_f(lv['cpr_width_percentile'])})."]

    rg = d["regimes"]
    md += ["", "## Regimes", "",
           f"- **Hidden Markov model:** {rg['hmm']['current_label']} (probability "
           f"{_p(max(rg['hmm']['current_probs']))}); regimes last ~"
           f"{_f(rg['hmm']['expected_duration_days'][rg['hmm']['current_regime']])} sessions on average.",
           f"- **Markov chain:** today's move is in state *{rg['markov']['current_label']}*; next-session P(up) "
           f"{_p(rg['markov']['next_p_up'])} vs unconditional {_p(rg['markov']['unconditional_p_up'])}; "
           f"independence test p = {_f(rg['markov']['p_value'], 3)}.",
           f"- {rg['note']}"]

    md += ["", "## Volatility desk", "",
           f"- Forecast volatility for session 1: {_f(vol['forecast_next_session_ann_pct'], 1)}% annualised "
           f"(≈ {_f(vol['expected_daily_move_pts'])} points average absolute move).",
           f"- India VIX {_f(vol['vix'].get('current'), 2)} (1-year percentile {_f(vol['vix'].get('percentile'))}); "
           f"forecast / VIX = {_f(vol.get('forecast_vs_vix'), 2)}. {vol.get('read', '')}.",
           f"- GJR-GARCH: persistence {_f(vol['garch']['persistence'], 3)}, half-life {_f(vol['garch']['half_life_days'], 1)} "
           f"sessions, leverage effect γ = {_f(vol['garch'].get('gamma'), 3)}, long-run vol {_f(vol['garch']['long_run_vol_ann_pct'], 1)}%.",
           f"- Blend weights: GARCH {_p(vol['blend_weights']['garch'])}, HAR {_p(vol['blend_weights']['har'])}, "
           f"VIX {_p(vol['blend_weights']['vix'])}; calibration factor κ = {_f(vol['calibration_kappa'], 2)}"
           + (f"; × {_f(vol['break_multiplier'], 2)} for the break before the next session (weekends and "
              "holidays let news pile up, so those sessions move more)" if finite(vol.get("break_multiplier"))
              and abs(vol["break_multiplier"] - 1) >= 0.03 else "") + ".",
           f"- Jumps (|move| > 3 robust σ): {_f(vol['jumps']['jumps_per_year'], 1)} per year, average {_f(100 * vol['jumps']['jump_mean'], 2, True, True)}."]
    if vol.get("rough"):
        md.append(f"- {vol['rough']['read']} RFSV forecast "
                  f"{_f(vol['rough']['forecast_ann_pct'], 1)}% annualised.")
    if vol.get("realized_garch"):
        md.append(f"- {vol['realized_garch']['read']} Forecast "
                  f"{_f(vol['realized_garch']['forecast_ann_pct'], 1)}% annualised.")

    tr = vol.get("tail_risk")
    if tr:
        md.append(f"- Tail risk: {tr['read']}")
    md += ["", "## Options desk", "",
           f"Expiry {opt['expiry']} ({opt['sessions_to_expiry']} sessions incl. session 1) · chain: "
           f"{'MODEL (Black-Scholes from VIX)' if opt['chain_is_model'] else opt['chain_source']} · ATM IV "
           f"{_f(100 * opt['atm_iv'], 1)}% vs forecast {_f(100 * opt['forecast_vol_to_expiry_ann'], 1)}% · "
           f"1σ move to expiry ±{_f(opt['expected_move_to_expiry_pts'])} pts · lot {opt['lot_size']}.",
           "", f"View: **{opt['view_direction']}**, {opt['view_volatility']}."]
    a = opt["analytics"]
    if a.get("pcr_oi") is not None:
        md.append(f"PCR (OI) {_f(a['pcr_oi'], 2)} — {a.get('pcr_read', '')}; max pain {_f(a.get('max_pain'))}.")
    if a.get("smile_read"):
        md.append(a["smile_read"])
    if a.get("heston"):
        md.append(a["heston"]["read"])
    if opt["recommendations"]:
        for i, r in enumerate(opt["recommendations"], 1):
            sz = r["sizing"]
            md += ["", f"**Idea {i}: {r['name']}** ({r['bias']}, judged at {'expiry' if r['horizon'] == 'expiry' else 'session-1 close'})",
                   "", "- Legs: " + "; ".join(r["legs"]),
                   f"- Expected value {_f(r['ev_pts'], 1, sign=True)} pts/unit after costs; probability of profit {_p(r['pop'])}; "
                   f"edge {_f(r['edge_pct_of_risk'], 1)}% of capital at risk.",
                   f"- Max loss {_f(r['max_loss_pts'], 1)} pts/unit; max profit "
                   f"{'unlimited' if r['max_profit_pts'] is None else _f(r['max_profit_pts'], 1) + ' pts/unit'}; breakevens "
                   + ", ".join(_f(b) for b in r["breakevens"]) + ".",
                   f"- Size: {sz['lots']} lot(s) = {sz['quantity']} units; max loss ₹{_f(sz['max_loss_rupees'])} "
                   f"(budget ₹{_f(sz['risk_budget_rupees'])}).{(' ' + sz['note']) if sz.get('note') else ''}"]
            md += [f"- {x}" for x in r["exit_plan"]]
    else:
        md += ["", "**No trade.** " + " ".join(opt["notes"][:2])]
    md += [""] + [f"> {n}" for n in opt["notes"] if n not in opt["notes"][:2] or opt["recommendations"]]
    lad = opt.get("strike_ladder") or []
    if lad:
        md += ["", "Strike ladder to expiry — engine vs market-implied probabilities"
               + (" (market side from MODEL prices, not quotes)" if opt["chain_is_model"] else "") + ":", "",
               "| Strike | P(above) engine | P(above) market | Engine − market | P(touch) engine | P(touch) market ≈ |",
               "|---:|---:|---:|---:|---:|---:|"]
        for r in lad:
            md.append(f"| {_f(r['strike'])} | {_p(r['p_above_engine'])} | {_p(r['p_above_market'])} | "
                      f"{r['edge_pp']:+.1f}pp | {_p(r['p_touch_engine'])} | {_p(r['p_touch_market_approx'])} |")
        md.append("")
        md.append("Differences in the wings mostly reflect the engine's volatility forecast against implied "
                  "volatility, not a directional view; market touch odds use the 2× reflection approximation.")
    rn = opt.get("risk_neutral")
    if rn:
        md += ["", "Market (risk-neutral, SVI) vs engine distribution at expiry:", "",
               "| Quantile | Market | Engine |", "|---:|---:|---:|"]
        for q in rn["quantiles"]:
            md.append(f"| {round(100 * q['q'])}% | {_f(q['rn'])} | {_f(q['engine'])} |")
        md += ["", rn["read"]]

    md += ["", "## Technical picture", "",
           f"Composite: **{tech['bias']}** (score {_f(tech['score'], 2, sign=True)}; {tech['buy']} buy / {tech['sell']} sell / "
           f"{tech['neutral']} neutral signals). RSI {_f(tech['values'].get('RSI'), 1)}, ADX {_f(tech['values'].get('ADX'), 1)}, "
           f"MACD {_f(tech['values'].get('MACD'), 1)} vs signal {_f(tech['values'].get('MACD_sig'), 1)}."
           + (" Volatility squeeze is ON." if tech.get("squeeze_on") else "") + (" NR7 day." if tech.get("nr7") else "")]
    for pat in d["patterns"]:
        md.append(f"- Candle: {pat['pattern']} ({pat['bias']}) — {pat['note']}")
    md.append("_Note: the 10-year backtest found the calibrated technical composite had slightly negative "
              "out-of-sample skill for next-day direction; the meta-layer gives it zero weight when that persists._")

    fu = d["fundamentals"]["index"]
    md += ["", "## Fundamentals", "", f"- Index valuation: **{fu['verdict']}**. {fu['note']}"]
    for s in fu.get("signals", []):
        md.append(f"  - {s['metric']}: {_f(s['value'], 2)}" + (f" (z = {_f(s['z'], 2, sign=True)})" if s.get("z") is not None else "")
                  + (f" — {s['read']}" if s.get("read") else ""))
    cons = d["fundamentals"].get("constituents")
    if cons and cons.get("count"):
        md.append(f"- Constituents scanned: {cons['count']}; approx. index P/E {_f(cons.get('approx_index_pe'), 1)}, "
                  f"weighted ROE {_f(100 * (cons.get('weighted_roe') or float('nan')), 1)}%.")

    mt = d["models"]
    md += ["", "## Model stack", "", "| Model | Signal (σ) | View | Trailing IC | Weight |", "|---|---|---|---|---|"]
    for r in mt["rows"]:
        md.append(f"| {r['model']} | {_f(r['signal_z'], 3, sign=True)} | {r['view']} | {_f(r['trailing_ic'], 3, sign=True)} | "
                  f"{'—' if r['weight'] is None else _p(r['weight'])} |")
    md += ["", f"Combined → calibrated: {_f(mt['combined_signal'], 3, sign=True)} → {_f(mt['final_z'], 3, sign=True)}σ "
               f"(slope {_f(mt['calibration_slope'], 2)}). {mt['note']}"]

    tr, bt = d["track_record"], d.get("backtest")
    md += ["", "## Track record (out-of-sample)", ""]
    if tr.get("eod"):
        e = tr["eod"]
        md.append(f"- This run, last {e['n']} sessions, EOD: hit rate {_p(e['hit_rate'])} vs always-up {_p(e['always_up_rate'])}, "
                  f"AUC {_f(e['auc'], 3)}, 80% band coverage {_p(e['cov80'])}, 90% {_p(e['cov90'])}.")
    if tr.get("pre_open"):
        p = tr["pre_open"]
        md.append(f"- This run, pre-open: hit rate {_p(p['hit_rate'])}, AUC {_f(p['auc'], 3)}, 80% coverage {_p(p['cov80'])}.")
    if bt:
        md.append(f"- 10-year backtest ({(bt.get('period') or {}).get('first_forecast_for')} → "
                  f"{(bt.get('period') or {}).get('last_forecast_for')}): EOD hit rate {_p(bt.get('eod_hit_rate'))} vs always-up "
                  f"{_p(bt.get('eod_always_up'))} (AUC {_f(bt.get('eod_auc'), 3)}); pre-open hit rate {_p(bt.get('pre_open_hit_rate'))} "
                  f"(AUC {_f(bt.get('pre_open_auc'), 3)}); gap direction {_p(bt.get('gap_direction_hit_rate'))}.")
    md += ["", "---", f"_{DISCLAIMER}_"]
    return "\n".join(md)


def bottom_line(d: dict) -> list[str]:
    ctx, s1, s2 = d["context"], d["forecast"]["session1"], d["forecast"]["session2"]
    vol, opt = d["volatility"], d["options"]
    out = []
    edge_txt = {"eod": "End-of-day direction calls have shown no reliable edge over 10 years, so treat the direction as a lean, not a signal.",
                "pre_open": "With overnight cues the direction forecast has a modest, tested edge (≈62% in the backtest).",
                "live": "Intraday direction has no tested edge; the value here is the conditional range and touch odds."}[ctx["mode"]]
    p_txt = (f"P(close above current {_f(ctx['spot'])}) {_p(s1['p_up_vs_spot'])}" if ctx["mode"] == "live"
             else f"P(up) {_p(s1['p_up'])}")
    out.append(f"Session 1 ({s1['date']}): median close {_f(s1['median'])}, 80% range {_f(s1['range_80'][0])}–"
               f"{_f(s1['range_80'][1])}, {p_txt} → **{s1['direction_call']}**.")
    out.append(f"Session 2 ({s2['date']}): median {_f(s2['median'])}, 80% range {_f(s2['range_80'][0])}–{_f(s2['range_80'][1])}; "
               f"session-2-alone P(up) {_p(s2['p_up_session_only'])}.")
    out.append(edge_txt)
    if vol.get("read"):
        out.append(f"Volatility: {vol['read']} (forecast {_f(vol['forecast_next_session_ann_pct'], 1)}% vs VIX "
                   f"{_f(vol['vix'].get('current'), 1)}).")
    if opt["recommendations"]:
        r = opt["recommendations"][0]
        sz = r["sizing"]
        size_txt = (f"{sz['lots']} lot(s), max loss ₹{_f(sz['max_loss_rupees'])}" if sz["lots"] else
                    f"not sizeable at your settings — one lot risks ₹{_f(sz['risk_per_lot_rupees'])} vs a "
                    f"₹{_f(sz['risk_budget_rupees'])} budget")
        out.append(f"Options: top idea **{r['name']}** — EV {_f(r['ev_pts'], 1, sign=True)} pts/unit under the "
                   f"{'model' if opt['chain_is_model'] else 'quoted'} chain, POP {_p(r['pop'])}; {size_txt}.")
    else:
        out.append("Options: **stand aside** — nothing clears the edge-after-costs hurdle.")
    return out


# ── Entry point ─────────────────────────────────────────────────────────────

def run_nifty_analysis(source: str = "yahoo", *, md: MarketData | None = None, now: dt.datetime | None = None,
                       capital: float | None = None, risk_pct: float | None = None, max_lots: int | None = None,
                       spot: float | None = None, mode: str | None = None,
                       pe: float | None = None, pb: float | None = None, dy: float | None = None,
                       gsec: float | None = None, option_chain_csv: str | None = None, fetch_chain: bool = False,
                       include_constituents: bool = False, history: int = LIVE_HISTORY, refit_every: int = 40,
                       mc_paths: int | None = None, seed: int = 7, progress=None) -> dict:
    """Run the full analysis. Returns {"report_text", "data", "error"}."""
    try:
        cfg = EngineConfig().with_risk(capital=capital, risk_per_trade_pct=risk_pct, max_lots=max_lots)
        cfg = cfg.with_model(mc_paths=mc_paths)
        cal = TradingCalendar(cfg.market)
        try:
            md = md or load_market(source)
        except Exception as e:  # network / provider errors
            return {"report_text": "", "data": None,
                    "error": f"Could not load market data from '{source}': {e}. Try source=synthetic for a demo, "
                             "or source=csv with your own files."}
        if len(md.nifty) < 700:
            return {"report_text": "", "data": None,
                    "error": f"Only {len(md.nifty)} daily bars available; at least 700 are needed."}
        now = (now or ist_now())
        if now.tzinfo is None:
            now = now.replace(tzinfo=IST)
        ctx = session_context(md, now, cal, spot=spot, mode=mode)
        md_fit = ctx["md_fit"]
        ctx["warnings"][:0] = [f"STALE DATA — {s}" for s in md.stale]
        if not md.is_synthetic:
            dq = audit_market(md_fit, cal)
            ctx["warnings"].extend(f"DATA CHECK — {q}" for q in dq)
            ctx["data_quality"] = [{"kind": q.kind, "severity": q.severity, "message": q.message} for q in dq]

        wf = live_forecast(md_fit, history=history, refit_every=refit_every, seed=0,
                           n_markov=cfg.model.markov_states, n_hmm=cfg.model.hmm_states,
                           next_date=ctx["session1"], use_cues=ctx["mode"] in ("pre_open", "live"), progress=progress)
        fc = forecast_and_simulate(wf, ctx, cfg, seed)
        df_fit = wf.indicators[["Open", "High", "Low", "Close"]]

        chain, chain_err = None, None
        if option_chain_csv:
            try:
                chain = parse_option_chain_csv(option_chain_csv, underlying=ctx["spot"])
            except Exception as e:
                chain_err = f"Could not parse the option-chain CSV ({e}); using the model chain."
        elif fetch_chain:
            try:
                chain = fetch_nse_option_chain()
            except Exception as e:
                chain_err = f"Live NSE option chain unavailable ({e}); using the model chain."
        if chain_err:
            ctx["warnings"].append(chain_err)

        vol = vol_desk(wf, md_fit, fc)
        try:
            vol["tail_risk"] = tail_risk(wf, fc, cfg.market.lot_size)
        except (ValueError, FloatingPointError) as e:     # too few or degenerate residuals
            vol["tail_risk"] = None
            ctx["warnings"].append(f"EVT tail-risk fit skipped ({e}).")
        pre_info = None
        if chain is not None:
            try:
                pre_info = chain_analytics(chain, ctx["spot"], 5 / TD, cfg.market)
            except Exception:
                pre_info = None
        levels = level_map(df_fit, fc, pre_info, ctx["spot"])
        bt_raw = load_backtest_summary()
        opt = options_desk(wf, md_fit, ctx, fc, cfg, cal, levels, vol, chain, bt_raw, seed)

        tech = technical_snapshot(wf.indicators, md_fit.vix)
        fundamentals = {"index": index_valuation(pe, pb, dy, gsec)}
        if include_constituents:
            try:
                fundamentals["constituents"] = constituent_analysis()
            except Exception as e:
                fundamentals["constituents"] = {"error": str(e)}

        data = {
            "context": {k: v for k, v in ctx.items() if k not in ("md_fit", "now")} | {
                "generated_at": now.isoformat(), "mode_label": ctx["mode"]},
            "data": {"source": md.source, "is_synthetic": md.is_synthetic, "notes": md.notes, "stale": md.stale,
                     "bars": len(md.nifty), "first_date": md.nifty.index[0].date(), "last_date": md.last_date,
                     "has_vix": md.vix is not None, "globals": sorted(md.globals.keys())},
            "forecast": {k: v for k, v in fc.items() if k in ("session1", "session2", "gap", "notes")},
            "levels": levels,
            "regimes": regimes(wf),
            "volatility": vol,
            "options": opt,
            "technical": {k: v for k, v in tech.items() if k != "score_history"}
            | {"score_history": [{"date": d.strftime("%Y-%m-%d"), "score": float(s)} for d, s in tech["score_history"].items()]},
            "patterns": candlestick_patterns(df_fit),
            "chart": chart_frame(wf.indicators, 180),
            "fundamentals": fundamentals,
            "models": model_table(fc),
            "track_record": track_record(wf),
            "backtest": backtest_headline(bt_raw),
            "config": {"lot_size": cfg.market.lot_size, "strike_step": cfg.market.strike_step,
                       "risk": dataclasses.asdict(cfg.risk), "mc_paths": cfg.model.mc_paths, "history": history},
            "disclaimer": DISCLAIMER,
        }
        data["bottom_line"] = bottom_line(data)
        report = write_note(data)
        return {"report_text": report, "data": to_jsonable(data, 6), "error": None}
    except Exception as e:  # pragma: no cover - surfaced to the API caller
        import traceback
        return {"report_text": "", "data": None, "error": f"{type(e).__name__}: {e}",
                "trace": traceback.format_exc(limit=6)}

"""Render the walk-forward evaluation as a plain, auditable Markdown report."""

from __future__ import annotations

import math

from .backtest_stats import render_rigour


def _p(x, d=1):
    return "n/a" if x is None or (isinstance(x, float) and not math.isfinite(x)) else f"{x * 100:.{d}f}%"


def _f(x, d=2):
    return "n/a" if x is None or (isinstance(x, float) and not math.isfinite(x)) else f"{x:,.{d}f}"


def _ci(ci):
    if not ci or any(c is None or not math.isfinite(c) for c in ci):
        return "n/a"
    return f"{ci[0] * 100:.1f}–{ci[1] * 100:.1f}%"


def _pv(x):
    if x is None or not math.isfinite(x):
        return "n/a"
    return "<0.0001" if x < 1e-4 else f"{x:.4f}"


def direction_table(title: str, d: dict) -> list[str]:
    L = [f"#### {title}", "",
         "| Metric | Value |", "|---|---|",
         f"| Sessions | {d['n']} |",
         f"| Hit rate (direction) | **{_p(d['hit_rate'])}** (95% CI {_ci(d['hit_ci95'])}) |",
         f"| Always-'up' baseline | {_p(d['always_up_rate'])} |",
         *([f"| Always-'down' baseline (down was the majority here) | {_p(1 - d['always_up_rate'])} |"]
           if d['always_up_rate'] < 0.5 else []),
         f"| Share of days forecast 'up' | {_p(d['predicted_up_share'])} |",
         f"| p-value: hit rate > 50% | {_pv(d['p_value_vs_50'])} |",
         f"| p-value: hit rate > always-up | {_pv(d['p_value_vs_always_up'])} |",
         f"| Brier score (model / climatology) | {_f(d['brier'], 4)} / {_f(d['brier_climatology'], 4)} |",
         f"| Brier skill score | {_p(d['brier_skill'], 2)} |",
         f"| Log loss (model / coin flip) | {_f(d['log_loss'], 4)} / {_f(d['log_loss_coin'], 4)} |",
         f"| AUC (0.5 = no discrimination) | {_f(d['auc'], 3)} |", ""]
    L += ["Calibration — when the model says X% chance of 'up', how often was it up?", "",
          "| Forecast P(up) bin | Days | Mean forecast | Actual up-rate | 95% CI |", "|---|---|---|---|---|"]
    for c in d["calibration"]:
        L.append(f"| {c['bin']} | {c['n']} | {_p(c['mean_pred'])} | {_p(c['actual_up'])} | {_ci(c['ci95'])} |")
    L += ["", "High-conviction subsets:", "", "| Filter | Days | Share of days | Hit rate | 95% CI |", "|---|---|---|---|---|"]
    for c in d["conviction"]:
        L.append(f"| {c['threshold']} | {c['n']} | {_p(c['share_of_days'])} | {_p(c['hit_rate'])} | {_ci(c['ci95'])} |")
    L.append("")
    return L


def distribution_table(title: str, d: dict) -> list[str]:
    L = [f"#### {title}", "", "| Interval | Nominal | Actual coverage | Kupiec p | Avg width (pts) | Avg width (%) |",
         "|---|---|---|---|---|---|"]
    for k, v in d["coverage"].items():
        L.append(f"| {k} | {_p(v['nominal'], 0)} | **{_p(v['actual'])}** | {_pv(v['kupiec_p'])} | "
                 f"{_f(v['avg_width_points'], 0)} | {_f(v['avg_width_pct'], 2)}% |")
    L += ["", f"- Tails: {_p(d['tails']['below_q05'])} of closes fell below the 5% quantile, "
              f"{_p(d['tails']['above_q95'])} above the 95% quantile (5% each expected).",
          f"- Pinball (quantile) loss skill vs trailing-empirical-quantile baseline: **{_p(d['pinball_skill_vs_baseline'], 2)}**.",
          f"- Median-close error: MAE {_f(d['mae_points_median'], 1)} pts vs random-walk MAE "
          f"{_f(d['mae_points_random_walk'], 1)} pts (Diebold-Mariano p = {_pv(d['dm_p_value'])}).", ""]
    return L


def render_markdown(ev: dict, meta: dict) -> str:
    L: list[str] = []
    per = ev["period"]
    L += ["# NIFTY 50 Engine — 10-Year Walk-Forward Backtest", "",
          f"*Generated {meta.get('generated_at', '')} from real NIFTY 50 daily data (Yahoo Finance `^NSEI`).*", "",
          "## How this test was run", "",
          f"- **Forecast target sessions:** {per['first_forecast_for']} → {per['last_forecast_for']} "
          f"({per['sessions']} sessions).",
          f"- **Data:** {meta.get('data_note', '')}",
          "- **Strictly out-of-sample:** each day's forecast uses only data up to that day's close (pre-open mode also "
          "uses global markets that closed before the NSE open). Models are refitted every "
          f"{meta.get('refit_every')} sessions on trailing data; the meta-layer's weights, calibration and error "
          "quantiles use only forecasts whose outcomes were already known.",
          f"- **Warm-up:** {meta.get('warmup')} sessions of walk-forward history before the first scored day, so "
          "the meta-layer starts with real out-of-sample history. Warm-up days are not scored.",
          "- **Same code as the live engine:** the live forecast calls the same `run_walk_forward` + `meta_combine`.",
          "- **No tuning on these results:** " + meta.get("tuning_note", ""), ""]

    if meta.get("post_hoc_changes"):
        L += ["### Changes made after the first full run (disclosed)", ""] + [f"- {x}" for x in meta["post_hoc_changes"]] + [""]

    if meta.get("data_issues"):
        L += ["### Data issues found", ""] + [f"- {x}" for x in meta["data_issues"]] + [""]

    L += ["## Headline results", ""]
    e = ev["eod_next_session"]["direction"]
    L += [f"- **Next-session direction (forecast after the close): {_p(e['hit_rate'])}** hit rate vs "
          f"{_p(e['always_up_rate'])} for always guessing 'up' (AUC {_f(e['auc'], 3)}).",
          ]
    if "pre_open_same_session" in ev:
        p = ev["pre_open_same_session"]["direction"]
        it = ev["pre_open_same_session"]["intraday_open_to_close"]
        L += [f"- **Same-session direction forecast before the open (with overnight global cues): {_p(p['hit_rate'])}** "
              f"close-vs-previous-close (AUC {_f(p['auc'], 3)}). Much of this is the overnight gap, which you cannot "
              f"trade: from the open to the close the hit rate is {_p(it['hit_rate'])} "
              f"(gap-continuation baseline {_p(ev['pre_open_same_session']['gap_follow_baseline_hit_rate'])}, "
              f"always guessing the more common direction {_p(max(it['always_up_rate'], 1 - it['always_up_rate']))}; "
              f"AUC {_f(it['auc'], 3)}, Brier skill {_p(it['brier_skill'], 2)})"
              + (" — no usable intraday edge." if it['auc'] < 0.53 or it['brier_skill'] <= 0 else ".")]
    cv = (ev.get("pre_open_same_session") or {}).get("conviction")
    if cv and cv.get("all", {}).get("days"):
        a, dv, ho = cv["all"], cv["dev"], cv["holdout"]
        L += [f"- **High-conviction pre-open calls (P(up) ≥ {_p(cv['threshold'], 0)} or ≤ {_p(1 - cv['threshold'], 0)}): "
              f"{_p(a['hit_rate'])}** close-vs-previous-close on {_p(a['share_of_days'])} of days "
              f"(2016–21 {_p(dv['hit_rate'])}, 2021–26 {_p(ho['hit_rate'])}, 95% CI {_ci(ho['hit_ci95'])}). "
              f"From the open to the close those days went the called way only {_p(a['open_to_close_hit_rate'])} "
              "of the time: the hit rate is mostly the overnight gap."]
    g = ev.get("gap_model") or {}
    if g:
        L += [f"- **Opening gap:** direction right {_p(g['direction_hit_rate'])} of days (95% CI {_ci(g['hit_ci95'])}); "
              f"open-price MAE {_f(g['mae_open_points'], 1)} pts vs {_f(g['mae_open_naive_points'], 1)} pts for "
              f"'open = previous close' (DM p = {_pv(g['dm_p_value'])})."]
    d = ev["eod_next_session"]["distribution"]["coverage"]
    L += [f"- **Ranges:** the 68% / 90% close ranges contained the actual close {_p(d['68%']['actual'])} / "
          f"{_p(d['90%']['actual'])} of the time (targets 68% / 90%), average 90% width "
          f"{_f(d['90%']['avg_width_points'], 0)} points."]
    L += ["", "**Plain reading:** " + meta.get("verdict", ""), ""]

    L += ["## 1. Next session, forecast made after the close (EOD mode)", ""]
    L += direction_table("Direction", ev["eod_next_session"]["direction"])
    L += distribution_table("Close distribution", ev["eod_next_session"]["distribution"])
    if "pre_open_same_session" in ev:
        L += ["## 2. Same session, forecast made before the open (pre-open mode)", ""]
        L += direction_table("Direction (close vs previous close)", ev["pre_open_same_session"]["direction"])
        L += direction_table("Tradeable part: open → close", ev["pre_open_same_session"]["intraday_open_to_close"])
        po = ev["pre_open_same_session"]
        L += [f"Open→close baselines: following the gap direction was right {_p(po['gap_follow_baseline_hit_rate'])}; "
              f"the discarded 'gap fully fills' variant was right {_p(po.get('gap_fill_variant_hit_rate'))} "
              f"(sign of its expected move vs the actual move; the first run scored it from probabilities and reported "
              f"49.7% — the small gap is how days with a zero expected move are counted).", ""]
        if cv and cv.get("all", {}).get("days"):
            L += [f"**High-conviction calls** (P(up) ≥ {_p(cv['threshold'], 0)} or ≤ {_p(1 - cv['threshold'], 0)}; "
                  "threshold chosen on 2016–21 as the first to clear 75%, then checked once on 2021–26):", "",
                  "| period | days | share of days | hit rate (close vs prev. close) | 95% CI | open → close hit rate |",
                  "|---|---|---|---|---|---|"]
            for nm, lbl in (("dev", "2016–21 (chosen here)"), ("holdout", "2021–26 (checked once)"), ("all", "all")):
                x = cv[nm]
                L.append(f"| {lbl} | {x['days']} | {_p(x['share_of_days'])} | {_p(x['hit_rate'])} | {_ci(x['hit_ci95'])} | "
                         f"{_p(x['open_to_close_hit_rate'])} |")
            L.append("")
        L += distribution_table("Close distribution", ev["pre_open_same_session"]["distribution"])
    L += ["## 3. Two sessions ahead", ""]
    L += direction_table("Cumulative: close of t+2 vs close of t", ev["eod_two_sessions_cumulative"]["direction"])
    L += distribution_table("Cumulative two-session distribution", ev["eod_two_sessions_cumulative"]["distribution"])
    L += direction_table("Day-2 alone: close of t+2 vs close of t+1", ev["eod_day2_alone"]["direction"])

    if ev.get("high_low"):
        hl = ev["high_low"]
        L += ["## 4. Intraday high / low (Monte Carlo)", "",
              "| Quantity | 80% interval coverage | MAE of median (pts) | MAE naive (pts) |", "|---|---|---|---|",
              f"| Session high | {_p(hl['high_cov80'])} | {_f(hl['high_mae'], 1)} | {_f(hl['high_mae_naive'], 1)} |",
              f"| Session low | {_p(hl['low_cov80'])} | {_f(hl['low_mae'], 1)} | {_f(hl['low_mae_naive'], 1)} |",
              f"| Day range (high−low) | {_p(hl['range_cov80'])} | {_f(hl['range_mae'], 1)} | {_f(hl['range_mae_naive'], 1)} |",
              "", "Naive baseline = trailing 20-session average of the same quantity relative to the previous close.", ""]

    L += ["## 5. Individual models (next-session direction, EOD)", "",
          "IC = correlation between the model's forecast and the realised standardised return. "
          "|IC×√n| > 2 is roughly significant. Weight = average meta-layer weight (0 when its trailing IC ≤ 0).", "",
          "| Model | Days | IC | IC·√n | Hit rate | 95% CI | Avg weight | Days weighted |", "|---|---|---|---|---|---|---|---|"]
    for m in ev["models"]:
        L.append(f"| {m['model']} | {m['n']} | {_f(m['ic'], 3)} | {_f(m['ic_t'], 2)} | {_p(m['hit_rate'])} | "
                 f"{_ci(m['hit_ci95'])} | {_f(m['avg_weight'], 3) if m['avg_weight'] is not None else '–'} | "
                 f"{_p(m['share_weighted']) if m['share_weighted'] is not None else '–'} |")
    L += ["", "## 6. Volatility forecasts", "",
          "QLIKE: lower is better. Mincer-Zarnowitz R²: share of the variation in squared returns explained.", "",
          "| Model | QLIKE | MZ R² | MZ slope | Avg forecast vol | Realised vol |", "|---|---|---|---|---|---|"]
    for v in ev["volatility"]:
        L.append(f"| {v['model']} | {_f(v['qlike'], 4)} | {_f(v['mz_r2'], 3)} | {_f(v['mz_slope'], 2)} | "
                 f"{_f(v['avg_ann_vol_pct'], 1)}% | {_f(v['realised_ann_vol_pct'], 1)}% |")
    L += ["", "## 7. Year by year (EOD next-session)", "",
          "| Year | Days | Hit rate | Always-up | Pre-open hit | Brier skill* | 68% cov | 90% cov | Avg daily σ | NIFTY |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for y in ev["yearly"]:
        L.append(f"| {y['year']} | {y['n']} | {_p(y['hit_rate'])} | {_p(y['always_up'])} | {_p(y.get('pre_open_hit_rate'))} | "
                 f"{_p(y['brier_skill_vs_in_year_base_rate'], 1)} | {_p(y['coverage68'])} | {_p(y['coverage90'])} | "
                 f"{_f(y['avg_sigma_pct'], 2)}% | {_f(y['nifty_return_pct'], 1)}% |")
    L += ["", "*Brier skill here is against that year's own up-rate, which is known only in hindsight — a deliberately "
              "hard benchmark.", ""]

    tr = ev["trading"]["directional"]
    L += ["## 8. Trading simulations (simplified, cost-inclusive)", "",
          f"**Directional (NIFTY futures proxy, trade only when |P(up) − 50%| ≥ {tr['threshold_pp']:.0f}pp, "
          f"cost {tr['cost_per_side_pct']:.3f}% per side):**", "",
          "| Strategy | Total return | CAGR | Ann. vol | Sharpe | Max drawdown |", "|---|---|---|---|---|---|"]
    for name, k in (("Long/short on forecast", "strategy_long_short"), ("Long-only on forecast", "strategy_long_only"),
                    ("Buy & hold NIFTY", "buy_and_hold")):
        s = tr[k]
        L.append(f"| {name} | {_f(s['total_return_pct'], 1)}% | {_f(s['cagr_pct'], 1)}% | {_f(s['ann_vol_pct'], 1)}% | "
                 f"{_f(s['sharpe'], 2)} | {_f(s['max_drawdown_pct'], 1)}% |")
    L += ["", f"Days in market: {_f(tr['days_in_market_pct'], 1)}%, position changes: {tr['trades']}. "
              "Buy & hold excludes dividends and any costs.", ""]
    if "pre_open_intraday" in tr:
        s = tr["pre_open_intraday"]
        L += [f"**Pre-open view traded from the open to the close:** {s['days_traded']} days, intraday hit rate "
              f"{_p(s['intraday_hit_rate'])} ({_ci(s['hit_ci95'])}), total {_f(s['total_return_pct'], 1)}%, "
              f"Sharpe {_f(s['sharpe'], 2)}, max drawdown {_f(s['max_drawdown_pct'], 1)}%. {s['note']}", ""]
    sp = ev["trading"].get("straddle_proxy") or {}
    if sp:
        a = sp["assumptions"]
        L += ["**Options proxy — one-day ATM straddle, model-priced:**", "",
              f"IV = {a['iv_source']}; {a['days_to_expiry']} calendar days to expiry; held {a['holding']}; "
              f"{a['cost_points_round_trip']} points round-trip cost. Signal: sell when forecast vol < VIX×(1−{a['edge_threshold']}), "
              f"buy when > VIX×(1+{a['edge_threshold']}). **Prices are Black-Scholes estimates, not traded quotes.**", "",
              "| Variant | Days | Avg P&L (pts/unit) | Total (pts/unit) | Win rate | Worst day | Sharpe |", "|---|---|---|---|---|---|---|"]
        for name, k in (("Vol-signal strategy", "vol_signal_strategy"), ("…its short trades", "short_when_signal_says_short"),
                        ("…its long trades", "long_when_signal_says_long"), ("Always short (baseline)", "always_short_baseline")):
            s = sp[k]
            L.append(f"| {name} | {s['days']} | {_f(s['avg_points'], 2)} | {_f(s['total_points'], 0)} | {_p(s['win_rate'])} | "
                     f"{_f(s['worst_day_points'], 0)} | {_f(s['points_sharpe'], 2)} |")
        L.append("")

    if ev.get("robustness"):
        L += render_rigour(ev["robustness"], 9)
    L += ["## 10. Limitations — read before trading", ""] + [f"- {x}" for x in meta.get("limitations", [])] + [""]
    L += ["## Files", "", "- `daily_forecasts.csv` — every scored day: forecasts, ranges and the actual outcome.",
          "- `summary.json` — all numbers in this report, machine-readable.",
          "- Re-run: `cd backend && python -m scripts.run_backtest` (see the script's `--help`).", ""]
    return "\n".join(L)

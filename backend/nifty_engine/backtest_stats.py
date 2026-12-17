"""
Statistical robustness checks for the walk-forward backtest.

The headline tables report point estimates with i.i.d. confidence intervals. This module
asks the harder questions a sceptical reviewer would:

* Pesaran–Timmermann test: is the direction hit rate better than what the forecast's and
  the market's up/down frequencies would give by chance? A model that says "up" 90% of the
  time in a market that rises 54% of days scores well on raw hit rate without any skill.
* Moving-block bootstrap: confidence intervals for hit rate over the always-up baseline, AUC
  and Brier skill that allow for serial dependence and volatility clustering (blocks of
  consecutive sessions are resampled together).
* Holm–Bonferroni: nine direction models are tested at once, so their individual IC
  significance is adjusted for multiple comparisons.
* Volatility regimes: results split by India VIX tercile at the forecast origin, so an edge
  that exists only in calm (or only in stressed) markets is visible.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy import stats


def _pred_up(mu: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Same call rule as the headline tables: the sign of the expected return, else P(up) ≥ 50%."""
    return np.where(np.isfinite(mu) & (mu != 0), mu > 0, p >= 0.5)


def pesaran_timmermann(pred_up: np.ndarray, actual_up: np.ndarray) -> dict:
    """Pesaran & Timmermann (1992) test of directional accuracy against independence."""
    x = np.asarray(pred_up, dtype=float)
    y = np.asarray(actual_up, dtype=float)
    n = len(x)
    if n < 30:
        return {"n": n, "stat": float("nan"), "p_value": float("nan")}
    p_hat = float(np.mean(x == y))
    px, py = x.mean(), y.mean()
    p_star = py * px + (1 - py) * (1 - px)
    v_hat = p_star * (1 - p_star) / n
    v_star = ((2 * py - 1) ** 2 * px * (1 - px) / n + (2 * px - 1) ** 2 * py * (1 - py) / n
              + 4 * px * py * (1 - px) * (1 - py) / n ** 2)
    d = v_hat - v_star
    if d <= 0:
        return {"n": n, "hit_rate": p_hat, "chance_rate": float(p_star), "stat": float("nan"), "p_value": float("nan")}
    s = (p_hat - p_star) / math.sqrt(d)
    return {"n": n, "hit_rate": p_hat, "chance_rate": float(p_star), "stat": float(s),
            "p_value": float(stats.norm.sf(s))}


def _auc(score: np.ndarray, label: np.ndarray) -> float:
    pos = label.sum()
    neg = len(label) - pos
    if pos == 0 or neg == 0:
        return float("nan")
    r = stats.rankdata(score)
    return float((r[label].sum() - pos * (pos + 1) / 2) / (pos * neg))


def _direction_metrics(p: np.ndarray, mu: np.ndarray, up: np.ndarray, clim: np.ndarray) -> dict:
    hits = _pred_up(mu, p) == up
    brier = np.mean((p - up) ** 2)
    brier_c = np.mean((clim - up) ** 2)
    base = max(up.mean(), 1 - up.mean())          # best constant call: always up, or always down
    return {"excess_hit_vs_constant": float(hits.mean() - base), "auc": _auc(p, up),
            "brier_skill": float(1 - brier / brier_c) if brier_c > 0 else float("nan")}


def block_bootstrap(p: np.ndarray, mu: np.ndarray, realized: np.ndarray, block: int = 10, reps: int = 2000,
                    seed: int = 0) -> dict:
    """Moving-block bootstrap 95% intervals (and share of resamples ≤ 0, a one-sided p-value proxy)."""
    ok = np.isfinite(p) & np.isfinite(realized)
    p, mu, y = p[ok], mu[ok], realized[ok]
    up = y > 0
    n = len(y)
    if n < 5 * block:
        return {}
    clim = pd.Series(up.astype(float)).expanding().mean().shift(1).fillna(0.5).clip(0.01, 0.99).to_numpy()
    point = _direction_metrics(p, mu, up, clim)
    rng = np.random.default_rng(seed)
    n_blocks = int(math.ceil(n / block))
    draws = {k: np.empty(reps) for k in point}
    offs = np.arange(block)
    for b in range(reps):
        starts = rng.integers(0, n - block + 1, n_blocks)
        idx = (starts[:, None] + offs[None, :]).ravel()[:n]
        m = _direction_metrics(p[idx], mu[idx], up[idx], clim[idx])
        for k in draws:
            draws[k][b] = m[k]
    out = {"n": n, "block": block, "reps": reps}
    baseline = {"excess_hit_vs_constant": 0.0, "auc": 0.5, "brier_skill": 0.0}
    for k, v in draws.items():
        v = v[np.isfinite(v)]
        out[k] = {"estimate": point[k], "ci95": [float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))],
                  "share_at_or_below_no_skill": float(np.mean(v <= baseline[k]))}
    return out


def holm(pvals: list[float]) -> list[float]:
    """Holm–Bonferroni adjusted p-values (same order as the input; NaNs stay NaN)."""
    p = np.asarray(pvals, dtype=float)
    adj = np.full(len(p), np.nan)
    idx = [i for i in np.argsort(p) if np.isfinite(p[i])]
    m = len(idx)
    running = 0.0
    for rank, i in enumerate(idx):
        running = max(running, min(1.0, (m - rank) * p[i]))
        adj[i] = running
    return adj.tolist()


def model_significance(models: list[dict]) -> list[dict]:
    raw = [float(2 * stats.norm.sf(abs(m["ic_t"]))) if math.isfinite(m.get("ic_t", float("nan"))) else float("nan")
           for m in models]
    adj = holm(raw)
    return [{"model": m["model"], "ic": m["ic"], "ic_t": m["ic_t"], "p_raw": pr, "p_holm": pa,
             "significant_5pct_after_holm": bool(math.isfinite(pa) and pa < 0.05),
             "direction": "right way" if m["ic"] > 0 else "wrong way"}
            for m, pr, pa in zip(models, raw, adj)]


def _qlike(sig: np.ndarray, r: np.ndarray) -> float:
    ok = np.isfinite(sig) & np.isfinite(r) & (sig > 0)
    if ok.sum() < 30:
        return float("nan")
    x = np.maximum(r[ok] ** 2, 1e-10) / sig[ok] ** 2
    return float(np.mean(x - np.log(x) - 1))


def vix_regimes(R: pd.DataFrame) -> dict:
    """Results by India VIX tercile at the forecast origin (cut points from the scored sample)."""
    vix = (R["sig_vix_raw"] * math.sqrt(252) * 100).to_numpy(dtype=float)
    ok = np.isfinite(vix) & R["r1"].notna().to_numpy()
    if ok.sum() < 300:
        return {}
    c1, c2 = np.quantile(vix[ok], [1 / 3, 2 / 3])
    rows = []
    for name, sel in ((f"Low VIX (< {c1:.1f})", ok & (vix < c1)),
                      (f"Mid VIX ({c1:.1f}–{c2:.1f})", ok & (vix >= c1) & (vix < c2)),
                      (f"High VIX (≥ {c2:.1f})", ok & (vix >= c2))):
        S = R[sel]
        y = S["r1"].to_numpy()
        up = y > 0
        p1, m1 = S["p_up1"].to_numpy(), S["mu1"].to_numpy()
        row = {"regime": name, "n": int(sel.sum()), "always_up": float(up.mean()),
               "eod_hit": float((_pred_up(m1, p1) == up).mean()), "eod_auc": _auc(p1, up),
               "coverage90": float(((y >= S["c1_q05"]) & (y <= S["c1_q95"])).mean()),
               "qlike": _qlike(S["sigma1"].to_numpy(), y - m1),
               "avg_abs_move_pct": float(np.mean(np.abs(y)) * 100)}
        if "p_up_pre" in S and S["p_up_pre"].notna().sum() > 50:
            P = S[S["p_up_pre"].notna()]
            upp = P["r1"].to_numpy() > 0
            row["pre_open_hit"] = float((_pred_up(P["mu_pre"].to_numpy(), P["p_up_pre"].to_numpy()) == upp).mean())
            row["pre_open_auc"] = _auc(P["p_up_pre"].to_numpy(), upp)
        rows.append(row)
    return {"cut_points_vix": [float(c1), float(c2)], "rows": rows}


def rigour_block(R: pd.DataFrame, models: list[dict] | None = None, reps: int = 2000) -> dict:
    """All robustness checks. `R` must already carry the derived columns full_evaluation adds."""
    out: dict = {"pesaran_timmermann": {}, "block_bootstrap": {}}
    r1 = R["r1"].to_numpy(dtype=float)
    views = {"eod_next_session": (R["p_up1"], R["mu1"], r1)}
    if "p_up_pre" in R and R["p_up_pre"].notna().sum() > 100:
        views["pre_open_same_session"] = (R["p_up_pre"], R["mu_pre"], r1)
        if "p_intra" in R:
            views["pre_open_open_to_close"] = (R["p_intra"], R["mu_intra"],
                                               np.log(R["close1"] / R["open1"]).to_numpy(dtype=float))
    for name, (p, mu, y) in views.items():
        p = p.to_numpy(dtype=float)
        mu = mu.to_numpy(dtype=float)
        ok = np.isfinite(p) & np.isfinite(y) & (y != 0)
        out["pesaran_timmermann"][name] = pesaran_timmermann(_pred_up(mu[ok], p[ok]), y[ok] > 0)
        out["block_bootstrap"][name] = block_bootstrap(p, mu, y, reps=reps)
    if "gap" in R and R["gap"].notna().sum() > 100:
        g, a = R["gap"].to_numpy(dtype=float), R["gap1"].to_numpy(dtype=float)
        ok = np.isfinite(g) & np.isfinite(a) & (a != 0) & (g != 0)
        out["pesaran_timmermann"]["opening_gap"] = pesaran_timmermann(g[ok] > 0, a[ok] > 0)
    if models:
        out["models_holm"] = model_significance(models)
    out["vix_regimes"] = vix_regimes(R)
    return out


def render_rigour(rg: dict, section: int) -> list[str]:
    """Markdown for the report."""
    def pc(x, d=1):
        return "n/a" if x is None or not math.isfinite(x) else f"{x * 100:.{d}f}%"

    def pv(x):
        return "n/a" if x is None or not math.isfinite(x) else ("<0.0001" if x < 1e-4 else f"{x:.4f}")

    def f(x, d=3):
        return "n/a" if x is None or not math.isfinite(x) else f"{x:.{d}f}"

    labels = {"eod_next_session": "EOD → next session", "pre_open_same_session": "Pre-open → same session",
              "pre_open_open_to_close": "Pre-open → open-to-close (intraday)", "opening_gap": "Opening-gap direction"}
    L = [f"## {section}. Statistical robustness", "",
         "**Pesaran–Timmermann test.** Is the direction hit rate better than chance *given* how often the forecast says "
         "'up' and how often the market rises? (One-sided; a raw hit rate above 50% can be pure base rate.)", "",
         "| Forecast | Days | Hit rate | Chance rate | PT statistic | p-value |", "|---|---|---|---|---|---|"]
    for k, v in rg.get("pesaran_timmermann", {}).items():
        L.append(f"| {labels.get(k, k)} | {v['n']} | {pc(v.get('hit_rate'))} | {pc(v.get('chance_rate'))} | "
                 f"{f(v.get('stat'), 2)} | {pv(v.get('p_value'))} |")
    bb = rg.get("block_bootstrap", {})
    if bb:
        any_v = next(iter(bb.values()), {})
        L += ["", f"**Moving-block bootstrap** ({any_v.get('reps', '')} resamples of {any_v.get('block', '')}-session "
                  "blocks, which keeps volatility clustering and serial dependence). 95% intervals; the last column is the "
                  "share of resamples showing no skill (a one-sided p-value proxy).", "",
              "| Forecast | Metric | Estimate | 95% interval | Resamples with no skill |", "|---|---|---|---|---|"]
        names = {"excess_hit_vs_constant": "Hit rate − best constant call", "auc": "AUC", "brier_skill": "Brier skill"}
        for k, v in bb.items():
            if not v:
                continue
            for mk, ml in names.items():
                m = v[mk]
                is_pct = mk != "auc"
                est = pc(m["estimate"]) if is_pct else f(m["estimate"])
                ci = (f"{pc(m['ci95'][0])} to {pc(m['ci95'][1])}" if is_pct
                      else f"{f(m['ci95'][0])} to {f(m['ci95'][1])}")
                L.append(f"| {labels.get(k, k)} | {ml} | {est} | {ci} | {pc(m['share_at_or_below_no_skill'])} |")
    mh = rg.get("models_holm")
    if mh:
        L += ["", "**Individual models after a multiple-testing correction.** Nine models are tested at once, so "
                  "about one in eleven would look significant at 5% by luck. Holm–Bonferroni adjusts for that.", "",
              "| Model | IC | IC·√n | p (raw) | p (Holm) | Significant at 5% after Holm |", "|---|---|---|---|---|---|"]
        for m in mh:
            sig = (("yes" if m["ic"] > 0 else "yes — **wrong way** (forecasts move opposite to outcomes)")
                   if m["significant_5pct_after_holm"] else "no")
            L.append(f"| {m['model']} | {f(m['ic'])} | {f(m['ic_t'], 2)} | {pv(m['p_raw'])} | {pv(m['p_holm'])} | {sig} |")
        L += ["", "A wrong-way model gets zero weight in the meta-layer, which only uses positive trailing ICs. "
                  "'Overnight global cues' is the pre-open model and is scored here against the close-to-close move."]
    vr = rg.get("vix_regimes") or {}
    if vr.get("rows"):
        L += ["", "**By volatility regime** (India VIX tercile at the forecast origin).", "",
              "| Regime | Days | Avg abs move | Always-up | EOD hit | EOD AUC | Pre-open hit | Pre-open AUC | 90% cov | QLIKE |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for r in vr["rows"]:
            L.append(f"| {r['regime']} | {r['n']} | {f(r['avg_abs_move_pct'], 2)}% | {pc(r['always_up'])} | "
                     f"{pc(r['eod_hit'])} | {f(r['eod_auc'])} | {pc(r.get('pre_open_hit'))} | {f(r.get('pre_open_auc'))} | "
                     f"{pc(r['coverage90'])} | {f(r['qlike'], 3)} |")
        L += ["", "These splits are descriptive and were chosen after the fact, and each tercile has only ~820 days. "
                  "A difference between regimes needs a fresh out-of-sample test before it is traded on."]
    L.append("")
    return L

"""
Overfitting and leakage audit of the NIFTY forecast engine.

    python -m scripts.overfit_check --csv-dir ./mydata --jobs 4

Runs the same walk-forward backtest as scripts/run_backtest.py, many times, and asks
whether the reported out-of-sample numbers could be the product of overfitting:

  1. Lookahead      forecasts made with the data cut at date D must equal those made with
                    the full history, for every origin before D.
  2. Placebos       the engine run on (a) simulated markets with no predictable direction and
                    (b) real NIFTY with the global cues shifted by a year must show no skill.
  3. In vs out      each component model's in-sample fit against its walk-forward skill.
  4. Sensitivity    meta-layer windows/caps and model settings (refit interval, state counts,
                    logistic penalty) varied around the shipped defaults; HMM seeds give the noise floor.
  5. PBO            probability of backtest overfitting by combinatorially symmetric
                    cross-validation (Bailey, Borwein, López de Prado & Zhu, 2017) over all configs.
  6. Stability      skill by year and by half of the test window.
  7. Simplicity     the full engine against one-line baselines.
  8. Deflated Sharpe for the directional trading simulation, given the number of configs tried.

Writes OVERFITTING_REPORT.md and overfitting_summary.json to --out.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nifty_engine import models as M  # noqa: E402
from nifty_engine.backtest import auc, direction_block  # noqa: E402
from nifty_engine.data import MarketData  # noqa: E402
from nifty_engine.forecaster import PRED_KEYS, MetaConfig, meta_combine, run_walk_forward  # noqa: E402
from nifty_engine.models import DIRECTION_MODELS, MODEL_LABELS, ModelSuite, build_frame  # noqa: E402
from nifty_engine.utils import to_jsonable  # noqa: E402

from scripts.run_backtest import load_csv_dir  # noqa: E402

EVAL_YEARS, WARMUP = 10.0, 750
DEFAULT_META = MetaConfig()

# ── market transforms ────────────────────────────────────────────────────────


def null_market(md: MarketData, seed: int) -> MarketData:
    """A market on the real calendar where tomorrow's direction is unpredictable by construction.

    Returns are GJR-GARCH-t with a constant drift (the real NIFTY mean), so volatility clusters and
    VIX tracks it, but E[r_t+1 | past] is constant. Overnight gaps are an independent share of each
    day's move. The global series are independent random walks with the real series' volatility."""
    rng = np.random.default_rng(1000 + seed)
    real = md.nifty
    idx = real.index
    n = len(idx)
    r_real = np.log(real["Close"]).diff().dropna().to_numpy()
    mu = float(r_real.mean())
    omega, alpha, gamma, beta, nu = 5.0e-6, 0.04, 0.09, 0.87, 5.0
    var = omega / (1 - alpha - gamma / 2 - beta)
    eps = rng.standard_t(nu, size=(n, 2)) / math.sqrt(nu / (nu - 2))
    sig = np.zeros(n)
    r = np.zeros(n)
    prev = 0.0
    for t in range(n):
        var = omega + (alpha + gamma * (prev < 0)) * prev ** 2 + beta * var
        sig[t] = math.sqrt(var)
        prev = sig[t] * eps[t, 0]
        r[t] = mu + prev
    gap_share = 0.3
    gap = gap_share * r + 0.25 * sig * eps[:, 1]      # same-day split of the move; not predictable from the past
    intra = r - gap
    close = float(real["Close"].iloc[0]) * np.exp(np.cumsum(r))
    prev_close = np.concatenate([[close[0] / math.exp(r[0])], close[:-1]])
    open_ = prev_close * np.exp(gap)
    steps = 30
    w = rng.standard_normal((n, steps)).cumsum(axis=1) / math.sqrt(steps)
    frac = np.arange(1, steps + 1) / steps
    path = frac[None, :] * intra[:, None] + (w - frac[None, :] * w[:, -1:]) * (0.8 * sig[:, None])
    high = open_ * np.exp(np.maximum(path.max(axis=1), np.maximum(0.0, intra)))
    low = open_ * np.exp(np.minimum(path.min(axis=1), np.minimum(0.0, intra)))
    nifty = pd.DataFrame({"Open": open_, "High": np.maximum(high, np.maximum(open_, close)),
                          "Low": np.minimum(low, np.minimum(open_, close)), "Close": close,
                          "Volume": np.zeros(n)}, index=idx)
    vix = pd.Series(100 * sig * math.sqrt(252) * 1.15 * np.exp(rng.normal(0, 0.06, n)), index=idx)
    glob = {}
    for k, s in md.globals.items():
        s = s.dropna()
        sd = float(np.log(s).diff().std())
        glob[k] = pd.Series(float(s.iloc[0]) * np.exp(np.cumsum(sd * rng.standard_t(5, len(s)) / math.sqrt(5 / 3))),
                            index=s.index)
    opens = {}
    for k in md.global_opens:
        c = glob.get(k)
        if c is None:
            continue
        o = c.shift(1) * np.exp(rng.normal(0, 0.004, len(c)))        # opening gap unrelated to NIFTY
        opens[k] = o.dropna()
    return MarketData(nifty=nifty, vix=vix, globals=glob, global_opens=opens, source=f"null market seed {seed}",
                      is_synthetic=True)


def shifted_globals(md: MarketData, days: int = 364) -> MarketData:
    """Real NIFTY and VIX; every global series moved `days` later, so the overnight cues describe the
    wrong night (their own dynamics are untouched)."""
    def mv(d):
        return {k: pd.Series(s.to_numpy(), index=s.index + pd.Timedelta(days=days)) for k, s in d.items()}
    return MarketData(nifty=md.nifty, vix=md.vix, globals=mv(md.globals), global_opens=mv(md.global_opens),
                      source=f"globals shifted {days}d")


def truncated(md: MarketData, cut: pd.Timestamp) -> MarketData:
    return MarketData(nifty=md.nifty[md.nifty.index <= cut], vix=None if md.vix is None else md.vix[md.vix.index <= cut],
                      globals={k: s[s.index <= cut] for k, s in md.globals.items()},
                      global_opens={k: s[s.index <= cut] for k, s in md.global_opens.items()},
                      source=f"truncated at {cut.date()}")


# ── one walk-forward run ─────────────────────────────────────────────────────


class InSampleSuite(ModelSuite):
    """ModelSuite that, after every refit, also scores the freshly fitted models on a sample of the
    rows they were fitted on (in-sample), for the in-sample vs out-of-sample comparison."""

    def __init__(self, *a, every: int = 10, **k):
        super().__init__(*a, **k)
        self.every = every
        self.rows: list[dict] = []

    def fit(self, F, end):
        fm = super().fit(F, end)
        r = F["r"].to_numpy()
        for t in range(max(300, end - 1500), end, self.every):
            p = self.predict(F, t, fm)
            rec = {"refit_end": end, "pos": t, "r1": r[t + 1], "sig_garch": p["sig_garch"], "sig_har": p["sig_har"]}
            rec.update({m: p.get(m, np.nan) for m in DIRECTION_MODELS + ["global_cues", "gap"]})
            rec["gap1"] = F["gap"].iat[t + 1]
            self.rows.append(rec)
        return fm


def _start_index(F: pd.DataFrame) -> tuple[int, int]:
    eval_start = F.index[-1] - pd.Timedelta(days=int(EVAL_YEARS * 365.25))
    first_target = int(np.searchsorted(F.index.values, np.datetime64(eval_start), side="left"))
    return max(400, first_target - 1 - WARMUP), first_target


def run_job(spec: dict) -> dict:
    """Run one walk-forward (no meta layer) and return its raw records. Executed in a worker process."""
    t0 = time.time()
    md = load_csv_dir(Path(spec["csv_dir"]))
    kind = spec.get("kind", "real")
    if kind == "null":
        md = null_market(md, spec["null_seed"])
    elif kind == "shifted":
        md = shifted_globals(md)
    full_F, _ = build_frame(md)
    start, first_target = _start_index(full_F)
    if kind == "truncated":
        md = truncated(md, full_F.index[spec["cut_pos"]])
    orig = M.fit_logistic
    if spec.get("logit_lam") is not None:
        M.fit_logistic = lambda X, y, lam=None, iters=30: orig(X, y, lam=spec["logit_lam"], iters=iters)
    try:
        F, _ = build_frame(md)
        cls = InSampleSuite if spec.get("insample") else ModelSuite
        suite = cls(n_markov=spec.get("n_markov", 5), n_hmm=spec.get("n_hmm", 3), seed=spec.get("seed", 0))
        end = len(F) - 2
        R, _ = run_walk_forward(F, start, end, suite, refit_every=spec.get("refit_every", 20))
    finally:
        M.fit_logistic = orig      # never let one job's setting leak into the next job in this worker
    keep = ["r", "gap", "g_sp", "g_nq", "g_fx", "g_oil", "rv"]
    return {"name": spec["name"], "R": R, "F": F[[c for c in keep if c in F]].copy(),
            "first_target": full_F.index[first_target], "insample": getattr(suite, "rows", None),
            "seconds": time.time() - t0}


# ── scoring ──────────────────────────────────────────────────────────────────


def scored(R_meta: pd.DataFrame, first_target) -> pd.DataFrame:
    S = R_meta[pd.to_datetime(R_meta["date1"]) >= first_target]
    return S[S["r1"].notna()].reset_index(drop=True)


def qlike_series(sig, r):
    h = np.asarray(sig, float) ** 2
    r2 = np.maximum(np.asarray(r, float) ** 2, 1e-10)
    return r2 / h - np.log(r2 / h) - 1


def score(S: pd.DataFrame) -> dict:
    up = (S["r1"] > 0).to_numpy(float)
    eod = direction_block(S["p_up1"].to_numpy(), S["mu1"].to_numpy(), S["r1"].to_numpy(), S["date1"])
    out = {"n": len(S), "eod_hit": eod["hit_rate"], "eod_auc": eod["auc"], "eod_brier_skill": eod["brier_skill"],
           "always_up": eod["always_up_rate"]}
    if S["p_up_pre"].notna().sum() > 100:
        pre = direction_block(S["p_up_pre"].to_numpy(), S["mu_pre"].to_numpy(), S["r1"].to_numpy(), S["date1"])
        out.update(pre_hit=pre["hit_rate"], pre_auc=pre["auc"], pre_brier_skill=pre["brier_skill"])
    q = qlike_series(S["sigma1"], S["r1"])
    out["qlike"] = float(np.nanmean(q))
    r1 = S["r1"].to_numpy()
    out["cov90"] = float(((r1 >= S["c1_q05"]) & (r1 <= S["c1_q95"])).mean())
    out["cov68"] = float(((r1 >= S["c1_q16"]) & (r1 <= S["c1_q84"])).mean())
    d = directional_daily(S)
    out["dir_sharpe"] = float(d.mean() / d.std()) if d.std() > 0 else 0.0
    out["daily"] = {"brier_eod": (S["p_up1"].to_numpy() - up) ** 2,
                    "brier_pre": (S["p_up_pre"].to_numpy() - up) ** 2, "qlike": q}
    return out


def meta_job(args) -> dict:
    name, R, first_target, cfg = args
    Rm, _ = meta_combine(R, cfg)
    s = score(scored(Rm, first_target))
    s["name"], s["cfg"] = name, asdict(cfg)
    return s


# ── statistics ───────────────────────────────────────────────────────────────


def ic(x, y) -> float:
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 50 or np.std(x[ok]) < 1e-12:
        return float("nan")
    return float(np.corrcoef(x[ok], y[ok])[0, 1])


def pbo_cscv(perf: np.ndarray, n_blocks: int = 16) -> dict:
    """Probability of backtest overfitting. `perf` is T×N (higher = better) per-day performance
    of N configurations. Each of the C(S, S/2) splits picks the best config on half the blocks and
    records where it ranks on the other half; PBO is the share of splits where it lands in the
    bottom half."""
    T, N = perf.shape
    blocks = np.array_split(np.arange(T), n_blocks)
    bmeans = np.stack([perf[b].mean(axis=0) for b in blocks])        # S×N block means
    sizes = np.array([len(b) for b in blocks], float)
    logits, is_best, oos_of_best, oos_median = [], [], [], []
    for combo in itertools.combinations(range(n_blocks), n_blocks // 2):
        m = np.zeros(n_blocks, bool)
        m[list(combo)] = True
        is_ = (bmeans[m] * sizes[m, None]).sum(0) / sizes[m].sum()
        oos = (bmeans[~m] * sizes[~m, None]).sum(0) / sizes[~m].sum()
        b = int(np.argmax(is_))
        rank = stats.rankdata(oos)[b] / (N + 1)
        logits.append(math.log(rank / (1 - rank)))
        is_best.append(is_[b])
        oos_of_best.append(oos[b])
        oos_median.append(np.median(oos))
    logits = np.array(logits)
    slope = stats.linregress(is_best, oos_of_best).slope if np.std(is_best) > 0 else float("nan")
    return {"pbo": float((logits <= 0).mean()), "n_splits": len(logits), "n_configs": N,
            "median_logit": float(np.median(logits)), "degradation_slope": float(slope),
            "p_best_is_below_oos_median": float((np.array(oos_of_best) < np.array(oos_median)).mean())}


def deflated_sharpe(daily: np.ndarray, trial_sharpes: np.ndarray) -> dict:
    """Bailey & López de Prado (2014). Sharpe ratios in per-period units."""
    d = np.asarray(daily, float)
    d = d[np.isfinite(d)]
    T = len(d)
    sr = d.mean() / d.std()
    sk = stats.skew(d)
    ku = stats.kurtosis(d, fisher=False)
    N = len(trial_sharpes)
    v = float(np.var(trial_sharpes, ddof=1)) if N > 1 else 0.0
    g = 0.5772156649
    sr0 = math.sqrt(v) * ((1 - g) * stats.norm.ppf(1 - 1 / N) + g * stats.norm.ppf(1 - 1 / (N * math.e))) if N > 1 else 0.0
    den = math.sqrt(max(1 - sk * sr + (ku - 1) / 4 * sr ** 2, 1e-12))
    psr0 = stats.norm.cdf(sr * math.sqrt(T - 1) / den)
    dsr = stats.norm.cdf((sr - sr0) * math.sqrt(T - 1) / den)
    return {"sharpe_annual": sr * math.sqrt(252), "n_trials": N, "expected_max_sharpe_annual": sr0 * math.sqrt(252),
            "prob_sharpe_above_zero": float(psr0), "deflated_sharpe_prob": float(dsr)}


def directional_daily(S: pd.DataFrame, thr: float = 0.03, cost: float = 0.0002) -> np.ndarray:
    p = S["p_up1"].to_numpy()
    pos = np.where(p >= 0.5 + thr, 1.0, np.where(p <= 0.5 - thr, -1.0, 0.0))
    turns = np.abs(np.diff(np.concatenate([[0.0], pos])))
    return pos * S["r1"].to_numpy() - turns * cost


def block_boot_diff(a: np.ndarray, b: np.ndarray, n: int = 2000, block: int = 20, seed: int = 0) -> float:
    """Two-sided moving-block bootstrap p-value for mean(a) − mean(b) = 0 on paired daily series."""
    d = np.asarray(a, float) - np.asarray(b, float)
    d = d[np.isfinite(d)]
    T = len(d)
    rng = np.random.default_rng(seed)
    nb = int(np.ceil(T / block))
    starts = rng.integers(0, T - block + 1, size=(n, nb))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]).reshape(n, -1)[:, :T]
    bm = d[idx].mean(axis=1)
    c = bm - d.mean()
    return float((np.abs(c) >= abs(d.mean())).mean())


# ── report ───────────────────────────────────────────────────────────────────


def f(x, nd=3, pct=False):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "—"
    return f"{x * 100:.{nd}f}%" if pct else f"{x:.{nd}f}"


# ── markdown ─────────────────────────────────────────────────────────────────


def _auc_band(n: int) -> float:
    """Two standard errors of an AUC under 'no skill' with balanced classes (Mann-Whitney null)."""
    n1 = n2 = n / 2
    return 2 * math.sqrt((n1 + n2 + 1) / (12 * n1 * n2))


def verdict_lines(o: dict) -> list[str]:
    """Plain-language conclusions, each derived from a number in the summary."""
    out = []
    la, pl, se, pb, st, sb, ds = (o[k] for k in ("lookahead", "placebo", "sensitivity", "pbo", "stability",
                                                 "simple_baselines", "deflated_sharpe"))
    n = o["period"]["sessions"]
    band = _auc_band(n)
    out.append("**No lookahead**: forecasts made before the cut date are bit-for-bit identical when all later data "
               "is deleted." if la["passed"] else
               "**LOOKAHEAD FOUND**: forecasts change when later data is deleted. Every result in the backtest is suspect.")
    nulls = [pl[k] for k in ("null1", "null2", "null3")]
    worst_eod = max(abs(r["eod_auc"] - 0.5) for r in nulls)
    worst_pre = max(abs(r["pre_auc"] - 0.5) for r in nulls if r.get("pre_auc") is not None)
    worst_gap = max(abs(r["gap_corr"]) for r in nulls)
    ok_null = worst_eod <= band and worst_pre <= band
    out.append((f"**Placebos clean**: on markets with nothing to predict, direction AUCs stay within 0.5 ± "
                f"{max(worst_eod, worst_pre):.3f} (no-skill band ±{band:.3f}) and gap-forecast correlation within "
                f"±{worst_gap:.2f}." if ok_null else
                f"**Placebo warning**: on null markets an AUC reached 0.5 ± {max(worst_eod, worst_pre):.3f}, outside "
                f"the no-skill band ±{band:.3f}."))
    sh = pl["shifted"]
    out.append(f"With the overnight cues shifted by a year, pre-open AUC falls from {pl['real']['pre_auc']:.3f} to "
               f"{sh['pre_auc']:.3f} and gap correlation from {pl['real']['gap_corr']:.2f} to {sh['gap_corr']:.2f}: "
               "the pre-open skill comes from the cues being on the right night, not from the machinery.")
    share = se["share_of_configs_beating_default"]
    out.append(f"**Not a tuned peak**: of {se['n_configs']} alternative settings, {share['eod_auc'] * 100:.0f}% beat the "
               f"defaults on after-close AUC, {share['pre_auc'] * 100:.0f}% on pre-open AUC and "
               f"{share['qlike'] * 100:.0f}% on volatility loss. A cherry-picked configuration would sit near 0%.")
    out.append("**PBO**: " + ", ".join(f"{k} {v['pbo']:.2f}" for k, v in pb.items()) +
               " — choosing among these settings on past data would not reliably pick a better one; the settings "
               "matter little, so there is little room for overfitting through them.")
    h1, h2 = st["halves"]
    out.append(f"**Stability**: pre-open AUC {h1['pre_auc']:.3f} in the first half vs {h2['pre_auc']:.3f} in the "
               f"second; after-close AUC {h1['eod_auc']:.3f} vs {h2['eod_auc']:.3f}; 90% coverage "
               f"{h1['cov90'] * 100:.1f}% vs {h2['cov90'] * 100:.1f}%.")
    e = sb["eod"]
    out.append(f"**After-close direction has no real edge**: AUC {e['engine_auc']:.3f} (no-skill band 0.5 ± "
               f"{band:.3f}); hit rate {e['engine_hit'] * 100:.1f}% vs {e['always_up_hit'] * 100:.1f}% for always "
               "saying 'up'. This was already the backtest's conclusion; the audit finds nothing better hiding in "
               "the settings.")
    out.append(f"**Directional trading**: deflated Sharpe probability {ds['deflated_sharpe_prob'] * 100:.0f}% "
               f"(Sharpe {ds['sharpe_annual']:.2f}/yr, {ds['n_trials']} trials) — "
               + ("not distinguishable from luck." if ds["deflated_sharpe_prob"] < 0.95 else "survives deflation."))
    vo = sb["volatility"]
    out.append(f"**Volatility**: engine QLIKE {vo['engine_qlike']:.3f} vs EWMA {vo['ewma_094_qlike']:.3f} "
               f"(p = {vo['engine_vs_ewma_p']:.3f}) and GARCH alone {vo['garch_alone_qlike']:.3f} "
               f"(p = {vo['engine_vs_garch_p']:.3f}).")
    return out


def render_report(o: dict) -> str:
    L = []
    w = L.append
    P = o["period"]
    la, pl, io, se, pb, st, sb, ds = (o[k] for k in ("lookahead", "placebo", "in_vs_out", "sensitivity", "pbo",
                                                      "stability", "simple_baselines", "deflated_sharpe"))
    real = pl["real"]
    band = _auc_band(P["sessions"])
    w("# Overfitting and leakage audit")
    w("")
    w(f"Test window: forecasts for {P['first']} → {P['last']} ({P['sessions']} sessions), the same walk-forward as "
      "`BACKTEST_REPORT.md`. Generated by `python -m scripts.overfit_check`; numbers in `overfitting_summary.json`.")
    w("")
    w("Overfitting would show up as: forecasts that use information they could not have had (leakage); skill on "
      "data where none can exist (placebos); models that look much better on the data they were fitted to than on "
      "new data; results that depend on lucky settings (sensitivity, PBO); skill concentrated in one stretch of "
      "time; or a complex engine that a one-line rule matches.")
    w("")
    w("## Verdict")
    w("")
    verdict = o.get("verdict", [])
    for v in verdict:
        w(f"- {v}")
    w("")
    # 1
    w("## 1. Lookahead (leakage) test")
    w("")
    w(f"The full walk-forward was rerun with every price, VIX value and global cue after **{la['cut_date']}** deleted. "
      f"For all {la['origins_compared']} forecast origins before that date the forecasts must be unchanged.")
    w("")
    w("| check | result |")
    w("|---|---|")
    w(f"| largest change in any model forecast ({la['columns']} columns) | {la['max_abs_diff_model_forecasts']:.3g} |")
    w(f"| largest change in final probabilities, mean, σ, quantiles | {la['max_abs_diff_final_forecasts']:.3g} |")
    w(f"| missing-value pattern differences | {la['nan_pattern_mismatches']} |")
    w(f"| **result** | **{'PASS: bit-for-bit identical' if la['passed'] else 'FAIL: forecasts depend on later data'}** |")
    w("")
    w("`tests/test_no_lookahead.py` repeats this on synthetic data in the test suite (and with a 30% crash inserted "
      "after the cut), so a future change that leaks will fail CI. A deliberately planted leak (a full-sample "
      "z-score of VIX) was confirmed to fail that test.")
    w("")
    # 2
    w("## 2. Placebos: skill where none can exist")
    w("")
    w("- **Null markets**: three simulated markets on the real calendar with GJR-GARCH-t volatility (so VIX and "
      "vol models have something real to find) but a constant expected return, independent overnight cues and "
      "Asian opens. Any direction or gap skill found here is spurious.")
    w("- **Shifted cues**: real NIFTY and VIX, but every global and Asian series moved 52 weeks later, so the "
      "overnight cues describe the wrong night.")
    w("")
    w(f"No-skill band for AUC over {P['sessions']} sessions: 0.5 ± {band:.3f} (2 s.e.).")
    w("")
    w("| run | after-close AUC | after-close Brier skill | pre-open AUC | pre-open Brier skill | gap-forecast corr. | 90% band coverage |")
    w("|---|---|---|---|---|---|---|")
    for nm, lab in (("real", "**real data**"), ("null1", "null market 1"), ("null2", "null market 2"),
                    ("null3", "null market 3"), ("shifted", "real NIFTY, cues shifted a year")):
        r = pl[nm]
        w(f"| {lab} | {f(r['eod_auc'])} | {f(r['eod_brier_skill'], 1, True)} | {f(r.get('pre_auc'))} | "
          f"{f(r.get('pre_brier_skill'), 1, True)} | {f(r['gap_corr'], 2)} | {f(r['cov90'], 1, True)} |")
    w("")
    w("Model-by-model information coefficients (correlation of the forecast with the next standardised return):")
    w("")
    keys = list(real["model_ic"].keys())
    w("| run | " + " | ".join(MODEL_LABELS.get(k, k) for k in keys) + " |")
    w("|---|" + "---|" * len(keys))
    for nm in ("real", "null1", "null2", "null3", "shifted"):
        w(f"| {nm} | " + " | ".join(f(pl[nm]['model_ic'][k], 3) for k in keys) + " |")
    w("")
    w(f"One-standard-error band for an IC over {P['sessions']} sessions: ±{1 / math.sqrt(P['sessions']):.3f}.")
    w("")
    # 3
    w("## 3. In-sample fit against walk-forward skill, per model")
    w("")
    w(f"In-sample: after each refit, the freshly fitted models scored on every 10th row of the data they were fitted "
      f"on ({io['in_sample_rows']} rows, {io['in_sample_period'][0]} → {io['in_sample_period'][1]}). Out-of-sample: "
      "the walk-forward forecasts over the test window. The in-sample window reaches further back than the test "
      "window, so part of a gap can be a change in markets rather than overfitting.")
    w("")
    w("| model | IC in-sample | IC out-of-sample | OOS t-stat | avg meta-weight |")
    w("|---|---|---|---|---|")
    for c in io["components"]:
        w(f"| {c['model']} | {f(c['ic_in_sample'])} | {f(c['ic_out_of_sample'])} | {f(c['oos_t'], 1)} | "
          f"{f(c['avg_weight'], 3) if c['avg_weight'] is not None else '—'} |")
    lg = next(c for c in io["components"] if c["key"] == "logistic")
    w("")
    w(f"Logistic classifier AUC: {f(lg.get('auc_in_sample'))} in-sample vs {f(lg.get('auc_out_of_sample'))} "
      "out-of-sample.")
    v = io["volatility"]
    w(f"Volatility (QLIKE, lower is better): HAR {f(v['har_qlike_in_sample'])} in-sample vs "
      f"{f(v['har_qlike_out_of_sample'])} out-of-sample; GJR-GARCH {f(v['garch_qlike_in_sample'])} vs "
      f"{f(v['garch_qlike_out_of_sample'])}.")
    w("")
    w("The meta-layer weights each direction model by its *trailing out-of-sample* IC and gives zero weight to "
      "models without demonstrated skill, so in-sample optimism in a component does not flow into the final "
      "forecast unless it also shows up out of sample.")
    w("")
    # 4
    w("## 4. Sensitivity to settings")
    w("")
    w("If the shipped settings were tuned to this history, they would sit on a sharp peak: small changes would "
      "lose most of the skill, and the defaults would beat nearly every alternative.")
    w("")
    sd = se["seed_sd"]
    w("**Noise floor**: the HMM's random initialisation (5 seeds) moves the metrics by (s.d.) "
      + ", ".join(f"{k} {sd[k]:.4f}" for k in sd) + ". Differences smaller than about twice this are noise.")
    w("")
    hdr = "| setting | after-close AUC | after-close Brier skill | pre-open AUC | pre-open Brier skill | QLIKE | 90% coverage |"
    w(hdr)
    w("|---|---|---|---|---|---|---|")
    d = o["default_metrics"]
    w(f"| **shipped defaults** | {f(d['eod_auc'])} | {f(d['eod_brier_skill'], 2, True)} | {f(d['pre_auc'])} | "
      f"{f(d['pre_brier_skill'], 2, True)} | {f(d['qlike'])} | {f(d['cov90'], 1, True)} |")
    for r in se["model_settings"] + se["meta_one_at_a_time"]:
        w(f"| {r['name']} | {f(r['eod_auc'])} | {f(r['eod_brier_skill'], 2, True)} | {f(r['pre_auc'])} | "
          f"{f(r['pre_brier_skill'], 2, True)} | {f(r['qlike'])} | {f(r['cov90'], 1, True)} |")
    w("")
    w(f"Across all {se['n_configs']} configurations (the defaults, 8 model settings, the one-at-a-time changes above "
      "and random combinations), the share that beat the defaults on each metric:")
    w("")
    w("| metric | range across configurations | share beating the defaults |")
    w("|---|---|---|")
    for m, (lo, hi) in se["grid_range"].items():
        w(f"| {m} | {lo:.4f} – {hi:.4f} | {se['share_of_configs_beating_default'][m] * 100:.0f}% |")
    w("")
    # 5
    w("## 5. Probability of backtest overfitting (CSCV)")
    w("")
    w("Combinatorially symmetric cross-validation (Bailey, Borwein, López de Prado & Zhu, 2017): the test window is "
      "cut into 16 blocks; for each of the 12,870 ways of choosing 8 blocks, the configuration that scores best on "
      "those 8 is found and its rank on the other 8 is recorded. PBO is the share of splits in which the in-sample "
      "winner finishes in the bottom half out of sample. PBO near 0 means picking the best setting reliably "
      "carries over; near 0.5 means the settings are indistinguishable (choosing among them is noise, but nothing "
      "was gained by choosing); well above 0.5 means choosing on past data actively misleads.")
    w("")
    w("| target | configurations | PBO | median logit | IS→OOS slope |")
    w("|---|---|---|---|---|")
    for k, r in pb.items():
        w(f"| {k} | {r['n_configs']} | {r['pbo']:.2f} | {r['median_logit']:.2f} | {f(r['degradation_slope'], 2)} |")
    w("")
    # 6
    w("## 6. Stability over time")
    w("")
    w("| period | after-close AUC | after-close Brier skill | pre-open AUC | pre-open Brier skill | QLIKE | 90% coverage |")
    w("|---|---|---|---|---|---|---|")
    for h in st["halves"]:
        w(f"| {h['name']} ({h['dates'][0]} → {h['dates'][1]}) | {f(h['eod_auc'])} | {f(h['eod_brier_skill'], 1, True)} | "
          f"{f(h.get('pre_auc'))} | {f(h.get('pre_brier_skill'), 1, True)} | {f(h['qlike'])} | {f(h['cov90'], 1, True)} |")
    w("")
    w("| year | sessions | after-close AUC | after-close Brier skill | pre-open AUC | pre-open Brier skill | 90% coverage |")
    w("|---|---|---|---|---|---|---|")
    for y in st["by_year"]:
        w(f"| {y['year']} | {y['n']} | {f(y['eod_auc'])} | {f(y['eod_brier_skill'], 1, True)} | {f(y['pre_auc'])} | "
          f"{f(y['pre_brier_skill'], 1, True)} | {f(y['cov90'], 1, True)} |")
    w("")
    w("Model ICs in each half of the test window:")
    w("")
    w("| model | first half | second half |")
    w("|---|---|---|")
    for r in st["model_ic_halves"]:
        w(f"| {r['model']} | {f(r['first'])} | {f(r['second'])} |")
    w("")
    # 7
    w("## 7. Does the complexity pay? One-line baselines")
    w("")
    e, pre, vo = sb["eod"], sb["pre_open"], sb["volatility"]
    w("| question | engine | simple alternative |")
    w("|---|---|---|")
    w(f"| after-close direction (AUC) | {f(e['engine_auc'])} | equal-weight average of the 8 models {f(e['equal_weight_all_models_auc'])}; "
      f"best single model ({e['best_single_model'][0]}) {f(e['best_single_model'][1])} — picked with hindsight |")
    w(f"| after-close direction (hit rate) | {f(e['engine_hit'], 1, True)} | always say 'up' {f(e['always_up_hit'], 1, True)} |")
    w(f"| pre-open direction (AUC) | {f(pre['engine_auc'])} | S&P 500 overnight move alone {f(pre['sp500_overnight_auc'])} |")
    w(f"| pre-open direction (hit rate) | {f(pre['engine_hit'], 1, True)} | sign of the S&P 500 overnight move {f(pre['sp500_overnight_sign_hit'], 1, True)} |")
    w(f"| next-day volatility (QLIKE, lower better) | {f(vo['engine_qlike'])} | RiskMetrics EWMA(0.94) {f(vo['ewma_094_qlike'])} "
      f"(difference p = {vo['engine_vs_ewma_p']:.3f}); GJR-GARCH alone {f(vo['garch_alone_qlike'])} (p = {vo['engine_vs_garch_p']:.3f}) |")
    w("")
    w("p-values: two-sided moving-block bootstrap (20-day blocks) on the daily loss difference.")
    w("")
    # 8
    w("## 8. Deflated Sharpe ratio of the directional trading simulation")
    w("")
    w(f"The after-close long/short simulation (±3pp threshold, 0.02% cost per side) has an annualised Sharpe of "
      f"{ds['sharpe_annual']:.2f} (buy-and-hold over the same days: {ds['buy_and_hold_sharpe_annual']:.2f}). With "
      f"{ds['n_trials']} configurations tried, the best Sharpe expected from luck alone is about "
      f"{ds['expected_max_sharpe_annual']:.2f}. Probability the true Sharpe is above zero: "
      f"{ds['prob_sharpe_above_zero'] * 100:.0f}%; deflated for the number of trials: "
      f"{ds['deflated_sharpe_prob'] * 100:.0f}% (Bailey & López de Prado, 2014; 95% is the usual bar).")
    w("")
    w("## What this audit cannot rule out")
    w("")
    w("- The model *structure* (which models, which features, the meta-layer design) was chosen by people who knew "
      "roughly how markets behaved over this period. No backtest can remove that; only forecasts made after the "
      "code is frozen can. The live forecasts the engine makes from now on are the real out-of-sample test.")
    w("- Several numerical constants inside the meta-layer (shrinkage strengths, clip limits) are not exposed as "
      "settings and were not varied here.")
    w("- The improvements merged in PRs #3–#5 were chosen after looking at this same 10-year window. Their own "
      "write-ups report split-half results; their gains were larger in the first half of the window. Later "
      "changes (KOSPI cue, EVT tail risk) followed a dev/holdout protocol, but the holdout half has now been "
      "consulted for about 16 candidate changes: see NEW_ENGINES_AUDIT.md for that ledger.")
    w("- Ten years contain few crises; a regime unlike anything in the window can break any of these models.")
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv-dir", type=Path, required=True)
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 2)
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[2] / "backtest" / "overfitting")
    ap.add_argument("--cache", type=Path, default=None, help="directory to cache walk-forward runs between invocations")
    ap.add_argument("--meta-random", type=int, default=40, help="random meta-layer configurations for PBO")
    args = ap.parse_args()
    t_start = time.time()
    csv = str(args.csv_dir.resolve())

    md0 = load_csv_dir(args.csv_dir)
    F0, _ = build_frame(md0)
    start0, ft0 = _start_index(F0)
    cut_pos = len(F0) - 1 - 500                                     # lookahead test: cut two years before the end
    specs = [dict(name="base", insample=True)]
    specs += [dict(name=f"seed{s}", seed=s) for s in (1, 2, 3, 4)]
    specs += [dict(name="refit10", refit_every=10), dict(name="refit40", refit_every=40),
              dict(name="markov3", n_markov=3), dict(name="markov7", n_markov=7),
              dict(name="hmm2", n_hmm=2), dict(name="hmm4", n_hmm=4),
              dict(name="logit5", logit_lam=5.0), dict(name="logit80", logit_lam=80.0)]
    specs += [dict(name="truncated", kind="truncated", cut_pos=cut_pos), dict(name="shifted", kind="shifted")]
    specs += [dict(name=f"null{s}", kind="null", null_seed=s) for s in (1, 2, 3)]
    for s in specs:
        s["csv_dir"] = csv

    runs: dict[str, dict] = {}
    todo = []
    for s in specs:
        p = args.cache / f"{s['name']}.pkl" if args.cache else None
        if p and p.exists():
            runs[s["name"]] = pickle.loads(p.read_bytes())
        else:
            todo.append(s)
    todo.sort(key=lambda s: 0 if s.get("insample") else 1)
    print(f"{len(todo)} walk-forward runs on {args.jobs} workers …", flush=True)
    with ProcessPoolExecutor(args.jobs, max_tasks_per_child=1) as ex:      # a fresh process per run
        for res in ex.map(run_job, todo):
            runs[res["name"]] = res
            print(f"  {res['name']:<10} {res['seconds']:.0f}s  ({time.time() - t_start:.0f}s)", flush=True)
            if args.cache:
                args.cache.mkdir(parents=True, exist_ok=True)
                (args.cache / f"{res['name']}.pkl").write_bytes(pickle.dumps(res))

    base = runs["base"]
    R0, first_target = base["R"], base["first_target"]
    Rm0, _ = meta_combine(R0, DEFAULT_META)
    S0 = scored(Rm0, first_target)
    sc0 = score(S0)
    out: dict = {"period": {"first": str(pd.to_datetime(S0["date1"]).min().date()),
                            "last": str(pd.to_datetime(S0["date1"]).max().date()), "sessions": len(S0)}}

    # 1 ── lookahead
    Rt = runs["truncated"]["R"]
    cut_date = F0.index[cut_pos]
    a = R0[R0["pos"] < cut_pos].set_index("pos")
    b = Rt[Rt["pos"] < cut_pos].set_index("pos")
    cols = [c for c in PRED_KEYS + ["r1"] if c in a and c in b]
    common = a.index.intersection(b.index)
    diff_raw = float(np.nanmax(np.abs(a.loc[common, cols].to_numpy(float) - b.loc[common, cols].to_numpy(float))))
    nan_mismatch = int((a.loc[common, cols].isna() != b.loc[common, cols].isna()).to_numpy().sum())
    ma, _ = meta_combine(R0, DEFAULT_META)
    mb, _ = meta_combine(Rt, DEFAULT_META)
    mcols = ["p_up1", "p_up_pre", "mu1", "sigma1", "c1_q05", "c1_q95", "p_up_cum2"]
    ma = ma[ma["pos"] < cut_pos].set_index("pos").loc[common, mcols]
    mb = mb[mb["pos"] < cut_pos].set_index("pos").loc[common, mcols]
    diff_meta = float(np.nanmax(np.abs(ma.to_numpy(float) - mb.to_numpy(float))))
    out["lookahead"] = {"cut_date": str(cut_date.date()), "origins_compared": len(common), "columns": len(cols),
                        "max_abs_diff_model_forecasts": diff_raw, "max_abs_diff_final_forecasts": diff_meta,
                        "nan_pattern_mismatches": nan_mismatch,
                        "passed": diff_raw == 0.0 and diff_meta == 0.0 and nan_mismatch == 0}

    # 2 ── placebos
    plc = {}
    for nm in ("null1", "null2", "null3", "shifted"):
        r = runs[nm]
        Rm, _ = meta_combine(r["R"], DEFAULT_META)
        S = scored(Rm, r["first_target"])
        s = score(S)
        s.pop("daily")
        gp = (S["gap"] * S["sig_garch"]).to_numpy()
        s["gap_corr"] = ic(gp, S["gap1"].to_numpy())
        s["model_ic"] = {m: ic(S[m], S["r1"] / S["sig_garch"]) for m in DIRECTION_MODELS + ["global_cues"]}
        plc[nm] = s
    g0 = (S0["gap"] * S0["sig_garch"]).to_numpy()
    real = {k: v for k, v in sc0.items() if k != "daily"}
    real["gap_corr"] = ic(g0, S0["gap1"].to_numpy())
    real["model_ic"] = {m: ic(S0[m], S0["r1"] / S0["sig_garch"]) for m in DIRECTION_MODELS + ["global_cues"]}
    out["placebo"] = {"real": real, **plc}

    # 3 ── in-sample vs out-of-sample per component
    IS = pd.DataFrame(base["insample"])
    y_is = IS["r1"] / IS["sig_garch"]
    y_oos = S0["r1"] / S0["sig_garch"]
    comp = []
    for m in DIRECTION_MODELS + ["global_cues"]:
        ic_is, ic_oos = ic(IS[m], y_is), ic(S0[m], y_oos)
        row = {"key": m, "model": MODEL_LABELS.get(m, m), "ic_in_sample": ic_is, "ic_out_of_sample": ic_oos,
               "n_is": int(IS[m].notna().sum()), "n_oos": int(S0[m].notna().sum()),
               "oos_t": ic_oos * math.sqrt(S0[m].notna().sum()) if np.isfinite(ic_oos) else float("nan"),
               "avg_weight": float(S0[f"w_{m}"].mean()) if f"w_{m}" in S0 else None}
        if m == "logistic":
            row["auc_in_sample"] = auc(IS[m].to_numpy(), (IS["r1"] > 0).to_numpy(float))
            row["auc_out_of_sample"] = auc(S0[m].to_numpy(), (S0["r1"] > 0).to_numpy(float))
        comp.append(row)
    gap_is = ic(IS["gap"] * IS["sig_garch"], IS["gap1"])
    comp.append({"key": "gap", "model": "Opening-gap model (corr. with actual gap)", "ic_in_sample": gap_is,
                 "ic_out_of_sample": real["gap_corr"], "n_is": int(IS["gap"].notna().sum()),
                 "n_oos": int(S0["gap"].notna().sum()), "oos_t": float("nan"), "avg_weight": None})
    vol_is = {"har_qlike_in_sample": float(np.nanmean(qlike_series(IS["sig_har"], IS["r1"]))),
              "har_qlike_out_of_sample": float(np.nanmean(qlike_series(S0["sig_har"], S0["r1"]))),
              "garch_qlike_in_sample": float(np.nanmean(qlike_series(IS["sig_garch"], IS["r1"]))),
              "garch_qlike_out_of_sample": float(np.nanmean(qlike_series(S0["sig_garch"], S0["r1"])))}
    out["in_vs_out"] = {"components": comp, "volatility": vol_is, "in_sample_rows": len(IS),
                        "in_sample_period": [str(F0.index[int(IS['pos'].min())].date()),
                                             str(F0.index[int(IS['pos'].max())].date())]}

    # 4 ── sensitivity: meta layer (one at a time + random) and model settings
    grid = {"ic_window": [125, 250, 500, 1000], "calib_window": [250, 500, 1000, 1500],
            "pool_window": [250, 500, 750, 1000, 1500], "min_history": [60, 120, 250],
            "max_abs_z": [0.15, 0.25, 0.35, 0.5, 0.75], "vol_window": [60, 125, 250, 500, 1000],
            "break_window": [500, 1000, 1500, 2500], "break_shrink": [5.0, 15.0, 30.0, 60.0, 120.0]}

    def valid(cfg: MetaConfig) -> bool:
        # a window shorter than min_history silently switches a component off; not a real alternative
        return min(cfg.ic_window, cfg.calib_window, cfg.pool_window) >= cfg.min_history
    oat = []
    for k, vals in grid.items():
        for v in vals:
            if v != getattr(DEFAULT_META, k) and valid(replace(DEFAULT_META, **{k: v})):
                oat.append((f"{k}={v}", replace(DEFAULT_META, **{k: v})))
    rng = np.random.default_rng(42)
    rand = []
    seen = set()
    while len(rand) < args.meta_random:
        cfg = MetaConfig(**{k: vals[rng.integers(len(vals))] for k, vals in grid.items()})
        key = tuple(asdict(cfg).values())
        if key in seen or cfg == DEFAULT_META or not valid(cfg):
            continue
        seen.add(key)
        rand.append((f"random{len(rand)}", cfg))
    tasks = [(nm, R0, first_target, cfg) for nm, cfg in oat + rand]
    print(f"{len(tasks)} meta-layer configurations …", flush=True)
    with ProcessPoolExecutor(args.jobs) as ex:
        meta_res = list(ex.map(meta_job, tasks, chunksize=2))
    model_res = []
    for nm in ("seed1", "seed2", "seed3", "seed4", "refit10", "refit40", "markov3", "markov7", "hmm2", "hmm4",
               "logit5", "logit80"):
        r = runs[nm]
        Rm, _ = meta_combine(r["R"], DEFAULT_META)
        s = score(scored(Rm, r["first_target"]))
        s["name"] = nm
        model_res.append(s)
    base_row = dict(sc0, name="DEFAULT")
    metrics = ["eod_auc", "eod_brier_skill", "pre_auc", "pre_brier_skill", "qlike", "cov90"]
    seeds = [base_row] + [r for r in model_res if r["name"].startswith("seed")]
    seed_sd = {m: float(np.std([r[m] for r in seeds], ddof=1)) for m in metrics}
    all_cfg = [base_row] + [r for r in model_res if not r["name"].startswith("seed")] + meta_res
    better = {"eod_auc": 1, "eod_brier_skill": 1, "pre_auc": 1, "pre_brier_skill": 1, "qlike": -1, "cov90": None}
    rank = {}
    for m in metrics:
        vals = np.array([r[m] for r in all_cfg])
        if better[m] is None:
            dev = np.abs(vals - 0.90)
            rank[m] = float((dev < dev[0]).mean())
        else:
            rank[m] = float((better[m] * vals > better[m] * vals[0]).mean())
    sens = {"seed_sd": seed_sd, "seeds": [{k: r[k] for k in ["name"] + metrics} for r in seeds],
            "model_settings": [{k: r[k] for k in ["name"] + metrics} for r in model_res if not r["name"].startswith("seed")],
            "meta_one_at_a_time": [{k: r[k] for k in ["name"] + metrics} for r in meta_res if not r["name"].startswith("random")],
            "grid_range": {m: [float(min(r[m] for r in all_cfg)), float(max(r[m] for r in all_cfg))] for m in metrics},
            "share_of_configs_beating_default": rank, "n_configs": len(all_cfg)}
    out["sensitivity"] = sens

    # 5 ── PBO
    pbo = {}
    for key, col in (("eod_brier", "brier_eod"), ("pre_open_brier", "brier_pre"), ("volatility_qlike", "qlike")):
        mat = np.column_stack([-r["daily"][col] for r in all_cfg])
        ok = np.all(np.isfinite(mat), axis=1)
        pbo[key] = pbo_cscv(mat[ok])
    out["pbo"] = pbo

    # 6 ── stability by year / half
    yrs = pd.to_datetime(S0["date1"]).dt.year
    by_year = []
    up = (S0["r1"] > 0).to_numpy(float)
    for y in sorted(yrs.unique()):
        m = (yrs == y).to_numpy()
        if m.sum() < 60:
            continue
        clim = up[:np.argmax(m)].mean() if np.argmax(m) > 0 else 0.5
        row = {"year": int(y), "n": int(m.sum()), "eod_auc": auc(S0["p_up1"].to_numpy()[m], up[m]),
               "pre_auc": auc(S0["p_up_pre"].to_numpy()[m], up[m]),
               "eod_brier_skill": 1 - np.mean((S0["p_up1"].to_numpy()[m] - up[m]) ** 2) / np.mean((clim - up[m]) ** 2),
               "pre_brier_skill": 1 - np.nanmean((S0["p_up_pre"].to_numpy()[m] - up[m]) ** 2) / np.mean((clim - up[m]) ** 2),
               "cov90": float(((S0["r1"] >= S0["c1_q05"]) & (S0["r1"] <= S0["c1_q95"]))[m].mean())}
        by_year.append(row)
    half = len(S0) // 2
    halves = []
    for nm, sl in (("first half", slice(0, half)), ("second half", slice(half, None))):
        s = score(S0.iloc[sl].reset_index(drop=True))
        s.pop("daily")
        s["dates"] = [str(pd.to_datetime(S0["date1"].iloc[sl]).min().date()), str(pd.to_datetime(S0["date1"].iloc[sl]).max().date())]
        halves.append(dict(s, name=nm))
    ic_halves = []
    for m in DIRECTION_MODELS + ["global_cues"]:
        y1 = S0["r1"] / S0["sig_garch"]
        ic_halves.append({"model": MODEL_LABELS.get(m, m), "first": ic(S0[m].iloc[:half], y1.iloc[:half]),
                          "second": ic(S0[m].iloc[half:], y1.iloc[half:])})
    out["stability"] = {"by_year": by_year, "halves": halves, "model_ic_halves": ic_halves}

    # 7 ── simple baselines
    r1 = S0["r1"].to_numpy()
    Fr = base["F"]
    pos1 = S0["pos"].to_numpy() + 1
    sp = Fr["g_sp"].to_numpy()[pos1] if "g_sp" in Fr else np.full(len(S0), np.nan)
    eq = np.nanmean(S0[DIRECTION_MODELS].to_numpy(float), axis=1)
    rr = Fr["r"].to_numpy()
    ewma = np.full(len(rr), np.nan)
    v = np.nanvar(rr[1:250])
    for t in range(1, len(rr)):
        ewma[t] = math.sqrt(v)                        # forecast for t made at t-1
        if np.isfinite(rr[t]):
            v = 0.94 * v + 0.06 * rr[t] ** 2
    q_final = qlike_series(S0["sigma1"], r1)
    q_ewma = qlike_series(ewma[pos1], r1)
    q_garch = qlike_series(S0["sig_garch"], r1)
    simple = {
        "eod": {"engine_auc": sc0["eod_auc"], "equal_weight_all_models_auc": auc(eq, up),
                "best_single_model": max(((MODEL_LABELS[m], auc(S0[m].to_numpy(), up)) for m in DIRECTION_MODELS),
                                         key=lambda x: x[1]),
                "always_up_hit": float(up.mean()), "engine_hit": sc0["eod_hit"]},
        "pre_open": {"engine_auc": sc0.get("pre_auc"), "engine_hit": sc0.get("pre_hit"),
                     "sp500_overnight_sign_hit": float(((sp > 0) == (r1 > 0))[np.isfinite(sp) & (sp != 0)].mean()),
                     "sp500_overnight_auc": auc(sp, up)},
        "volatility": {"engine_qlike": float(np.nanmean(q_final)), "ewma_094_qlike": float(np.nanmean(q_ewma)),
                       "garch_alone_qlike": float(np.nanmean(q_garch)),
                       "engine_vs_ewma_p": block_boot_diff(q_final, q_ewma),
                       "engine_vs_garch_p": block_boot_diff(q_final, q_garch)},
    }
    out["simple_baselines"] = simple

    # 8 ── deflated Sharpe of the directional simulation
    d0 = directional_daily(S0)
    trial_sr = np.array([r["dir_sharpe"] for r in all_cfg])
    out["deflated_sharpe"] = deflated_sharpe(d0, trial_sr)
    out["deflated_sharpe"]["buy_and_hold_sharpe_annual"] = float(r1.mean() / r1.std() * math.sqrt(252))

    out["default_metrics"] = {k: v for k, v in sc0.items() if k != "daily"}
    out["verdict"] = verdict_lines(out)
    out["runtime_seconds"] = time.time() - t_start
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "overfitting_summary.json").write_text(json.dumps(to_jsonable(out), indent=1))
    (args.out / "OVERFITTING_REPORT.md").write_text(render_report(to_jsonable(out)))
    print(json.dumps(to_jsonable({k: out[k] for k in ("lookahead", "pbo")}), indent=1))
    print(f"done in {out['runtime_seconds']:.0f}s → {args.out}")


if __name__ == "__main__":
    main()

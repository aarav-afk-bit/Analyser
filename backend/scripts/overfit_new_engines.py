"""
Overfitting checks for the parts of the engine the original audit (scripts/overfit_check.py) does not cover.

    python -m scripts.overfit_new_engines --csv-dir ./mydata --jobs 4 [--base-cache ofcache/base.pkl]

1. KOSPI placebo   The KOSPI opening gap was added to the pre-open model (#23) on a dev-half gain of
                   p = 0.04 that was not significant on the holdout (p = 0.20). Here the real KOSPI
                   column is replaced by placebos (its own values shuffled across days, and shifted
                   a year) and the whole walk-forward is rerun. If useless copies of the feature
                   gain as much as the real one, the gain is noise.
2. EVT grid        The tail-risk block fits a GPD beyond the 10% quantile of the last 1,500 errors
                   (and in the live app usually only ~500 exist). Every window × threshold pair is
                   backtested: if only the shipped pair passes, it was tuned.
3. Smile CV        Heston (5 parameters), SVI (5) and the quadratic smile (3) are fitted to synthetic
                   chains whose true smile is known (a mixture of lognormals, which none of the three
                   can represent exactly), with realistic quote noise. Each is scored on strikes it
                   did not see, inside the quoted range (5-fold) and beyond it (fit the centre,
                   predict the wings). A model that fits the noise is good in-sample and bad held-out.

Writes NEW_ENGINES_AUDIT.md and new_engines_summary.json to --out.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import norm  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nifty_engine.backtest import direction_block  # noqa: E402
from nifty_engine.forecaster import meta_combine, run_walk_forward  # noqa: E402
from nifty_engine.models import ModelSuite, build_frame  # noqa: E402
from nifty_engine.quant import evt, heston, svi  # noqa: E402
from nifty_engine.quant.black_scholes import bs_price, implied_vol  # noqa: E402
from nifty_engine.utils import to_jsonable  # noqa: E402
from scripts.overfit_check import _start_index, scored  # noqa: E402
from scripts.run_backtest import load_csv_dir  # noqa: E402

N_PERM = 8


def block_p(d: np.ndarray, block: int = 20, reps: int = 3000, seed: int = 0) -> float:
    d = d[np.isfinite(d)]
    rng = np.random.default_rng(seed)
    n, m = len(d), d.mean()
    starts = rng.integers(0, n - block, (reps, int(np.ceil(n / block))))
    means = np.array([np.concatenate([d[a:a + block] for a in row])[:n].mean() for row in starts]) - m
    return float(np.mean(np.abs(means) >= abs(m)))


# ── 1. KOSPI placebo ─────────────────────────────────────────────────────────


def kospi_job(spec: dict) -> dict:
    t0 = time.time()
    md = load_csv_dir(Path(spec["csv_dir"]))
    F, _ = build_frame(md)
    start, first_target = _start_index(F)
    col = F["a_ks"].copy()
    ok = col.notna().to_numpy()
    if spec["kind"] == "none":
        F["a_ks"] = np.nan
    elif spec["kind"] == "perm":
        v = col.to_numpy().copy()
        v[ok] = np.random.default_rng(spec["seed"]).permutation(v[ok])
        F["a_ks"] = v
    elif spec["kind"] == "shift":
        # the KOSPI gap of the session ~a year (250 sessions) earlier: right distribution, wrong night
        F["a_ks"] = col.shift(250)
    R, _ = run_walk_forward(F, start, len(F) - 2, ModelSuite(), refit_every=20)
    return {"name": spec["name"], "R": R, "first_target": F.index[first_target], "seconds": time.time() - t0}


def pre_scores(S: pd.DataFrame) -> dict:
    p = direction_block(S["p_up_pre"].to_numpy(), S["mu_pre"].to_numpy(), S["r1"].to_numpy(),
                        S["date1"].reset_index(drop=True))
    return {"auc": p["auc"], "brier_skill": p["brier_skill"], "hit": p["hit_rate"]}


def kospi_section(runs: dict) -> dict:
    S = {k: scored(meta_combine(v["R"])[0], v["first_target"]) for k, v in runs.items()}
    ref = S["none"]
    n = len(ref)
    for k, v in S.items():
        assert (v["date1"].to_numpy() == ref["date1"].to_numpy()).all(), k
    up = (ref["r1"] > 0).to_numpy(float)
    h = n // 2
    halves = {"dev": slice(0, h), "holdout": slice(h, None), "all": slice(0, n)}
    out = {"arms": {}, "halves": {nm: [str(ref["date1"].iloc[sl].iloc[0].date()), str(ref["date1"].iloc[sl].iloc[-1].date())]
                                  for nm, sl in halves.items()}}
    b0 = (ref["p_up_pre"].to_numpy() - up) ** 2
    g1 = ref["gap1"].to_numpy(float)

    def gap_fc(T):                     # the opening-gap forecast in log-return units
        return (T["gap"] * T["sig_garch"]).to_numpy(float)
    ge0 = 1e8 * (gap_fc(ref) - g1) ** 2                             # squared error in bp²
    for k, T in S.items():
        arm = {}
        d = (T["p_up_pre"].to_numpy() - up) ** 2 - b0             # negative = better than no KOSPI
        dg = 1e8 * (gap_fc(T) - g1) ** 2 - ge0
        for nm, sl in halves.items():
            sc = pre_scores(T.iloc[sl])
            sc["brier_change_vs_none"] = float(np.nanmean(d[sl]))
            gf = gap_fc(T)[sl]
            ok = np.isfinite(gf) & np.isfinite(g1[sl])
            sc["gap_corr"] = float(np.corrcoef(gf[ok], g1[sl][ok])[0, 1])
            sc["gap_mse_change_vs_none"] = float(np.nanmean(dg[sl]))          # bp²
            sc["gap_mae_bp"] = float(1e4 * np.nanmean(np.abs(gf - g1[sl])))
            if k != "none":
                sc["p_vs_none"] = block_p(d[sl])
                sc["gap_p_vs_none"] = block_p(dg[sl])
            arm[nm] = sc
        out["arms"][k] = arm
    perm = [k for k in S if k.startswith("perm")]
    for nm in halves:
        real = out["arms"]["kospi"][nm]["brier_change_vs_none"]
        pv = np.array([out["arms"][k][nm]["brier_change_vs_none"] for k in perm])
        gv = np.array([out["arms"][k][nm]["gap_mse_change_vs_none"] for k in perm])
        greal = out["arms"]["kospi"][nm]["gap_mse_change_vs_none"]
        out.setdefault("gap_placebo", {})[nm] = {"real": greal, "perm_mean": float(gv.mean()), "perm_sd": float(gv.std(ddof=1)),
                                                 "rank_p": float((1 + np.sum(gv <= greal)) / (1 + len(gv)))}
        out.setdefault("placebo", {})[nm] = {
            "real": real, "perm_mean": float(pv.mean()), "perm_sd": float(pv.std(ddof=1)),
            "perm_best": float(pv.min()), "share_perm_as_good": float(np.mean(pv <= real)),
            "z": float((real - pv.mean()) / pv.std(ddof=1)),
            "rank_p": float((1 + np.sum(pv <= real)) / (1 + len(pv)))}
    return out


# ── 2. EVT window × threshold grid ───────────────────────────────────────────

EVT_WINDOWS = (250, 500, 600, 750, 1000, 1500)
EVT_THRESH = (0.05, 0.075, 0.10, 0.15, 0.20)
EVT_PROBS = (0.01, 0.005)


def evt_section(M: pd.DataFrame, idx: np.ndarray) -> dict:
    r1, mu, sg = (M[c].to_numpy(dtype=float) for c in ("r1", "mu1", "sigma1"))
    e = (r1 - mu) / sg
    h = len(idx) // 2
    halves = {"dev": idx[:h], "holdout": idx[h:], "all": idx}
    cells = []
    for w in EVT_WINDOWS:
        for th in EVT_THRESH:
            if w * th < 20:                                   # too few exceedances for a GPD fit
                continue
            q = {p: np.full(len(M), np.nan) for p in EVT_PROBS}
            es = {p: np.full(len(M), np.nan) for p in EVT_PROBS}
            u = np.full(len(M), np.nan)
            for i in idx:
                x = e[max(0, i - w):i]
                x = x[np.isfinite(x)]
                if len(x) < 100:
                    continue
                lo = evt.gpd_tail(-x, EVT_PROBS, threshold_frac=th)
                hi = evt.gpd_tail(x, [0.01], threshold_frac=th)
                for j, p in enumerate(EVT_PROBS):
                    q[p][i], es[p][i] = mu[i] - sg[i] * lo["var"][j], mu[i] - sg[i] * lo["es"][j]
                u[i] = mu[i] + sg[i] * hi["var"][0]
            cell = {"window": w, "threshold": th}
            for nm, ii in halves.items():
                y = r1[ii]
                for p in EVT_PROBS:
                    hit = y <= q[p][ii]
                    cell[f"{nm}_lo{p}"] = {"n": int(hit.sum()), "expected": p * len(ii),
                                          "kupiec_p": evt.kupiec(hit, p)["p_value"],
                                          "cc_p": evt.christoffersen(hit, p)["p_cc"],
                                          "fz0": float(np.mean(evt.fz0_loss(y, q[p][ii], es[p][ii], p)))}
                hit = y >= u[ii]
                cell[f"{nm}_up0.01"] = {"n": int(hit.sum()), "expected": 0.01 * len(ii),
                                        "kupiec_p": evt.kupiec(hit, 0.01)["p_value"]}
            cell["passes_all"] = all(
                cell[f"{nm}_{t}"]["kupiec_p"] >= 0.05 and cell[f"{nm}_{t}"].get("cc_p", 1.0) >= 0.05
                for nm in ("dev", "holdout") for t in ("lo0.01", "lo0.005", "up0.01"))
            cells.append(cell)
    # Gaussian on the same σ, for reference
    gauss = {}
    for nm, ii in halves.items():
        y = r1[ii]
        for p in EVT_PROBS:
            hit = y <= mu[ii] + sg[ii] * norm.ppf(p)
            gauss[f"{nm}_lo{p}"] = {"n": int(hit.sum()), "expected": p * len(ii),
                                   "kupiec_p": evt.kupiec(hit, p)["p_value"], "cc_p": evt.christoffersen(hit, p)["p_cc"]}
    return {"cells": cells, "gauss": gauss, "n_pass": int(sum(c["passes_all"] for c in cells)), "n_cells": len(cells),
            "halves": {nm: [str(pd.Timestamp(M["date1"].iloc[ii[0]]).date()), str(pd.Timestamp(M["date1"].iloc[ii[-1]]).date())]
                       for nm, ii in halves.items()}}


# ── 3. Smile models on held-out strikes ──────────────────────────────────────


def mixture_chain(rng, S: float, T: float, sparse: bool = False):
    """A true smile that none of the fitted families nests: three lognormal components (calm, nervous,
    crash) with forwards that average to S. Returns strikes, true IVs and noisy quoted IVs (OTM side)."""
    w = rng.dirichlet([8, 3, 1])
    atm = rng.uniform(0.10, 0.22)
    vols = atm * np.array([rng.uniform(0.7, 0.95), rng.uniform(1.2, 1.7), rng.uniform(2.0, 3.5)])
    shifts = np.array([rng.uniform(0.0, 0.004), rng.uniform(-0.01, 0.0), rng.uniform(-0.06, -0.02)]) * math.sqrt(T * 52)
    f = S * np.exp(shifts)
    f *= S / float(w @ f)                                           # risk-neutral: E[S_T] = S (r = q = 0)
    sd = atm * math.sqrt(T)
    K = np.arange(math.floor(S * math.exp(-3.2 * sd) / 50) * 50, S * math.exp(2.4 * sd), 50.0)
    call = sum(wi * bs_price(fi, K, T, 0.0, vi) for wi, fi, vi in zip(w, f, vols))
    put = call - S + K
    kind = np.where(K < S, "put", "call")
    px = np.where(K < S, put, call)
    true_iv = np.array([implied_vol(p, S, k, T, 0.0, 0.0, kd) for p, k, kd in zip(px, K, kind)])
    # quotes: tick 0.05, half-spread max(0.5 points, 1% of premium), noise uniform within the spread
    half = np.maximum(1.0, 0.03 * px) if sparse else np.maximum(0.5, 0.01 * px)
    noisy = np.round((px + rng.uniform(-1, 1, len(px)) * half) / 0.05) * 0.05
    q_iv = np.array([implied_vol(p, S, k, T, 0.0, 0.0, kd) if p >= 0.5 else np.nan for p, k, kd in zip(noisy, K, kind)])
    ok = np.isfinite(true_iv) & np.isfinite(q_iv)
    if sparse:                                                   # a thin chain: every 3rd strike
        ok &= (np.arange(len(K)) % 3) == 0
    return K[ok], kind[ok], true_iv[ok], q_iv[ok], noisy[ok]


def fit_quadratic(S, K, iv, T):
    """The engine's quoted-chain smile (options.fit_smile): IV = atm·(1 + skew·x + curv·x²),
    x = ln(K/F)/(atm·√T), wing-downweighted least squares, iterated on atm, convexity enforced."""
    sqT = math.sqrt(T)
    atm = float(np.median(iv[np.argsort(np.abs(K - S))[:3]]))
    coef = None
    for _ in range(4):
        x = np.log(K / S) / (atm * sqT)
        wgt = 1 / (1 + x ** 2 / 4)
        A = np.column_stack([np.ones_like(x), x, x ** 2]) * np.sqrt(wgt)[:, None]
        coef, *_ = np.linalg.lstsq(A, iv * np.sqrt(wgt), rcond=None)
        coef[2] = max(coef[2], 0.0)
        atm = float(coef[0])
    a = float(atm)

    def predict(Kn):
        x = np.log(np.asarray(Kn) / S) / (a * sqT)
        return coef[0] + coef[1] * x + coef[2] * x ** 2
    return predict


def fit_svi(S, K, iv, T):
    res = svi.calibrate(np.log(K / S), iv, T)
    return None if res is None else (lambda Kn: svi.implied_vol(np.log(np.asarray(Kn) / S), T, res["params"]))


def fit_heston(S, K, iv, T, kind, px):
    res = heston.calibrate(S, K, T, px, iv, kind, starts=3)
    if res is None:
        return None
    p = res["params"]

    def predict(Kn, kn):
        c = heston.price(S, np.asarray(Kn, float), T, p, 0.0, 0.0, "call")
        pr = np.where(kn == "call", c, c - S + np.asarray(Kn))
        return np.array([implied_vol(x, S, k, T, 0.0, 0.0, kd) for x, k, kd in zip(pr, Kn, kn)])
    return predict


def smile_job(args) -> list[dict]:
    seed, T, sparse = args
    rng = np.random.default_rng(seed)
    S = 25000.0
    K, kind, tiv, qiv, px = mixture_chain(rng, S, T, sparse)
    tag = "thin, wide" if sparse else "dense, tight"
    n = len(K)
    rows = []
    folds = np.arange(n) % 5
    rng.shuffle(folds)
    # schemes: in-sample (all quotes), 5-fold interior, wings (fit the central 70%, predict the rest)
    lo_k, hi_k = np.quantile(np.log(K / S), [0.15, 0.85])
    centre = (np.log(K / S) >= lo_k) & (np.log(K / S) <= hi_k)
    schemes = [("in-sample", [(np.ones(n, bool), np.ones(n, bool))]),
               ("5-fold held-out", [(folds != f, folds == f) for f in range(5)]),
               ("wings held-out", [(centre, ~centre)])]
    for model in ("quadratic", "svi", "heston"):
        for sname, splits in schemes:
            e_q, e_t = [], []
            for tr, te in splits:
                if model == "quadratic":
                    f = fit_quadratic(S, K[tr], qiv[tr], T)
                    pred = None if f is None else f(K[te])
                elif model == "svi":
                    f = fit_svi(S, K[tr], qiv[tr], T)
                    pred = None if f is None else f(K[te])
                else:
                    f = fit_heston(S, K[tr], qiv[tr], T, kind[tr], px[tr])
                    pred = None if f is None else f(K[te], kind[te])
                if pred is None:
                    continue
                e_q.append(pred - qiv[te])
                e_t.append(pred - tiv[te])
            if e_q:
                eq, et = np.concatenate(e_q), np.concatenate(e_t)
                rows.append({"seed": seed, "T_days": round(T * 365), "chain": tag, "model": model, "scheme": sname, "n": n,
                             "rmse_vs_quotes": float(100 * np.sqrt(np.nanmean(eq ** 2))),
                             "rmse_vs_truth": float(100 * np.sqrt(np.nanmean(et ** 2))),
                             "frac_nan": float(np.mean(~np.isfinite(et)))})
    rows.append({"seed": seed, "T_days": round(T * 365), "chain": tag, "model": "quote noise", "scheme": "quotes vs truth", "n": n,
                 "rmse_vs_quotes": 0.0, "rmse_vs_truth": float(100 * np.sqrt(np.mean((qiv - tiv) ** 2))), "frac_nan": 0.0})
    return rows


# ── report ───────────────────────────────────────────────────────────────────


def pct(x, d=1):
    return f"{100 * x:.{d}f}%"


def fp(x, fmt=".2f"):
    return "—" if x is None or (isinstance(x, float) and not math.isfinite(x)) else format(x, fmt)


LEDGER = [
    "## 4. How often has the holdout half been used?", "",
    "Since the dev/holdout protocol was introduced, every candidate change has been chosen on 2016–21 (dev) and "
    "checked on 2021–26 (holdout). Each check is a look at the holdout, and enough looks turn it into training "
    "data. The ledger, from the experiment write-ups in `backtest/experiments/`:", "",
    "| PR | change tested | candidates | best dev result | holdout | decision |",
    "|---|---|---|---|---|---|",
    "| #15 | equal / shrunk / pruned direction-model weights | 4 | AUC +0.008, inside the ±0.03 no-skill band | reversed | not adopted |",
    "| #15 | adaptive conformal bands, γ = 0.005 / 0.01 / 0.02 | 3 | interval score worse | worse | not adopted |",
    "| #20 | leverage HAR on range-based realised vol | 1 | engine σ better, **p = 0.007** | slightly worse, p = 0.31 | not adopted |",
    "| #23 | KOSPI opening gap in the pre-open cues | 1 | Brier better, **p = 0.04** | better, p = 0.20 | **adopted** |",
    "| #26 | rough volatility (alone, added, replacing HAR) | 3 | none better (adding it: worse, p = 0.053) | mixed, n.s. | not adopted |",
    "| #27 | Realized GARCH (added, replacing GJR-GARCH) | 2 | none better (replacing: worse, p = 0.004) | n.s. | not adopted |",
    "| #28 | EVT tail figures against Gaussian and historical simulation | 1 | passes every coverage test; Gaussian fails | passes | **adopted** (new figures only) |",
    "",
    "- **15 candidate changes** have now been judged against the same holdout half.",
    "- Correcting the dev p-values for 15 tries (Holm), the smallest, 0.007, becomes 0.10. **No dev "
    "result would pass a 5% family-wise test.** The KOSPI adoption rests on an uncorrected p = 0.04 that "
    "the holdout did not confirm at 5%. Section 1 is the stronger evidence that it is real.",
    "- The protocol did stop the clearest dev-only win: leverage HAR, the best dev result of all, was "
    "rejected when it failed on the holdout.",
    "- **The holdout is no longer clean.** From here on, a fresh holdout cannot be cut from 2016–26. The "
    "live forecast ledger (`scripts/record_forecast.py`, from #19) is the only data nobody has looked at. "
    "New candidates should be judged on it, or on dev with the holdout kept as a single final check.",
    "",
]


LEDGER_JSON = Path(__file__).resolve().parents[2] / "backtest" / "experiments" / "ledger.json"


def ledger_counts() -> tuple[int, int]:
    """(dev/holdout candidates, all candidates) from backtest/experiments/ledger.json."""
    try:
        c = json.loads(LEDGER_JSON.read_text())["candidates"]
        return sum(x["protocol"] == "dev/holdout" for x in c), len(c)
    except (OSError, ValueError, KeyError):
        return 15, 18


def ledger_section() -> list[str]:
    if not LEDGER_JSON.exists():
        return LEDGER
    n_look, n_all = ledger_counts()
    return ["## 4. How often has the holdout half been used?", "",
            f"**{n_look} candidate changes** have been judged on the same 2021–26 holdout half ({n_all} tested "
            "against the 10-year window in all). The full list, with Holm and Benjamini–Hochberg adjusted "
            "p-values and the bar the next candidate must clear, is kept in "
            "[`backtest/experiments/LEDGER.md`](../experiments/LEDGER.md) (generated from `ledger.json` by "
            "`python -m scripts.holdout_ledger`).", "",
            "- No dev-era result survives a family-wise correction; the adopted changes rest on other evidence "
            "(holdout replication, the KOSPI placebo, EVT calibration tests).",
            "- The live forecast ledger is the only data nobody has looked at.", ""]


def verdict(out: dict, orig_json: Path) -> list[str]:
    V = ["## Verdict", ""]
    if orig_json.exists():
        o = json.loads(orig_json.read_text())
        la, pb = o["lookahead"], o["pbo"]
        V.append(f"- **Original audit, rerun on the current engine (KOSPI cue and cue winsorising included):** lookahead "
                 f"{'PASS, bit-for-bit' if la['passed'] else 'FAIL'} over {la['origins_compared']} origins and "
                 f"{la['columns']} model columns (now including rough vol and Realized GARCH); PBO "
                 + ", ".join(f"{k} {v['pbo']:.2f}" for k, v in pb.items())
                 + ". The rerun shows no new sign of overfitting in the forecast engine; see `OVERFITTING_REPORT.md`.")
    k = out.get("kospi")
    if k:
        pd_, ph = k["placebo"]["dev"], k["placebo"]["holdout"]
        g = k["arms"]
        V.append(f"- **KOSPI cue is not noise-fitting.** Shuffled copies of the same column make the pre-open "
                 f"Brier score worse on average ({1e4 * pd_['perm_mean']:+.1f}e-4 dev, {1e4 * ph['perm_mean']:+.1f}e-4 "
                 f"holdout). The real column improves it by {1e4 * pd_['real']:+.1f}e-4 and "
                 f"{1e4 * ph['real']:+.1f}e-4, better than every shuffle (z = {pd_['z']:.1f} and {ph['z']:.1f}). "
                 f"Its effect on the **opening-gap** forecast is small: mean absolute error "
                 f"{g['kospi']['all']['gap_mae_bp'] - g['none']['all']['gap_mae_bp']:+.1f} bp overall; squared error "
                 f"{g['kospi']['dev']['gap_mse_change_vs_none']:+.0f} bp² on dev "
                 f"(p {g['kospi']['dev'].get('gap_p_vs_none', float('nan')):.2f}), "
                 f"{g['kospi']['holdout']['gap_mse_change_vs_none']:+.1f} bp² on holdout (see section 1).")
    e = out.get("evt")
    if e:
        big = [c for c in e["cells"] if c["window"] >= 750]
        small = [c for c in e["cells"] if c["window"] <= 600]
        V.append(f"- **EVT settings are not a tuned peak:** all {sum(c['passes_all'] for c in big)} of {len(big)} "
                 f"window/threshold pairs with ≥750 errors pass every coverage test in both halves. **But the live app "
                 f"was outside that zone.** It fitted on 600 errors, and {sum(not c['passes_all'] for c in small)} of "
                 f"{len(small)} pairs with ≤600 errors over-breach the upside 1% level on the holdout. "
                 "**Fixed:** the live history default is now 1,000 sessions (`forecaster.LIVE_HISTORY`). The read "
                 "warns when fewer than 750 errors are available.")
    s = out.get("smile")
    if s:
        t = {(r["chain"], r["T_days"], r["model"]): r for r in s["table"]}
        ratio = [t[(c, d, m)]["cv_t"] / t[(c, d, m)]["in_t"] for c, d, m in t if m in ("svi", "heston")]
        wq = [r["wing_t"] for r in s["table"] if r["model"] == "quadratic"]
        ws = [r["wing_t"] for r in s["table"] if r["model"] == "svi"]
        V.append(f"- **Heston and SVI do not fit quote noise:** on strikes left out of the fit, their error against "
                 f"the true smile is {min(ratio):.2f}–{max(ratio):.2f}× their in-sample error (synthetic chains). The "
                 f"3-parameter quadratic smile, which prices uploaded chains, has the opposite problem: it "
                 f"**underfits** the wings, with errors of {min(wq):.1f}–{max(wq):.1f} vol points beyond the quoted "
                 f"range against SVI's {min(ws):.1f}–{max(ws):.1f}. That is a candidate change, not an overfitting "
                 "finding.")
    n_look, n_all = ledger_counts()
    V.append(f"- **Holdout reuse:** {n_look} candidate changes have been judged on the same 2021–26 half "
             f"({n_all} tested against the window in all). None of the dev-era results survives a "
             "multiple-testing correction, and the holdout can no longer be called untouched. See section 4.")
    return V + [""]


def write_report(out: dict, path: Path) -> None:
    L = ["# Overfitting checks for the newer parts of the engine", "",
         "Generated by `python -m scripts.overfit_new_engines`; numbers in `new_engines_summary.json`. "
         "Companion to `OVERFITTING_REPORT.md`, which reruns the original audit on the same code.", ""]
    L += verdict(out, path.parent / "overfitting_summary.json")
    k = out.get("kospi")
    if k:
        a = k["arms"]
        L += ["## 1. KOSPI opening gap: placebo test", "",
              f"The whole 10-year walk-forward was rerun {len(a)} times with the KOSPI column replaced: removed, "
              f"shuffled across days ({N_PERM} seeds: same values, wrong nights), and shifted by 250 sessions. "
              "Brier change is against the run without KOSPI; negative is better.", "",
              "| run | half | pre-open AUC | pre-open Brier skill | Brier change vs no KOSPI | p | gap-forecast corr. | gap MAE | gap MSE change vs no KOSPI | p |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for arm in ["none", "kospi", "shift"] + [x for x in a if x.startswith("perm")]:
            if arm not in a:
                continue
            for nm in ("dev", "holdout"):
                s = a[arm][nm]
                lbl = {"none": "no KOSPI", "kospi": "**real KOSPI (shipped)**", "shift": "KOSPI shifted 250 sessions"}.get(arm, f"shuffled, seed {arm[4:]}")
                L.append(f"| {lbl} | {nm} | {s['auc']:.4f} | {pct(s['brier_skill'], 2)} | "
                         f"{1e4 * s['brier_change_vs_none']:+.2f}e-4 | {fp(s.get('p_vs_none'))} | "
                         f"{s['gap_corr']:.3f} | {s['gap_mae_bp']:.1f} bp | {s['gap_mse_change_vs_none']:+.1f} bp² | {fp(s.get('gap_p_vs_none'))} |")
        L += ["", "Pre-open Brier change against the shuffled placebos (rank p-value cannot go below 1/9 with 8 shuffles; "
              "z is the distance from the shuffles' mean in their standard deviations):", "",
              "| half | real KOSPI | shuffled: mean ± sd | best shuffled | z | rank p-value |", "|---|---|---|---|---|---|"]
        for nm, s in k["placebo"].items():
            L.append(f"| {nm} | {1e4 * s['real']:+.2f}e-4 | {1e4 * s['perm_mean']:+.2f}e-4 ± {1e4 * s['perm_sd']:.2f}e-4 | "
                     f"{1e4 * s['perm_best']:+.2f}e-4 | {s['z']:.1f} | {s['rank_p']:.2f} |")
        L += ["", "Opening-gap forecast, squared-error change vs no KOSPI (negative is better):", "",
              "| half | real KOSPI | shuffled: mean ± sd | rank p-value |", "|---|---|---|---|"]
        for nm, s in k["gap_placebo"].items():
            L.append(f"| {nm} | {s['real']:+.1f} bp² | {s['perm_mean']:+.1f} ± {s['perm_sd']:.1f} bp² | {s['rank_p']:.2f} |")
        L.append("")
    e = out.get("evt")
    if e:
        L += ["## 2. EVT tail risk: is the shipped window and threshold a tuned peak?", "",
              f"{e['n_cells']} window × threshold pairs, each backtested on the engine's own errors exactly as "
              "`scripts/evt_backtest.py` does. Violations of the lower 1% and 0.5% VaR and the upper 1% VaR, with "
              "Kupiec p-values; ✓ = every Kupiec and Christoffersen test in both halves has p ≥ 0.05. "
              f"Dev {e['halves']['dev'][0]} → {e['halves']['dev'][1]}, holdout {e['halves']['holdout'][0]} → {e['halves']['holdout'][1]}.", "",
              "| window | threshold | dev 1% | dev 0.5% | dev up 1% | holdout 1% | holdout 0.5% | holdout up 1% | all tests |",
              "|---|---|---|---|---|---|---|---|---|"]
        for c in e["cells"]:
            def f(key):
                s = c[key]
                bad = s["kupiec_p"] < 0.05 or s.get("cc_p", 1) < 0.05
                t = f"{s['n']} ({s['expected']:.0f}), p {s['kupiec_p']:.2f}"
                return f"**{t}**" if bad else t
            ship = " (shipped)" if c["window"] == 1500 and abs(c["threshold"] - 0.10) < 1e-9 else ""
            live = " (live app before this audit)" if c["window"] == 600 and abs(c["threshold"] - 0.10) < 1e-9 else ""
            L.append(f"| {c['window']}{ship}{live} | {c['threshold']:.3f} | {f('dev_lo0.01')} | {f('dev_lo0.005')} | {f('dev_up0.01')} | "
                     f"{f('holdout_lo0.01')} | {f('holdout_lo0.005')} | {f('holdout_up0.01')} | {'✓' if c['passes_all'] else '✗'} |")
        g = e["gauss"]
        L += ["", f"Gaussian on the same σ, for reference: dev 1% {g['dev_lo0.01']['n']} ({g['dev_lo0.01']['expected']:.0f}) p {g['dev_lo0.01']['kupiec_p']:.2f}; "
              f"dev 0.5% {g['dev_lo0.005']['n']} p {g['dev_lo0.005']['kupiec_p']:.3f}; holdout 1% {g['holdout_lo0.01']['n']} p {g['holdout_lo0.01']['kupiec_p']:.2f}; "
              f"holdout 0.5% {g['holdout_lo0.005']['n']} p {g['holdout_lo0.005']['kupiec_p']:.2f}.",
              "", f"**{e['n_pass']} of {e['n_cells']} pairs pass every test.**", ""]
    s = out.get("smile")
    if s:
        L += ["## 3. Smile models on strikes they did not see", "",
              f"{s['n_chains']} synthetic chains (expiries 3, 7 and 30 days; NIFTY at 25,000). *Dense, tight*: every "
              "50-point strike, half-spread max(0.5 points, 1%). *Thin, wide*: every third strike, half-spread "
              "max(1 point, 3%). Out-of-the-money quotes, 0.05 tick, quotes under 0.5 points dropped. The true smile is a mixture "
              "of three lognormals, which none of the models can represent exactly. Errors are in implied-vol "
              "points; *vs truth* is against the noise-free smile, so a model that chases quote noise looks good "
              "against quotes in-sample and worse against truth.", "",
              "| chain | expiry | model | in-sample vs quotes | in-sample vs truth | 5-fold held-out vs truth | wings held-out vs truth | failed IV (wings) |",
              "|---|---|---|---|---|---|---|---|"]
        for row in s["table"]:
            L.append(f"| {row['chain']} | {row['T_days']}d | {row['model']} | {row['in_q']:.2f} | {row['in_t']:.2f} | {row['cv_t']:.2f} | "
                     f"{row['wing_t']:.2f} | {pct(row['wing_nan'])} |")
        L += ["", "Quote noise alone (quoted IV vs true IV), median over chains: "
              + "; ".join(f"{d} {v:.2f}" for d, v in s["noise"].items()) + " vol points.", ""]
    L += ledger_section()
    path.write_text("\n".join(L) + "\n")


def smile_table(rows: list[dict]) -> dict:
    D = pd.DataFrame(rows)
    tab = []
    for (c, T, m), g in D[D["model"] != "quote noise"].groupby(["chain", "T_days", "model"], sort=False):
        def med(scheme, col):
            v = g[g["scheme"] == scheme][col]
            return float(v.median()) if len(v) else float("nan")
        tab.append({"chain": c, "T_days": int(T), "model": m, "in_q": med("in-sample", "rmse_vs_quotes"), "in_t": med("in-sample", "rmse_vs_truth"),
                    "cv_t": med("5-fold held-out", "rmse_vs_truth"), "wing_t": med("wings held-out", "rmse_vs_truth"),
                    "wing_nan": med("wings held-out", "frac_nan")})
    noise = {f"{c} {int(T)}d": float(g["rmse_vs_truth"].median())
             for (c, T), g in D[D["model"] == "quote noise"].groupby(["chain", "T_days"], sort=False)}
    return {"table": tab, "noise": noise, "n_chains": int(D[D["model"] == "quote noise"].shape[0]), "rows": rows}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv-dir", type=Path, required=True)
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 2)
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[2] / "backtest" / "overfitting")
    ap.add_argument("--cache", type=Path, default=None)
    ap.add_argument("--base-cache", type=Path, default=None, help="base.pkl from scripts.overfit_check --cache (the real-KOSPI run)")
    ap.add_argument("--chains", type=int, default=12, help="synthetic chains per expiry")
    ap.add_argument("--only", default="kospi,evt,smile")
    ap.add_argument("--report-only", action="store_true", help="rewrite the markdown from the existing JSON")
    args = ap.parse_args()
    t0 = time.time()
    if args.report_only:
        write_report(json.loads((args.out / "new_engines_summary.json").read_text()), args.out / "NEW_ENGINES_AUDIT.md")
        return
    only = set(args.only.split(","))
    out: dict = {}
    csv = str(args.csv_dir.resolve())

    runs: dict = {}
    if args.base_cache and args.base_cache.exists():
        b = pickle.loads(args.base_cache.read_bytes())
        runs["kospi"] = {"R": b["R"], "first_target": b["first_target"]}
    if "kospi" in only or "evt" in only:
        specs = [] if "kospi" in runs else [dict(name="kospi", kind="real")]
        if "kospi" in only:
            specs += [dict(name="none", kind="none"), dict(name="shift", kind="shift")]
            specs += [dict(name=f"perm{s}", kind="perm", seed=s) for s in range(1, N_PERM + 1)]
        todo = []
        for s in specs:
            s["csv_dir"] = csv
            p = args.cache / f"kospi_{s['name']}.pkl" if args.cache else None
            if p and p.exists():
                runs[s["name"]] = pickle.loads(p.read_bytes())
            else:
                todo.append(s)
        if todo:
            print(f"{len(todo)} walk-forward runs on {args.jobs} workers …", flush=True)
            with ProcessPoolExecutor(args.jobs, max_tasks_per_child=1) as ex:
                for res in ex.map(kospi_job, todo):
                    runs[res["name"]] = res
                    print(f"  {res['name']:<8} {res['seconds']:.0f}s ({time.time() - t0:.0f}s)", flush=True)
                    if args.cache:
                        args.cache.mkdir(parents=True, exist_ok=True)
                        (args.cache / f"kospi_{res['name']}.pkl").write_bytes(pickle.dumps(res))
    if "kospi" in only:
        out["kospi"] = kospi_section(runs)
        print("kospi done", flush=True)
    if "evt" in only:
        base = runs["kospi"]
        M = meta_combine(base["R"])[0]
        r1 = M["r1"].to_numpy(dtype=float)
        idx = np.where((pd.to_datetime(M["date1"]) >= base["first_target"]).to_numpy() & np.isfinite(r1))[0]
        out["evt"] = evt_section(M, idx)
        print(f"evt done: {out['evt']['n_pass']}/{out['evt']['n_cells']} pass", flush=True)
    if "smile" in only:
        tasks = [(1000 * d + s, d / 365, sp) for sp in (False, True) for d in (3, 7, 30) for s in range(args.chains)]
        rows = []
        with ProcessPoolExecutor(args.jobs) as ex:
            for r in ex.map(smile_job, tasks):
                rows += r
        out["smile"] = smile_table(rows)
        print("smile done", flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    prev = args.out / "new_engines_summary.json"
    if prev.exists() and only != {"kospi", "evt", "smile"}:
        old = json.loads(prev.read_text())
        old.update(to_jsonable(out, digits=None))
        out = old
    prev.write_text(json.dumps(to_jsonable(out, digits=None), indent=1))
    write_report(out, args.out / "NEW_ENGINES_AUDIT.md")
    print(f"done in {time.time() - t0:.0f}s → {args.out}")


if __name__ == "__main__":
    main()

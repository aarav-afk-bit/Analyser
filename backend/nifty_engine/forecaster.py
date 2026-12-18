"""
Walk-forward forecaster and meta-layer.

1. `run_walk_forward` steps through history one session at a time. At each
   origin t it (re)fits models on data up to the close of t only, and records
   every model's forecast for sessions t+1 and t+2. Nothing after t is used.
2. `meta_combine` turns those raw forecasts into the final forecast, again
   using only information available at t:
     • direction: each model is weighted by its trailing out-of-sample
       information coefficient (correlation of forecast with outcome).
       Models with no demonstrated skill get zero weight. The combination is
       then recalibrated by a trailing regression, so its size reflects what
       it has actually been able to predict, capped at ±0.35σ.
     • volatility: GARCH, HAR and VIX-implied forecasts are blended by inverse
       trailing QLIKE loss, then rescaled so trailing standardised errors have
       unit variance — separately for sessions that follow a normal overnight,
       a weekend / one-day holiday, or a longer break (more news piles up over
       a long break, so the next session moves more than daily models expect).
     • distribution: quantiles come from the empirical distribution of
       trailing out-of-sample standardised errors (conformal-style), which
       keeps fat tails and skew and calibrates interval coverage.
3. `live_forecast` runs the same machinery up to the latest close and returns
   the forecast for the next two sessions — the identical code path that the
   backtest evaluates.

Three forecast modes:
  eod       made after the close of t, for the close of t+1 (and t+2)
  pre_open  made before the open of t+1, adding overnight global cues
            (S&P 500, Nasdaq, USD/INR, Brent) and the Nikkei 225 / Hang Seng
            opening gaps of that morning, all known by 09:15 IST
  live      during session t+1: conditions on today's open, high, low and the
            current price (not backtestable on daily data; derived from eod)
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .data import ASIA_OPEN_CUES, asia_open_gap
from .models import DIRECTION_MODELS, FittedModels, ModelSuite, _align_before, build_frame, clip_cues

PRED_KEYS = DIRECTION_MODELS + ["global_cues", "gap", "sig_garch", "sig_garch2", "sig_har", "sig_vix",
                                "sig_vix_raw", "markov_2", "hmm_2", "kalman_t", "sig_rough", "sig_rgarch"]
QS = np.array([0.05, 0.10, 0.16, 0.25, 0.50, 0.75, 0.84, 0.90, 0.95])
QNAMES = ["q05", "q10", "q16", "q25", "q50", "q75", "q84", "q90", "q95"]


@dataclass
class MetaConfig:
    ic_window: int = 250
    calib_window: int = 500
    pool_window: int = 750
    min_history: int = 120
    max_abs_z: float = 0.35
    vol_window: int = 250
    # volatility forecasts blended by inverse trailing QLIKE; each name reads column sig_<name>.
    # "rough" (RFSV, quant/rough_vol.py) and "rgarch" (Realized GARCH, quant/realized_garch.py) are
    # recorded but left out by default: see backtest/experiments/rough-vol.md and realized-garch.md.
    vol_candidates: tuple = ("garch", "har", "vix")
    break_window: int = 1500      # trailing sessions used for the break-length volatility multipliers
    break_shrink: float = 30.0    # pseudo-observations pulling each break multiplier toward the overall one
    # experimental options, off by default (scripts/meta_experiments.py; both were tested and not adopted)
    aci_gamma: float = 0.0        # adaptive conformal step (Gibbs & Candès 2021); 0 = plain residual-pool quantiles
    weight_shrink: float = 0.0    # 0 = trailing-IC weights, 1 = equal weights across the combined models
    exclude_models: tuple = ()    # direction models left out of the combination (still reported)


def break_bucket(cal_days) -> np.ndarray:
    """0 = next session follows a normal overnight (≤1 calendar day), 1 = a weekend or one-day
    holiday (2–3 days), 2 = a longer break (≥4 days). Unknown gaps count as normal."""
    d = np.asarray(cal_days, dtype=float)
    return np.where(d >= 4, 2, np.where(d >= 2, 1, 0))


@dataclass
class WalkForwardResult:
    records: pd.DataFrame
    fitted: FittedModels
    frame: pd.DataFrame
    indicators: pd.DataFrame
    meta_state: dict = field(default_factory=dict)


def run_walk_forward(F: pd.DataFrame, start: int, end: int, suite: ModelSuite, refit_every: int = 20,
                     progress=None, extra_last: dict | None = None) -> tuple[pd.DataFrame, FittedModels]:
    rows = []
    fm: FittedModels | None = None
    n = len(F)
    for t in range(start, end + 1):
        if fm is None or t - fm.end >= refit_every:
            fm = suite.fit(F, t)
        p = suite.predict(F, t, fm)
        if t == end and extra_last:
            p.update(extra_last(fm))
        rec = {"pos": t, "date": F.index[t], "close0": F["close"].iat[t]}
        for k in PRED_KEYS:
            rec[k] = float(p.get(k, np.nan)) if np.isscalar(p.get(k, np.nan)) else np.nan
        rec["markov_state"] = p.get("markov_state")
        for j, v in enumerate(np.atleast_1d(p.get("hmm_probs", []))):
            rec[f"hmm_p{j}"] = float(v)
        if t + 1 < n:
            rec.update(r1=F["r"].iat[t + 1], gap1=F["gap"].iat[t + 1], open1=F["open"].iat[t + 1],
                       high1=F["high"].iat[t + 1], low1=F["low"].iat[t + 1], close1=F["close"].iat[t + 1],
                       date1=F.index[t + 1])
        if t + 2 < n:
            rec.update(r2=F["r"].iat[t + 2], close2=F["close"].iat[t + 2], date2=F.index[t + 2])
        rows.append(rec)
        if progress and (t - start) % 100 == 0:
            progress(t - start, end - start + 1)
    R = pd.DataFrame(rows)
    for c in ("r1", "r2", "gap1", "open1", "high1", "low1", "close1", "close2"):
        if c not in R.columns:
            R[c] = np.nan
    return R, fm


def _qlike(sig: np.ndarray, r: np.ndarray) -> float:
    h = sig ** 2
    r2 = np.maximum(r ** 2, 1e-10)
    ok = np.isfinite(h) & np.isfinite(r2) & (h > 0)
    if ok.sum() < 30:
        return np.nan
    return float(np.mean(r2[ok] / h[ok] - np.log(r2[ok] / h[ok]) - 1))


def _ols1(x: np.ndarray, y: np.ndarray):
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < 30 or np.std(x) < 1e-9:
        return (float(np.mean(y)) if len(y) else 0.0), 0.0, 0.0
    b = np.cov(x, y, bias=True)[0, 1] / np.var(x)
    a = y.mean() - b * x.mean()
    resid = y - a - b * x
    se_b = np.sqrt(resid.var() / (len(x) * np.var(x)))
    return float(a), float(b), float(b / se_b) if se_b > 0 else 0.0


def meta_combine(R: pd.DataFrame, cfg: MetaConfig | None = None) -> tuple[pd.DataFrame, dict]:
    """Causal meta-layer. Row i only uses realised outcomes of rows j ≤ i-1 (1-step) / j ≤ i-2 (2-step)."""
    cfg = cfg or MetaConfig()
    R = R.copy().reset_index(drop=True)
    n = len(R)
    P = R[DIRECTION_MODELS].to_numpy(dtype=float)
    P = np.where(np.isfinite(P), P, 0.0)
    r1 = R["r1"].to_numpy(dtype=float)
    r2 = R["r2"].to_numpy(dtype=float)
    sg = R["sig_garch"].to_numpy(dtype=float)
    sg2 = R["sig_garch2"].to_numpy(dtype=float)
    sh = R["sig_har"].to_numpy(dtype=float)
    sv = R["sig_vix"].to_numpy(dtype=float)
    vol_cols = {"garch": sg, "har": sh, "vix": sv}
    for k in cfg.vol_candidates:
        if k not in vol_cols:
            vol_cols[k] = (R[f"sig_{k}"].to_numpy(dtype=float) if f"sig_{k}" in R
                           else np.full(n, np.nan))
    gpred = R["global_cues"].to_numpy(dtype=float)
    cal_days = ((pd.to_datetime(R["date1"]) - pd.to_datetime(R["date"])).dt.days.to_numpy(dtype=float)
                if "date1" in R else np.full(n, np.nan))
    bkt = break_bucket(cal_days)
    y1 = r1 / sg                                   # realised standardised next-session return
    y2 = r2 / sg2

    W = np.zeros((n, len(DIRECTION_MODELS)))
    IC = np.full((n, len(DIRECTION_MODELS)), np.nan)
    comb = np.zeros(n)
    out = {k: np.full(n, np.nan) for k in ("z1", "z2", "zpre", "sigma1", "sigma2", "sigma_pre", "mu1", "mu2",
                                         "mu_pre", "p_up1", "p_up2", "p_up_pre", "p_up_cum2", "b1", "a1",
                                         "kappa1", "kappa_break", "w_garch", "w_har", "w_vix", "sigma_raw")}
    for k in cfg.vol_candidates:
        out.setdefault(f"w_{k}", np.full(n, np.nan))
    e1_hist = np.full(n, np.nan)
    eraw2 = np.full(n, np.nan)          # squared raw standardised errors, for the break multipliers
    e2_hist = np.full(n, np.nan)
    ec_hist = np.full(n, np.nan)
    ep_hist = np.full(n, np.nan)
    qcols = {f"{m}_{q}": np.full(n, np.nan) for m in ("c1", "c2", "pre") for q in QNAMES}
    # adaptive conformal inference: each quantile's level is nudged after every realised session so that the
    # running share of outcomes below it tracks its nominal level (levels used by row i depend on rows < i only)
    lvl1, lvlp = QS.astype(float).copy(), QS.astype(float).copy()

    use_model = np.array([0.0 if m in cfg.exclude_models else 1.0 for m in DIRECTION_MODELS])
    for i in range(n):
        lo = max(0, i - cfg.ic_window)
        known1 = slice(lo, i)               # rows j ≤ i-1 have realised r1
        # ── direction weights from trailing information coefficients ──
        yk = y1[known1]
        if np.isfinite(yk).sum() >= cfg.min_history:
            for m in range(P.shape[1]):
                x = P[known1, m]
                ok = np.isfinite(yk) & np.isfinite(x)
                if ok.sum() >= cfg.min_history and np.std(x[ok]) > 1e-9:
                    IC[i, m] = np.corrcoef(x[ok], yk[ok])[0, 1]
            w = np.where(np.isfinite(IC[i]), np.maximum(IC[i], 0.0), 0.0)
        else:
            w = np.ones(P.shape[1])
        if cfg.weight_shrink > 0:
            wn = w / w.sum() if w.sum() > 0 else np.full(len(w), 1.0 / len(w))
            w = cfg.weight_shrink / len(w) + (1 - cfg.weight_shrink) * wn
        w = w * use_model
        W[i] = w
        comb[i] = (w @ P[i]) / w.sum() if w.sum() > 0 else 0.0

        # ── calibrate the combination's size (1-step) ──
        lo_c = max(0, i - cfg.calib_window)
        if i - lo_c >= cfg.min_history:
            a, b, tb = _ols1(comb[lo_c:i], y1[lo_c:i])
            b = float(np.clip(b, 0.0, 1.0))
            ym = y1[lo_c:i]
            ym = ym[np.isfinite(ym)]
            t_a = ym.mean() / (ym.std() / np.sqrt(len(ym))) if len(ym) > 30 and ym.std() > 0 else 0.0
            a = a * (t_a ** 2 / (t_a ** 2 + 4.0))      # shrink the drift unless it is well established
        else:
            a, b = 0.0, 0.3
        z1 = float(np.clip(a + b * comb[i], -cfg.max_abs_z, cfg.max_abs_z))
        out["a1"][i], out["b1"][i], out["z1"][i] = a, b, z1

        # ── 2-step: calibrate how much of today's signal survives to t+2 ──
        lo2 = max(0, i - 1 - cfg.calib_window)
        if i - 1 - lo2 >= cfg.min_history:
            a2, b2, _ = _ols1(comb[lo2:i - 1], y2[lo2:i - 1])
            b2 = float(np.clip(b2, 0.0, 1.0))
            a2 *= 0.5
        else:
            a2, b2 = 0.0, 0.0
        z2 = float(np.clip(a2 + b2 * comb[i], -cfg.max_abs_z, cfg.max_abs_z))
        out["z2"][i] = z2

        # ── pre-open: add overnight global cues ──
        if np.isfinite(gpred[i]) and i - lo_c >= cfg.min_history:
            X = np.column_stack([comb[lo_c:i], gpred[lo_c:i]])
            yy = y1[lo_c:i]
            ok = np.all(np.isfinite(X), axis=1) & np.isfinite(yy)
            if ok.sum() >= cfg.min_history:
                A = np.column_stack([np.ones(ok.sum()), X[ok]])
                coef, *_ = np.linalg.lstsq(A, yy[ok], rcond=None)
                coef[1:] = np.clip(coef[1:], 0.0, 1.5)
                coef[0] *= 0.5
                zpre = coef[0] + coef[1] * comb[i] + coef[2] * gpred[i]
            else:
                zpre = z1 + gpred[i]
            out["zpre"][i] = float(np.clip(zpre, -3.0, 3.0))

        # ── volatility blend (inverse trailing QLIKE) & calibration ──
        lo_v = max(0, i - cfg.vol_window)
        cands = {k: vol_cols[k] for k in cfg.vol_candidates}
        ws = {}
        for name, arr in cands.items():
            if not np.isfinite(arr[i]):
                continue
            ql = _qlike(arr[lo_v:i], r1[lo_v:i])
            ws[name] = 1.0 / ql if np.isfinite(ql) and ql > 0 else 1.0
        tot = sum(ws.values())
        var_b = sum(ws[k] * cands[k][i] ** 2 for k in ws) / tot if tot > 0 else sg[i] ** 2
        # two sessions ahead: GARCH has its own 2-step forecast, the others carry their 1-step one
        var_b2 = sum(ws[k] * (sg2[i] if k == "garch" else cands[k][i]) ** 2 for k in ws) / tot if tot > 0 \
            else sg2[i] ** 2
        for k in vol_cols:
            out[f"w_{k}"][i] = ws.get(k, 0.0) / tot if tot > 0 else np.nan
        sb = np.sqrt(var_b)
        out["sigma_raw"][i] = sb
        prev_raw = out["sigma_raw"][lo_c:i]
        mu_prev = out["mu1"][lo_c:i]
        e_raw = (r1[lo_c:i] - mu_prev) / prev_raw
        e_raw = e_raw[np.isfinite(e_raw)]
        kappa = float(np.sqrt(np.mean(e_raw ** 2))) if len(e_raw) >= cfg.min_history else 1.0
        kappa = float(np.clip(kappa, 0.7, 1.4))
        # break-length multiplier: mean squared raw error for this kind of break relative to all sessions,
        # shrunk toward 1 when that kind of break is rare in the trailing window (QLIKE-optimal scaling)
        lo_b = max(0, i - cfg.break_window)
        eb = eraw2[lo_b:i]
        okb = np.isfinite(eb)
        kb = 1.0
        if okb.sum() >= cfg.min_history:
            v_all = float(np.mean(eb[okb]))
            sel = okb & (bkt[lo_b:i] == bkt[i])
            nb = int(sel.sum())
            v_b = float(np.mean(eb[sel])) if nb else v_all
            if v_all > 0:
                kb = float(np.sqrt(np.clip((nb * v_b + cfg.break_shrink * v_all) / (nb + cfg.break_shrink) / v_all,
                                           0.5, 3.0)))
        s1 = kappa * kb * sb
        s2 = kappa * np.sqrt(var_b2)
        out["kappa1"][i], out["kappa_break"][i], out["sigma1"][i], out["sigma2"][i] = kappa, kb, s1, s2
        out["mu1"][i] = z1 * s1
        out["mu2"][i] = z2 * s2

        # residual pools from rows whose outcomes are known
        lp = max(0, i - cfg.pool_window)
        e1 = e1_hist[lp:i]
        e1 = e1[np.isfinite(e1)]
        pool1 = e1 if len(e1) >= cfg.min_history else None
        if pool1 is not None:
            pool1 = pool1 - pool1.mean()
            pool1 = pool1 / pool1.std()
        q1 = np.quantile(pool1, _aci_levels(lvl1)) if pool1 is not None else _tq(QS)
        for q, v in zip(QNAMES, q1):
            qcols[f"c1_{q}"][i] = out["mu1"][i] + s1 * v
        out["p_up1"][i] = float((pool1 > -z1).mean()) if pool1 is not None else float(_tcdf(z1))
        out["p_up2"][i] = float((pool1 > -z2).mean()) if pool1 is not None else float(_tcdf(z2))

        # cumulative two-session return
        sc = np.sqrt(s1 ** 2 + s2 ** 2)
        mc = out["mu1"][i] + out["mu2"][i]
        ec = ec_hist[max(0, i - 1 - cfg.pool_window):i - 1]
        ec = ec[np.isfinite(ec)]
        poolc = (ec - ec.mean()) / ec.std() if len(ec) >= cfg.min_history else None
        qc = np.quantile(poolc, QS) if poolc is not None else _tq(QS)
        for q, v in zip(QNAMES, qc):
            qcols[f"c2_{q}"][i] = mc + sc * v
        out["p_up_cum2"][i] = float((poolc > -mc / sc).mean()) if poolc is not None else float(_tcdf(mc / sc))

        # pre-open distribution
        if np.isfinite(out["zpre"][i]):
            ep = ep_hist[lp:i]
            ep = ep[np.isfinite(ep)]
            kp = float(np.sqrt(np.mean(ep ** 2))) if len(ep) >= cfg.min_history else 1.0
            sp = s1 * float(np.clip(kp, 0.5, 1.2))
            mp = out["zpre"][i] * s1
            out["sigma_pre"][i], out["mu_pre"][i] = sp, mp
            poolp = (ep - ep.mean()) / ep.std() if len(ep) >= cfg.min_history else None
            qp = np.quantile(poolp, _aci_levels(lvlp)) if poolp is not None else _tq(QS)
            for q, v in zip(QNAMES, qp):
                qcols[f"pre_{q}"][i] = mp + sp * v
            out["p_up_pre"][i] = float((poolp > -mp / sp).mean()) if poolp is not None else float(_tcdf(mp / sp))

        # record this row's standardised errors (used only by later rows)
        if np.isfinite(r1[i]) and cfg.aci_gamma > 0:
            if pool1 is not None:
                below = np.array([r1[i] < qcols[f"c1_{q}"][i] for q in QNAMES], dtype=float)
                lvl1 = lvl1 + cfg.aci_gamma * (QS - below)
            if np.isfinite(out["mu_pre"][i]) and np.isfinite(qcols["pre_q50"][i]):
                below = np.array([r1[i] < qcols[f"pre_{q}"][i] for q in QNAMES], dtype=float)
                lvlp = lvlp + cfg.aci_gamma * (QS - below)
        if np.isfinite(r1[i]):
            e1_hist[i] = (r1[i] - out["mu1"][i]) / s1
            eraw2[i] = ((r1[i] - out["mu1"][i]) / sb) ** 2
            if np.isfinite(out["mu_pre"][i]):
                ep_hist[i] = (r1[i] - out["mu_pre"][i]) / s1
        if np.isfinite(r2[i]) and np.isfinite(r1[i]):
            e2_hist[i] = (r2[i] - out["mu2"][i]) / s2
            ec_hist[i] = (r1[i] + r2[i] - mc) / sc

    for k, v in out.items():
        R[k] = v
    for k, v in qcols.items():
        R[k] = v
    R["comb"] = comb
    for m_i, m in enumerate(DIRECTION_MODELS):
        R[f"w_{m}"] = W[:, m_i]
        R[f"ic_{m}"] = IC[:, m_i]
    last_pool = e1_hist[max(0, n - cfg.pool_window):]
    state = {"pool1": last_pool[np.isfinite(last_pool)],
             "pool_pre": ep_hist[np.isfinite(ep_hist)][-cfg.pool_window:]}
    return R, state


def _aci_levels(lvl: np.ndarray) -> np.ndarray:
    """Adaptive levels clipped inside (0, 1) and kept in order, so the quantiles never cross."""
    return np.maximum.accumulate(np.clip(lvl, 0.002, 0.998))


def _tq(qs, nu: float = 5.0):
    from scipy.stats import t as tdist
    return tdist.ppf(qs, nu) / np.sqrt(nu / (nu - 2))


def _tcdf(z, nu: float = 5.0):
    from scipy.stats import t as tdist
    return tdist.cdf(z * np.sqrt(nu / (nu - 2)), nu)


# ── Live forecasting ────────────────────────────────────────────────────────

def next_session_cues(md, origin_date: pd.Timestamp, next_date: pd.Timestamp) -> dict:
    """Global-cue features for the upcoming session (moves since the origin session's open window)."""
    vals = {}
    for name, col in (("sp500", "g_sp"), ("nasdaq", "g_nq"), ("usdinr", "g_fx"), ("brent", "g_oil")):
        s = md.globals.get(name)
        if s is None or len(s.dropna()) < 50:
            vals[col] = np.nan
            continue
        lvl = _align_before(np.log(s), pd.DatetimeIndex([origin_date, next_date]))
        vals[col] = float(np.clip(lvl.iloc[1] - lvl.iloc[0], -0.15, 0.15))
    nd = pd.Timestamp(next_date).normalize()
    for name, col in ASIA_OPEN_CUES.items():
        o, c = md.global_opens.get(name), md.globals.get(name)
        g = asia_open_gap(o, c) if (o is not None and c is not None) else pd.Series(dtype=float)
        vals[col] = float(g.loc[nd]) if nd in g.index else np.nan   # only that morning's print counts
    return vals


# Sessions the live analysis walks forward over. 1,000 lets the conformal pool (pool_window = 750) and the
# EVT tail fit see as many past errors as the backtest validated; at 600 both were truncated, and the EVT
# upside 1% level over-breached (backtest/overfitting/NEW_ENGINES_AUDIT.md, section 2).
LIVE_HISTORY = 1000


def live_forecast(md, history: int = LIVE_HISTORY, refit_every: int = 40, seed: int = 0, n_markov: int = 5,
                  n_hmm: int = 3, next_date=None, use_cues: bool = False, meta_cfg: MetaConfig | None = None,
                  progress=None) -> WalkForwardResult:
    """Walk forward over the last `history` sessions, then forecast from the latest close."""
    F, ind = build_frame(md)
    T = len(F) - 1
    start = max(300, T - history)
    suite = ModelSuite(n_markov=n_markov, n_hmm=n_hmm, seed=seed)
    extra = None
    if use_cues and next_date is not None:
        cues = next_session_cues(md, F.index[T], pd.Timestamp(next_date))

        def extra(fm: FittedModels) -> dict:
            cols = fm.global_cues.get("cols") or []
            if not cols or "coef" not in fm.global_cues:
                return {}
            x = np.array([cues.get(c, np.nan) for c in cols])
            if not np.any(np.isfinite(x)):
                return {}
            x = clip_cues(fm.global_cues, x) / 0.01
            return {"global_cues": float(fm.global_cues["coef"][0] + fm.global_cues["coef"][1:] @ x),
                    "gap": float(fm.gap["coef"][0] + fm.gap["coef"][1:] @ x), "cues": cues}

    R, fm = run_walk_forward(F, start, T, suite, refit_every=refit_every, progress=progress, extra_last=extra)
    if next_date is not None:           # the forecast row's target session is known from the calendar
        R.loc[R.index[-1], "date1"] = pd.Timestamp(next_date)
    R, state = meta_combine(R, meta_cfg)
    state["cues"] = next_session_cues(md, F.index[T], pd.Timestamp(next_date)) if (use_cues and next_date is not None) else None
    return WalkForwardResult(records=R, fitted=fm, frame=F, indicators=ind, meta_state=state)

"""
Forecasting models and the feature frame they share.

Every model exposes `fit(F, end)` (use rows ≤ end only) and
`predict(F, t)` (use rows ≤ t only), returning the expected next-session
return in *volatility units* (z = E[r] / σ). Working in σ-units makes models
comparable and lets the meta-layer weight them by measured skill.

Directional models
  markov          5-state Markov chain on GARCH-standardised returns
  hmm             3-state Gaussian hidden Markov model (regimes)
  garch_mean      constant mean of the GJR-GARCH-t model (drift only)
  kalman          local-linear-trend Kalman filter on log price (trend slope)
  ar              AR(p) on standardised returns, p chosen by BIC
  logistic        ridge logistic regression on 12 technical/vol features
  technical       composite technical score, regression-calibrated
  mean_reversion  distance from 20-day mean in ATRs, regression-calibrated
Pre-open models (use overnight global cues: S&P 500, Nasdaq, USD/INR, Brent, and the
same-morning opening gaps of the Nikkei 225 and Hang Seng, printed before 09:15 IST)
  global_cues     regression of the close-to-close move on overnight cues
  gap             regression of the opening gap on overnight cues
Volatility models
  GJR-GARCH(1,1)-t, HAR-RV-IV (HAR with India VIX implied variance), India VIX × VRP ratio
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm

from .data import ASIA_OPEN_CUES, MarketData, asia_open_gap
from .quant.markov import GaussianHMM, ReturnMarkovChain
from .quant import rough_vol
from .quant.realized_garch import RealizedGarch, filter_log_h, fit_realized_garch
from .quant.volatility import (GarchResult, daily_variance_proxy, fit_gjr_garch,
                               garch_conditional_vol)
from .technical import compute_indicators, composite_series

TD = 252

DIRECTION_MODELS = ["markov", "hmm", "garch_mean", "kalman", "ar", "logistic", "technical", "mean_reversion"]
MODEL_LABELS = {
    "markov": "Markov chain (5-state)",
    "hmm": "Hidden Markov regimes (3-state)",
    "garch_mean": "GJR-GARCH-t drift",
    "kalman": "Kalman trend filter",
    "ar": "AR(p) autoregression",
    "logistic": "Ridge logistic classifier",
    "technical": "Technical composite (calibrated)",
    "mean_reversion": "Mean reversion (calibrated)",
    "global_cues": "Overnight global cues",
    "gap": "Opening-gap model",
}
LOGIT_FEATURES = ["z", "r5n", "r20n", "rsi_c", "dist20", "pctb", "volratio", "vix_chg", "vix_z", "tech", "gapz", "intraz"]
GLOBAL_FEATURES = ["g_sp", "g_nq", "g_fx", "g_oil", "a_nk", "a_hs", "a_ks"]


# ── Feature frame ───────────────────────────────────────────────────────────

def _align_before(series: pd.Series, dates: pd.DatetimeIndex) -> pd.Series:
    """Value of `series` at the last date strictly before each date in `dates`."""
    s = series.dropna()
    if s.empty:
        return pd.Series(np.nan, index=dates)
    pos = np.searchsorted(s.index.values, dates.values, side="left") - 1
    vals = np.where(pos >= 0, s.values[np.clip(pos, 0, None)], np.nan)
    return pd.Series(vals, index=dates)


def build_frame(md: MarketData) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = md.nifty
    ind = compute_indicators(df)
    lc = np.log(df["Close"])
    F = pd.DataFrame(index=df.index)
    F["close"], F["open"], F["high"], F["low"] = df["Close"], df["Open"], df["High"], df["Low"]
    F["r"] = lc.diff()
    F["gap"] = np.log(df["Open"]) - lc.shift(1)
    F["intraday"] = np.log(df["Close"] / df["Open"])
    F["up_move"] = np.log(df["High"] / df["Open"])
    F["down_move"] = np.log(df["Low"] / df["Open"])
    F["rv"] = daily_variance_proxy(df)
    if md.vix is not None and len(md.vix.dropna()) > 50:
        F["vix"] = md.vix.reindex(df.index).ffill()
    else:
        F["vix"] = np.nan
    F["tech"] = composite_series(ind, md.vix)
    F["dist20"] = ((df["Close"] - ind["SMA_20"]) / ind["ATR"]).clip(-6, 6)
    F["rsi_c"] = (ind["RSI"] - 50) / 50
    F["pctb"] = (ind["BB_pctb"] - 0.5).clip(-1.5, 1.5)
    F["r5"] = lc.diff(5)
    F["r20"] = lc.diff(20)
    r = F["r"]
    F["volratio"] = np.log(r.rolling(10).std() / r.rolling(60).std())
    F["vix_chg"] = np.log(F["vix"]).diff()
    F["vix_z"] = (F["vix"] - F["vix"].rolling(252, min_periods=60).mean()) / F["vix"].rolling(252, min_periods=60).std()
    for name, col in (("sp500", "g_sp"), ("nasdaq", "g_nq"), ("usdinr", "g_fx"), ("brent", "g_oil")):
        s = md.globals.get(name)
        if s is not None and len(s.dropna()) > 50:
            lvl = _align_before(np.log(s), df.index)
            F[col] = (lvl - lvl.shift(1)).clip(-0.15, 0.15)
        else:
            F[col] = np.nan
    # Asian opening gaps on the NSE session's own date (exact date match, never forward-filled:
    # a stale value from an earlier day would be information the market had already priced).
    for name, col in ASIA_OPEN_CUES.items():
        o, c = md.global_opens.get(name), md.globals.get(name)
        if o is not None and c is not None and len(o.dropna()) > 50:
            F[col] = asia_open_gap(o, c).reindex(df.index)
        else:
            F[col] = np.nan
    return F, ind


def add_garch_columns(F: pd.DataFrame, g: GarchResult) -> None:
    r = F["r"].fillna(0.0).to_numpy()
    sig = garch_conditional_vol(g, r)
    F["sig_g"] = sig
    F["z"] = F["r"] / F["sig_g"]
    s = F["sig_g"]
    F["r5n"] = F["r5"] / (s * np.sqrt(5))
    F["r20n"] = F["r20"] / (s * np.sqrt(20))
    F["gapz"] = F["gap"] / s
    F["intraz"] = F["intraday"] / s


# ── Small numerical helpers ─────────────────────────────────────────────────

def ridge_ols(X: np.ndarray, y: np.ndarray, lam: float = 1.0):
    """OLS with intercept and an L2 penalty on slopes. Returns coef, t-stats, resid sd."""
    ok = np.isfinite(y) & np.all(np.isfinite(X), axis=1)
    X, y = X[ok], y[ok]
    n, k = X.shape
    A = np.column_stack([np.ones(n), X])
    pen = np.eye(k + 1) * lam
    pen[0, 0] = 0.0
    G = A.T @ A + pen
    coef = np.linalg.solve(G, A.T @ y)
    resid = y - A @ coef
    s2 = resid @ resid / max(n - k - 1, 1)
    cov = s2 * np.linalg.inv(G)
    tstat = coef / np.sqrt(np.maximum(np.diag(cov), 1e-18))
    return coef, tstat, float(np.sqrt(s2)), n


def shrink(t: float, c: float = 4.0) -> float:
    """James-Stein-style shrinkage factor from a t-statistic: t²/(t²+c)."""
    return float(t * t / (t * t + c)) if np.isfinite(t) else 0.0


def fit_logistic(X: np.ndarray, y: np.ndarray, lam: float = 5.0, iters: int = 30) -> np.ndarray:
    n, k = X.shape
    A = np.column_stack([np.ones(n), X])
    w = np.zeros(k + 1)
    w[0] = np.log(max(y.mean(), 1e-3) / max(1 - y.mean(), 1e-3))
    pen = np.full(k + 1, lam)
    pen[0] = 0.0
    for _ in range(iters):
        p = 1 / (1 + np.exp(-np.clip(A @ w, -30, 30)))
        g = A.T @ (p - y) + pen * w
        H = (A * (p * (1 - p))[:, None]).T @ A + np.diag(pen)
        step = np.linalg.solve(H, g)
        w -= step
        if np.max(np.abs(step)) < 1e-8:
            break
    return w


def _kalman_llt(y: np.ndarray, ql: float, qs: float, ro: float):
    """Local linear trend Kalman filter. Returns (loglik, level, slope, var_slope)."""
    lv, sl = float(y[0]), 0.0
    p00, p01, p11 = ro + 1e-4, 0.0, 1e-6
    ll = 0.0
    for t in range(1, len(y)):
        lv, sl = lv + sl, sl
        p00, p01, p11 = p00 + 2 * p01 + p11 + ql, p01 + p11, p11 + qs
        v = y[t] - lv
        S = p00 + ro
        k0, k1 = p00 / S, p01 / S
        lv += k0 * v
        sl += k1 * v
        p00, p01, p11 = (1 - k0) * p00, (1 - k0) * p01, p11 - k1 * p01
        ll += -0.5 * (np.log(2 * np.pi * S) + v * v / S)
    return ll, lv, sl, p11


# ── Fitted model bundle ─────────────────────────────────────────────────────

@dataclass
class FittedModels:
    end: int
    garch: GarchResult
    markov: ReturnMarkovChain
    hmm: GaussianHMM
    kalman_params: tuple
    ar: dict
    logistic: dict
    technical: dict
    mean_rev: dict
    global_cues: dict
    gap: dict
    har: dict
    vrp: float
    gap_share: float
    rough: dict | None = None
    rgarch: RealizedGarch | None = None


def clip_cues(gc: dict, x) -> np.ndarray:
    """Overnight cue vector ready for the cue/gap regressions: NaN → 0, then the fit window's winsorising
    bounds when the suite was fitted with cue_clip > 0."""
    x = np.asarray(x, dtype=float)
    x = np.where(np.isfinite(x), x, 0.0)
    if "clip_lo" in gc:
        x = np.clip(x, gc["clip_lo"], gc["clip_hi"])
    return x


class ModelSuite:
    def __init__(self, n_markov: int = 5, n_hmm: int = 3, seed: int = 0, har_leverage: bool = False,
                 cue_clip: float = 0.01):
        self.n_markov = n_markov
        # winsorise each overnight cue at its (cue_clip, 1 − cue_clip) quantiles of the fit window, in fitting
        # and prediction; 0 = off. Keeps a crash-night S&P move from producing a ±10% gap forecast
        # (backtest/experiments/robust-gap.md).
        self.cue_clip = cue_clip
        self.har_leverage = har_leverage
        self.n_hmm = n_hmm
        self.seed = seed
        self._prev: FittedModels | None = None

    # ── fitting (rows ≤ end) ─────────────────────────────────────────────
    def fit(self, F: pd.DataFrame, end: int) -> FittedModels:
        prev = self._prev
        r_all = F["r"].fillna(0.0).to_numpy()
        lo = max(1, end - 2500)
        garch = fit_gjr_garch(r_all[lo:end + 1], start=prev.garch if prev else None)
        add_garch_columns(F, garch)
        z = F["z"].to_numpy()

        mk = ReturnMarkovChain(self.n_markov).fit(z[max(1, end - 1500):end + 1])

        hmm = GaussianHMM(self.n_hmm, n_init=3 if prev is None else 1, seed=self.seed)
        r_h = r_all[max(1, end - 1250):end + 1]
        hmm.fit(r_h, warm_start=prev.hmm.params if prev is not None else None)

        y = np.log(F["close"].to_numpy())
        seg = y[max(0, end - 500):end + 1]
        if prev is None:
            v = np.var(np.diff(seg))

            def nll(p):
                return -_kalman_llt(seg, *np.exp(p))[0]

            res = minimize(nll, np.log([0.5 * v, 1e-3 * v, 0.5 * v]), method="Nelder-Mead",
                           options={"maxiter": 400, "xatol": 1e-3, "fatol": 1e-3})
            kal = tuple(np.exp(res.x))
        else:
            kal = prev.kalman_params

        win = slice(max(1, end - 1500), end)          # origins whose next-day target is known
        tgt = np.roll(z, -1)                          # z_{t+1} aligned to origin t
        zt = z[win]
        best = None
        for p in range(1, 6):
            X = np.column_stack([np.roll(z, k)[win] for k in range(p)])
            coef, tstat, sd, n = ridge_ols(X, tgt[win], lam=0.0)
            bic = n * np.log(sd ** 2) + (p + 1) * np.log(n)
            if best is None or bic < best["bic"]:
                best = {"p": p, "coef": coef, "t": tstat, "bic": bic}
        ar = best

        # features with no history in this window (e.g. the VIX features when India VIX is unavailable)
        # are left out instead of emptying the training set
        lcols = [c for c in LOGIT_FEATURES if F[c].iloc[win].notna().mean() > 0.8]
        Xl = F[lcols].to_numpy()[win]
        yl = (np.roll(F["r"].to_numpy(), -1)[win] > 0).astype(float)
        ok = np.all(np.isfinite(Xl), axis=1) & np.isfinite(np.roll(F["r"].to_numpy(), -1)[win])
        mu_, sd_ = Xl[ok].mean(0), Xl[ok].std(0) + 1e-9
        w = fit_logistic((Xl[ok] - mu_) / sd_, yl[ok], lam=20.0)
        logistic = {"w": w, "mu": mu_, "sd": sd_, "cols": lcols}

        def calibrated(col):
            x = F[col].to_numpy()[win][:, None]
            coef, tstat, _, _ = ridge_ols(x, tgt[win], lam=0.0)
            return {"a": coef[0], "b": coef[1], "t": tstat[1], "k": shrink(tstat[1])}

        technical = calibrated("tech")
        mean_rev = calibrated("dist20")

        gcols = [c for c in GLOBAL_FEATURES if F[c].notna().sum() > 300]
        global_cues = {"cols": gcols}
        gap = {"cols": gcols}
        if gcols:
            # target on date x uses cues known before the open of x: rows x ≤ end
            wg = slice(max(1, end - 1500), end + 1)
            Xg = F[gcols].to_numpy()[wg]
            Xg = np.where(np.isfinite(Xg), Xg, 0.0)
            if self.cue_clip > 0:
                lo_c, hi_c = np.quantile(Xg, self.cue_clip, axis=0), np.quantile(Xg, 1 - self.cue_clip, axis=0)
                Xg = np.clip(Xg, lo_c, hi_c)
                global_cues.update({"clip_lo": lo_c, "clip_hi": hi_c})
            cz, ct, csd, _ = ridge_ols(Xg / 0.01, z[wg], lam=5.0)
            gz, gt, gsd, _ = ridge_ols(Xg / 0.01, (F["gap"] / F["sig_g"]).to_numpy()[wg], lam=5.0)
            global_cues.update({"coef": cz, "t": ct, "resid_sd": csd})
            gap.update({"coef": gz, "t": gt, "resid_sd": gsd})

        har = self._fit_har(F, end, leverage=self.har_leverage)
        vrp = self._vrp(F, end)
        rough = self._fit_rough(F, end)
        rgarch = self._fit_rgarch(F, end, prev.rgarch if prev else None)
        g2 = (F["gap"] ** 2).to_numpy()[max(1, end - 500):end + 1]
        r2 = (F["r"] ** 2).to_numpy()[max(1, end - 500):end + 1]
        gap_share = float(np.clip(np.nansum(g2) / max(np.nansum(r2), 1e-12), 0.05, 0.8))

        fm = FittedModels(end=end, garch=garch, markov=mk, hmm=hmm, kalman_params=kal, ar=ar,
                          logistic=logistic, technical=technical, mean_rev=mean_rev,
                          global_cues=global_cues, gap=gap, har=har, vrp=vrp, gap_share=gap_share,
                          rough=rough, rgarch=rgarch)
        self._prev = fm
        return fm

    @staticmethod
    def _leverage_terms(r: pd.Series) -> list[pd.Series]:
        """Negative parts of the daily, weekly and monthly average return (Corsi & Renò 2012): falls raise
        next-day volatility more than rises of the same size."""
        return [r.clip(upper=0), r.rolling(5).mean().clip(upper=0), r.rolling(22).mean().clip(upper=0)]

    @classmethod
    def _har_design(cls, F: pd.DataFrame, with_iv: bool, leverage: bool = False) -> np.ndarray:
        rv = F["rv"].clip(lower=1e-10)
        cols = [np.log(rv), np.log(rv.rolling(5).mean()), np.log(rv.rolling(22).mean())]
        if with_iv:  # implied daily variance from India VIX, known at the close of t
            cols.append(np.log((F["vix"] / 100) ** 2 / TD))
        if leverage:
            cols += cls._leverage_terms(F["r"])
        return pd.concat(cols, axis=1).to_numpy()

    @classmethod
    def _fit_har(cls, F: pd.DataFrame, end: int, leverage: bool = False) -> dict:
        """HAR-RV in logs; HAR-RV-IV (adds log implied variance from India VIX) when VIX history exists.
        Adding implied variance to HAR is the standard extension (Busch, Christensen & Nielsen 2011).
        With `leverage`, LHAR: the negative parts of past returns as extra regressors (Corsi & Renò 2012)."""
        win = slice(max(30, end - 1500), end)
        y = np.roll(np.log(F["rv"].clip(lower=1e-10)).to_numpy(), -1)
        with_iv = bool(F["vix"].iloc[win].notna().sum() >= 500)
        X = cls._har_design(F, with_iv, leverage)
        coef, tstat, sd, _ = ridge_ols(X[win], y[win], lam=0.0)
        return {"coef": coef, "resid_var": sd ** 2, "with_iv": with_iv, "leverage": leverage, "t": tstat}

    @staticmethod
    def _vrp(F: pd.DataFrame, end: int, h: int = 21) -> float:
        if F["vix"].notna().sum() < 300:
            return float("nan")
        r = F["r"].to_numpy()
        vix = F["vix"].to_numpy() / 100
        ratios = []
        for i in range(max(60, end - 1000), end - h, 5):
            fv = np.nanstd(r[i + 1:i + 1 + h]) * np.sqrt(TD)
            if np.isfinite(vix[i]) and vix[i] > 0:
                ratios.append(fv / vix[i])
        return float(np.clip(np.median(ratios), 0.5, 1.2)) if len(ratios) > 20 else 0.85

    @staticmethod
    def _fit_rough(F: pd.DataFrame, end: int, memory: int = 500) -> dict | None:
        """Rough-volatility (RFSV) forecaster: Hurst exponent from the last ~10 years of log-variance
        increments (noise-corrected), the RFSV power-law forecast of log variance, and a HAR-style
        regression of next-day log variance on it (plus log implied variance when India VIX exists)."""
        lrv = np.log(F["rv"].clip(lower=1e-10)).to_numpy()[:end + 1]
        if end < memory + 300:
            return None
        est = rough_vol.estimate_hurst(0.5 * lrv[max(0, end - 2500):])
        if not np.isfinite(est["H"]):
            return None
        lo = max(0, end - 1500 - memory)
        pred = rough_vol.rfsv_log_forecast(lrv[lo:], est["H"], memory)
        win = slice(max(memory, end - 1500) - lo, end - lo)          # origins whose next-day rv is known
        y = np.roll(lrv[lo:], -1)[win]
        liv = np.log((F["vix"] / 100) ** 2 / TD).to_numpy()[:end + 1][lo:]
        with_iv = bool(np.isfinite(liv[win]).sum() >= 500)
        X = np.column_stack([pred[win]] + ([liv[win]] if with_iv else []))
        coef, tstat, sd, _ = ridge_ols(X, y, lam=0.0)
        return {**est, "coef": coef, "t": tstat, "resid_var": sd ** 2, "with_iv": with_iv, "memory": memory,
                "weights": rough_vol.rfsv_weights(est["H"], memory)}

    @staticmethod
    def _fit_rgarch(F: pd.DataFrame, end: int, start: RealizedGarch | None = None) -> RealizedGarch | None:
        """Realized GARCH (log-linear) on the last ~10 years of returns and the daily range-plus-gap
        realised variance. Warm-started from the previous fit."""
        lo = max(1, end - 2500)
        r = F["r"].to_numpy()[lo:end + 1]
        x = F["rv"].ffill().to_numpy()[lo:end + 1]
        try:
            return fit_realized_garch(r, x, start=start)
        except (ValueError, FloatingPointError, np.linalg.LinAlgError):
            return None

    @staticmethod
    def rgarch_next(F: pd.DataFrame, t: int, fm: FittedModels) -> float:
        m = fm.rgarch
        if m is None or t < fm.end:
            return float("nan")
        x = F["rv"].ffill().to_numpy()
        lh = m.last_log_h if t == fm.end else float(filter_log_h(m, x[fm.end:t], m.last_log_h)[-1])
        if not np.isfinite(x[t]) or x[t] <= 0:
            return float("nan")
        return float(np.sqrt(np.exp(m.omega + m.beta * lh + m.gamma * np.log(x[t]))))

    @staticmethod
    def rough_next(F: pd.DataFrame, t: int, fm: FittedModels) -> float:
        rf = fm.rough
        if not rf:
            return float("nan")
        mem = rf["memory"]
        if t + 1 < mem:
            return float("nan")
        xs = np.log(F["rv"].clip(lower=1e-10)).to_numpy()[t - mem + 1:t + 1][::-1].copy()   # lag 0 first
        if not np.isfinite(xs).any():
            return float("nan")
        for k in range(len(xs) - 2, -1, -1):          # a missing day takes the value of the day before it
            if not np.isfinite(xs[k]):
                xs[k] = xs[k + 1]
        xs = np.where(np.isfinite(xs), xs, np.nanmean(xs))
        x = [1.0, float(rf["weights"] @ xs)]
        if rf["with_iv"]:
            vix = F["vix"].to_numpy()[t]
            if not np.isfinite(vix) or vix <= 0:
                return float("nan")
            x.append(np.log((vix / 100) ** 2 / TD))
        return float(np.sqrt(np.exp(np.array(x) @ rf["coef"] + 0.5 * rf["resid_var"])))

    # ── prediction (rows ≤ t) ────────────────────────────────────────────
    def predict(self, F: pd.DataFrame, t: int, fm: FittedModels) -> dict:
        z = F["z"].to_numpy()
        r = F["r"].to_numpy()
        sig_next = self.garch_next(F, t, fm)
        out: dict = {"sig_garch": sig_next[0], "sig_garch2": sig_next[1]}

        mk = fm.markov.predict(fm.markov.state_of(z[t]))
        mk2 = fm.markov.predict(fm.markov.state_of(z[t]), steps=2)
        out["markov"] = mk["exp_z"]
        out["markov_2"] = mk2["exp_z"]
        out["markov_state"] = mk["label"]

        hp = fm.hmm.predict_next(r[max(1, t - 250):t + 1])
        hp2 = fm.hmm.predict_next(None, steps=2, filtered=hp["filtered"])     # same window: reuse the filter
        out["hmm"] = hp["mean"] / sig_next[0]
        out["hmm_2"] = hp2["mean"] / sig_next[1]
        out["hmm_probs"] = hp["filtered"]

        out["garch_mean"] = (fm.garch.mu / fm.garch.scale) / sig_next[0]

        y = np.log(F["close"].to_numpy()[max(0, t - 250):t + 1])
        _, _, slope, pvar = _kalman_llt(y, *fm.kalman_params)
        out["kalman"] = slope / sig_next[0]
        out["kalman_t"] = slope / np.sqrt(max(pvar, 1e-18))

        p, coef = fm.ar["p"], fm.ar["coef"]
        lags = np.array([z[t - k] for k in range(p)])
        out["ar"] = float(coef[0] + coef[1:] @ np.nan_to_num(lags))

        x = F[fm.logistic["cols"]].to_numpy()[t]
        if np.all(np.isfinite(x)):
            lg = fm.logistic
            pu = 1 / (1 + np.exp(-(lg["w"][0] + lg["w"][1:] @ ((x - lg["mu"]) / lg["sd"]))))
            out["logistic"] = float(norm.ppf(np.clip(pu, 0.01, 0.99)))
        else:
            out["logistic"] = 0.0

        for key, col, prm in (("technical", "tech", fm.technical), ("mean_reversion", "dist20", fm.mean_rev)):
            xv = F[col].to_numpy()[t]
            out[key] = float(prm["a"] + prm["k"] * prm["b"] * xv) if np.isfinite(xv) else float(prm["a"])

        # pre-open models for the session after t use cues observed before that open
        if fm.global_cues.get("cols") and t + 1 < len(F):
            xg = clip_cues(fm.global_cues, F[fm.global_cues["cols"]].to_numpy()[t + 1]) / 0.01
            out["global_cues"] = float(fm.global_cues["coef"][0] + fm.global_cues["coef"][1:] @ xg)
            out["gap"] = float(fm.gap["coef"][0] + fm.gap["coef"][1:] @ xg)
        else:
            out["global_cues"] = np.nan
            out["gap"] = np.nan

        out["sig_har"] = self.har_next(F, t, fm)
        vix = F["vix"].to_numpy()[t]
        out["sig_vix"] = (vix / 100 / np.sqrt(TD) * fm.vrp) if np.isfinite(vix) and np.isfinite(fm.vrp) else np.nan
        out["sig_vix_raw"] = vix / 100 / np.sqrt(TD) if np.isfinite(vix) else np.nan
        out["sig_rough"] = self.rough_next(F, t, fm)
        out["sig_rgarch"] = self.rgarch_next(F, t, fm)
        return out

    @staticmethod
    def garch_next(F: pd.DataFrame, t: int, fm: FittedModels) -> tuple[float, float]:
        g = fm.garch
        sc = g.scale
        s2_t = (F["sig_g"].to_numpy()[t] * sc) ** 2
        e_t = F["r"].to_numpy()[t] * sc - g.mu
        nxt = g.omega + (g.alpha + g.gamma * (e_t < 0)) * e_t ** 2 + g.beta * s2_t
        nxt2 = g.omega + g.persistence * nxt
        return float(np.sqrt(nxt) / sc), float(np.sqrt(nxt2) / sc)

    @staticmethod
    def har_next(F: pd.DataFrame, t: int, fm: FittedModels) -> float:
        rv = F["rv"].clip(lower=1e-10).to_numpy()
        x = [1.0, np.log(rv[t]), np.log(np.nanmean(rv[t - 4:t + 1])), np.log(np.nanmean(rv[t - 21:t + 1]))]
        if fm.har.get("with_iv"):
            vix = F["vix"].to_numpy()[t]
            if not np.isfinite(vix) or vix <= 0:
                return float("nan")          # the blend then falls back to GARCH and VIX
            x.append(np.log((vix / 100) ** 2 / TD))
        if fm.har.get("leverage"):
            r = F["r"].to_numpy()
            x += [min(r[t], 0.0), min(np.mean(r[t - 4:t + 1]), 0.0), min(np.mean(r[t - 21:t + 1]), 0.0)]
        x = np.array(x)
        if not np.all(np.isfinite(x)):
            return float("nan")
        return float(np.sqrt(np.exp(x @ fm.har["coef"] + 0.5 * fm.har["resid_var"])))

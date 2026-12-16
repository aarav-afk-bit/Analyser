"""
Volatility models.

* Realised-volatility estimators: close-to-close, Parkinson, Garman-Klass,
  Rogers-Satchell, Yang-Zhang.
* GJR-GARCH(1,1) with Student-t innovations, fitted by maximum likelihood.
  The variance recursion is linear given the residuals, so it runs through
  scipy.signal.lfilter — fast enough to refit inside a walk-forward backtest.
* HAR-RV (Corsi 2009) in logs on a range-based daily variance proxy.
* Volatility cone, IV rank / percentile, and the variance-risk-premium ratio
  that converts India VIX into an unbiased realised-vol forecast.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.signal import lfilter
from scipy.special import gammaln

TD = 252


# ── Realised estimators (annualised, decimals) ──────────────────────────────

def _logs(df: pd.DataFrame):
    o, h, l, c = (np.log(df[k].astype(float)) for k in ("Open", "High", "Low", "Close"))
    return o, h, l, c


def close_to_close(df: pd.DataFrame, window: int = 20) -> pd.Series:
    r = np.log(df["Close"]).diff()
    return r.rolling(window).std() * np.sqrt(TD)


def parkinson(df: pd.DataFrame, window: int = 20) -> pd.Series:
    _, h, l, _ = _logs(df)
    v = (h - l) ** 2 / (4 * np.log(2))
    return np.sqrt(v.rolling(window).mean() * TD)


def garman_klass(df: pd.DataFrame, window: int = 20) -> pd.Series:
    o, h, l, c = _logs(df)
    v = 0.5 * (h - l) ** 2 - (2 * np.log(2) - 1) * (c - o) ** 2
    return np.sqrt(v.clip(lower=0).rolling(window).mean() * TD)


def rogers_satchell(df: pd.DataFrame, window: int = 20) -> pd.Series:
    o, h, l, c = _logs(df)
    v = (h - c) * (h - o) + (l - c) * (l - o)
    return np.sqrt(v.clip(lower=0).rolling(window).mean() * TD)


def yang_zhang(df: pd.DataFrame, window: int = 20) -> pd.Series:
    o, h, l, c = _logs(df)
    overnight = o - c.shift(1)
    open_close = c - o
    rs = (h - c) * (h - o) + (l - c) * (l - o)
    k = 0.34 / (1.34 + (window + 1) / (window - 1))
    v = (overnight.rolling(window).var() + k * open_close.rolling(window).var()
         + (1 - k) * rs.rolling(window).mean())
    return np.sqrt(v.clip(lower=0) * TD)


def daily_variance_proxy(df: pd.DataFrame) -> pd.Series:
    """Per-day total variance: squared overnight gap + Garman-Klass intraday variance."""
    o, h, l, c = _logs(df)
    gk = (0.5 * (h - l) ** 2 - (2 * np.log(2) - 1) * (c - o) ** 2).clip(lower=0)
    gap2 = ((o - c.shift(1)) ** 2).fillna(0)
    return (gk + gap2).replace(0, np.nan)


def realized_vol_table(df: pd.DataFrame) -> dict:
    out = {}
    for w in (10, 20, 60):
        out[f"{w}d"] = {
            "close_to_close": float(close_to_close(df, w).iloc[-1]),
            "parkinson": float(parkinson(df, w).iloc[-1]),
            "garman_klass": float(garman_klass(df, w).iloc[-1]),
            "rogers_satchell": float(rogers_satchell(df, w).iloc[-1]),
            "yang_zhang": float(yang_zhang(df, w).iloc[-1]),
        }
    return out


def vol_cone(returns: pd.Series, windows=(5, 10, 21, 63, 126)) -> list[dict]:
    r = returns.dropna()
    rows = []
    for w in windows:
        rv = (r.rolling(w).std() * np.sqrt(TD)).dropna()
        if len(rv) < 30:
            continue
        cur = float(rv.iloc[-1])
        rows.append({
            "window": w,
            "min": float(rv.min()), "p10": float(rv.quantile(0.10)), "p25": float(rv.quantile(0.25)),
            "median": float(rv.median()), "p75": float(rv.quantile(0.75)), "p90": float(rv.quantile(0.90)),
            "max": float(rv.max()), "current": cur,
            "percentile": float((rv < cur).mean() * 100),
        })
    return rows


def iv_rank(series: pd.Series, lookback: int = 252) -> dict:
    s = series.dropna().iloc[-lookback:]
    if len(s) < 20:
        return {"rank": None, "percentile": None, "current": None, "low": None, "high": None}
    cur, lo, hi = float(s.iloc[-1]), float(s.min()), float(s.max())
    return {
        "current": cur, "low": lo, "high": hi,
        "rank": (cur - lo) / (hi - lo) * 100 if hi > lo else 50.0,
        "percentile": float((s < cur).mean() * 100),
    }


def vrp_ratio(close: pd.Series, vix: pd.Series, horizon: int = 21, lookback: int = 750) -> float:
    """Median of realised forward vol ÷ VIX. Multiplying VIX by this gives an
    approximately unbiased forecast of realised vol (VIX carries a premium)."""
    r = np.log(close).diff()
    fwd = r[::-1].rolling(horizon).std()[::-1].shift(-1) * np.sqrt(TD)
    v = (vix / 100.0).reindex(fwd.index).ffill()
    ratio = (fwd / v).replace([np.inf, -np.inf], np.nan).dropna().iloc[-lookback:]
    if len(ratio) < 60:
        return 0.85
    return float(np.clip(ratio.median(), 0.5, 1.2))


# ── GJR-GARCH(1,1)-t ────────────────────────────────────────────────────────

@dataclass
class GarchResult:
    mu: float
    omega: float
    alpha: float
    gamma: float
    beta: float
    nu: float
    loglik: float
    scale: float = 100.0              # returns were multiplied by this before fitting
    sigma2: np.ndarray = field(default_factory=lambda: np.array([]))   # in-sample conditional variance (scaled units)
    resid: np.ndarray = field(default_factory=lambda: np.array([]))
    converged: bool = True

    @property
    def persistence(self) -> float:
        return self.alpha + 0.5 * self.gamma + self.beta

    @property
    def unconditional_vol(self) -> float:
        p = self.persistence
        if p >= 1:
            return float("nan")
        return float(np.sqrt(self.omega / (1 - p)) / self.scale * np.sqrt(TD))

    @property
    def half_life(self) -> float:
        p = self.persistence
        return float(np.log(0.5) / np.log(p)) if 0 < p < 1 else float("inf")

    def std_resid(self) -> np.ndarray:
        z = self.resid / np.sqrt(self.sigma2)
        return z[np.isfinite(z)]

    def params(self) -> dict:
        return {"mu": self.mu / self.scale, "omega": self.omega, "alpha": self.alpha, "gamma": self.gamma,
                "beta": self.beta, "nu": self.nu, "persistence": self.persistence,
                "half_life_days": self.half_life, "unconditional_vol": self.unconditional_vol,
                "loglik": self.loglik, "converged": self.converged}


def _garch_filter(eps: np.ndarray, omega: float, alpha: float, gamma: float, beta: float, s2_0: float) -> np.ndarray:
    lag_eps = np.concatenate([[0.0], eps[:-1]])
    x = omega + (alpha + gamma * (lag_eps < 0)) * lag_eps ** 2
    x[0] = omega + (alpha + 0.5 * gamma) * s2_0
    s2, _ = lfilter([1.0], [1.0, -beta], x, zi=[beta * s2_0])
    return np.maximum(s2, 1e-10)


def _t_loglik(eps, s2, nu):
    return (gammaln((nu + 1) / 2) - gammaln(nu / 2) - 0.5 * np.log(np.pi * (nu - 2))
            - 0.5 * np.log(s2) - (nu + 1) / 2 * np.log1p(eps ** 2 / (s2 * (nu - 2))))


def fit_gjr_garch(returns, scale: float = 100.0, start: GarchResult | None = None) -> GarchResult:
    """MLE fit of r_t = mu + e_t, e_t = sigma_t z_t, z ~ standardised Student-t,
    sigma²_t = ω + (α + γ·1[e_{t-1}<0]) e²_{t-1} + β sigma²_{t-1}."""
    r = np.asarray(returns, dtype=float)
    r = r[np.isfinite(r)] * scale
    s2_0 = float(np.var(r[:252]))

    def nll(theta):
        mu, omega, alpha, gamma, beta, nu = theta
        if alpha + 0.5 * gamma + beta >= 0.9995 or omega <= 0:
            return 1e12
        eps = r - mu
        s2 = _garch_filter(eps, omega, alpha, gamma, beta, s2_0)
        ll = _t_loglik(eps, s2, nu)
        val = -np.sum(ll)
        return val if np.isfinite(val) else 1e12

    if start is not None:
        x0 = [start.mu, start.omega, start.alpha, start.gamma, start.beta, start.nu]
    else:
        x0 = [float(np.mean(r)), 0.05 * s2_0, 0.04, 0.08, 0.86, 7.0]
    bounds = [(-1.0, 1.0), (1e-6, 2 * s2_0), (0.0, 0.4), (0.0, 0.5), (0.5, 0.999), (2.2, 60.0)]
    res = minimize(nll, x0, method="L-BFGS-B", bounds=bounds, options={"maxiter": 500})
    if not np.isfinite(res.fun) or res.fun >= 1e11:
        res = minimize(nll, [float(np.mean(r)), 0.05 * s2_0, 0.05, 0.05, 0.85, 8.0], method="Nelder-Mead",
                       options={"maxiter": 3000, "xatol": 1e-6, "fatol": 1e-6})
    mu, omega, alpha, gamma, beta, nu = res.x
    eps = r - mu
    s2 = _garch_filter(eps, omega, alpha, gamma, beta, s2_0)
    return GarchResult(mu=float(mu), omega=float(omega), alpha=float(alpha), gamma=float(gamma),
                       beta=float(beta), nu=float(nu), loglik=float(-res.fun), scale=scale,
                       sigma2=s2, resid=eps, converged=bool(res.success))


def garch_conditional_vol(g: GarchResult, returns) -> np.ndarray:
    """Re-run the fitted recursion on (possibly longer) data; returns daily sigma (decimal)
    where element t is the forecast for day t made with data up to t-1. The recursion is
    seeded with the variance of the first year only, so no future data leaks in."""
    r = np.asarray(returns, dtype=float) * g.scale
    eps = r - g.mu
    s2 = _garch_filter(eps, g.omega, g.alpha, g.gamma, g.beta, float(np.var(r[:252])))
    return np.sqrt(s2) / g.scale


def garch_forecast(g: GarchResult, returns, horizon: int = 5) -> np.ndarray:
    """Daily sigma forecasts (decimal) for the next `horizon` sessions after the last return."""
    r = np.asarray(returns, dtype=float) * g.scale
    eps = r - g.mu
    s2 = _garch_filter(eps, g.omega, g.alpha, g.gamma, g.beta, float(np.var(r[:252])))
    last_eps, last_s2 = eps[-1], s2[-1]
    nxt = g.omega + (g.alpha + g.gamma * (last_eps < 0)) * last_eps ** 2 + g.beta * last_s2
    out = [nxt]
    p = g.persistence
    for _ in range(horizon - 1):
        out.append(g.omega + p * out[-1])
    return np.sqrt(np.array(out)) / g.scale


# ── HAR-RV ──────────────────────────────────────────────────────────────────

def har_forecast(df: pd.DataFrame, train: int = 1000) -> dict:
    """log-HAR: log RV_{t+1} = b0 + b_d log RV_t + b_w log RV^w_t + b_m log RV^m_t."""
    rv = daily_variance_proxy(df).dropna()
    rv = rv[rv > 0]
    lrv = np.log(rv)
    w = np.log(rv.rolling(5).mean())
    m = np.log(rv.rolling(22).mean())
    X = pd.concat([lrv, w, m], axis=1).dropna()
    y = lrv.shift(-1).reindex(X.index)
    data = pd.concat([X, y.rename("y")], axis=1).dropna().iloc[-train:]
    if len(data) < 100:
        return {"sigma": float(np.sqrt(rv.iloc[-22:].mean())), "r2": None, "coef": None}
    A = np.column_stack([np.ones(len(data)), data.iloc[:, :3].to_numpy()])
    coef, *_ = np.linalg.lstsq(A, data["y"].to_numpy(), rcond=None)
    resid = data["y"].to_numpy() - A @ coef
    s2 = float(np.var(resid))
    x_last = np.concatenate([[1.0], X.iloc[-1].to_numpy()])
    pred_var = float(np.exp(x_last @ coef + 0.5 * s2))       # lognormal bias correction
    ss_tot = float(np.var(data["y"].to_numpy()))
    return {"sigma": float(np.sqrt(pred_var)), "r2": 1 - s2 / ss_tot if ss_tot > 0 else None,
            "coef": {"const": coef[0], "daily": coef[1], "weekly": coef[2], "monthly": coef[3]}}


def qlike(sigma_forecast: np.ndarray, realized_ret: np.ndarray) -> float:
    """QLIKE loss for variance forecasts (robust to noisy proxies; lower is better)."""
    h = np.asarray(sigma_forecast, dtype=float) ** 2
    r2 = np.maximum(np.asarray(realized_ret, dtype=float) ** 2, 1e-12)
    ok = np.isfinite(h) & (h > 0)
    return float(np.mean(r2[ok] / h[ok] - np.log(r2[ok] / h[ok]) - 1))

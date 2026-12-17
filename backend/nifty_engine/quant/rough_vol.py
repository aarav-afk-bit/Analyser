"""
Rough volatility (Gatheral, Jaisson & Rosenbaum 2018, "Volatility is rough").

Log-volatility behaves like a fractional Brownian motion with a Hurst exponent
H far below ½ (about 0.1 in most equity indices): the increments of
log σ scale as

    E[(log σ_{t+Δ} − log σ_t)²] = ν²·Δ^{2H}.

Daily volatility is not observed, only a noisy proxy (here the Garman–Klass
range plus the overnight gap), and the proxy's noise adds a constant to every
lag's second moment. The estimator below fits that constant together with
ν² and H instead of letting the noise drag H toward zero.

The RFSV forecast of log variance Δ days ahead is a power-law weighted average
of the whole past (GJR 2018, eq. 5.1):

    E[log σ²_{t+Δ} | F_t] = (cos Hπ / π)·Δ^{H+½} ∫₀^∞ log σ²_{t−u} / ((u + Δ)·u^{H+½}) du,

whose kernel integrates to one. With daily data the integral is taken cell by
cell (exactly, per day) over a finite memory and renormalised. Because the
proxy is noisy and biased, the forecast enters a two-parameter regression for
next-day log variance (optionally with India VIX), fitted like HAR-RV.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.integrate import quad
from scipy.optimize import curve_fit


def estimate_hurst(log_sig: np.ndarray, max_lag: int = 100) -> dict:
    """Fit m₂(Δ) = noise + ν²·Δ^{2H} to the second moments of log-vol increments, Δ = 1…max_lag.
    Also returns the naive log-log slope (no noise term) for comparison."""
    x = np.asarray(log_sig, dtype=float)
    x = x[np.isfinite(x)]
    lags = np.arange(1, min(max_lag, len(x) // 4) + 1)
    if len(lags) < 10:
        return {"H": float("nan"), "nu": float("nan"), "noise": float("nan"), "H_naive": float("nan"), "n": len(x)}
    m2 = np.array([np.mean((x[k:] - x[:-k]) ** 2) for k in lags])
    naive = float(np.polyfit(np.log(lags), np.log(m2), 1)[0] / 2)

    def f(lag, noise, nu2, H):
        return noise + nu2 * lag ** (2 * H)

    try:
        p, _ = curve_fit(f, lags, m2, p0=[0.5 * m2[0], 0.5 * m2[0], 0.12],
                         bounds=([0.0, 1e-8, 0.01], [10.0, 10.0, 0.5]), maxfev=5000)
        noise, nu2, H = (float(v) for v in p)
    except (RuntimeError, ValueError):
        noise, nu2, H = 0.0, float(m2[0]), max(naive, 0.01)
    return {"H": H, "nu": math.sqrt(nu2), "noise": noise, "H_naive": naive, "n": int(len(x))}


def rfsv_weights(H: float, memory: int = 500, delta: float = 1.0) -> np.ndarray:
    """Weights on log σ² at lags 0…memory−1 (lag 0 = today): the RFSV kernel integrated over each
    day, normalised to sum to one."""
    a = H + 0.5

    def kern(u):
        return 1.0 / ((u + delta) * u ** a)

    w = np.empty(memory)
    for j in range(memory):
        w[j] = quad(kern, j, j + 1, limit=50)[0] if j < 30 else kern(j + 0.5)
    return w / w.sum()


def rfsv_log_forecast(log_var: np.ndarray, H: float, memory: int = 500, delta: float = 1.0) -> np.ndarray:
    """RFSV forecast of log σ² for t + Δ from data up to each t (NaN until `memory` days exist).
    Missing values are filled with the previous one."""
    x = np.asarray(log_var, dtype=float).copy()
    fin = np.flatnonzero(np.isfinite(x))
    if len(fin) == 0:
        return np.full(len(x), np.nan)
    x[:fin[0]] = x[fin[0]]
    for i in range(1, len(x)):
        if not np.isfinite(x[i]):
            x[i] = x[i - 1]
    w = rfsv_weights(H, memory, delta)
    out = np.full(len(x), np.nan)
    if len(x) >= memory:
        out[memory - 1:] = np.convolve(x, w, mode="valid")    # out[t] = Σ_j w_j x[t − j]
    return out

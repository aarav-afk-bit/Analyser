"""
Extreme value theory for the tails of standardised returns, and the standard
backtests for Value-at-Risk and Expected Shortfall.

Conditional EVT (McNeil & Frey 2000): a volatility model filters returns into
roughly i.i.d. standardised residuals. The tail of those residuals beyond a
high threshold u is modelled by the generalised Pareto distribution (GPD),
which the Pickands–Balkema–de Haan theorem makes the natural limit for
exceedances:

    P(Z − u > y | Z > u) = (1 + ξ·y/β)^(−1/ξ)

ξ > 0 is a fat (power-law) tail with tail index 1/ξ; ξ = 0 is exponential, as in the
normal distribution's neighbourhood. With k of n residuals beyond u, the tail
quantile and expected shortfall at probability p are

    VaR_p = u + (β/ξ)·[(n·p/k)^(−ξ) − 1]
    ES_p  = VaR_p/(1 − ξ) + (β − ξ·u)/(1 − ξ)        (ξ < 1).

These residual quantiles are scaled by tomorrow's σ forecast. Far in the tail,
where an empirical quantile rests on a handful of points, the GPD borrows
strength from all exceedances.

Backtests:
* Kupiec (1995) proportion-of-failures likelihood-ratio test of the violation rate;
* Christoffersen (1998) independence and conditional-coverage tests, which
  catch violations that cluster;
* the Fissler–Ziegel FZ0 loss (Patton, Ziegel & Chen 2019), a strictly
  consistent joint score for a (VaR, ES) pair, for comparing models.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.optimize import minimize
from scipy.stats import chi2


# ── GPD ─────────────────────────────────────────────────────────────────────

def _gpd_nll(params, y):
    xi, lb = params
    beta = math.exp(lb)
    if abs(xi) < 1e-8:
        return len(y) * lb + float(np.sum(y)) / beta
    t = 1 + xi * y / beta
    if np.any(t <= 0):
        return 1e10
    return len(y) * lb + (1 + 1 / xi) * float(np.sum(np.log(t)))


def fit_gpd(y: np.ndarray) -> dict:
    """Maximum-likelihood GPD fit to exceedances y > 0, started from probability-weighted
    moments (Hosking & Wallis 1987). ξ is kept in [−0.5, 0.9] (finite variance of the MLE
    requires ξ > −0.5; ES needs ξ < 1). Returns ξ, β, the standard error of ξ and n."""
    y = np.sort(np.asarray(y, dtype=float))
    y = y[np.isfinite(y) & (y > 0)]
    n = len(y)
    if n < 15:
        raise ValueError("GPD fit needs at least 15 exceedances")
    b0 = y.mean()
    b1 = float(np.sum((np.arange(n)) / (n - 1) * y) / n)          # PWM a1 on the ascending sample
    a0, a1 = b0, b0 - b1
    xi0 = float(np.clip(2 - a0 / (a0 - 2 * a1), -0.4, 0.8)) if a0 - 2 * a1 > 0 else 0.1
    beta0 = max(2 * a0 * a1 / (a0 - 2 * a1), 1e-6) if a0 - 2 * a1 > 0 else b0
    res = minimize(_gpd_nll, np.array([xi0, math.log(beta0)]), args=(y,), method="L-BFGS-B",
                   bounds=[(-0.5, 0.9), (math.log(1e-6), math.log(1e3))])
    xi, beta = float(res.x[0]), float(math.exp(res.x[1]))
    # asymptotic standard error of ξ: Var(ξ̂) ≈ (1 + ξ)² / n
    se = (1 + xi) / math.sqrt(n)
    return {"xi": xi, "beta": beta, "xi_se": se, "n_exceed": n, "nll": float(res.fun)}


def gpd_tail(losses: np.ndarray, probs, threshold_frac: float = 0.10) -> dict:
    """GPD tail for the right tail of `losses` (pass −z for the left tail of z).

    The threshold is the empirical (1 − threshold_frac) quantile. Returns VaR and ES at each
    tail probability in `probs` (e.g. 0.01 = the worst 1%), with ξ, β, u and k."""
    x = np.asarray(losses, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    u = float(np.quantile(x, 1 - threshold_frac))
    y = x[x > u] - u
    k = len(y)
    g = fit_gpd(y)
    xi, beta = g["xi"], g["beta"]
    probs = np.atleast_1d(np.asarray(probs, dtype=float))
    ratio = n * probs / k
    if abs(xi) < 1e-8:
        var = u - beta * np.log(ratio)
    else:
        var = u + beta / xi * (ratio ** (-xi) - 1)
    es = var / (1 - xi) + (beta - xi * u) / (1 - xi)
    return {"var": var, "es": es, "xi": xi, "xi_se": g["xi_se"], "beta": beta, "u": u, "k": k, "n": n,
            "probs": probs}


# ── Backtests ───────────────────────────────────────────────────────────────

def _xlogy(x, y):
    return x * math.log(y) if x > 0 else 0.0


def kupiec(hits: np.ndarray, p: float) -> dict:
    """Proportion-of-failures LR test: is the violation rate p?"""
    h = np.asarray(hits, dtype=bool)
    n, x = len(h), int(h.sum())
    pi = x / n if n else float("nan")
    ll0 = _xlogy(n - x, 1 - p) + _xlogy(x, p)
    ll1 = _xlogy(n - x, 1 - pi) + _xlogy(x, pi) if 0 < x < n else 0.0
    lr = max(-2 * (ll0 - ll1), 0.0)
    return {"n": n, "violations": x, "rate": pi, "expected": p, "lr": lr, "p_value": float(chi2.sf(lr, 1))}


def christoffersen(hits: np.ndarray, p: float) -> dict:
    """Independence (first-order Markov) and conditional-coverage LR tests."""
    h = np.asarray(hits, dtype=int)
    a, b = h[:-1], h[1:]
    n00 = int(np.sum((a == 0) & (b == 0)))
    n01 = int(np.sum((a == 0) & (b == 1)))
    n10 = int(np.sum((a == 1) & (b == 0)))
    n11 = int(np.sum((a == 1) & (b == 1)))
    p01 = n01 / (n00 + n01) if n00 + n01 else 0.0
    p11 = n11 / (n10 + n11) if n10 + n11 else 0.0
    p1 = (n01 + n11) / max(n00 + n01 + n10 + n11, 1)
    ll_ind = _xlogy(n00, 1 - p01) + _xlogy(n01, p01) + _xlogy(n10, 1 - p11) + _xlogy(n11, p11)
    ll_null = _xlogy(n00 + n10, 1 - p1) + _xlogy(n01 + n11, p1)
    lr_ind = max(-2 * (ll_null - ll_ind), 0.0)
    lr_pof = kupiec(h.astype(bool), p)["lr"]
    lr_cc = lr_pof + lr_ind
    return {"lr_ind": lr_ind, "p_ind": float(chi2.sf(lr_ind, 1)), "lr_cc": lr_cc, "p_cc": float(chi2.sf(lr_cc, 2)),
            "clustered_violations": n11}


def fz0_loss(y: np.ndarray, var: np.ndarray, es: np.ndarray, p: float) -> np.ndarray:
    """FZ0 loss for a lower-tail (VaR, ES) forecast in return units (both negative):
    −1/(p·e)·1{y ≤ v}·(v − y) + v/e + log(−e) − 1. Lower is better."""
    y, v, e = (np.asarray(a, dtype=float) for a in (y, var, es))
    hit = (y <= v).astype(float)
    return -hit * (v - y) / (p * e) + v / e + np.log(-e) - 1


def tick_loss(y: np.ndarray, q: np.ndarray, p: float) -> np.ndarray:
    """Quantile (pinball) loss of forecast q for level p."""
    y, q = np.asarray(y, dtype=float), np.asarray(q, dtype=float)
    return (p - (y < q)) * (y - q)

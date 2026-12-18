"""
SVI volatility smile (Gatheral 2004) with a butterfly-arbitrage check, and the
risk-neutral density it implies.

Raw SVI gives total implied variance w = σ_imp²·T as a function of log-moneyness
k = ln(K/F):

    w(k) = a + b·(ρ·(k − m) + √((k − m)² + s²))

Five numbers describe a whole expiry's smile: a sets the level, b the wing
slopes, ρ the asymmetry (negative = put skew), m shifts it, s rounds the vertex.
The wings are linear in k, which is what Lee's (2004) moment formula allows, and
the slopes b(1 ± ρ) are kept at or below 2 so the extrapolation stays inside
Lee's bound.

Calibration follows the quasi-explicit method of Zeliade (2009): for fixed
(m, s) the smile is linear in three numbers (a, d = ρbs, c = bs), so that inner
problem is a small constrained least-squares fit, and only (m, s) are searched.

No-butterfly-arbitrage means the implied density is non-negative. For a smile
in total variance that is Gatheral & Jacquier's (2014) condition g(k) ≥ 0 with

    g(k) = (1 − k·w′/(2w))² − (w′²/4)·(1/w + 1/4) + w″/2,

and then the risk-neutral density of k is, in closed form,

    p(k) = g(k) / √(2πw) · exp(−d₋²/2),   d₋ = −k/√w − √w/2,

so there is no numerical second derivative of prices (Breeden–Litzenberger) and
no noise from it. P(S_T > K) is N(d₋) − φ(d₋)·w′/(2√w).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np
from scipy.optimize import lsq_linear, minimize
from scipy.stats import norm

LEE_SLOPE = 2.0
_trap = getattr(np, "trapezoid", None) or np.trapz


@dataclass(frozen=True)
class SVIParams:
    a: float
    b: float
    rho: float
    m: float
    s: float

    def as_dict(self) -> dict:
        return asdict(self)

    @property
    def min_variance(self) -> float:
        """Smallest total variance on the curve: a + b·s·√(1 − ρ²)."""
        return self.a + self.b * self.s * math.sqrt(max(1 - self.rho ** 2, 0.0))


def total_variance(k, p: SVIParams):
    k = np.asarray(k, dtype=float)
    x = k - p.m
    return p.a + p.b * (p.rho * x + np.sqrt(x * x + p.s * p.s))


def _derivs(k, p: SVIParams):
    k = np.asarray(k, dtype=float)
    x = k - p.m
    r = np.sqrt(x * x + p.s * p.s)
    w = p.a + p.b * (p.rho * x + r)
    w1 = p.b * (p.rho + x / r)
    w2 = p.b * p.s * p.s / r ** 3
    return w, w1, w2


def implied_vol(k, T: float, p: SVIParams):
    return np.sqrt(np.maximum(total_variance(k, p), 1e-12) / T)


def g_function(k, p: SVIParams):
    """Gatheral–Jacquier butterfly function; the density is non-negative where g ≥ 0."""
    w, w1, w2 = _derivs(k, p)
    w = np.maximum(w, 1e-12)
    return (1 - k * w1 / (2 * w)) ** 2 - (w1 * w1 / 4) * (1 / w + 0.25) + w2 / 2


def butterfly_check(p: SVIParams, k_lo: float = -1.5, k_hi: float = 1.5, n: int = 601) -> dict:
    k = np.linspace(k_lo, k_hi, n)
    g = g_function(k, p)
    i = int(np.argmin(g))
    return {"arbitrage_free": bool(g.min() >= -1e-9 and p.min_variance > 0), "min_g": float(g[i]),
            "k_at_min_g": float(k[i]), "min_total_variance": p.min_variance}


def density_k(k, p: SVIParams):
    """Risk-neutral density of k = ln(S_T/F)."""
    w = np.maximum(total_variance(k, p), 1e-12)
    sw = np.sqrt(w)
    dm = -np.asarray(k, dtype=float) / sw - sw / 2
    return g_function(k, p) / np.sqrt(2 * np.pi * w) * np.exp(-dm * dm / 2)


def prob_above(K, F: float, p: SVIParams):
    """Risk-neutral P(S_T > K) = −∂C/∂K (undiscounted), including the smile's slope."""
    k = np.log(np.asarray(K, dtype=float) / F)
    w, w1, _ = _derivs(k, p)
    sw = np.sqrt(np.maximum(w, 1e-12))
    dm = -k / sw - sw / 2
    return np.clip(norm.cdf(dm) - norm.pdf(dm) * w1 / (2 * sw), 0.0, 1.0)


# ── Calibration ─────────────────────────────────────────────────────────────

def _inner(y, z, w_mkt, wt, s: float, w_max: float):
    """For fixed (m, s), fit w = a + d·y + c·z (y = (k−m)/s, z = √(y²+1)) by weighted least squares
    subject to |d| ≤ c, c + |d| ≤ LEE_SLOPE·s and 0 ≤ a ≤ w_max. With u = c + d and v = c − d
    those constraints are a box (0 ≤ u, v ≤ LEE_SLOPE·s), so it is a bounded linear least-squares
    problem. Returns (a, d, c, sse)."""
    sw = np.sqrt(wt)
    A = np.column_stack([np.ones_like(y), (z + y) / 2, (z - y) / 2])
    cap = LEE_SLOPE * s
    res = lsq_linear(A * sw[:, None], w_mkt * sw, bounds=([0.0, 0.0, 0.0], [w_max, cap, cap]), method="bvls")
    a, u, v = res.x
    sse = float(np.sum(wt * (A @ res.x - w_mkt) ** 2))
    return float(a), float((u - v) / 2), float((u + v) / 2), sse


def _to_raw(m: float, s: float, a: float, d: float, c: float) -> SVIParams:
    b = c / s
    rho = d / c if c > 0 else 0.0
    return SVIParams(a=float(a), b=float(b), rho=float(np.clip(rho, -0.999, 0.999)), m=float(m), s=float(s))


def calibrate(k, iv, T: float, weights=None) -> dict | None:
    """Fit raw SVI to (log-moneyness, implied vol) points of one expiry.

    Errors are measured in implied vol (total-variance errors divided by 2·σ·T), the
    outer (m, s) search runs from a grid of starts, and if the best fit still shows
    butterfly arbitrage a final pass adds a penalty on negative g. Returns None for
    fewer than 5 points."""
    k = np.asarray(k, dtype=float)
    iv = np.asarray(iv, dtype=float)
    ok = np.isfinite(k) & np.isfinite(iv) & (iv > 0)
    k, iv = k[ok], iv[ok]
    if len(k) < 5:
        return None
    w_mkt = iv * iv * T
    wt = 1.0 / (2 * iv * T) ** 2
    if weights is not None:
        wt = wt * np.asarray(weights, dtype=float)[ok]
    w_max = float(w_mkt.max())
    span = float(k.max() - k.min()) or 0.1

    def sse_ms(x):
        m, ls = x
        s = math.exp(ls)
        y = (k - m) / s
        z = np.sqrt(y * y + 1)
        return _inner(y, z, w_mkt, wt, s, w_max)

    best = None
    for m0 in np.linspace(k.min(), k.max(), 3):
        for s0 in (0.1 * span, 0.5 * span):
            res = minimize(lambda x: sse_ms(x)[3], np.array([m0, math.log(max(s0, 1e-4))]), method="Nelder-Mead",
                           options={"xatol": 1e-7, "fatol": 1e-14, "maxiter": 400})
            if best is None or res.fun < best.fun:
                best = res
    m, ls = best.x
    s = math.exp(ls)
    a, d, c, _ = sse_ms(best.x)
    p = _to_raw(float(m), s, a, d, c)

    chk = butterfly_check(p, min(-1.5, k.min() - 0.5), max(1.5, k.max() + 0.5))
    repaired = False
    if not chk["arbitrage_free"]:
        p, repaired = _repair(p, k, w_mkt, wt), True
        chk = butterfly_check(p, min(-1.5, k.min() - 0.5), max(1.5, k.max() + 0.5))
    fit = implied_vol(k, T, p)
    err = (fit - iv) * 100
    return {"params": p, "rmse_vol_pts": float(np.sqrt(np.mean(err ** 2))), "max_err_vol_pts": float(np.abs(err).max()),
            "n_quotes": int(len(k)), "butterfly": chk, "repaired": repaired}


def _repair(p: SVIParams, k, w_mkt, wt) -> SVIParams:
    """Refit all five parameters with a penalty on negative g over a wide grid."""
    grid = np.linspace(min(-1.5, k.min() - 0.5), max(1.5, k.max() + 0.5), 241)
    scale = float(np.sum(wt * w_mkt ** 2)) or 1.0

    def unpack(x):
        a, lb, th, m, ls = x
        b = math.exp(lb)
        rho = math.tanh(th)
        b = min(b, LEE_SLOPE / (1 + abs(rho)))
        return SVIParams(a=float(a), b=float(b), rho=float(rho), m=float(m), s=float(math.exp(ls)))

    def obj(x):
        q = unpack(x)
        fit = float(np.sum(wt * (total_variance(k, q) - w_mkt) ** 2))
        neg = np.minimum(g_function(grid, q) - 1e-3, 0.0)        # aim for a small margin above zero
        floor = min(q.min_variance - 1e-6, 0.0)
        return fit + scale * (1e6 * float(np.sum(neg * neg)) + 1e6 * floor * floor)

    x0 = np.array([p.a, math.log(max(p.b, 1e-6)), math.atanh(np.clip(p.rho, -0.99, 0.99)), p.m, math.log(p.s)])
    res = minimize(obj, x0, method="Nelder-Mead", options={"xatol": 1e-9, "fatol": 1e-16, "maxiter": 4000})
    return unpack(res.x)


# ── Distribution summaries ──────────────────────────────────────────────────

def rn_distribution(F: float, T: float, p: SVIParams, k_lo: float | None = None, k_hi: float | None = None,
                    n: int = 2001) -> dict:
    """Density, CDF and moments of the risk-neutral terminal price on a log-moneyness grid."""
    sd = math.sqrt(max(float(total_variance(0.0, p)), 1e-8))
    if k_lo is None:                                   # widen until the left tail is negligible
        k_lo = -8 * sd
        while k_lo > -5 and density_k(k_lo, p) > 1e-9:
            k_lo *= 1.25
    if k_hi is None:
        k_hi = 8 * sd
        while k_hi < 5 and density_k(k_hi, p) > 1e-9:
            k_hi *= 1.25
    k = np.linspace(k_lo, k_hi, n)
    pk = np.maximum(density_k(k, p), 0.0)
    dk = k[1] - k[0]
    mass = float(_trap(pk, k))
    cdf = np.concatenate([[0.0], np.cumsum((pk[1:] + pk[:-1]) / 2 * dk)])
    pn = pk / mass if mass > 0 else pk
    mu = float(_trap(k * pn, k))
    var = float(_trap((k - mu) ** 2 * pn, k))
    m3 = float(_trap((k - mu) ** 3 * pn, k))
    m4 = float(_trap((k - mu) ** 4 * pn, k))
    mean_S = float(_trap(F * np.exp(k) * pk, k))
    return {"k": k, "density_k": pk, "cdf": cdf / max(cdf[-1], 1e-12), "mass": mass,
            "mean_over_forward": mean_S / F, "sd_log": math.sqrt(max(var, 0.0)),
            "skew_log": m3 / var ** 1.5 if var > 0 else float("nan"),
            "excess_kurt_log": m4 / var ** 2 - 3 if var > 0 else float("nan")}


def quantile(dist: dict, F: float, q):
    """Risk-neutral price quantile(s) by inverting the CDF on the grid."""
    return F * np.exp(np.interp(np.asarray(q, dtype=float), dist["cdf"], dist["k"]))

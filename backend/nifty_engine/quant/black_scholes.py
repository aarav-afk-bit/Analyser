"""
Black-Scholes-Merton (with continuous dividend yield) and Black-76 pricing,
full Greeks, and a robust implied-volatility solver.

Conventions
-----------
* `cp` = +1 for calls, -1 for puts (arrays allowed — everything is vectorised).
* T is in years (calendar days / 365, the NSE convention for quoted IVs).
* sigma, r, q are annualised decimals (0.14 = 14%).
* vega and rho are per 1 percentage point; theta is per calendar day.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm

_EPS_T = 1e-10


def _cp(kind) -> np.ndarray:
    if isinstance(kind, str):
        return np.asarray(1.0 if kind.lower().startswith("c") else -1.0)
    k = np.asarray(kind)
    if k.dtype.kind in "US":
        return np.where(np.char.lower(k.astype(str)).astype(str) == "call", 1.0, -1.0)
    return k.astype(float)


def d1_d2(S, K, T, r, sigma, q=0.0):
    S, K, T, sigma = (np.asarray(x, dtype=float) for x in (S, K, T, sigma))
    Tc = np.maximum(T, _EPS_T)
    sig = np.maximum(sigma, 1e-12)
    vol_sqrt = sig * np.sqrt(Tc)
    d1 = (np.log(S / K) + (r - q + 0.5 * sig ** 2) * Tc) / vol_sqrt
    return d1, d1 - vol_sqrt


def bs_price(S, K, T, r, sigma, q=0.0, kind="call"):
    """European option price under Black-Scholes-Merton."""
    cp = _cp(kind)
    S, K, T, sigma = (np.asarray(x, dtype=float) for x in (S, K, T, sigma))
    d1, d2 = d1_d2(S, K, T, r, sigma, q)
    disc_q, disc_r = np.exp(-q * np.maximum(T, 0)), np.exp(-r * np.maximum(T, 0))
    price = cp * (S * disc_q * norm.cdf(cp * d1) - K * disc_r * norm.cdf(cp * d2))
    zero_vol = np.maximum(cp * (S * disc_q - K * disc_r), 0.0)   # deterministic forward payoff
    intrinsic = np.maximum(cp * (S - K), 0.0)
    out = np.where(sigma <= 1e-12, zero_vol, price)
    out = np.where(T <= _EPS_T, intrinsic, out)
    return out if out.ndim else float(out)


def bs_greeks(S, K, T, r, sigma, q=0.0, kind="call") -> dict:
    """Delta, gamma, vega (per vol point), theta (per day), rho (per 1%), vanna, vomma."""
    cp = _cp(kind)
    S, K, T, sigma = (np.asarray(x, dtype=float) for x in (S, K, T, sigma))
    Tc = np.maximum(T, _EPS_T)
    sig = np.maximum(sigma, 1e-12)
    d1, d2 = d1_d2(S, K, Tc, r, sig, q)
    pdf = norm.pdf(d1)
    dq, dr = np.exp(-q * Tc), np.exp(-r * Tc)
    sqrtT = np.sqrt(Tc)
    delta = cp * dq * norm.cdf(cp * d1)
    gamma = dq * pdf / (S * sig * sqrtT)
    vega = S * dq * pdf * sqrtT / 100.0
    theta = (-S * dq * pdf * sig / (2 * sqrtT)
             - cp * r * K * dr * norm.cdf(cp * d2)
             + cp * q * S * dq * norm.cdf(cp * d1)) / 365.0
    rho = cp * K * Tc * dr * norm.cdf(cp * d2) / 100.0
    vanna = -dq * pdf * d2 / sig / 100.0
    vomma = vega * d1 * d2 / sig / 100.0
    expired = T <= _EPS_T
    if np.any(expired):
        itm = (cp * (S - K)) > 0
        delta = np.where(expired, np.where(itm, cp, 0.0), delta)
        gamma = np.where(expired, 0.0, gamma)
        vega = np.where(expired, 0.0, vega)
        theta = np.where(expired, 0.0, theta)
        rho = np.where(expired, 0.0, rho)
        vanna = np.where(expired, 0.0, vanna)
        vomma = np.where(expired, 0.0, vomma)
    g = dict(delta=delta, gamma=gamma, vega=vega, theta=theta, rho=rho, vanna=vanna, vomma=vomma)
    return {k: (v if np.ndim(v) else float(v)) for k, v in g.items()}


def black76_price(F, K, T, r, sigma, kind="call"):
    """Black-76 price of an option on a futures contract F."""
    cp = _cp(kind)
    F, K, T, sigma = (np.asarray(x, dtype=float) for x in (F, K, T, sigma))
    Tc = np.maximum(T, _EPS_T)
    sig = np.maximum(sigma, 1e-12)
    d1 = (np.log(F / K) + 0.5 * sig ** 2 * Tc) / (sig * np.sqrt(Tc))
    d2 = d1 - sig * np.sqrt(Tc)
    price = np.exp(-r * Tc) * cp * (F * norm.cdf(cp * d1) - K * norm.cdf(cp * d2))
    price = np.where(T <= _EPS_T, np.maximum(cp * (F - K), 0.0), price)
    return price if price.ndim else float(price)


def implied_vol(price, S, K, T, r, q=0.0, kind="call", lo=1e-4, hi=5.0) -> float:
    """Implied volatility by Brent's method. NaN if the price violates no-arbitrage bounds."""
    cp = float(_cp(kind))
    if not (np.isfinite(price) and price > 0 and T > _EPS_T and S > 0 and K > 0):
        return float("nan")
    disc_q, disc_r = np.exp(-q * T), np.exp(-r * T)
    lower = max(cp * (S * disc_q - K * disc_r), 0.0)
    upper = S * disc_q if cp > 0 else K * disc_r
    if price <= lower + 1e-10 or price >= upper:
        return float("nan")

    def f(sig):
        return bs_price(S, K, T, r, sig, q, kind) - price

    try:
        if f(lo) > 0 or f(hi) < 0:
            return float("nan")
        return float(brentq(f, lo, hi, xtol=1e-8, maxiter=200))
    except (ValueError, RuntimeError):
        return float("nan")


def implied_vol_vec(prices, S, K, T, r, q=0.0, kinds="call") -> np.ndarray:
    prices = np.atleast_1d(np.asarray(prices, dtype=float))
    K = np.broadcast_to(np.asarray(K, dtype=float), prices.shape)
    kinds_arr = np.broadcast_to(np.asarray(kinds), prices.shape)
    return np.array([implied_vol(p, S, k, T, r, q, kd) for p, k, kd in zip(prices, K, kinds_arr)])


def prob_itm(S, K, T, sigma, mu=None, r=0.0, q=0.0, kind="call"):
    """Probability of finishing in the money. With `mu` (real-world drift, annualised)
    this is the physical probability; otherwise the risk-neutral N(d2)."""
    cp = _cp(kind)
    drift = (r - q) if mu is None else mu
    S, K, T, sigma = (np.asarray(x, dtype=float) for x in (S, K, T, sigma))
    Tc = np.maximum(T, _EPS_T)
    d2 = (np.log(S / K) + (drift - 0.5 * sigma ** 2) * Tc) / (sigma * np.sqrt(Tc))
    p = norm.cdf(cp * d2)
    return p if np.ndim(p) else float(p)


def forward_price(S, T, r, q=0.0) -> float:
    return float(S * np.exp((r - q) * T))

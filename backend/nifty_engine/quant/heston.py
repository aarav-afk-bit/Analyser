"""
Heston (1993) stochastic-volatility model: Fourier-cosine pricing and calibration to an option chain.

    dS/S = (r − q) dt + √v dW₁,   dv = κ(θ − v) dt + σ √v dW₂,   d⟨W₁, W₂⟩ = ρ dt

Black–Scholes assumes one constant volatility, so every strike needs its own "implied" volatility to match
the market; the smile is the patch. Heston explains the smile with two mechanisms instead: volatility that
moves (vol-of-vol σ makes the tails fat on both sides) and volatility that rises when the index falls
(ρ < 0 makes the left tail fatter: the NIFTY put skew). One set of five parameters prices every strike.

Pricing uses the COS method (Fang & Oosterlee 2008): the risk-neutral density of log(S_T/K) is expanded in a
cosine series on a truncated interval, whose coefficients come straight from the model's characteristic
function, so a whole strip of strikes prices in one vectorised pass to ~1e-8 accuracy. The characteristic
function uses the "little Heston trap" form (Albrecher et al. 2007), which stays on the right branch of the
complex logarithm for long maturities.

Calibration fits the five parameters to out-of-the-money quotes by least squares on vega-scaled price
errors (≈ implied-volatility errors) with bounds, from several starting points.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np
from scipy.optimize import least_squares
from scipy.stats import norm


@dataclass
class HestonParams:
    v0: float      # current variance
    kappa: float   # speed of mean reversion of variance
    theta: float   # long-run variance
    sigma: float   # volatility of variance ("vol of vol")
    rho: float     # correlation between price and variance shocks

    @property
    def feller(self) -> float:
        """2κθ/σ²: above 1 the variance process never touches zero."""
        return 2 * self.kappa * self.theta / self.sigma ** 2

    def as_dict(self) -> dict:
        return asdict(self) | {"feller_ratio": self.feller}


def char_fn(u: np.ndarray, T: float, p: HestonParams, r: float = 0.0, q: float = 0.0) -> np.ndarray:
    """E[exp(iu·ln(S_T/S_0))] under the risk-neutral measure (little-trap form)."""
    u = np.asarray(u, dtype=complex)
    k, th, s, rho, v0 = p.kappa, p.theta, p.sigma, p.rho, p.v0
    b = k - rho * s * 1j * u
    d = np.sqrt(b * b + s * s * (1j * u + u * u))
    g = (b - d) / (b + d)
    e = np.exp(-d * T)
    C = (r - q) * 1j * u * T + k * th / s ** 2 * ((b - d) * T - 2 * np.log((1 - g * e) / (1 - g)))
    D = (b - d) / s ** 2 * (1 - e) / (1 - g * e)
    return np.exp(C + D * v0)


def _cumulants(T: float, p: HestonParams, r: float, q: float) -> tuple[float, float]:
    """First two cumulants of ln(S_T/S_0) (Fang & Oosterlee 2008, appendix), for the truncation range."""
    k, th, s, rho, v0 = p.kappa, p.theta, p.sigma, p.rho, p.v0
    ekt = math.exp(-k * T)
    c1 = (r - q) * T + (1 - ekt) * (th - v0) / (2 * k) - 0.5 * th * T
    c2 = (1 / (8 * k ** 3)) * (
        s * T * k * ekt * (v0 - th) * (8 * k * rho - 4 * s)
        + k * rho * s * (1 - ekt) * (16 * th - 8 * v0)
        + 2 * th * k * T * (-4 * k * rho * s + s ** 2 + 4 * k ** 2)
        + s ** 2 * ((th - 2 * v0) * math.exp(-2 * k * T) + th * (6 * ekt - 7) + 2 * v0)
        + 8 * k ** 2 * (v0 - th) * (1 - ekt))
    c2 = max(c2, 1e-12, 0.25 * (v0 + th) * T)
    return c1, c2


def _chi_psi(a: np.ndarray, c: np.ndarray, d: np.ndarray, uk: np.ndarray):
    """Cosine coefficients of e^y and of 1 over [c, d], on the series anchored at a (Fang & Oosterlee
    eqs. 22–23). a, c, d have one entry per strike; uk is the shared frequency grid."""
    w = uk[None, :]
    ca, da = (c - a)[:, None], (d - a)[:, None]
    ec, ed = np.exp(c)[:, None], np.exp(d)[:, None]
    chi = (np.cos(w * da) * ed - np.cos(w * ca) * ec + w * np.sin(w * da) * ed - w * np.sin(w * ca) * ec) / (1 + w ** 2)
    wsafe = np.where(w == 0, 1.0, w)
    psi = np.where(w == 0, (d - c)[:, None], (np.sin(w * da) - np.sin(w * ca)) / wsafe)
    return chi, psi


def _cos_setup(S: float, K, T: float, p: HestonParams, r: float, q: float, N: int, L: float):
    K = np.atleast_1d(np.asarray(K, dtype=float))
    x = np.log(S / K)
    c1, c2 = _cumulants(T, p, r, q)
    # the interval is centred on each strike's expected log-moneyness; one common width keeps the
    # frequency grid shared across strikes, so the characteristic function is evaluated once
    half = L * math.sqrt(c2)
    a, b = x + c1 - half, x + c1 + half
    uk = np.arange(N) * math.pi / (2 * half)
    phi = char_fn(uk, T, p, r, q)
    terms = (phi[None, :] * np.exp(1j * uk[None, :] * (x - a)[:, None])).real
    terms[:, 0] *= 0.5
    return K, a, b, uk, terms


def price(S: float, K, T: float, p: HestonParams, r: float = 0.0, q: float = 0.0, kind: str = "call",
          N: int = 256, L: float = 16.0) -> np.ndarray:
    """European option prices by the COS method (puts expanded directly, calls by put-call parity)."""
    K, a, b, uk, terms = _cos_setup(S, K, T, p, r, q, N, L)
    zero = np.zeros_like(a)
    chi, psi = _chi_psi(a, a, zero, uk)
    Vk = 2 / (b - a)[:, None] * (-chi + psi)                 # payoff K·(1 − e^y)⁺ on y = ln(S_T/K)
    put = K * math.exp(-r * T) * np.sum(terms * Vk, axis=1)
    put = np.maximum(put, np.maximum(K * math.exp(-r * T) - S * math.exp(-q * T), 0.0))
    if kind == "put":
        return put
    return put + S * math.exp(-q * T) - K * math.exp(-r * T)


def prob_above(S: float, K, T: float, p: HestonParams, r: float = 0.0, q: float = 0.0,
               N: int = 256, L: float = 16.0) -> np.ndarray:
    """Risk-neutral P(S_T > K): the COS density integrated over y = ln(S_T/K) > 0."""
    K, a, b, uk, terms = _cos_setup(S, K, T, p, r, q, N, L)
    _, psi = _chi_psi(a, np.zeros_like(a), b, uk)
    return np.clip(np.sum(terms * (2 / (b - a)[:, None]) * psi, axis=1), 0.0, 1.0)


def density(S: float, T: float, p: HestonParams, r: float = 0.0, q: float = 0.0, n: int = 201,
            width: float = 5.0, N: int = 256) -> tuple[np.ndarray, np.ndarray]:
    """Risk-neutral density of S_T on a grid of ±width standard deviations (prices, density per point)."""
    c1, c2 = _cumulants(T, p, r, q)
    half = 16.0 * math.sqrt(c2)
    a, b = c1 - half, c1 + half
    uk = np.arange(N) * math.pi / (b - a)
    phi = char_fn(uk, T, p, r, q)
    Fk = 2 / (b - a) * (phi * np.exp(-1j * uk * a)).real
    Fk[0] *= 0.5
    xs = np.linspace(c1 - width * math.sqrt(c2), c1 + width * math.sqrt(c2), n)
    f_x = np.maximum(np.cos(np.outer(xs - a, uk)) @ Fk, 0.0)          # density of X = ln(S_T/S_0)
    ST = S * np.exp(xs)
    return ST, f_x / ST


def _bs_vega(S, K, T, r, q, iv):
    d1 = (np.log(S / K) + (r - q + 0.5 * iv ** 2) * T) / (iv * math.sqrt(T))
    return S * math.exp(-q * T) * norm.pdf(d1) * math.sqrt(T)


# calibration bounds for (v0, κ, θ, σ, ρ)
PARAM_NAMES = ("v0", "kappa", "theta", "sigma", "rho")
PARAM_LO = np.array([1e-4, 0.05, 1e-4, 0.05, -0.99])
PARAM_HI = np.array([1.5, 25.0, 1.5, 6.0, 0.6])


def expected_avg_variance(p: HestonParams, T: float) -> float:
    """E[(1/T)∫₀ᵀ v_t dt] = θ + (v0 − θ)·(1 − e^{−κT})/(κT): the variance the model expects on average to expiry."""
    kt = p.kappa * T
    w = (1 - math.exp(-kt)) / kt if kt > 1e-8 else 1.0
    return p.theta + (p.v0 - p.theta) * w


def calibrate(S: float, K, T: float, mkt_price, mkt_iv, kind, r: float = 0.0, q: float = 0.0,
              starts: int = 4, seed: int = 0) -> dict | None:
    """Fit HestonParams to option quotes. `kind` is 'call'/'put' per quote (use out-of-the-money quotes).

    Minimises Σ ((model − market) / vega)², i.e. squared implied-volatility errors to first order, over
    v0 ∈ [1e-4, 1.5], κ ∈ [0.05, 25], θ ∈ [1e-4, 1.5], σ ∈ [0.05, 6], ρ ∈ [−0.99, 0.6], from `starts`
    starting points. Returns the best fit with its IV error, or None if fewer than 5 quotes."""
    K = np.asarray(K, float)
    mp = np.asarray(mkt_price, float)
    iv = np.asarray(mkt_iv, float)
    kind = np.broadcast_to(np.asarray(kind), K.shape)
    ok = np.isfinite(K) & np.isfinite(mp) & np.isfinite(iv) & (mp > 0) & (iv > 0)
    K, mp, iv, kind = K[ok], mp[ok], iv[ok], kind[ok]
    if len(K) < 5:
        return None
    vega = np.maximum(_bs_vega(S, K, T, r, q, iv), 1e-3 * S * math.sqrt(T))
    is_call = kind == "call"

    def model(x):
        p = HestonParams(*x)
        pc = price(S, K, T, p, r, q, "call")
        return np.where(is_call, pc, pc - S * math.exp(-q * T) + K * math.exp(-r * T))

    def resid(x):
        return (model(x) - mp) / vega

    atm = float(np.median(iv[np.argsort(np.abs(np.log(K / S)))[:3]]))
    lo, hi = PARAM_LO, PARAM_HI
    rng = np.random.default_rng(seed)
    x0s = [np.array([atm ** 2, 3.0, atm ** 2, 1.0, -0.6])]
    for _ in range(starts - 1):
        x0s.append(np.array([atm ** 2 * rng.uniform(0.6, 1.5), rng.uniform(0.5, 10), atm ** 2 * rng.uniform(0.5, 2),
                             rng.uniform(0.3, 3), rng.uniform(-0.9, 0.0)]))
    best = None
    for x0 in x0s:
        try:
            res = least_squares(resid, np.clip(x0, lo + 1e-9, hi - 1e-9), bounds=(lo, hi), method="trf",
                                x_scale="jac", max_nfev=400)
        except (ValueError, FloatingPointError):
            continue
        if best is None or res.cost < best.cost:
            best = res
    if best is None:
        return None
    p = HestonParams(*best.x)
    err = resid(best.x)
    return {"params": p, "rmse_vol_pts": float(100 * np.sqrt(np.mean(err ** 2))),
            "max_err_vol_pts": float(100 * np.max(np.abs(err))), "n_quotes": int(len(K)),
            "converged": bool(best.success),
            "at_bounds": [n for n, v, a, b in zip(PARAM_NAMES, best.x, PARAM_LO, PARAM_HI)
                          if v <= a + 1e-3 * (b - a) or v >= b - 1e-3 * (b - a)]}

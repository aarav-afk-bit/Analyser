"""
Realized GARCH (Hansen, Huang & Shek 2012), log-linear specification.

A GARCH model learns about today's variance only through today's squared
return, one noisy draw. Realized GARCH adds a realised measure x_t (here the
day's range-based variance plus the overnight gap) and models it jointly with
the return:

    r_t     = μ + √h_t · z_t,                        z_t ~ N(0, 1)
    log h_t = ω + β·log h_{t−1} + γ·log x_{t−1}                       (GARCH equation)
    log x_t = ξ + φ·log h_t + τ₁·z_t + τ₂·(z_t² − 1) + u_t,  u_t ~ N(0, σ_u²)   (measurement)

The measurement equation ties the realised measure to the latent variance (φ
near 1 when the measure is a good proxy) and τ(z) is the leverage function:
with τ₁ < 0 a negative return raises the measure, and through it tomorrow's
variance. Persistence is π = β + φ·γ.

The likelihood is the joint density of (r_t, x_t). In the log-linear form h_t
is a linear filter of past log x_t, so for fixed (μ, ω, β, γ) the whole path of
h is one recursive filter and the measurement parameters (ξ, φ, τ₁, τ₂, σ_u²)
follow by least squares. They are profiled out, and only four parameters are
searched numerically.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.signal import lfilter


@dataclass(frozen=True)
class RealizedGarch:
    mu: float
    omega: float
    beta: float
    gamma: float
    xi: float
    phi: float
    tau1: float
    tau2: float
    sigma_u: float
    loglik: float
    n: int
    last_log_h: float           # log h at the last observation
    last_log_x: float           # log x at the last observation

    @property
    def persistence(self) -> float:
        return self.beta + self.phi * self.gamma

    @property
    def half_life(self) -> float:
        p = self.persistence
        return math.log(0.5) / math.log(p) if 0 < p < 1 else float("inf")

    def as_dict(self) -> dict:
        d = asdict(self)
        d["persistence"] = self.persistence
        d["half_life_days"] = self.half_life
        return d

    def forecast_var(self, horizon: int = 1) -> np.ndarray:
        """E[h_{T+k}], k = 1…horizon. log h is Gaussian-AR(1) beyond one step, so the mean
        includes the log-normal correction for the variance of the log forecast."""
        lh = self.omega + self.beta * self.last_log_h + self.gamma * self.last_log_x
        var_lx = self.tau1 ** 2 + 2 * self.tau2 ** 2 + self.sigma_u ** 2     # Var(log x | h)
        out, v = [], 0.0
        for k in range(horizon):
            out.append(math.exp(lh + 0.5 * v))
            lh = self.omega + self.persistence * lh + self.gamma * self.xi
            v = self.persistence ** 2 * v + self.gamma ** 2 * var_lx
        return np.array(out)


def _log_h_path(log_x: np.ndarray, omega: float, beta: float, gamma: float, lh0: float) -> np.ndarray:
    """log h_t for t = 0…n−1 with log h_0 = lh0: log h_t = ω + β log h_{t−1} + γ log x_{t−1}."""
    drive = omega + gamma * log_x[:-1]
    zi = np.array([beta * lh0])
    rest = lfilter([1.0], [1.0, -beta], drive, zi=zi)[0]
    return np.concatenate([[lh0], rest])


def _profile(theta, r, log_x, lh0, return_all=False):
    mu, omega, beta, gamma = theta
    lh = _log_h_path(log_x, omega, beta, gamma, lh0)
    if not np.all(np.isfinite(lh)) or lh.max() > 5 or lh.min() < -40:
        return (1e10, None) if return_all else 1e10
    h = np.exp(lh)
    z = (r - mu) / np.sqrt(h)
    A = np.column_stack([np.ones_like(lh), lh, z, z * z - 1])
    coef, *_ = np.linalg.lstsq(A, log_x, rcond=None)
    u = log_x - A @ coef
    su2 = max(float(np.mean(u * u)), 1e-8)
    n = len(r)
    ll = -0.5 * (np.sum(lh + z * z) + n * math.log(su2) + n + 2 * n * math.log(2 * math.pi))
    if return_all:
        return -ll, (coef, su2, lh)
    return -ll


def fit_realized_garch(r: np.ndarray, x: np.ndarray, start: RealizedGarch | None = None) -> RealizedGarch:
    """Maximum likelihood (profile) for returns r and realised variances x (same days, x > 0)."""
    r = np.asarray(r, dtype=float)
    x = np.asarray(x, dtype=float)
    ok = np.isfinite(r) & np.isfinite(x) & (x > 0)
    r, x = r[ok], x[ok]
    if len(r) < 250:
        raise ValueError("Realized GARCH needs at least 250 days with a realised measure")
    log_x = np.log(x)
    lh0 = float(np.log(np.mean(r[:20] ** 2) + 1e-12))
    # map unconstrained → constrained: β ∈ (0, 1), γ ∈ (0, 1)
    def unpack(p):
        mu, omega, b, g = p
        return mu, omega, 1 / (1 + math.exp(-b)), 1 / (1 + math.exp(-g))

    def obj(p):
        return _profile(unpack(p), r, log_x, lh0)

    if start is not None:
        p0s = [np.array([start.mu, start.omega, math.log(start.beta / (1 - start.beta)),
                         math.log(start.gamma / (1 - start.gamma))])]
    else:
        p0s = []
        lv = float(np.log(np.var(r)))
        for b0, g0 in ((0.55, 0.40), (0.70, 0.30), (0.40, 0.55)):
            # choose ω so the stationary level of log h starts near log var(r)
            om = lv * (1 - b0) - g0 * float(np.mean(log_x))
            p0s.append(np.array([float(np.mean(r)), om, math.log(b0 / (1 - b0)), math.log(g0 / (1 - g0))]))
    best = None
    for p0 in p0s:
        res = minimize(obj, p0, method="Nelder-Mead", options={"xatol": 1e-7, "fatol": 1e-6, "maxiter": 3000})
        res = minimize(obj, res.x, method="BFGS", options={"gtol": 1e-6, "maxiter": 200})
        if best is None or res.fun < best.fun:
            best = res
    mu, omega, beta, gamma = unpack(best.x)
    nll, (coef, su2, lh) = _profile((mu, omega, beta, gamma), r, log_x, lh0, return_all=True)
    return RealizedGarch(mu=float(mu), omega=float(omega), beta=float(beta), gamma=float(gamma),
                         xi=float(coef[0]), phi=float(coef[1]), tau1=float(coef[2]), tau2=float(coef[3]),
                         sigma_u=math.sqrt(su2), loglik=float(-nll), n=int(len(r)),
                         last_log_h=float(lh[-1]), last_log_x=float(log_x[-1]))


def filter_log_h(m: RealizedGarch, x: np.ndarray, lh_anchor: float) -> np.ndarray:
    """Run the GARCH equation forward from log h = lh_anchor over realised measures x
    (the first x is the day of the anchor). Returns log h for each following day."""
    log_x = np.log(np.maximum(np.asarray(x, dtype=float), 1e-12))
    out, lh = [], lh_anchor
    for lx in log_x:
        lh = m.omega + m.beta * lh + m.gamma * lx
        out.append(lh)
    return np.array(out)

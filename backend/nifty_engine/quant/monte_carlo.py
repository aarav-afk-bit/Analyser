"""
Monte Carlo simulation engines.

simulate_sessions
    Filtered-historical-simulation (FHS) GARCH Monte Carlo for the next one or
    two sessions. Each session is split into an overnight gap and an intraday
    path (Brownian bridge on 5-minute steps), so the simulation gives the
    distribution of the open, high, low and close, plus touch probabilities for
    any price level. Shocks are bootstrapped from the GARCH standardised
    residuals, which keeps NIFTY's real fat tails and skew. Session-2 volatility
    reacts path-by-path to the session-1 shock through the fitted GJR-GARCH
    recursion (volatility clustering, leverage effect).

simulate_daily_to_horizon
    Daily-step FHS paths out to an option expiry.

Merton jump-diffusion
    Jump calibration from returns beyond 3 robust σ, and a terminal sampler used
    as a tail-risk cross-check.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .volatility import GarchResult

QUANTILES = (0.05, 0.10, 0.16, 0.25, 0.50, 0.75, 0.84, 0.90, 0.95)


@dataclass
class SessionSpec:
    mu: float                 # expected log return from the reference price to this session's close
    sigma: float              # σ of that log return (total: gap + intraday)
    gap_share: float = 0.3    # share of variance that arrives overnight (0 for a session already open)
    gap_mean: float = 0.0     # expected overnight gap (log), part of `mu`
    gap_sigma_mult: float = 1.0  # <1 when the gap is partly known (e.g. GIFT Nifty provided)
    known_open: float | None = None   # live mode: today's open is already known
    known_high: float | None = None
    known_low: float | None = None
    current_price: float | None = None  # live mode: last traded price
    frac_remaining: float = 1.0         # live mode: share of the session still to trade


def _draw(pool: np.ndarray | None, size, rng: np.random.Generator, nu: float = 5.0) -> np.ndarray:
    if pool is not None and len(pool) > 200:
        return rng.choice(pool, size=size, replace=True)
    t = rng.standard_t(nu, size=size)
    return t / np.sqrt(nu / (nu - 2))


def standardise_pool(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z, dtype=float)
    z = z[np.isfinite(z)]
    return (z - z.mean()) / z.std()


def simulate_sessions(S0: float, sessions: list[SessionSpec], pool: np.ndarray | None = None,
                      n_paths: int = 20_000, steps: int = 75, seed: int = 7,
                      garch: GarchResult | None = None, base_sigma2: float | None = None) -> list[dict]:
    """Simulate consecutive sessions. Returns per-session arrays: open, high, low, close."""
    rng = np.random.default_rng(seed)
    ref = np.full(n_paths, float(S0))
    out = []
    prev_shock = None
    for i, sp in enumerate(sessions):
        sigma = np.full(n_paths, sp.sigma)
        if i > 0 and garch is not None and prev_shock is not None and base_sigma2:
            # Path-wise GJR-GARCH update of the variance, relative to its expectation
            sc = garch.scale
            e = prev_shock * sc
            s2_prev = base_sigma2 * sc ** 2
            pathwise = garch.omega + (garch.alpha + garch.gamma * (e < 0)) * e ** 2 + garch.beta * s2_prev
            expected = garch.omega + garch.persistence * s2_prev
            sigma = sigma * np.sqrt(np.clip(pathwise / expected, 0.25, 9.0))
        gs = float(np.clip(sp.gap_share, 0.0, 0.95))
        if sp.known_open is not None:
            # session already open: the gap is known, only the rest of the intraday variance remains
            open_ = np.full(n_paths, float(sp.known_open))
            cur = float(sp.current_price) if sp.current_price is not None else float(sp.known_open)
            f = float(np.clip(sp.frac_remaining, 0.0, 1.0)) if sp.current_price is not None else 1.0
            start = float(np.log(cur / sp.known_open))
            intra_sigma = np.sqrt(1.0 - gs) * sigma * np.sqrt(f)
            intra_mean = (sp.mu - sp.gap_mean) * f
        else:
            e_gap = _draw(pool, n_paths, rng)
            gap = sp.gap_mean + np.sqrt(gs) * sigma * sp.gap_sigma_mult * e_gap
            open_ = ref * np.exp(gap)
            start = 0.0
            intra_sigma = np.sqrt(1.0 - gs) * sigma
            intra_mean = sp.mu - sp.gap_mean
        e_in = _draw(pool, n_paths, rng)
        rem = intra_mean + intra_sigma * e_in
        intraday = start + rem
        close = open_ * np.exp(intraday)
        # Brownian bridge from `start` to `intraday` for the high / low of the remaining session
        w = rng.standard_normal((n_paths, steps)).cumsum(axis=1) / np.sqrt(steps)
        frac = np.arange(1, steps + 1) / steps
        bridge = w - frac[None, :] * w[:, -1:]
        path = start + frac[None, :] * rem[:, None] + bridge * np.broadcast_to(intra_sigma, (n_paths,))[:, None]
        hi = np.maximum(path.max(axis=1), max(start, 0.0))
        lo = np.minimum(path.min(axis=1), min(start, 0.0))
        high = open_ * np.exp(hi)
        low = open_ * np.exp(lo)
        if sp.known_high is not None:
            high = np.maximum(high, sp.known_high)
        if sp.known_low is not None:
            low = np.minimum(low, sp.known_low)
        total = np.log(close / ref)
        prev_shock = total - sp.mu
        out.append({"open": open_, "high": high, "low": low, "close": close, "ref": ref.copy()})
        ref = close
    return out


def simulate_daily_to_horizon(S0: float, mus: np.ndarray, sigmas: np.ndarray, pool: np.ndarray | None = None,
                              n_paths: int = 20_000, seed: int = 11,
                              first_closes: np.ndarray | None = None) -> np.ndarray:
    """Daily close paths, shape (n_paths, n_days). If `first_closes` is given (e.g. from
    simulate_sessions) those columns are used as the first sessions of each path."""
    rng = np.random.default_rng(seed)
    n_days = len(mus)
    paths = np.empty((n_paths, n_days))
    start = 0
    level = np.full(n_paths, float(S0))
    if first_closes is not None:
        fc = np.atleast_2d(first_closes)
        if fc.shape[0] != n_paths:
            fc = fc.T
        k = min(fc.shape[1], n_days)
        paths[:, :k] = fc[:, :k]
        level = fc[:, k - 1].copy()
        start = k
    for d in range(start, n_days):
        e = _draw(pool, n_paths, rng)
        level = level * np.exp(mus[d] + sigmas[d] * e)
        paths[:, d] = level
    return paths


def bridge_extremes(a: np.ndarray, b: np.ndarray, sigma, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Exact draws of the maximum and minimum of a Brownian bridge in log price from `a` to `b`
    with total variance sigma² over the step: max = (a+b+√((b−a)² − 2σ² ln U))/2 (and the mirror
    for the minimum). Used to fill in the path between two simulated daily closes."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    s2 = np.asarray(sigma, dtype=float) ** 2
    d2 = (b - a) ** 2
    u1 = rng.random(a.shape)
    u2 = rng.random(a.shape)
    hi = 0.5 * (a + b + np.sqrt(d2 - 2 * s2 * np.log(np.maximum(u1, 1e-300))))
    lo = 0.5 * (a + b - np.sqrt(d2 - 2 * s2 * np.log(np.maximum(u2, 1e-300))))
    return hi, lo


def path_extremes(sessions: list[dict], daily_paths: np.ndarray | None, daily_sigmas: np.ndarray | None,
                  n_days: int, seed: int = 13) -> tuple[np.ndarray, np.ndarray]:
    """Running high and low of each path up to `n_days` sessions ahead: the simulated intraday
    high/low for the sessions in `sessions`, then a Brownian bridge between later daily closes."""
    k = min(len(sessions), max(n_days, 1))
    hi = np.max([sessions[i]["high"] for i in range(k)], axis=0)
    lo = np.min([sessions[i]["low"] for i in range(k)], axis=0)
    if daily_paths is not None and n_days > k:
        rng = np.random.default_rng(seed)
        lp = np.log(daily_paths)
        for d in range(k, n_days):
            h, l = bridge_extremes(lp[:, d - 1], lp[:, d], daily_sigmas[d], rng)
            hi = np.maximum(hi, np.exp(h))
            lo = np.minimum(lo, np.exp(l))
    return hi, lo


def summarize(x: np.ndarray, ref: float | None = None) -> dict:
    x = np.asarray(x, dtype=float)
    q = np.quantile(x, QUANTILES)
    out = {"mean": float(x.mean()), "median": float(np.median(x)), "std": float(x.std()),
           "quantiles": {f"p{int(round(k * 100))}": float(v) for k, v in zip(QUANTILES, q)}}
    if ref is not None:
        out["p_above_ref"] = float((x > ref).mean())
    return out


def histogram(x: np.ndarray, bins: int = 40, clip=(0.002, 0.998)) -> list[dict]:
    lo, hi = np.quantile(x, clip)
    counts, edges = np.histogram(np.clip(x, lo, hi), bins=bins, range=(lo, hi))
    dens = counts / counts.sum()
    return [{"x": float((edges[i] + edges[i + 1]) / 2), "p": float(dens[i])} for i in range(bins)]


def touch_probabilities(high: np.ndarray, low: np.ndarray, close: np.ndarray, levels: dict[str, float],
                        ref: float) -> list[dict]:
    rows = []
    for name, lvl in levels.items():
        if lvl is None or not np.isfinite(lvl):
            continue
        if lvl >= ref:
            p_touch = float((high >= lvl).mean())
            p_close = float((close >= lvl).mean())
            side = "above"
        else:
            p_touch = float((low <= lvl).mean())
            p_close = float((close <= lvl).mean())
            side = "below"
        rows.append({"level": name, "price": float(lvl), "side": side,
                     "p_touch": p_touch, "p_close_beyond": p_close})
    rows.sort(key=lambda r: r["price"], reverse=True)
    return rows


# ── Merton jump-diffusion ───────────────────────────────────────────────────

def calibrate_merton(returns: np.ndarray, threshold: float = 3.0) -> dict:
    r = np.asarray(returns, dtype=float)
    r = r[np.isfinite(r)]
    med = np.median(r)
    robust_sd = 1.4826 * np.median(np.abs(r - med))
    jumps = r[np.abs(r - med) > threshold * robust_sd]
    normal = r[np.abs(r - med) <= threshold * robust_sd]
    lam = len(jumps) / len(r)
    return {
        "lambda_per_day": float(lam),
        "jumps_per_year": float(lam * 252),
        "jump_mean": float(jumps.mean()) if len(jumps) else 0.0,
        "jump_sd": float(jumps.std()) if len(jumps) > 1 else 0.0,
        "diffusion_sigma": float(normal.std()),
        "n_jumps": int(len(jumps)),
    }


def merton_terminal(S0: float, days: int, diffusion_sigma: float, lam: float, jump_mean: float,
                    jump_sd: float, mu: float = 0.0, n_paths: int = 20_000, seed: int = 5) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n_jumps = rng.poisson(lam * days, n_paths)
    jump_total = jump_mean * n_jumps + jump_sd * np.sqrt(n_jumps) * rng.standard_normal(n_paths)
    diff = mu * days + diffusion_sigma * np.sqrt(days) * rng.standard_normal(n_paths)
    # remove the jump drift so the jump component is mean-neutral in price terms
    k = np.exp(jump_mean + 0.5 * jump_sd ** 2) - 1
    comp = -lam * days * k
    return S0 * np.exp(diff + jump_total + comp)


def mc_european_price(S0: float, K: float, T: float, r: float, sigma: float, q: float = 0.0,
                      kind: str = "call", n_paths: int = 200_000, seed: int = 3) -> tuple[float, float]:
    """Risk-neutral GBM Monte Carlo price with antithetic variates (validates Black-Scholes)."""
    rng = np.random.default_rng(seed)
    z = rng.standard_normal(n_paths // 2)
    z = np.concatenate([z, -z])
    ST = S0 * np.exp((r - q - 0.5 * sigma ** 2) * T + sigma * np.sqrt(T) * z)
    cp = 1.0 if kind == "call" else -1.0
    pay = np.exp(-r * T) * np.maximum(cp * (ST - K), 0.0)
    return float(pay.mean()), float(pay.std() / np.sqrt(len(pay)))

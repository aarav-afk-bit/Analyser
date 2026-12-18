"""
The market's distribution next to the engine's.

An SVI smile fitted to the chain's out-of-the-money quotes gives, in closed form,
the risk-neutral density of the expiry price (quant/svi.py). This module fits
it and sets it beside the engine's own simulated expiry distribution: quantiles,
spread, skew and tail odds.

The two are different objects. The risk-neutral distribution is the one under
which today's option prices are fair; it carries the premium sellers charge
for crash risk, so its left tail is normally fatter than the real-world one.
A gap between the two is therefore a statement about risk premia as much as
about the engine's view, and not by itself a trading edge.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde, kurtosis, skew

from .config import MarketConventions
from .data import OptionChain
from .quant import svi

QUANTILES = (0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95)


def _mid(row: pd.Series, side: str) -> float:
    bid, ask, ltp = row.get(f"{side}_bid"), row.get(f"{side}_ask"), row.get(f"{side}_ltp")
    if pd.notna(bid) and pd.notna(ask) and bid > 0 and ask > 0 and ask >= bid:
        return float((bid + ask) / 2)
    return float(ltp) if pd.notna(ltp) and ltp > 0 else float("nan")


def fit_svi_chain(chain: OptionChain, spot: float, T: float, market: MarketConventions, min_quotes: int = 6,
                  min_premium: float = 0.5) -> dict | None:
    """Fit raw SVI to the chain's out-of-the-money implied vols (puts below the forward, calls
    above). Needs IVs filled in (options.fill_chain_iv). None for a model chain or too few quotes."""
    if chain.is_model or T <= 0:
        return None
    F = float(chain.forward) if getattr(chain, "forward", None) else \
        spot * math.exp((market.risk_free_rate - market.dividend_yield) * T)
    k, iv = [], []
    for _, row in chain.table.iterrows():
        K = float(row["strike"])
        side = "pe" if K < F else "ce"
        v, prem = row.get(f"{side}_iv"), _mid(row, side)
        if pd.notna(v) and 1.0 < v < 300.0 and np.isfinite(prem) and prem >= min_premium:
            k.append(math.log(K / F))
            iv.append(v / 100)
    k, iv = np.array(k), np.array(iv)
    if len(k) < min_quotes or (k < 0).sum() < 2 or (k > 0).sum() < 2:
        return None
    fit = svi.calibrate(k, iv, T)
    if fit is None:
        return None
    fit["forward"] = F
    fit["T"] = T
    fit["k_range"] = [float(k.min()), float(k.max())]
    return fit


def _engine_density(x_log: np.ndarray, grid_log: np.ndarray) -> np.ndarray:
    """Smoothed density of the engine's log-returns (Scott bandwidth), on a log grid."""
    x = x_log[np.isfinite(x_log)]
    if len(x) > 20000:
        x = np.random.default_rng(0).choice(x, 20000, replace=False)
    if len(x) < 10 or np.std(x) <= 0:
        return np.zeros_like(grid_log)
    return gaussian_kde(x)(grid_log)


def compare(fit: dict, spot: float, T: float, S_exp: np.ndarray, n_points: int = 121) -> dict:
    """Risk-neutral (SVI) vs engine expiry distribution."""
    p: svi.SVIParams = fit["params"]
    F = fit["forward"]
    dist = svi.rn_distribution(F, T, p)
    S_exp = np.asarray(S_exp, dtype=float)
    S_exp = S_exp[np.isfinite(S_exp) & (S_exp > 0)]
    q_rn = svi.quantile(dist, F, QUANTILES)
    q_en = np.quantile(S_exp, QUANTILES)
    r_en = np.log(S_exp / F)
    sd_rn, sd_en = dist["sd_log"], float(np.std(r_en))

    tails = []
    for n_sd in (1.0, 2.0):
        lo, hi = F * math.exp(-n_sd * sd_rn), F * math.exp(n_sd * sd_rn)
        p_lo_rn = float(1 - svi.prob_above(lo, F, p))
        p_hi_rn = float(svi.prob_above(hi, F, p))
        tails.append({"move_sd": n_sd, "below": float(lo), "above": float(hi),
                      "p_below_rn": p_lo_rn, "p_below_engine": float((S_exp < lo).mean()),
                      "p_above_rn": p_hi_rn, "p_above_engine": float((S_exp > hi).mean())})

    lo_q = min(float(svi.quantile(dist, F, 0.002)), float(np.quantile(S_exp, 0.002)))
    hi_q = max(float(svi.quantile(dist, F, 0.998)), float(np.quantile(S_exp, 0.998)))
    S_grid = np.linspace(lo_q, hi_q, n_points)
    k_grid = np.log(S_grid / F)
    dens_rn = np.maximum(svi.density_k(k_grid, p), 0.0) / S_grid           # per point of index
    dens_en = _engine_density(r_en, k_grid) / S_grid
    step = S_grid[1] - S_grid[0]

    out = {
        "forward": F, "params": p.as_dict(), "rmse_vol_pts": fit["rmse_vol_pts"],
        "max_err_vol_pts": fit["max_err_vol_pts"], "n_quotes": fit["n_quotes"],
        "k_range": fit["k_range"], "butterfly": fit["butterfly"], "repaired": fit["repaired"],
        "density_mass": dist["mass"], "mean_over_forward": dist["mean_over_forward"],
        "quantiles": [{"q": q, "rn": float(a), "engine": float(b)} for q, a, b in zip(QUANTILES, q_rn, q_en)],
        "sd_log_rn": sd_rn, "sd_log_engine": sd_en,
        "vol_ann_rn": sd_rn / math.sqrt(T), "vol_ann_engine": sd_en / math.sqrt(T),
        "skew_rn": dist["skew_log"], "skew_engine": float(skew(r_en)),
        "excess_kurt_rn": dist["excess_kurt_log"], "excess_kurt_engine": float(kurtosis(r_en)),
        "tails": tails,
        "curve": [{"x": float(s), "rn": float(a * step * 100), "engine": float(b * step * 100)}
                  for s, a, b in zip(S_grid, dens_rn, dens_en)],
    }
    def pct(x):
        return "under 0.1%" if x < 0.001 else f"{100 * x:.1f}%"

    t2 = tails[1]
    arb = ("no butterfly arbitrage" if fit["butterfly"]["arbitrage_free"] else
           "butterfly arbitrage could not be removed — read the tails with care")
    out["read"] = (
        f"SVI smile on {fit['n_quotes']} out-of-the-money quotes (fit error {fit['rmse_vol_pts']:.2f} vol pts, "
        f"{arb}{'; repaired' if fit['repaired'] else ''}). To expiry the market prices a "
        f"{100 * out['vol_ann_rn']:.1f}% annualised spread against the engine's {100 * out['vol_ann_engine']:.1f}%, "
        f"log-return skew {out['skew_rn']:+.2f} against {out['skew_engine']:+.2f}, and a fall of more than "
        f"{100 * (1 - t2['below'] / F):.1f}% at {pct(t2['p_below_rn'])} against "
        f"{pct(t2['p_below_engine'])}. Risk-neutral odds include the premium option sellers charge for "
        "crash risk, so a fatter market left tail is normal and not by itself an edge.")
    return out


def risk_neutral_view(chain: OptionChain, spot: float, T: float, market: MarketConventions,
                      S_exp: np.ndarray) -> dict | None:
    fit = getattr(chain, "svi", None) or fit_svi_chain(chain, spot, T, market)
    if fit is None:
        return None
    return compare(fit, spot, T, S_exp)

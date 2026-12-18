"""
Options desk.

* Chain analytics: PCR (OI and volume), max pain, call/put OI walls, fresh
  writing, ATM IV, skew, straddle-implied move.
* Smile fit: for a real chain, the quadratic smile IV(x) = atm·(1 + skew·x + curv·x²)
  is fitted to the out-of-the-money quotes, so strikes without a usable quote
  are priced off today's actual skew instead of a textbook one.
* Model chain: when no live chain is supplied, premiums are Black-Scholes
  estimates from India VIX with a typical NIFTY put skew — clearly flagged.
* Strategy lab: defined-risk strategies (long call/put, debit and credit
  spreads, long straddle/strangle, iron condor, iron fly) evaluated under the
  engine's own forecast distribution (not the risk-neutral one):
    - P&L at the next session's close (Black-Scholes revaluation with a
      spot-vol beta for IV), and at expiry (payoff on simulated paths)
    - expected value after costs, probability of profit, CVaR(5%),
      max profit / loss, breakevens, net Greeks
* Strike ladder: for strikes around the money, the engine's probability of
  finishing above each strike at expiry and of touching it before expiry,
  next to the market's risk-neutral probabilities implied by the chain's
  prices (−∂C/∂K, so the skew is included).
* Recommendation & risk management: ranks strategies by edge per rupee at
  risk, sizes them with a fixed-fractional cap and fractional Kelly, and
  writes an exit plan. Says "no trade" when nothing clears costs.
"""

from __future__ import annotations

import datetime as dt
import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .config import CostModel, MarketConventions, RiskConfig
from .data import CHAIN_COLUMNS, OptionChain
from .quant import heston, svi
from .quant.black_scholes import bs_greeks, bs_price, implied_vol


# ── Chain analytics ─────────────────────────────────────────────────────────

def model_iv(K, F: float, atm_iv: float, T: float, skew: float = -0.10, smile: float = 0.035):
    """Stylised NIFTY smile: IV(k) = atm·(1 + skew·x + smile·x²), x = ln(K/F)/(atm·√T)."""
    K = np.asarray(K, dtype=float)
    x = np.log(K / F) / max(atm_iv * math.sqrt(max(T, 1e-6)), 1e-6)
    x = np.clip(x, -4, 4)
    return np.maximum(atm_iv * (1 + skew * x + smile * x * x), 0.03)


def fit_smile(chain: OptionChain, spot: float, T: float, market: MarketConventions, min_points: int = 5,
              min_premium: float = 0.5) -> dict | None:
    """Fit IV(K) = atm·(1 + skew·x + curv·x²), x = ln(K/F)/(atm·√T), to out-of-the-money quotes.

    Uses puts below the forward and calls above it (the liquid side), ignores quotes under
    `min_premium` points (tick-size noise) and |x| > 4, and down-weights the far wings. The
    standardised moneyness x depends on atm, so the weighted least-squares fit is iterated.
    Returns None when the chain has too few usable quotes on either side of the forward."""
    if chain.is_model:
        return None
    t = chain.table
    F, _ = carry(chain, spot, T, market)
    K, iv = [], []
    for _, row in t.iterrows():
        k = float(row["strike"])
        side = "pe" if k < F else "ce"
        v, prem = row.get(f"{side}_iv"), _mid(row, side)
        if pd.notna(v) and 1.0 < v < 300.0 and np.isfinite(prem) and prem >= min_premium:
            K.append(k)
            iv.append(v / 100)
    K, iv = np.array(K), np.array(iv)
    if len(K) < min_points or (K < F).sum() < 2 or (K > F).sum() < 2:
        return None
    sqT = math.sqrt(max(T, 1e-6))
    atm = float(np.median(iv[np.argsort(np.abs(K - F))[:3]]))
    coef = None
    for _ in range(4):
        x = np.log(K / F) / (atm * sqT)
        keep = np.abs(x) <= 4
        if keep.sum() < min_points:
            return None
        xk, yk = x[keep], iv[keep]
        w = 1 / (1 + xk ** 2 / 4)
        A = np.column_stack([np.ones_like(xk), xk, xk ** 2]) * np.sqrt(w)[:, None]
        coef, *_ = np.linalg.lstsq(A, yk * np.sqrt(w), rcond=None)
        if coef[0] <= 0.01:
            return None
        coef[2] = max(coef[2], 0.0)                          # a smile, never a frown
        atm = float(coef[0])
    x = np.log(K / F) / (atm * sqT)
    keep = np.abs(x) <= 4
    fit = coef[0] + coef[1] * x[keep] + coef[2] * x[keep] ** 2
    rmse = float(np.sqrt(np.mean((fit - iv[keep]) ** 2)))
    skew, curv = float(coef[1] / atm), float(coef[2] / atm)
    return {"atm_iv": atm, "skew": skew, "curvature": curv, "forward": F, "n_quotes": int(keep.sum()),
            "rmse_vol_pts": 100 * rmse,
            "iv_down_1sd": float(model_iv(F * math.exp(-atm * sqT), F, atm, T, skew, curv)),
            "iv_up_1sd": float(model_iv(F * math.exp(atm * sqT), F, atm, T, skew, curv)),
            "x_range": [float(x[keep].min()), float(x[keep].max())]}


def smile_iv(chain: OptionChain, K, F: float, atm_iv: float, T: float):
    """IV for strike(s) K without a quote: the chain's arbitrage-free SVI fit when there is one, else its
    quadratic smile, else the stylised default.

    SVI goes first because unquoted strikes are mostly beyond the quoted range, and there the quadratic
    smile underfits: on held-out wing strikes of synthetic chains its error was 1.2–1.7 vol points
    against SVI's 0.3–0.6 (backtest/overfitting/NEW_ENGINES_AUDIT.md, section 3)."""
    fit = getattr(chain, "svi", None)
    if fit:
        k = np.log(np.asarray(K, dtype=float) / fit["forward"])
        return np.clip(svi.implied_vol(k, fit["T"], fit["params"]), 0.03, 3.0)
    sm = chain.smile
    if sm:
        return model_iv(K, F, sm["atm_iv"], T, sm["skew"], sm["curvature"])
    return model_iv(K, F, atm_iv, T)


def model_chain(spot: float, atm_iv: float, T: float, market: MarketConventions, width: int = 30,
                expiry: dt.date | None = None) -> OptionChain:
    step = market.strike_step
    atm = round(spot / step) * step
    strikes = atm + step * np.arange(-width, width + 1)
    F = spot * math.exp((market.risk_free_rate - market.dividend_yield) * T)
    iv = model_iv(strikes, F, atm_iv, T)
    tbl = pd.DataFrame({c: np.nan for c in CHAIN_COLUMNS}, index=range(len(strikes)))
    tbl["strike"] = strikes
    tbl["ce_ltp"] = bs_price(spot, strikes, T, market.risk_free_rate, iv, market.dividend_yield, "call")
    tbl["pe_ltp"] = bs_price(spot, strikes, T, market.risk_free_rate, iv, market.dividend_yield, "put")
    tbl["ce_iv"] = tbl["pe_iv"] = iv * 100
    return OptionChain(table=tbl, expiry=expiry, underlying=spot, source="model", is_model=True,
                       notes=["Premiums are Black-Scholes estimates from India VIX with a typical put skew — "
                              "check live quotes before trading."])


def _mid(row: pd.Series, side: str) -> float:
    if bool(row.get(f"{side}_bad", False)):
        return float("nan")
    bid, ask, ltp = row.get(f"{side}_bid"), row.get(f"{side}_ask"), row.get(f"{side}_ltp")
    if pd.notna(bid) and pd.notna(ask) and bid > 0 and ask > 0 and ask >= bid:
        return float((bid + ask) / 2)
    return float(ltp) if pd.notna(ltp) and ltp > 0 else float("nan")


def _two_sided(row: pd.Series, side: str) -> bool:
    bid, ask = row.get(f"{side}_bid"), row.get(f"{side}_ask")
    return bool(pd.notna(bid) and pd.notna(ask) and bid > 0 and ask >= bid)


def carry(chain: OptionChain | None, spot: float, T: float, market: MarketConventions) -> tuple[float, float]:
    """(forward, effective dividend yield) for pricing: the chain's parity forward when it has one,
    else spot carried at the configured rate and dividend yield."""
    r = market.risk_free_rate
    if chain is not None and chain.forward and T > 0:
        return float(chain.forward), float(r - math.log(chain.forward / spot) / T)
    return spot * math.exp((r - market.dividend_yield) * T), market.dividend_yield


def parity_forward(chain: OptionChain, spot: float, T: float, market: MarketConventions,
                   n_strikes: int = 5, max_basis: float = 0.05) -> dict | None:
    """Forward implied by put-call parity, C − P = e^{−rT}(F − K), on the strikes nearest spot.

    Uses two-sided quotes when there are at least two such strikes (last prices are not synchronous across
    strikes), else last prices. The median across strikes resists one bad quote. None when no strike has
    both a call and a put price, or the result is more than `max_basis` from spot (a broken chain)."""
    if chain.is_model or T <= 0:
        return None
    t = chain.table.copy()
    t = t.iloc[(t["strike"] - spot).abs().argsort()]
    est = {"two-sided quotes": [], "last prices": []}
    for _, row in t.iterrows():
        c, p = _mid(row, "ce"), _mid(row, "pe")
        if not (np.isfinite(c) and np.isfinite(p)):
            continue
        key = "two-sided quotes" if _two_sided(row, "ce") and _two_sided(row, "pe") else "last prices"
        est[key].append(float(row["strike"]) + (c - p) * math.exp(market.risk_free_rate * T))
    src = "two-sided quotes" if len(est["two-sided quotes"]) >= 2 else "last prices"
    vals = est[src][:n_strikes] if src == "two-sided quotes" else (est["two-sided quotes"] + est["last prices"])[:n_strikes]
    if not vals:
        return None
    F = float(np.median(vals))
    if abs(F / spot - 1) > max_basis:
        return None
    return {"forward": F, "basis_pts": F - spot, "n_strikes": len(vals), "from": src,
            "spread_pts": float(np.max(vals) - np.min(vals)),
            "implied_carry": float(math.log(F / spot) / T)}


def arbitrage_filter(chain: OptionChain, spot: float, T: float, market: MarketConventions,
                     max_rel_spread: float = 0.6, tol: float = 0.5) -> dict:
    """Mark quotes that cannot be right (or cannot be used) so no IV, smile point or price comes from them.

    Flags per side: below intrinsic value or above the no-arbitrage ceiling on the chain's forward; a bid/ask
    spread wider than `max_rel_spread` of the mid and more than 2 points; and, for neighbouring strikes,
    a call (put) that is cheaper (dearer) than the next strike up by more than `tol`, or a vertical spread
    worth more than the strike gap; the less liquid quote of the pair is the one dropped. `tol` is in index
    points (tick size and rounding). Adds boolean `ce_bad` / `pe_bad` columns; returns counts by reason."""
    t = chain.table
    t["ce_bad"], t["pe_bad"] = False, False
    if chain.is_model:
        return {}
    F, _ = carry(chain, spot, T, market)
    df = math.exp(-market.risk_free_rate * T)
    reasons: dict[str, int] = {}

    def flag(i, side, why):
        if not t.at[i, f"{side}_bad"]:
            t.at[i, f"{side}_bad"] = True
            reasons[why] = reasons.get(why, 0) + 1

    for i, row in t.iterrows():
        K = float(row["strike"])
        for side in ("ce", "pe"):
            m = _mid(row, side)
            if not np.isfinite(m):
                continue
            intrinsic = df * max(F - K, 0.0) if side == "ce" else df * max(K - F, 0.0)
            ceiling = df * F if side == "ce" else df * K
            if m < intrinsic - tol or m > ceiling:
                flag(i, side, "outside no-arbitrage bounds")
            elif _two_sided(row, side) and (row[f"{side}_ask"] - row[f"{side}_bid"]) > max(max_rel_spread * m, 2.0):
                flag(i, side, "bid/ask spread too wide")

    def liquidity(i, side):
        return float(np.nansum([t.at[i, f"{side}_oi"], t.at[i, f"{side}_volume"]]))

    order = t.sort_values("strike").index.to_list()
    for side, sign in (("ce", 1), ("pe", -1)):
        for _ in range(3):                    # a dropped quote can expose the next violation
            live = [i for i in order if not t.at[i, f"{side}_bad"] and np.isfinite(_mid(t.loc[i], side))]
            bad_pair = False
            for a, b in zip(live, live[1:]):
                gap = float(t.at[b, "strike"] - t.at[a, "strike"])
                d = sign * (_mid(t.loc[a], side) - _mid(t.loc[b], side))    # must lie in [0, e^{-rT}·gap]
                if d < -tol or d > df * gap + tol:
                    worse = a if liquidity(a, side) < liquidity(b, side) else b
                    flag(worse, side, "out of line with the neighbouring strike")
                    bad_pair = True
            if not bad_pair:
                break
    return reasons


def fill_chain_iv(chain: OptionChain, spot: float, T: float, market: MarketConventions) -> None:
    """Find the parity forward, drop quotes that cannot be right, and compute IVs (percent units, like NSE).

    With a parity forward, every IV with a usable premium is recomputed on that forward, so calls and puts
    at the same strike agree and the futures basis (dividends, funding) is not mistaken for skew. The
    exchange's own figures are kept as `ce_iv_src` / `pe_iv_src`. Flagged quotes get no IV."""
    t = chain.table
    pf = parity_forward(chain, spot, T, market) if not chain.is_model else None
    chain.forward = pf["forward"] if pf else None
    filt = arbitrage_filter(chain, spot, T, market)
    _, q_eff = carry(chain, spot, T, market)
    for side, kind in (("ce", "call"), ("pe", "put")):
        t[f"{side}_iv_src"] = t[f"{side}_iv"]
        for i in t.index:
            if t.at[i, f"{side}_bad"]:
                t.at[i, f"{side}_iv"] = np.nan
                continue
            have = pd.notna(t.at[i, f"{side}_iv"]) and t.at[i, f"{side}_iv"] > 0
            if have and pf is None:
                continue
            p = _mid(t.loc[i], side)
            iv = implied_vol(p, spot, float(t.at[i, "strike"]), T, market.risk_free_rate, q_eff, kind)
            if np.isfinite(iv):
                t.at[i, f"{side}_iv"] = iv * 100
            elif not have:
                t.at[i, f"{side}_iv"] = np.nan
    if pf:
        chain.notes.append(f"Forward from put-call parity on {pf['n_strikes']} strikes near spot ({pf['from']}): "
                           f"{pf['forward']:,.1f}, {pf['basis_pts']:+.1f} points from spot. IVs are computed on this "
                           f"forward, so dividends and funding are not mistaken for skew.")
    n_bad = sum(filt.values())
    if n_bad:
        chain.notes.append(f"Ignored {n_bad} quote(s) that cannot be right or are too wide to use ("
                           + "; ".join(f"{v} {k}" for k, v in filt.items()) + "): no IV, smile point or "
                           "strategy price comes from them.")


def chain_analytics(chain: OptionChain, spot: float, T: float, market: MarketConventions) -> dict:
    t = chain.table.copy()
    step = market.strike_step
    atm = float(t.iloc[(t["strike"] - spot).abs().argsort().iloc[0]]["strike"])
    row = t[t["strike"] == atm].iloc[0]
    ivs = [v for v in (row["ce_iv"], row["pe_iv"]) if pd.notna(v) and v > 0]
    atm_iv = float(np.mean(ivs)) / 100 if ivs else float("nan")
    straddle = _mid(row, "ce") + _mid(row, "pe")
    out = {
        "source": chain.source, "is_model": chain.is_model, "expiry": chain.expiry, "atm_strike": atm,
        "atm_iv": atm_iv, "atm_straddle": straddle,
        "straddle_implied_move_pts": straddle * math.sqrt(math.pi / 2) if np.isfinite(straddle) else None,
        "iv_implied_move_pts": spot * atm_iv * math.sqrt(T) if np.isfinite(atm_iv) else None,
    }
    if np.isfinite(atm_iv):
        em = spot * atm_iv * math.sqrt(T)
        kp = round((spot - em) / step) * step
        kc = round((spot + em) / step) * step
        piv = t.loc[t["strike"] == kp, "pe_iv"]
        civ = t.loc[t["strike"] == kc, "ce_iv"]
        if len(piv) and len(civ) and pd.notna(piv.iloc[0]) and pd.notna(civ.iloc[0]):
            out["skew_1sd_put_minus_call_pts"] = float(piv.iloc[0] - civ.iloc[0])
    if chain.has_oi:
        ce_oi, pe_oi = t["ce_oi"].fillna(0), t["pe_oi"].fillna(0)
        out["pcr_oi"] = float(pe_oi.sum() / ce_oi.sum()) if ce_oi.sum() > 0 else None
        cv, pv = t["ce_volume"].fillna(0).sum(), t["pe_volume"].fillna(0).sum()
        out["pcr_volume"] = float(pv / cv) if cv > 0 else None
        strikes = t["strike"].to_numpy()
        pain = [float((ce_oi * np.maximum(k - strikes, 0)).sum() + (pe_oi * np.maximum(strikes - k, 0)).sum())
                for k in strikes]
        out["max_pain"] = float(strikes[int(np.argmin(pain))])
        above, below = t[t["strike"] > spot], t[t["strike"] < spot]
        out["call_walls"] = above.nlargest(3, "ce_oi")[["strike", "ce_oi"]].to_dict("records")
        out["put_walls"] = below.nlargest(3, "pe_oi")[["strike", "pe_oi"]].to_dict("records")
        if t["ce_chg_oi"].notna().any():
            out["fresh_call_writing"] = t.nlargest(3, "ce_chg_oi")[["strike", "ce_chg_oi"]].to_dict("records")
            out["fresh_put_writing"] = t.nlargest(3, "pe_chg_oi")[["strike", "pe_chg_oi"]].to_dict("records")
        pcr = out["pcr_oi"] or 1.0
        out["pcr_read"] = ("Very high PCR — heavy put writing; supportive, but crowded (contrarian caution)" if pcr > 1.6 else
                           "High PCR — put writers confident; supportive bias" if pcr > 1.2 else
                           "Low PCR — call writing dominates; resistance overhead" if pcr < 0.7 else
                           "Neutral PCR")
    else:
        out["oi_note"] = "No open-interest data (model chain or OI not supplied): PCR, max pain and OI walls unavailable."
    if chain.forward:
        out["forward"] = float(chain.forward)
        out["forward_basis_pts"] = float(chain.forward - spot)
    if chain.smile:
        sm = chain.smile
        out["smile"] = sm
        out["smile_read"] = (f"Fitted smile on {sm['n_quotes']} out-of-the-money quotes (fit error "
                             f"{sm['rmse_vol_pts']:.2f} vol pts): IV {100 * sm['iv_down_1sd']:.1f}% one σ below the "
                             f"forward, {100 * sm['atm_iv']:.1f}% at the money, {100 * sm['iv_up_1sd']:.1f}% one σ above.")
    if getattr(chain, "svi", None):
        out["unquoted_strikes_priced_with"] = "svi"
        out["smile_read"] = (out.get("smile_read", "") + " Strikes without a quote are priced on the arbitrage-free "
                             f"SVI fit (error {chain.svi['rmse_vol_pts']:.2f} vol pts), which extrapolates into the "
                             "wings better than the quadratic smile.").strip()
    elif chain.smile:
        out["unquoted_strikes_priced_with"] = "quadratic smile"
    return out


def fit_heston(chain: OptionChain, spot: float, T: float, market: MarketConventions, min_quotes: int = 8,
               min_premium: float = 0.5) -> dict | None:
    """Calibrate the Heston stochastic-volatility model to the chain's out-of-the-money quotes.

    Puts below the forward and calls above it, premiums of at least `min_premium` points, IV between 1% and
    300%. Returns the parameters, the fit error in vol points and a plain-language read, or None for model
    chains and chains with fewer than `min_quotes` usable quotes."""
    if chain.is_model:
        return None
    r, q = market.risk_free_rate, market.dividend_yield
    F = spot * math.exp((r - q) * T)
    K, prem, iv, kind = [], [], [], []
    for _, row in chain.table.iterrows():
        k = float(row["strike"])
        side = "pe" if k < F else "ce"
        v, m = row.get(f"{side}_iv"), _mid(row, side)
        if pd.notna(v) and 1.0 < v < 300.0 and np.isfinite(m) and m >= min_premium:
            K.append(k)
            prem.append(m)
            iv.append(v / 100)
            kind.append("put" if side == "pe" else "call")
    if len(K) < min_quotes:
        return None
    fit = heston.calibrate(spot, K, T, prem, iv, kind, r, q)
    if fit is None:
        return None
    p = fit["params"]
    out = {**{k: float(v) for k, v in p.as_dict().items()}, "rmse_vol_pts": fit["rmse_vol_pts"],
           "max_err_vol_pts": fit["max_err_vol_pts"], "n_quotes": fit["n_quotes"], "converged": fit["converged"],
           "spot_vol": math.sqrt(p.v0), "long_run_vol": math.sqrt(p.theta),
           "avg_vol_to_expiry": math.sqrt(heston.expected_avg_variance(p, T)),
           "half_life_days": math.log(2) / p.kappa * 252, "at_bounds": fit["at_bounds"]}
    out["read"] = (f"Heston fit on {fit['n_quotes']} quotes (error {fit['rmse_vol_pts']:.2f} vol pts): expected average "
                   f"vol to expiry {100 * out['avg_vol_to_expiry']:.1f}%, vol-of-vol {p.sigma:.2f}, price–vol "
                   f"correlation {p.rho:+.2f}"
                   + (" — the market prices sharp volatility spikes on falls" if p.rho < -0.5 else "")
                   + ". With one expiry the mean-reversion speed and long-run level are only loosely pinned down.")
    if fit["at_bounds"]:
        out["read"] += (" Some parameters sit at their limits (" + ", ".join(fit["at_bounds"]) + "): Heston can only "
                        "match a smile this steep at this short an expiry with extreme values, so read them as a "
                        "fit to the quotes, not as measurements; the instantaneous vol "
                        f"({100 * out['spot_vol']:.1f}%) in particular is not meaningful here.")
    out["_params"] = p
    return out


# ── Strike ladder ───────────────────────────────────────────────────────────

def _otm_iv_curve(chain: OptionChain, F: float):
    """(strikes, IVs as decimals) from out-of-the-money quotes: puts below the forward, calls above."""
    t = chain.table.sort_values("strike")
    K, iv = [], []
    for _, row in t.iterrows():
        k = float(row["strike"])
        v = row.get("pe_iv") if k < F else row.get("ce_iv")
        if pd.notna(v) and 1.0 < v < 300.0:
            K.append(k)
            iv.append(v / 100)
    return np.array(K), np.array(iv)


def market_prob_above(chain: OptionChain, K: np.ndarray, spot: float, T: float, market: MarketConventions,
                      atm_iv: float) -> np.ndarray:
    """Risk-neutral P(S_T > K) = −e^{rT}·∂C/∂K, from call prices on the chain's own IV curve
    (interpolated across strikes, flat beyond the quoted range), so the skew is included."""
    r = market.risk_free_rate
    F, q = carry(chain, spot, T, market)
    ks, ivs = _otm_iv_curve(chain, F)
    K = np.asarray(K, dtype=float)
    h = market.strike_step / 2

    def iv_at(x):
        if len(ks) >= 2:
            return np.interp(x, ks, ivs)
        return model_iv(x, F, atm_iv, T)

    c_lo = bs_price(spot, K - h, T, r, iv_at(K - h), q, "call")
    c_hi = bs_price(spot, K + h, T, r, iv_at(K + h), q, "call")
    return np.clip(-(c_hi - c_lo) / (2 * h) * math.exp(r * T), 0.0, 1.0)


def strike_ladder(chain: OptionChain, spot: float, T: float, market: MarketConventions, atm_iv: float,
                  S_exp: np.ndarray, path_high: np.ndarray, path_low: np.ndarray, move_sigma: float,
                  n_each_side: int = 5) -> list[dict]:
    """Engine vs market probabilities for strikes spaced about half a forecast σ apart around spot."""
    step = market.strike_step
    gap = max(round(0.5 * max(move_sigma, step) / step), 1) * step
    atm = round(spot / step) * step
    strikes = atm + gap * np.arange(-n_each_side, n_each_side + 1)
    p_mkt = market_prob_above(chain, strikes, spot, T, market, atm_iv)
    rows = []
    for K, pm in zip(strikes, p_mkt):
        above = K >= spot
        pe = float((S_exp > K).mean())
        touch = float((path_high >= K).mean()) if above else float((path_low <= K).mean())
        beyond_mkt = pm if above else 1 - pm
        rows.append({"strike": float(K), "side": "above" if above else "below",
                     "p_above_engine": pe, "p_above_market": float(pm), "edge_pp": 100 * (pe - float(pm)),
                     "p_touch_engine": touch,
                     # reflection principle, zero drift: P(touch) ≈ 2·P(finish beyond); an approximation
                     "p_touch_market_approx": float(min(1.0, 2 * beyond_mkt))})
    return rows


# ── Strategies ──────────────────────────────────────────────────────────────

@dataclass
class Leg:
    kind: str            # 'call' | 'put'
    strike: float
    qty: int             # +1 long, -1 short (in lots)
    premium: float       # per unit
    iv: float            # decimal

    def label(self) -> str:
        return f"{'BUY' if self.qty > 0 else 'SELL'} {abs(self.qty)}× {int(self.strike)} {'CE' if self.kind == 'call' else 'PE'} @ {self.premium:.1f}"


@dataclass
class Strategy:
    name: str
    bias: str            # bullish | bearish | neutral | long_vol
    legs: list[Leg]
    style: str           # 'debit' | 'credit'
    horizon: str = "session"
    metrics: dict = field(default_factory=dict)

    @property
    def net_premium(self) -> float:
        """Per unit: positive = debit paid."""
        return float(sum(l.qty * l.premium for l in self.legs))

    def payoff(self, S: np.ndarray) -> np.ndarray:
        S = np.asarray(S, dtype=float)
        v = np.zeros_like(S)
        for l in self.legs:
            intr = np.maximum(S - l.strike, 0) if l.kind == "call" else np.maximum(l.strike - S, 0)
            v += l.qty * intr
        return v - self.net_premium

    def value(self, S: np.ndarray, T: float, r: float, q: float, iv_mult: np.ndarray | float = 1.0) -> np.ndarray:
        S = np.asarray(S, dtype=float)
        v = np.zeros_like(S)
        for l in self.legs:
            v += l.qty * bs_price(S, l.strike, T, r, l.iv * iv_mult, q, l.kind)
        return v

    def greeks(self, S: float, T: float, r: float, q: float) -> dict:
        tot = {"delta": 0.0, "gamma": 0.0, "vega": 0.0, "theta": 0.0}
        for l in self.legs:
            g = bs_greeks(S, l.strike, T, r, l.iv, q, l.kind)
            for k in tot:
                tot[k] += l.qty * g[k]
        return tot


def _price(chain: OptionChain, K: float, kind: str, spot: float, T: float, market: MarketConventions,
           atm_iv: float) -> tuple[float, float]:
    t = chain.table
    side = "ce" if kind == "call" else "pe"
    row = t[t["strike"] == K]
    if len(row):
        p = _mid(row.iloc[0], side)
        iv = row.iloc[0][f"{side}_iv"]
        if np.isfinite(p) and p > 0:
            ivd = iv / 100 if pd.notna(iv) and iv > 0 else implied_vol(p, spot, K, T, market.risk_free_rate,
                                                                          carry(chain, spot, T, market)[1], kind)
            if not np.isfinite(ivd):
                ivd = atm_iv
            return float(p), float(ivd)
    F, q = carry(chain, spot, T, market)
    iv = float(smile_iv(chain, K, F, atm_iv, T))
    return float(bs_price(spot, K, T, market.risk_free_rate, iv, q, kind)), iv


def build_candidates(chain: OptionChain, spot: float, T: float, atm_iv: float, market: MarketConventions,
                     move_sigma: float) -> list[Strategy]:
    """Strikes are placed off the forecast 1σ move to expiry (`move_sigma`, in points)."""
    step = market.strike_step
    rnd = lambda x: float(round(x / step) * step)
    atm = rnd(spot)
    em = max(move_sigma, 2 * step)
    wing = max(rnd(0.5 * em), 2 * step)

    def leg(kind, K, qty):
        p, iv = _price(chain, K, kind, spot, T, market, atm_iv)
        return Leg(kind, K, qty, p, iv)

    C = []
    C.append(Strategy("Long call (ATM)", "bullish", [leg("call", atm, 1)], "debit"))
    C.append(Strategy("Bull call spread", "bullish", [leg("call", atm, 1), leg("call", rnd(atm + em), -1)], "debit"))
    k = rnd(spot - 0.5 * em)
    C.append(Strategy("Bull put spread (credit)", "bullish", [leg("put", k, -1), leg("put", k - wing, 1)], "credit", "expiry"))
    C.append(Strategy("Long put (ATM)", "bearish", [leg("put", atm, 1)], "debit"))
    C.append(Strategy("Bear put spread", "bearish", [leg("put", atm, 1), leg("put", rnd(atm - em), -1)], "debit"))
    k = rnd(spot + 0.5 * em)
    C.append(Strategy("Bear call spread (credit)", "bearish", [leg("call", k, -1), leg("call", k + wing, 1)], "credit", "expiry"))
    C.append(Strategy("Long straddle", "long_vol", [leg("call", atm, 1), leg("put", atm, 1)], "debit"))
    C.append(Strategy("Long strangle", "long_vol", [leg("call", rnd(atm + 0.5 * em), 1), leg("put", rnd(atm - 0.5 * em), 1)], "debit"))
    kc, kp = rnd(spot + em), rnd(spot - em)
    C.append(Strategy("Iron condor", "neutral", [leg("call", kc, -1), leg("call", kc + wing, 1),
                                                 leg("put", kp, -1), leg("put", kp - wing, 1)], "credit", "expiry"))
    C.append(Strategy("Iron butterfly", "neutral", [leg("call", atm, -1), leg("put", atm, -1),
                                                    leg("call", rnd(atm + em), 1), leg("put", rnd(atm - em), 1)], "credit", "expiry"))
    return C


def _breakevens(st: Strategy, lo: float, hi: float) -> list[float]:
    S = np.linspace(lo, hi, 4001)
    pay = st.payoff(S)
    s = np.sign(pay)
    idx = np.where(np.diff(s) != 0)[0]
    out = []
    for i in idx:
        x0, x1, y0, y1 = S[i], S[i + 1], pay[i], pay[i + 1]
        out.append(float(x0 - y0 * (x1 - x0) / (y1 - y0)) if y1 != y0 else float(x0))
    return out


def evaluate_strategy(st: Strategy, spot: float, T: float, dt_session: float, S_session: np.ndarray,
                      S_expiry: np.ndarray, iv_beta: float, market: MarketConventions, costs: CostModel) -> dict:
    r, q, lot = market.risk_free_rate, market.dividend_yield, market.lot_size
    # P&L at the next session close: BS revaluation, IV moves with spot (spot-vol beta)
    ret = np.log(S_session / spot)
    iv_mult = np.exp(np.clip(iv_beta * ret, -1.0, 1.0))
    entry_val = st.value(np.array([spot]), T, r, q)[0]
    T1 = max(T - dt_session, 1e-6)
    val1 = st.value(S_session, T1, r, q, iv_mult)
    pnl_session = val1 - entry_val
    pnl_expiry = st.payoff(S_expiry)
    cost_units = sum(costs.leg_round_trip(l.premium, lot) for l in st.legs) / lot
    grid = np.linspace(spot * 0.75, spot * 1.25, 4001)
    pay = st.payoff(grid)
    max_profit = float(pay.max())
    max_loss = float(-pay.min())
    unlimited_up = pay[-1] > pay[-2] + 1e-9 and sum(l.qty for l in st.legs if l.kind == "call") > 0
    horizon_pnl = pnl_session if st.horizon == "session" else pnl_expiry
    net = horizon_pnl - cost_units
    cvar = float(np.mean(np.sort(net)[: max(1, int(0.05 * len(net)))]))
    risk = max_loss + cost_units
    g = st.greeks(spot, T, r, q)
    m = {
        "legs": [l.label() for l in st.legs],
        "net_premium": st.net_premium, "style": st.style, "horizon": st.horizon,
        "max_profit_pts": None if unlimited_up else max_profit,
        "max_loss_pts": max_loss, "breakevens": _breakevens(st, spot * 0.75, spot * 1.25),
        "costs_pts": cost_units,
        "ev_session_pts": float(np.mean(pnl_session) - cost_units),
        "pop_session": float(np.mean(pnl_session - cost_units > 0)),
        "ev_expiry_pts": float(np.mean(pnl_expiry) - cost_units),
        "pop_expiry": float(np.mean(pnl_expiry - cost_units > 0)),
        "ev_pts": float(np.mean(net)), "pop": float(np.mean(net > 0)), "cvar5_pts": cvar,
        "edge_pct_of_risk": float(np.mean(net) / risk * 100) if risk > 0 else 0.0,
        "risk_pts": risk,
        "greeks_per_lot": {k: v * lot for k, v in g.items()},
        "pnl_samples": net,
    }
    st.metrics = m
    return m


def size_position(m: dict, risk: RiskConfig, market: MarketConventions) -> dict:
    lot = market.lot_size
    risk_per_lot = m["risk_pts"] * lot
    budget = risk.capital * risk.risk_per_trade_pct / 100
    lots_risk = int(budget // risk_per_lot) if risk_per_lot > 0 else 0
    x = m["pnl_samples"] / max(m["risk_pts"], 1e-9)          # return on capital at risk, per lot
    ex2 = float(np.mean(x ** 2))
    kelly_f = float(np.mean(x) / ex2) if ex2 > 0 else 0.0
    f = max(0.0, kelly_f) * risk.kelly_cap
    lots_kelly = int((f * risk.capital) // risk_per_lot) if risk_per_lot > 0 else 0
    lots = max(0, min(lots_risk, lots_kelly, risk.max_lots))
    needed = risk_per_lot / (risk.risk_per_trade_pct / 100) if risk.risk_per_trade_pct > 0 else float("inf")
    if lots:
        note = None
    elif lots_risk == 0:
        note = (f"One lot risks ₹{risk_per_lot:,.0f}, more than the ₹{budget:,.0f} per-trade budget "
                f"({risk.risk_per_trade_pct:g}% of ₹{risk.capital:,.0f}); one lot needs capital of about "
                f"₹{needed:,.0f} at this risk level. Do not size up to make it fit.")
    else:
        note = "The expected edge is too small for even one lot under quarter-Kelly sizing."
    return {"lots": lots, "quantity": lots * lot, "lots_by_risk_budget": lots_risk, "lots_by_kelly": lots_kelly,
            "kelly_fraction_full": kelly_f, "max_loss_rupees": lots * risk_per_lot,
            "risk_budget_rupees": budget, "risk_per_lot_rupees": risk_per_lot,
            "capital_needed_for_one_lot": needed, "note": note}


def exit_plan(st: Strategy, m: dict, spot: float, levels: dict) -> list[str]:
    plan = []
    if st.style == "debit":
        prem = st.net_premium
        plan.append(f"Stop-loss: exit if the position loses 40% of the debit (≈{0.4 * prem:.0f} pts/unit).")
        plan.append(f"Target: book at least half at +60% of the debit (≈{0.6 * prem:.0f} pts/unit); trail the rest.")
        plan.append("Time stop: if the expected move has not happened by the next session's close, exit — theta works against you.")
    else:
        cr = -st.net_premium
        plan.append(f"Take profit at 50–60% of the credit (≈{0.5 * cr:.0f}–{0.6 * cr:.0f} pts/unit).")
        plan.append(f"Stop-loss: exit if the spread's value reaches 2× the credit received (loss ≈{cr:.0f} pts/unit).")
        shorts = [l for l in st.legs if l.qty < 0]
        for l in shorts:
            plan.append(f"Adjust/exit if NIFTY closes beyond the short {int(l.strike)} {'CE' if l.kind == 'call' else 'PE'} strike.")
        plan.append("Close before expiry day afternoon to avoid gamma and physical-settlement-style risks.")
    if levels.get("support") and levels.get("resistance"):
        plan.append(f"Underlying reference: support {levels['support']:.0f}, resistance {levels['resistance']:.0f}.")
    return plan


def recommend(strategies: list[Strategy], direction_p_up: float, vol_ratio: float, risk: RiskConfig,
              market: MarketConventions, spot: float, levels: dict, iv_rank: float | None) -> dict:
    """Rank by edge per unit risk; require edge after costs; prefer structures that match the view."""
    view_dir = "bullish" if direction_p_up >= 0.55 else ("bearish" if direction_p_up <= 0.45 else "neutral")
    vol_view = ("IV rich vs forecast (favour selling premium, defined risk)" if vol_ratio < 0.9 else
                "IV cheap vs forecast (favour buying premium)" if vol_ratio > 1.1 else "IV roughly fair vs forecast")
    rows = []
    for st in strategies:
        m = st.metrics
        aligned = (st.bias == view_dir or (view_dir == "neutral" and st.bias in ("neutral", "long_vol"))
                   or (st.bias == "long_vol" and vol_ratio > 1.1) or (st.bias == "neutral" and vol_ratio < 0.9))
        score = m["edge_pct_of_risk"] + (0.5 if aligned else 0.0)
        rows.append({"name": st.name, "bias": st.bias, "aligned_with_view": aligned, "score": score,
                     **{k: v for k, v in m.items() if k != "pnl_samples"}})
    rows.sort(key=lambda r: r["score"], reverse=True)
    picks = []
    for st in sorted(strategies, key=lambda s: -s.metrics["edge_pct_of_risk"]):
        m = st.metrics
        if m["edge_pct_of_risk"] < risk.min_edge_pct_of_risk or m["cvar5_pts"] < -1.2 * m["risk_pts"]:
            continue
        sz = size_position(m, risk, market)
        picks.append({"name": st.name, "bias": st.bias, "legs": m["legs"], "horizon": st.horizon,
                      "ev_pts": m["ev_pts"], "pop": m["pop"], "edge_pct_of_risk": m["edge_pct_of_risk"],
                      "max_loss_pts": m["max_loss_pts"], "max_profit_pts": m["max_profit_pts"],
                      "breakevens": m["breakevens"], "sizing": sz, "exit_plan": exit_plan(st, m, spot, levels)})
        if len(picks) == 2:
            break
    reasons = []
    if not picks:
        reasons.append(f"No defined-risk strategy clears {risk.min_edge_pct_of_risk:.1f}% expected edge per rupee at risk "
                       "after costs under the engine's forecast distribution.")
        reasons.append("When the forecast distribution and option prices agree, the best trade is no trade.")
    if iv_rank is not None and iv_rank > 85:
        reasons.append("India VIX is near the top of its 1-year range — premiums are expensive but gap risk is high.")
    return {"view_direction": view_dir, "view_volatility": vol_view, "vol_ratio_forecast_over_iv": vol_ratio,
            "ranked": rows, "recommendations": picks, "stand_aside": not picks, "notes": reasons}


def payoff_curve(st: Strategy, spot: float, T: float, dt_session: float, market: MarketConventions,
                 width: float = 0.06, n: int = 121) -> list[dict]:
    S = np.linspace(spot * (1 - width), spot * (1 + width), n)
    exp_ = st.payoff(S)
    now_ = st.value(S, max(T - dt_session, 1e-6), market.risk_free_rate, market.dividend_yield) - st.net_premium
    return [{"spot": float(s), "expiry": float(a), "next_session": float(b)} for s, a, b in zip(S, exp_, now_)]

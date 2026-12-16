"""
Fundamental analysis for the NIFTY 50.

Index level
  P/E, P/B and dividend yield against reference bands (z-scores), earnings
  yield vs the 10-year G-sec (equity risk premium), and the bond-equity
  earnings-yield ratio (BEER). Inputs come from you (NSE publishes the index
  P/E, P/B and dividend yield daily) or are approximated from constituents.

Constituent level (live data only, opt-in — ~50 Yahoo requests)
  Valuation, profitability, balance sheet and growth for each NIFTY 50 stock,
  a 0-100 quality / value / growth score, market-cap-weighted aggregates,
  sector mix, and breadth (share of stocks above their 50- and 200-day averages).
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from .config import VALUATION_REFERENCE

CONSTITUENTS_FILE = Path(__file__).with_name("nifty50_constituents.json")


def load_constituents() -> dict:
    return json.loads(CONSTITUENTS_FILE.read_text())


def index_valuation(pe: float | None = None, pb: float | None = None, dy: float | None = None,
                    gsec_10y: float | None = None, ref: dict | None = None) -> dict:
    """pe, pb as multiples; dy and gsec_10y in percent (e.g. 1.3, 6.6)."""
    ref = ref or VALUATION_REFERENCE
    out: dict = {"inputs": {"pe": pe, "pb": pb, "dividend_yield_pct": dy, "gsec_10y_pct": gsec_10y},
                 "reference": ref, "signals": []}
    score, n = 0.0, 0
    if pe and pe > 0:
        z = (pe - ref["pe_mean"]) / ref["pe_sd"]
        out["pe_z"] = z
        out["earnings_yield_pct"] = 100 / pe
        out["signals"].append({"metric": "P/E", "value": pe, "z": z,
                               "read": "expensive" if z > 1 else "rich" if z > 0.4 else "cheap" if z < -1 else "fair"})
        score -= z
        n += 1
    if pb and pb > 0:
        z = (pb - ref["pb_mean"]) / ref["pb_sd"]
        out["pb_z"] = z
        out["signals"].append({"metric": "P/B", "value": pb, "z": z,
                               "read": "expensive" if z > 1 else "rich" if z > 0.4 else "cheap" if z < -1 else "fair"})
        score -= z
        n += 1
    if dy and dy > 0:
        z = (dy - ref["dy_mean"]) / ref["dy_sd"]
        out["dy_z"] = z
        out["signals"].append({"metric": "Dividend yield", "value": dy, "z": z,
                               "read": "cheap (high yield)" if z > 1 else "expensive (low yield)" if z < -1 else "fair"})
        score += z
        n += 1
    if pe and pe > 0 and gsec_10y:
        ey = 100 / pe
        out["equity_risk_premium_pct"] = ey - gsec_10y
        out["beer"] = gsec_10y / ey
        beer = out["beer"]
        out["signals"].append({"metric": "Bond / earnings yield (BEER)", "value": beer, "z": None,
                               "read": "equities expensive vs bonds" if beer > 1.6 else
                               "equities cheap vs bonds" if beer < 1.2 else "neutral"})
        score -= (beer - 1.4) / 0.2
        n += 1
    if n:
        s = score / n
        out["composite_z"] = s
        out["verdict"] = ("Undervalued" if s > 1 else "Attractive" if s > 0.35 else "Overvalued" if s < -1
                          else "Expensive" if s < -0.35 else "Fairly valued")
        out["note"] = ("Valuation sets the long-run return backdrop; it has almost no power over the next one or two "
                       "sessions and is kept out of the short-term forecast.")
    else:
        out["verdict"] = "Not assessed"
        out["note"] = "Enter the index P/E, P/B, dividend yield (NSE publishes these daily) and the 10-year G-sec yield."
    return out


def _score_stock(info: dict) -> dict:
    g = lambda k: info.get(k)
    pe, pb = g("trailingPE"), g("priceToBook")
    roe, de = g("returnOnEquity"), g("debtToEquity")
    pm, om = g("profitMargins"), g("operatingMargins")
    rg, eg = g("revenueGrowth"), g("earningsGrowth")
    q, v, gr = [], [], []
    if roe is not None:
        q.append(np.clip(roe / 0.25, 0, 1.2))
    if pm is not None:
        q.append(np.clip(pm / 0.20, 0, 1.2))
    if de is not None:
        q.append(np.clip(1 - de / 200, 0, 1))
    if pe and pe > 0:
        v.append(np.clip(1 - (pe - 15) / 45, 0, 1))
    if pb and pb > 0:
        v.append(np.clip(1 - (pb - 2) / 10, 0, 1))
    if rg is not None:
        gr.append(np.clip((rg + 0.05) / 0.30, 0, 1))
    if eg is not None:
        gr.append(np.clip((eg + 0.05) / 0.40, 0, 1))
    f = lambda xs: float(np.mean(xs) * 100) if xs else None
    return {"quality": f(q), "value": f(v), "growth": f(gr)}


def constituent_analysis(tickers: list[str] | None = None, fetch_info=None) -> dict:
    """Pull fundamentals for constituents through yfinance. `fetch_info(ticker) -> dict` can be injected for tests."""
    meta = load_constituents()
    tickers = tickers or [c["symbol"] for c in meta["constituents"]]
    if fetch_info is None:
        import yfinance as yf

        def fetch_info(t):
            return yf.Ticker(t).info or {}

    rows, errors = [], []
    for t in tickers:
        try:
            info = fetch_info(t)
            if not info:
                raise ValueError("empty info")
            sc = _score_stock(info)
            rows.append({"symbol": t, "name": info.get("shortName") or t, "sector": info.get("sector"),
                         "market_cap": info.get("marketCap"), "pe": info.get("trailingPE"),
                         "forward_pe": info.get("forwardPE"), "pb": info.get("priceToBook"),
                         "roe": info.get("returnOnEquity"), "debt_to_equity": info.get("debtToEquity"),
                         "profit_margin": info.get("profitMargins"), "revenue_growth": info.get("revenueGrowth"),
                         "earnings_growth": info.get("earningsGrowth"), "dividend_yield": info.get("dividendYield"),
                         **sc})
        except Exception as e:  # keep going; report what failed
            errors.append(f"{t}: {e}")
    df = pd.DataFrame(rows)
    out = {"as_of_list": meta.get("as_of"), "list_note": meta.get("note"), "count": len(df), "errors": errors}
    if df.empty:
        return out
    df["market_cap"] = pd.to_numeric(df["market_cap"], errors="coerce")
    w = df["market_cap"].fillna(0)
    w = w / w.sum() if w.sum() > 0 else pd.Series(1 / len(df), index=df.index)
    df["weight_mcap"] = w
    pos_pe = df[(df["pe"] > 0) & df["market_cap"].notna()]
    if len(pos_pe):
        out["approx_index_pe"] = float(pos_pe["market_cap"].sum() / (pos_pe["market_cap"] / pos_pe["pe"]).sum())
    pos_pb = df[(df["pb"] > 0) & df["market_cap"].notna()]
    if len(pos_pb):
        out["approx_index_pb"] = float(pos_pb["market_cap"].sum() / (pos_pb["market_cap"] / pos_pb["pb"]).sum())
    for col in ("quality", "value", "growth", "roe", "earnings_growth", "revenue_growth"):
        s = pd.to_numeric(df[col], errors="coerce")
        ok = s.notna()
        if ok.any():
            out[f"weighted_{col}"] = float((s[ok] * df.loc[ok, "weight_mcap"]).sum() / df.loc[ok, "weight_mcap"].sum())
    out["sectors"] = (df.groupby(df["sector"].fillna("Unknown"))["weight_mcap"].sum().sort_values(ascending=False)
                      .round(4).to_dict())
    out["table"] = df.sort_values("weight_mcap", ascending=False)
    out["note"] = ("Market-cap weights are an approximation of NSE's free-float weights. Yahoo fundamentals for "
                   "Indian stocks are sometimes stale or missing — check against company filings.")
    return out


def breadth(prices: pd.DataFrame) -> dict:
    """`prices`: columns = tickers, daily closes."""
    if prices is None or prices.empty:
        return {}
    last = prices.ffill().iloc[-1]
    above50 = (last > prices.rolling(50).mean().iloc[-1]).mean()
    above200 = (last > prices.rolling(200).mean().iloc[-1]).mean()
    adv = (prices.ffill().pct_change().iloc[-1] > 0).mean()
    hi52 = (last >= prices.rolling(252, min_periods=120).max().iloc[-1] * 0.98).mean()
    return {"pct_above_50dma": float(above50 * 100), "pct_above_200dma": float(above200 * 100),
            "pct_advancing_last_session": float(adv * 100), "pct_near_52w_high": float(hi52 * 100),
            "read": ("Broad participation" if above50 > 0.65 else "Narrow / weak participation" if above50 < 0.35
                     else "Mixed participation")}


def fetch_breadth(tickers: list[str]) -> dict:
    import yfinance as yf

    df = yf.download(tickers, period="2y", interval="1d", auto_adjust=True, progress=False)["Close"]
    return breadth(df)


def safe_num(x):
    try:
        f = float(x)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None

"""
Technical analysis for the NIFTY 50.

Every rule is vectorised over the full history (+1 bullish / 0 neutral / -1
bearish per day). That lets the forecasting layer *measure* how much the
composite technical score has actually predicted next-day returns, instead of
assuming it does. The latest values become the human-readable signal list.

Also: pivot levels (classic, Camarilla, Fibonacci), Central Pivot Range,
swing support/resistance clusters, candlestick patterns and chart data.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# ── Indicators ──────────────────────────────────────────────────────────────


def ema(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(span=n, adjust=False).mean()


def wilder(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(alpha=1.0 / n, adjust=False).mean()


def rsi(close: pd.Series, n: int = 14) -> pd.Series:
    d = close.diff()
    up = wilder(d.clip(lower=0), n)
    dn = wilder((-d).clip(lower=0), n)
    rs = up / dn.replace(0, np.nan)
    return (100 - 100 / (1 + rs)).fillna(50.0)


def true_range(df: pd.DataFrame) -> pd.Series:
    pc = df["Close"].shift(1)
    return pd.concat([df["High"] - df["Low"], (df["High"] - pc).abs(), (df["Low"] - pc).abs()], axis=1).max(axis=1)


def atr(df: pd.DataFrame, n: int = 14) -> pd.Series:
    return wilder(true_range(df), n)


def adx(df: pd.DataFrame, n: int = 14):
    up = df["High"].diff()
    dn = -df["Low"].diff()
    plus_dm = pd.Series(np.where((up > dn) & (up > 0), up, 0.0), index=df.index)
    minus_dm = pd.Series(np.where((dn > up) & (dn > 0), dn, 0.0), index=df.index)
    tr = wilder(true_range(df), n)
    pdi = 100 * wilder(plus_dm, n) / tr
    mdi = 100 * wilder(minus_dm, n) / tr
    dx = 100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)
    return wilder(dx.fillna(0), n), pdi, mdi


def supertrend(df: pd.DataFrame, n: int = 10, mult: float = 3.0):
    a = atr(df, n).to_numpy()
    h, l, c = (df[k].to_numpy() for k in ("High", "Low", "Close"))
    mid = (h + l) / 2
    ub, lb = mid + mult * a, mid - mult * a
    fub, flb = ub.copy(), lb.copy()
    trend = np.ones(len(c))
    line = np.full(len(c), np.nan)
    for i in range(1, len(c)):
        fub[i] = ub[i] if (ub[i] < fub[i - 1] or c[i - 1] > fub[i - 1]) else fub[i - 1]
        flb[i] = lb[i] if (lb[i] > flb[i - 1] or c[i - 1] < flb[i - 1]) else flb[i - 1]
        if trend[i - 1] == 1:
            trend[i] = -1 if c[i] < flb[i] else 1
        else:
            trend[i] = 1 if c[i] > fub[i] else -1
        line[i] = flb[i] if trend[i] == 1 else fub[i]
    return pd.Series(line, index=df.index), pd.Series(trend, index=df.index)


def rolling_slope(y: pd.Series, n: int) -> pd.Series:
    """Least-squares slope over a trailing window, computed as a convolution."""
    x = np.arange(n, dtype=float)
    w = (x - x.mean()) / ((x - x.mean()) ** 2).sum()
    vals = np.convolve(y.to_numpy(dtype=float), w[::-1], mode="valid")
    out = np.full(len(y), np.nan)
    out[n - 1:] = vals
    return pd.Series(out, index=y.index)


def compute_indicators(df: pd.DataFrame) -> pd.DataFrame:
    c, h, l = df["Close"], df["High"], df["Low"]
    ind = df.copy()
    for n in (9, 20, 50, 100, 200):
        ind[f"EMA_{n}"] = ema(c, n)
    ind["SMA_20"] = c.rolling(20).mean()
    ind["SMA_50"] = c.rolling(50).mean()
    ind["SMA_200"] = c.rolling(200).mean()
    ind["RSI"] = rsi(c, 14)
    macd = ema(c, 12) - ema(c, 26)
    ind["MACD"], ind["MACD_sig"] = macd, ema(macd, 9)
    ind["MACD_hist"] = macd - ind["MACD_sig"]
    sd = c.rolling(20).std()
    ind["BB_mid"] = ind["SMA_20"]
    ind["BB_upper"], ind["BB_lower"] = ind["SMA_20"] + 2 * sd, ind["SMA_20"] - 2 * sd
    ind["BB_pctb"] = (c - ind["BB_lower"]) / (ind["BB_upper"] - ind["BB_lower"])
    ind["BB_width"] = (ind["BB_upper"] - ind["BB_lower"]) / ind["SMA_20"]
    ind["ATR"] = atr(df, 14)
    ind["ATR_pct"] = ind["ATR"] / c * 100
    ind["ADX"], ind["PDI"], ind["MDI"] = adx(df, 14)
    ll14, hh14 = l.rolling(14).min(), h.rolling(14).max()
    ind["STOCH_K"] = 100 * (c - ll14) / (hh14 - ll14).replace(0, np.nan)
    ind["STOCH_D"] = ind["STOCH_K"].rolling(3).mean()
    ind["WILLR"] = -100 * (hh14 - c) / (hh14 - ll14).replace(0, np.nan)
    tp = (h + l + c) / 3
    md = tp.rolling(20).apply(lambda x: np.mean(np.abs(x - x.mean())), raw=True)
    ind["CCI"] = (tp - tp.rolling(20).mean()) / (0.015 * md.replace(0, np.nan))
    ind["ROC_10"] = c.pct_change(10) * 100
    ind["ST_line"], ind["ST_trend"] = supertrend(df, 10, 3.0)
    tenkan = (h.rolling(9).max() + l.rolling(9).min()) / 2
    kijun = (h.rolling(26).max() + l.rolling(26).min()) / 2
    ind["ICH_tenkan"], ind["ICH_kijun"] = tenkan, kijun
    ind["ICH_span_a"] = ((tenkan + kijun) / 2).shift(26)
    ind["ICH_span_b"] = ((h.rolling(52).max() + l.rolling(52).min()) / 2).shift(26)
    kc_mid = ema(c, 20)
    atr10 = atr(df, 10)
    ind["KC_upper"], ind["KC_lower"] = kc_mid + 1.5 * atr10, kc_mid - 1.5 * atr10
    ind["SQUEEZE"] = (ind["BB_upper"] < ind["KC_upper"]) & (ind["BB_lower"] > ind["KC_lower"])
    rng = h - l
    ind["NR7"] = rng <= rng.rolling(7).min()
    ind["DON_high"], ind["DON_low"] = h.rolling(20).max().shift(1), l.rolling(20).min().shift(1)
    ind["HIGH_52W"], ind["LOW_52W"] = h.rolling(252, min_periods=60).max(), l.rolling(252, min_periods=60).min()
    ind["LR_slope"] = rolling_slope(np.log(c), 20) * 252
    vol_ok = (df["Volume"] > 0).rolling(20).mean() > 0.9
    obv = (np.sign(c.diff()).fillna(0) * df["Volume"]).cumsum()
    ind["OBV"] = obv.where(vol_ok)
    ind["VOL_ratio"] = (df["Volume"] / df["Volume"].rolling(20).mean()).where(vol_ok)
    return ind


# ── Vectorised signal rules ─────────────────────────────────────────────────

def _sig(cond_bull, cond_bear, index) -> pd.Series:
    s = pd.Series(0.0, index=index)
    s[cond_bull.fillna(False).astype(bool)] = 1.0
    s[cond_bear.fillna(False).astype(bool)] = -1.0
    return s


CATEGORY_WEIGHTS = {"Trend": 1.0, "Momentum": 0.8, "Volatility": 0.5, "Volume": 0.4, "Structure": 0.8, "Sentiment": 0.6}


def signal_matrix(ind: pd.DataFrame, vix: pd.Series | None = None) -> tuple[pd.DataFrame, dict]:
    """Return (signals DataFrame [-1,0,1] per rule per day, metadata per rule)."""
    c = ind["Close"]
    idx = ind.index
    S, meta = {}, {}

    def add(name, cat, bull, bear):
        S[name] = _sig(bull, bear, idx)
        meta[name] = cat

    add("Price vs EMA 20", "Trend", c > ind["EMA_20"], c < ind["EMA_20"])
    add("Price vs EMA 50", "Trend", c > ind["EMA_50"], c < ind["EMA_50"])
    add("Price vs EMA 200", "Trend", c > ind["EMA_200"], c < ind["EMA_200"])
    add("EMA 20 vs EMA 50", "Trend", ind["EMA_20"] > ind["EMA_50"], ind["EMA_20"] < ind["EMA_50"])
    add("Supertrend (10,3)", "Trend", ind["ST_trend"] > 0, ind["ST_trend"] < 0)
    add("ADX / DMI", "Trend", (ind["ADX"] > 20) & (ind["PDI"] > ind["MDI"]), (ind["ADX"] > 20) & (ind["MDI"] > ind["PDI"]))
    cloud_top = ind[["ICH_span_a", "ICH_span_b"]].max(axis=1)
    cloud_bot = ind[["ICH_span_a", "ICH_span_b"]].min(axis=1)
    add("Ichimoku cloud", "Trend", c > cloud_top, c < cloud_bot)
    add("MACD vs signal", "Momentum", ind["MACD"] > ind["MACD_sig"], ind["MACD"] < ind["MACD_sig"])
    add("RSI (14)", "Momentum", (ind["RSI"] > 55) & (ind["RSI"] < 75), (ind["RSI"] < 45) & (ind["RSI"] > 25))
    add("RSI extremes (contrarian)", "Momentum", ind["RSI"] <= 25, ind["RSI"] >= 75)
    add("Stochastic (14,3)", "Momentum", (ind["STOCH_K"] > ind["STOCH_D"]) & (ind["STOCH_K"] < 80),
        (ind["STOCH_K"] < ind["STOCH_D"]) & (ind["STOCH_K"] > 20))
    add("CCI (20)", "Momentum", ind["CCI"] > 100, ind["CCI"] < -100)
    add("ROC (10)", "Momentum", ind["ROC_10"] > 1.0, ind["ROC_10"] < -1.0)
    add("Bollinger %B", "Volatility", (ind["BB_pctb"] < 0.05), (ind["BB_pctb"] > 0.95))
    add("20-day breakout (Donchian)", "Structure", c > ind["DON_high"], c < ind["DON_low"])
    add("Regression slope (20d)", "Structure", ind["LR_slope"] > 0.10, ind["LR_slope"] < -0.10)
    hh = (ind["High"].rolling(10).max() > ind["High"].rolling(10).max().shift(10))
    hl = (ind["Low"].rolling(10).min() > ind["Low"].rolling(10).min().shift(10))
    lh = (ind["High"].rolling(10).max() < ind["High"].rolling(10).max().shift(10))
    ll = (ind["Low"].rolling(10).min() < ind["Low"].rolling(10).min().shift(10))
    add("Swing structure (HH/HL)", "Structure", hh & hl, lh & ll)
    if ind["OBV"].notna().sum() > 50:
        obv = ind["OBV"]
        add("OBV trend", "Volume", obv > obv.rolling(20).mean(), obv < obv.rolling(20).mean())
    if vix is not None and len(vix.dropna()) > 50:
        v = vix.reindex(idx).ffill()
        add("India VIX trend", "Sentiment", v < v.rolling(10).mean() * 0.97, v > v.rolling(10).mean() * 1.03)
    return pd.DataFrame(S, index=idx), meta


def composite_score(sig: pd.DataFrame, meta: dict) -> pd.Series:
    w = np.array([CATEGORY_WEIGHTS.get(meta[c], 0.5) for c in sig.columns])
    return (sig.to_numpy() @ w) / w.sum()


def composite_series(ind: pd.DataFrame, vix: pd.Series | None = None) -> pd.Series:
    sig, meta = signal_matrix(ind, vix)
    return pd.Series(composite_score(sig, meta), index=ind.index)


def _detail(name: str, row: pd.Series, vix_now: float | None) -> str:
    f = lambda x, d=1: "N/A" if x is None or not np.isfinite(x) else f"{x:,.{d}f}"
    c = row["Close"]
    m = {
        "Price vs EMA 20": f"Close {f(c)} vs EMA20 {f(row['EMA_20'])}",
        "Price vs EMA 50": f"Close {f(c)} vs EMA50 {f(row['EMA_50'])}",
        "Price vs EMA 200": f"Close {f(c)} vs EMA200 {f(row['EMA_200'])}",
        "EMA 20 vs EMA 50": f"EMA20 {f(row['EMA_20'])} / EMA50 {f(row['EMA_50'])}",
        "Supertrend (10,3)": f"Line {f(row['ST_line'])}",
        "ADX / DMI": f"ADX {f(row['ADX'])}  +DI {f(row['PDI'])}  -DI {f(row['MDI'])}",
        "Ichimoku cloud": f"Cloud {f(min(row['ICH_span_a'], row['ICH_span_b']))}–{f(max(row['ICH_span_a'], row['ICH_span_b']))}",
        "MACD vs signal": f"MACD {f(row['MACD'], 2)} / signal {f(row['MACD_sig'], 2)}",
        "RSI (14)": f"RSI {f(row['RSI'])}",
        "RSI extremes (contrarian)": f"RSI {f(row['RSI'])} (≤25 / ≥75 triggers)",
        "Stochastic (14,3)": f"%K {f(row['STOCH_K'])} / %D {f(row['STOCH_D'])}",
        "CCI (20)": f"CCI {f(row['CCI'])}",
        "ROC (10)": f"ROC {f(row['ROC_10'], 2)}%",
        "Bollinger %B": f"%B {f(row['BB_pctb'], 2)} (mean-reversion at extremes)",
        "20-day breakout (Donchian)": f"20d range {f(row['DON_low'])}–{f(row['DON_high'])}",
        "Regression slope (20d)": f"Annualised slope {f(row['LR_slope'] * 100)}%",
        "Swing structure (HH/HL)": "10-day swing highs/lows vs prior 10 days",
        "OBV trend": "OBV vs its 20-day mean",
        "India VIX trend": f"VIX {f(vix_now, 2)} vs 10-day mean",
    }
    return m.get(name, "")


def technical_snapshot(ind: pd.DataFrame, vix: pd.Series | None = None) -> dict:
    sig, meta = signal_matrix(ind, vix)
    score = composite_score(sig, meta)
    row = ind.iloc[-1]
    vix_now = float(vix.dropna().iloc[-1]) if vix is not None and len(vix.dropna()) else None
    rows = []
    for name in sig.columns:
        v = sig[name].iloc[-1]
        rows.append({"indicator": name, "category": meta[name],
                     "signal": "buy" if v > 0 else ("sell" if v < 0 else "neutral"),
                     "detail": _detail(name, row, vix_now)})
    tally = {}
    for r in rows:
        t = tally.setdefault(r["category"], {"buy": 0, "sell": 0, "neutral": 0})
        t[r["signal"]] += 1
    buys = sum(r["signal"] == "buy" for r in rows)
    sells = sum(r["signal"] == "sell" for r in rows)
    sc = float(score[-1])
    bias = "Bullish" if sc > 0.25 else "Mildly bullish" if sc > 0.08 else "Bearish" if sc < -0.25 else "Mildly bearish" if sc < -0.08 else "Neutral"
    return {
        "signals": rows, "score": sc, "bias": bias, "buy": buys, "sell": sells,
        "neutral": len(rows) - buys - sells, "category_tally": tally,
        "score_history": pd.Series(score, index=ind.index).iloc[-120:],
        "values": {k: float(row[k]) for k in ("RSI", "MACD", "MACD_sig", "ADX", "PDI", "MDI", "ATR", "ATR_pct",
                                              "BB_pctb", "BB_width", "STOCH_K", "CCI", "ROC_10", "EMA_20", "EMA_50",
                                              "EMA_200", "ST_line", "LR_slope") if k in row and pd.notna(row[k])},
        "squeeze_on": bool(row.get("SQUEEZE", False)),
        "nr7": bool(row.get("NR7", False)),
    }


# ── Levels ──────────────────────────────────────────────────────────────────

def pivot_levels(h: float, l: float, c: float) -> dict:
    p = (h + l + c) / 3
    rg = h - l
    bc = (h + l) / 2
    tc = 2 * p - bc
    tc, bc = max(tc, bc), min(tc, bc)
    return {
        "classic": {"R3": h + 2 * (p - l), "R2": p + rg, "R1": 2 * p - l, "P": p, "S1": 2 * p - h, "S2": p - rg, "S3": l - 2 * (h - p)},
        "camarilla": {"R4": c + rg * 1.1 / 2, "R3": c + rg * 1.1 / 4, "S3": c - rg * 1.1 / 4, "S4": c - rg * 1.1 / 2},
        "fibonacci": {"R3": p + rg, "R2": p + 0.618 * rg, "R1": p + 0.382 * rg, "P": p,
                      "S1": p - 0.382 * rg, "S2": p - 0.618 * rg, "S3": p - rg},
        "cpr": {"TC": tc, "P": p, "BC": bc, "width_pct": (tc - bc) / p * 100},
    }


def cpr_width_percentile(df: pd.DataFrame, lookback: int = 120) -> float:
    h, l, c = df["High"], df["Low"], df["Close"]
    p = (h + l + c) / 3
    bc = (h + l) / 2
    w = (2 * (p - bc)).abs() / p * 100
    hist = w.iloc[-lookback:]
    return float((hist < hist.iloc[-1]).mean() * 100)


def swing_levels(df: pd.DataFrame, lookback: int = 180, k: int = 3, tol_pct: float = 0.35) -> list[dict]:
    d = df.iloc[-lookback:]
    h, l = d["High"].to_numpy(), d["Low"].to_numpy()
    pts = []
    for i in range(k, len(d) - k):
        if h[i] == h[i - k:i + k + 1].max():
            pts.append(h[i])
        if l[i] == l[i - k:i + k + 1].min():
            pts.append(l[i])
    pts.sort()
    clusters: list[list[float]] = []
    for p in pts:
        if clusters and abs(p - np.mean(clusters[-1])) / p * 100 <= tol_pct:
            clusters[-1].append(p)
        else:
            clusters.append([p])
    return [{"price": float(np.mean(cl)), "touches": len(cl)} for cl in clusters]


def key_levels(df: pd.DataFrame) -> dict:
    last = df.iloc[-1]
    piv = pivot_levels(float(last["High"]), float(last["Low"]), float(last["Close"]))
    close = float(last["Close"])
    swings = swing_levels(df)
    supports = sorted([s for s in swings if s["price"] < close], key=lambda s: -s["price"])[:4]
    resist = sorted([s for s in swings if s["price"] > close], key=lambda s: s["price"])[:4]
    wk = df.iloc[-6:-1] if len(df) > 6 else df
    return {
        "pivots": piv,
        "cpr_width_percentile": cpr_width_percentile(df),
        "prev_day": {"high": float(last["High"]), "low": float(last["Low"]), "close": close},
        "prev_week": {"high": float(wk["High"].max()), "low": float(wk["Low"].min())},
        "swing_supports": supports,
        "swing_resistances": resist,
        "round_numbers": {"below": float(np.floor(close / 500) * 500), "above": float(np.ceil(close / 500) * 500)},
    }


# ── Candlestick patterns (last bars) ────────────────────────────────────────

def candlestick_patterns(df: pd.DataFrame) -> list[dict]:
    if len(df) < 4:
        return []
    o, h, l, c = (df[k].to_numpy()[-3:] for k in ("Open", "High", "Low", "Close"))
    body = np.abs(c - o)
    rng = np.maximum(h - l, 1e-9)
    upper = h - np.maximum(o, c)
    lower = np.minimum(o, c) - l
    out = []

    def add(name, bias, note):
        out.append({"pattern": name, "bias": bias, "note": note})

    i = -1
    trend_down = df["Close"].iloc[-6] > df["Close"].iloc[-2]
    trend_up = df["Close"].iloc[-6] < df["Close"].iloc[-2]
    if body[i] / rng[i] < 0.1:
        add("Doji", "neutral", "Indecision; watch the next session's direction.")
    if lower[i] > 2 * body[i] and upper[i] < body[i] and trend_down:
        add("Hammer", "bullish", "Long lower wick after a decline — buyers defended the low.")
    if upper[i] > 2 * body[i] and lower[i] < body[i] and trend_up:
        add("Shooting star", "bearish", "Long upper wick after an advance — sellers rejected the high.")
    if c[-2] < o[-2] and c[i] > o[i] and c[i] >= o[-2] and o[i] <= c[-2]:
        add("Bullish engulfing", "bullish", "Today's body engulfs yesterday's bearish body.")
    if c[-2] > o[-2] and c[i] < o[i] and c[i] <= o[-2] and o[i] >= c[-2]:
        add("Bearish engulfing", "bearish", "Today's body engulfs yesterday's bullish body.")
    if c[-3] < o[-3] and body[-2] / rng[-2] < 0.3 and c[i] > o[i] and c[i] > (o[-3] + c[-3]) / 2:
        add("Morning star", "bullish", "Three-bar reversal pattern after weakness.")
    if c[-3] > o[-3] and body[-2] / rng[-2] < 0.3 and c[i] < o[i] and c[i] < (o[-3] + c[-3]) / 2:
        add("Evening star", "bearish", "Three-bar reversal pattern after strength.")
    if h[i] < h[-2] and l[i] > l[-2]:
        add("Inside bar", "neutral", "Range contraction — a breakout of yesterday's range often follows.")
    if h[i] > h[-2] and l[i] < l[-2]:
        add("Outside bar", "neutral", "Range expansion both sides — volatility rising.")
    return out


def chart_frame(ind: pd.DataFrame, n: int = 180) -> pd.DataFrame:
    cols = ["Open", "High", "Low", "Close", "EMA_20", "EMA_50", "EMA_200", "BB_upper", "BB_lower",
            "ST_line", "RSI", "MACD", "MACD_sig", "MACD_hist"]
    d = ind[cols].iloc[-n:].copy()
    d.insert(0, "date", d.index.strftime("%Y-%m-%d"))
    return d.reset_index(drop=True)

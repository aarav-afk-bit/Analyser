"""
Market data providers.

* YahooProvider   — live/EOD data through yfinance (NIFTY 50, India VIX, global cues).
                    Every successful download is cached on disk; when Yahoo fails
                    (rate limits, blocked cloud IPs) the last good copy is served
                    with a loud staleness warning instead of failing the analysis.
* CSVProvider     — your own OHLCV exports (e.g. from your broker or NSE).
* synthetic_market — a regime-switching, GARCH-style simulated market used for
                     tests and offline demos. Its output is always flagged
                     `is_synthetic=True` and the report says so loudly.

Option chains:
* fetch_nse_option_chain — best-effort pull from nseindia.com (NSE rate-limits
  and blocks datacenter IPs, so this often fails on cloud hosts).
* parse_option_chain_csv — the CSV you download from NSE's option-chain page,
  or a simple normalised CSV (strike, ce_ltp, pe_ltp, ce_oi, pe_oi, …).
"""

from __future__ import annotations

import datetime as dt
import io
import os
import re
import tempfile
import time
from pathlib import Path
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .utils import IST, TradingCalendar, ist_now

YAHOO_SYMBOLS = {
    "nifty": "^NSEI",
    "vix": "^INDIAVIX",
}

GLOBAL_SYMBOLS = {
    "sp500": "^GSPC",
    "nasdaq": "^IXIC",
    "nikkei": "^N225",
    "hangseng": "^HSI",
    "kospi": "^KS11",
    "usdinr": "INR=X",
    "brent": "BZ=F",
    "us10y": "^TNX",
    "dxy": "DX-Y.NYB",
}

# Asian indices whose opening print is known before NSE opens at 09:15 IST:
# Nikkei 225 and KOSPI open at 09:00 JST/KST (05:30 IST), Hang Seng at 09:30 HKT (07:00 IST).
# Their opening gap on the NSE session's own date is a legitimate pre-open cue.
ASIA_OPEN_CUES = {"nikkei": "a_nk", "hangseng": "a_hs", "kospi": "a_ks"}


@dataclass
class MarketData:
    nifty: pd.DataFrame                     # Open, High, Low, Close, Volume (DatetimeIndex, tz-naive)
    vix: pd.Series | None = None            # India VIX close
    globals: dict[str, pd.Series] = field(default_factory=dict)  # name -> close series
    global_opens: dict[str, pd.Series] = field(default_factory=dict)  # name -> open series (Asian cues)
    source: str = "unknown"
    is_synthetic: bool = False
    fetched_at: dt.datetime = field(default_factory=ist_now)
    notes: list[str] = field(default_factory=list)
    stale: list[str] = field(default_factory=list)   # series served from the on-disk cache, with how old

    @property
    def last_date(self) -> dt.date:
        return self.nifty.index[-1].date()


# ── Cleaning ────────────────────────────────────────────────────────────────

def clean_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    if isinstance(df.columns, pd.MultiIndex):
        df = df.copy()
        df.columns = [c[0] for c in df.columns]
    cols = {c.lower(): c for c in df.columns}
    rename = {}
    for want in ("open", "high", "low", "close", "volume"):
        if want in cols:
            rename[cols[want]] = want.capitalize()
    df = df.rename(columns=rename)
    if "Close" not in df.columns:
        raise ValueError("price data has no Close column")
    for c in ("Open", "High", "Low"):
        if c not in df.columns:
            df[c] = df["Close"]
    if "Volume" not in df.columns:
        df["Volume"] = 0.0
    df = df[["Open", "High", "Low", "Close", "Volume"]].apply(pd.to_numeric, errors="coerce")
    idx = pd.to_datetime(df.index)
    if getattr(idx, "tz", None) is not None:
        idx = idx.tz_localize(None)
    df.index = idx.normalize()
    df = df[~df.index.duplicated(keep="last")].sort_index()
    df = df.dropna(subset=["Close"])
    df = df[df["Close"] > 0].copy()
    for c in ("Open", "High", "Low"):
        df[c] = df[c].where(df[c] > 0, df["Close"])
    df["High"] = df[["Open", "High", "Low", "Close"]].max(axis=1)
    df["Low"] = df[["Open", "High", "Low", "Close"]].min(axis=1)
    df["Volume"] = df["Volume"].fillna(0.0).clip(lower=0)
    return df


def _clean_series(s: pd.Series) -> pd.Series:
    s = pd.to_numeric(s, errors="coerce").dropna()
    idx = pd.to_datetime(s.index)
    if getattr(idx, "tz", None) is not None:
        idx = idx.tz_localize(None)
    s.index = idx.normalize()
    s = s[~s.index.duplicated(keep="last")].sort_index()
    return s[s > 0]


# ── Yahoo ───────────────────────────────────────────────────────────────────

def default_cache_dir() -> Path:
    """NIFTY_DATA_CACHE, else a folder in the system temp directory (survives between requests on one host)."""
    return Path(os.environ.get("NIFTY_DATA_CACHE") or Path(tempfile.gettempdir()) / "nifty_engine_cache")


def _cache_path(cache_dir: Path, symbol: str) -> Path:
    return cache_dir / (re.sub(r"[^A-Za-z0-9]+", "_", symbol).strip("_") + ".csv")


def save_cached(cache_dir: Path, symbol: str, df: pd.DataFrame) -> None:
    """Write atomically, so a crash mid-write never leaves a truncated cache file behind."""
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
        path = _cache_path(cache_dir, symbol)
        tmp = path.with_suffix(".tmp")
        df.to_csv(tmp)
        os.replace(tmp, path)
    except OSError:
        pass                                    # a read-only disk must not break a live analysis


def load_cached(cache_dir: Path, symbol: str, max_age_days: float) -> tuple[pd.DataFrame, dt.datetime] | None:
    path = _cache_path(cache_dir, symbol)
    if not path.exists():
        return None
    saved = dt.datetime.fromtimestamp(path.stat().st_mtime, tz=dt.timezone.utc).astimezone(IST)
    if (ist_now() - saved).total_seconds() > max_age_days * 86400:
        return None
    try:
        df = clean_ohlcv(pd.read_csv(path, index_col=0, parse_dates=True))
    except (OSError, ValueError):
        return None
    return (df, saved) if len(df) else None


class YahooProvider:
    def __init__(self, years: int = 8, attempts: int = 3, cache_dir: str | Path | None = None,
                 max_cache_age_days: float = 10.0):
        self.years = years
        self.attempts = attempts
        self.cache_dir = Path(cache_dir) if cache_dir else default_cache_dir()
        self.max_cache_age_days = max_cache_age_days
        self.stale: list[str] = []
        self._session = None
        try:  # Yahoo blocks datacenter IPs unless requests look like a browser.
            from curl_cffi import requests as curl_requests

            self._session = curl_requests.Session(impersonate="chrome")
        except Exception:
            self._session = None

    def _download(self, symbol: str) -> pd.DataFrame:
        import yfinance as yf

        start = (dt.date.today() - dt.timedelta(days=int(self.years * 365.25))).isoformat()
        last_err: Exception | None = None
        for i in range(self.attempts):
            try:
                kwargs = dict(start=start, interval="1d", auto_adjust=False, progress=False)
                if self._session is not None:
                    kwargs["session"] = self._session
                df = yf.download(symbol, **kwargs)
                if df is None or df.empty:
                    raise ValueError(f"no data for {symbol}")
                save_cached(self.cache_dir, symbol, clean_ohlcv(df))
                return df
            except Exception as e:  # rate limits / transient errors
                last_err = e
                if i + 1 < self.attempts:
                    time.sleep(2 * (i + 1))
        cached = load_cached(self.cache_dir, symbol, self.max_cache_age_days)
        if cached is not None:
            df, saved = cached
            self.stale.append(f"{symbol}: Yahoo download failed ({str(last_err)[:120]}), so the copy saved "
                              f"{saved:%Y-%m-%d %H:%M} IST is used (last bar {df.index[-1].date()}). Anything after "
                              "that bar is missing from this analysis.")
            return df
        raise RuntimeError(f"Yahoo download failed for {symbol}: {last_err}")

    def fetch(self, include_globals: bool = True) -> MarketData:
        notes: list[str] = []
        nifty = clean_ohlcv(self._download(YAHOO_SYMBOLS["nifty"]))
        vix = None
        try:
            vix = _clean_series(clean_ohlcv(self._download(YAHOO_SYMBOLS["vix"]))["Close"])
        except Exception as e:
            notes.append(f"India VIX unavailable ({e}); implied-vol inputs fall back to realised vol.")
        glob: dict[str, pd.Series] = {}
        opens: dict[str, pd.Series] = {}
        if include_globals:
            for name, sym in GLOBAL_SYMBOLS.items():
                try:
                    bars = clean_ohlcv(self._download(sym))
                    glob[name] = _clean_series(bars["Close"])
                    if name in ASIA_OPEN_CUES:
                        opens[name] = _clean_series(bars["Open"])
                except Exception as e:
                    notes.append(f"{name} ({sym}) unavailable: {e}")
        return MarketData(nifty=nifty, vix=vix, globals=glob, global_opens=opens, source="yahoo", notes=notes)


def asia_open_gap(open_: pd.Series, close: pd.Series) -> pd.Series:
    """Log opening gap of an Asian index, dated by its own session: ln(open_x / close_prev).

    A bar is dropped when its open equals the previous close (no opening print yet) or equals its own
    close: `clean_ohlcv` fills a missing open with the close, and the close of an Asian session is
    printed after NSE opens, so using it would leak later information into the pre-open forecast."""
    o = open_.dropna()
    c = close.dropna()
    prev = c.shift(1).reindex(o.index)
    same = c.reindex(o.index)
    g = np.log(o / prev)
    filled = np.abs(np.log(o / same)) < 1e-9
    g = g[np.isfinite(g) & (g.abs() > 1e-7) & ~filled.fillna(False)]
    return g.clip(-0.15, 0.15)


# ── CSV ─────────────────────────────────────────────────────────────────────

def _read_price_csv(path_or_buf) -> pd.DataFrame:
    df = pd.read_csv(path_or_buf)
    date_col = next((c for c in df.columns if c.strip().lower() in ("date", "datetime", "timestamp")), df.columns[0])
    df[date_col] = pd.to_datetime(df[date_col], dayfirst=False, errors="coerce")
    df = df.dropna(subset=[date_col]).set_index(date_col)
    df.columns = [c.strip() for c in df.columns]
    return df


class CSVProvider:
    """Load NIFTY OHLCV (and optional VIX / global closes) from CSV files."""

    def __init__(self, nifty_csv, vix_csv=None, global_csvs: dict | None = None):
        self.nifty_csv = nifty_csv
        self.vix_csv = vix_csv
        self.global_csvs = global_csvs or {}

    def fetch(self) -> MarketData:
        nifty = clean_ohlcv(_read_price_csv(self.nifty_csv))
        vix = None
        if self.vix_csv:
            vix = _clean_series(clean_ohlcv(_read_price_csv(self.vix_csv))["Close"])
        glob = {k: _clean_series(clean_ohlcv(_read_price_csv(v))["Close"]) for k, v in self.global_csvs.items()}
        return MarketData(nifty=nifty, vix=vix, globals=glob, source="csv")


# ── Synthetic ───────────────────────────────────────────────────────────────

def synthetic_market(n_days: int = 1600, seed: int = 7, end: dt.date | None = None,
                     end_price: float = 25_800.0) -> MarketData:
    """Regime-switching GJR-GARCH market with fat tails, overnight gaps driven by
    a simulated US session, intraday ranges from Brownian bridges and an India-VIX
    proxy. Realistic enough to exercise every model; NOT real market data."""
    rng = np.random.default_rng(seed)
    cal = TradingCalendar()
    if end is None:
        now = ist_now()
        end = now.date()
        # last *completed* session
        if not (cal.is_trading_day(end) and now.time() >= cal.close_t):
            end = cal.prev_trading_day(end)
    days: list[dt.date] = []
    d = end
    while len(days) < n_days:
        if cal.is_trading_day(d):
            days.append(d)
        d -= dt.timedelta(days=1)
    dates = pd.DatetimeIndex(sorted(days))

    # Hidden regimes: 0 calm bull, 1 choppy, 2 stress
    A = np.array([[0.985, 0.012, 0.003], [0.020, 0.970, 0.010], [0.030, 0.050, 0.920]])
    reg_mu = np.array([0.0006, 0.0000, -0.0011])
    reg_vm = np.array([0.80, 1.00, 1.75])
    regimes = np.zeros(n_days, dtype=int)
    for t in range(1, n_days):
        regimes[t] = rng.choice(3, p=A[regimes[t - 1]])

    nu = 5.0
    tdraw = rng.standard_t(nu, size=(n_days, 3)) / np.sqrt(nu / (nu - 2))
    us = 0.0095 * tdraw[:, 0]                       # simulated US session return (date t, after India close)
    omega, alpha, gamma, beta = 2.0e-6, 0.04, 0.08, 0.88
    var_t = omega / (1 - alpha - gamma / 2 - beta)
    intraday = np.zeros(n_days)
    gaps = np.zeros(n_days)
    sig = np.zeros(n_days)
    prev_eps = 0.0
    for t in range(n_days):
        var_t = omega + (alpha + gamma * (prev_eps < 0)) * prev_eps ** 2 + beta * var_t
        s = np.sqrt(var_t) * reg_vm[regimes[t]]
        sig[t] = s
        gap_noise = 0.35 * s * tdraw[t, 1]
        gaps[t] = (0.30 * us[t - 1] if t > 0 else 0.0) + gap_noise
        intraday[t] = reg_mu[regimes[t]] + 0.85 * s * tdraw[t, 2]
        prev_eps = gaps[t] + intraday[t] - reg_mu[regimes[t]]

    logc = np.cumsum(gaps + intraday)
    close = np.exp(logc - logc[-1]) * end_price
    prev_close = np.concatenate([[close[0] / np.exp(gaps[0] + intraday[0])], close[:-1]])
    open_ = prev_close * np.exp(gaps)

    steps = 30
    w = rng.standard_normal((n_days, steps)).cumsum(axis=1) / np.sqrt(steps)
    frac = np.arange(1, steps + 1) / steps
    bridge = w - frac[None, :] * w[:, -1:]
    path = frac[None, :] * intraday[:, None] + bridge * (0.85 * sig[:, None])
    hi = np.maximum(path.max(axis=1), np.maximum(0.0, intraday))
    lo = np.minimum(path.min(axis=1), np.minimum(0.0, intraday))
    high = open_ * np.exp(hi)
    low = open_ * np.exp(lo)
    volume = rng.lognormal(np.log(2.5e5), 0.25, n_days) * (1 + 8 * np.abs(gaps + intraday))

    nifty = pd.DataFrame({"Open": open_, "High": high, "Low": low, "Close": close, "Volume": volume}, index=dates)
    nifty = clean_ohlcv(nifty)

    tot_sig = np.sqrt(sig ** 2 * (0.35 ** 2 + 0.85 ** 2))
    vix_raw = 100 * tot_sig * np.sqrt(252) * 1.15 * np.exp(rng.normal(0, 0.04, n_days))
    vix = pd.Series(pd.Series(vix_raw).ewm(span=3).mean().values, index=dates, name="vix")

    us_close = pd.Series(4800 * np.exp(np.cumsum(us)), index=dates)
    nasdaq = pd.Series(15000 * np.exp(np.cumsum(1.25 * us + 0.004 * rng.standard_normal(n_days))), index=dates)
    usdinr = pd.Series(83 * np.exp(np.cumsum(0.0025 * rng.standard_normal(n_days) - 0.05 * (gaps + intraday))), index=dates)
    brent = pd.Series(80 * np.exp(np.cumsum(0.018 * rng.standard_normal(n_days))), index=dates)
    glob = {"sp500": us_close, "nasdaq": nasdaq, "usdinr": usdinr, "brent": brent}

    md = MarketData(nifty=nifty, vix=vix, globals=glob, source="synthetic", is_synthetic=True)
    md.notes.append("SYNTHETIC DEMO DATA — simulated prices, not the real NIFTY 50. Use source=yahoo or csv for real analysis.")
    return md


def load_market(source: str = "yahoo", years: int = 8, seed: int = 7, nifty_csv=None, vix_csv=None) -> MarketData:
    source = (source or "yahoo").lower()
    if source == "synthetic":
        return synthetic_market(n_days=min(int(years * 252), 2200), seed=seed)
    if source == "csv":
        if not nifty_csv:
            raise ValueError("source=csv needs nifty_csv")
        return CSVProvider(nifty_csv, vix_csv).fetch()
    prov = YahooProvider(years=years)
    md = prov.fetch()
    md.stale = list(prov.stale)
    return md


# ── Option chains ───────────────────────────────────────────────────────────

CHAIN_COLUMNS = [
    "strike", "ce_ltp", "pe_ltp", "ce_bid", "ce_ask", "pe_bid", "pe_ask",
    "ce_iv", "pe_iv", "ce_oi", "pe_oi", "ce_chg_oi", "pe_chg_oi", "ce_volume", "pe_volume",
]


@dataclass
class OptionChain:
    table: pd.DataFrame                  # CHAIN_COLUMNS, one row per strike
    expiry: dt.date | None = None
    underlying: float | None = None
    source: str = "unknown"              # nse | csv | model
    is_model: bool = False               # True when premiums are model estimates, not quotes
    notes: list[str] = field(default_factory=list)
    smile: dict | None = None            # fitted smile (options.fit_smile) for strikes without quotes
    forward: float | None = None         # put-call-parity forward for this expiry (options.parity_forward)
    svi: dict | None = None              # arbitrage-free SVI fit (risk_neutral.fit_svi_chain); preferred over
                                         # `smile` for strikes without a quote, which are mostly in the wings

    @property
    def has_oi(self) -> bool:
        return not self.is_model and self.table[["ce_oi", "pe_oi"]].fillna(0).to_numpy().sum() > 0


def _num(x) -> float:
    if x is None:
        return np.nan
    if isinstance(x, (int, float, np.number)):
        return float(x)
    s = str(x).replace(",", "").strip()
    if s in ("", "-", "--", "nan", "None"):
        return np.nan
    try:
        return float(s)
    except ValueError:
        return np.nan


def _empty_chain_frame(strikes) -> pd.DataFrame:
    df = pd.DataFrame({c: np.nan for c in CHAIN_COLUMNS}, index=range(len(strikes)))
    df["strike"] = list(strikes)
    return df


def parse_nse_chain_json(payload: dict, expiry: str | None = None) -> OptionChain:
    """Parse NSE's option-chain JSON (legacy `option-chain-indices` or v3 format)."""
    rec = payload.get("records", payload)
    rows = rec.get("data") or payload.get("filtered", {}).get("data") or []
    underlying = _num(rec.get("underlyingValue"))
    expiries = rec.get("expiryDates") or []
    target = expiry or (expiries[0] if expiries else None)
    out = []
    for r in rows:
        exp = r.get("expiryDate") or r.get("expiryDates")
        if target and exp and str(exp) != str(target):
            continue
        ce, pe = r.get("CE") or {}, r.get("PE") or {}
        if not np.isfinite(underlying):
            underlying = _num(ce.get("underlyingValue") or pe.get("underlyingValue"))
        out.append({
            "strike": _num(r.get("strikePrice")),
            "ce_ltp": _num(ce.get("lastPrice")), "pe_ltp": _num(pe.get("lastPrice")),
            "ce_bid": _num(ce.get("bidprice", ce.get("buyPrice1"))), "ce_ask": _num(ce.get("askPrice", ce.get("sellPrice1"))),
            "pe_bid": _num(pe.get("bidprice", pe.get("buyPrice1"))), "pe_ask": _num(pe.get("askPrice", pe.get("sellPrice1"))),
            "ce_iv": _num(ce.get("impliedVolatility")), "pe_iv": _num(pe.get("impliedVolatility")),
            "ce_oi": _num(ce.get("openInterest")), "pe_oi": _num(pe.get("openInterest")),
            "ce_chg_oi": _num(ce.get("changeinOpenInterest")), "pe_chg_oi": _num(pe.get("changeinOpenInterest")),
            "ce_volume": _num(ce.get("totalTradedVolume")), "pe_volume": _num(pe.get("totalTradedVolume")),
        })
    if not out:
        raise ValueError("option chain JSON contained no rows")
    table = pd.DataFrame(out).groupby("strike", as_index=False).first().sort_values("strike").reset_index(drop=True)
    exp_date = None
    if target:
        try:
            exp_date = dt.datetime.strptime(str(target), "%d-%b-%Y").date()
        except ValueError:
            exp_date = None
    return OptionChain(table=table[CHAIN_COLUMNS], expiry=exp_date,
                       underlying=underlying if np.isfinite(underlying) else None, source="nse")


def fetch_nse_option_chain(symbol: str = "NIFTY", timeout: float = 10.0) -> OptionChain:
    """Best-effort live option chain from nseindia.com. Raises on failure."""
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                      "(KHTML, like Gecko) Chrome/124.0 Safari/537.36",
        "Accept": "application/json, text/plain, */*",
        "Accept-Language": "en-US,en;q=0.9",
        "Referer": "https://www.nseindia.com/option-chain",
    }
    try:
        from curl_cffi import requests as http

        s = http.Session(impersonate="chrome")
    except Exception:
        import requests as http

        s = http.Session()
    base = "https://www.nseindia.com"
    s.get(f"{base}/option-chain", headers=headers, timeout=timeout)
    errors = []
    try:
        info = s.get(f"{base}/api/option-chain-contract-info?symbol={symbol}", headers=headers, timeout=timeout).json()
        exp = (info.get("expiryDates") or [None])[0]
        data = s.get(f"{base}/api/option-chain-v3?type=Indices&symbol={symbol}&expiry={exp}",
                     headers=headers, timeout=timeout).json()
        return parse_nse_chain_json(data, exp)
    except Exception as e:
        errors.append(f"v3: {e}")
    try:
        data = s.get(f"{base}/api/option-chain-indices?symbol={symbol}", headers=headers, timeout=timeout).json()
        return parse_nse_chain_json(data)
    except Exception as e:
        errors.append(f"legacy: {e}")
    raise RuntimeError("NSE option chain unavailable — " + "; ".join(errors))


_NORMALISED_ALIASES = {
    "strike": ["strike", "strike price", "strikeprice", "strike_price"],
    "ce_ltp": ["ce_ltp", "call_ltp", "call ltp", "ce ltp", "c_ltp"],
    "pe_ltp": ["pe_ltp", "put_ltp", "put ltp", "pe ltp", "p_ltp"],
    "ce_oi": ["ce_oi", "call_oi", "call oi", "ce oi"],
    "pe_oi": ["pe_oi", "put_oi", "put oi", "pe oi"],
    "ce_iv": ["ce_iv", "call_iv", "call iv"],
    "pe_iv": ["pe_iv", "put_iv", "put iv"],
    "ce_chg_oi": ["ce_chg_oi", "call_chg_oi", "ce_change_oi"],
    "pe_chg_oi": ["pe_chg_oi", "put_chg_oi", "pe_change_oi"],
    "ce_volume": ["ce_volume", "call_volume", "ce_vol"],
    "pe_volume": ["pe_volume", "put_volume", "pe_vol"],
    "ce_bid": ["ce_bid", "call_bid"], "ce_ask": ["ce_ask", "call_ask"],
    "pe_bid": ["pe_bid", "put_bid"], "pe_ask": ["pe_ask", "put_ask"],
}


def parse_option_chain_csv(text: str, expiry: dt.date | None = None, underlying: float | None = None) -> OptionChain:
    """Parse NSE's downloaded option-chain CSV (calls | STRIKE | puts) or a normalised CSV."""
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if not lines:
        raise ValueError("empty option chain CSV")
    header_idx = next((i for i, ln in enumerate(lines[:5]) if "STRIKE" in ln.upper()), None)

    def _cells(ln: str) -> list[str]:
        return [c.strip().strip('"').upper() for c in ln.split(",")]

    # NSE's own file has bare "OI" columns on both sides of STRIKE; a normalised file has ce_oi / pe_oi
    if header_idx is not None and "STRIKE" in _cells(lines[header_idx]) and _cells(lines[header_idx]).count("OI") >= 2:
        # NSE layout: OI, CHNG IN OI, VOLUME, IV, LTP, CHNG, BID QTY, BID, ASK, ASK QTY, STRIKE, (mirrored puts)
        import csv

        rows = list(csv.reader(lines[header_idx:]))
        head = [h.strip().upper() for h in rows[0]]
        k = head.index("STRIKE")
        left, right = head[:k], head[k + 1:]

        def col(side, names, row):
            for n in names:
                if n in side:
                    j = side.index(n)
                    return _num(row[j] if side is left else row[k + 1 + j])
            return np.nan

        recs = []
        for r in rows[1:]:
            if len(r) <= k:
                continue
            strike = _num(r[k])
            if not np.isfinite(strike):
                continue
            recs.append({
                "strike": strike,
                "ce_oi": col(left, ["OI"], r), "ce_chg_oi": col(left, ["CHNG IN OI"], r),
                "ce_volume": col(left, ["VOLUME"], r), "ce_iv": col(left, ["IV"], r),
                "ce_ltp": col(left, ["LTP"], r), "ce_bid": col(left, ["BID"], r), "ce_ask": col(left, ["ASK"], r),
                "pe_oi": col(right, ["OI"], r), "pe_chg_oi": col(right, ["CHNG IN OI"], r),
                "pe_volume": col(right, ["VOLUME"], r), "pe_iv": col(right, ["IV"], r),
                "pe_ltp": col(right, ["LTP"], r), "pe_bid": col(right, ["BID"], r), "pe_ask": col(right, ["ASK"], r),
            })
        table = pd.DataFrame(recs)
    else:
        df = pd.read_csv(io.StringIO("\n".join(lines)))
        norm = {re.sub(r"\s+", " ", c.strip().lower()): c for c in df.columns}
        table = pd.DataFrame()
        for want, aliases in _NORMALISED_ALIASES.items():
            src = next((norm[a] for a in aliases if a in norm), None)
            table[want] = df[src].map(_num) if src is not None else np.nan
        if table["strike"].isna().all():
            raise ValueError("could not find a strike column in the option chain CSV")
    for c in CHAIN_COLUMNS:
        if c not in table.columns:
            table[c] = np.nan
    table = table[CHAIN_COLUMNS].dropna(subset=["strike"]).sort_values("strike").reset_index(drop=True)
    return OptionChain(table=table, expiry=expiry, underlying=underlying, source="csv")

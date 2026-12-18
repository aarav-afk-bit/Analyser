"""
Company fundamentals that survive Yahoo's rate limits.

Yahoo throttles `Ticker.info` (the call behind every fundamental figure) hard from cloud IPs: on Render it
fails with YFRateLimitError while price history still loads, and the stock page showed N/A for every
fundamental. `get_info` tries, in order:

  1. an in-process copy less than a day old;
  2. Yahoo live;
  3. the last good copy on local disk (any age);
  4. the weekly snapshot on the `fundamentals-snapshot` branch (written by
     .github/workflows/fundamentals-snapshot.yml, whose runners Yahoo does not throttle);
  5. the snapshot bundled with the code (backend/data/fundamentals_snapshot.json, NIFTY 50).

Whatever the source, `refresh_price_fields` then recomputes everything that depends on the share price
from the price history that did load: previous close, 52-week range, average volume, market cap and the
price ratios (P/E, forward P/E, P/B, dividend yield). A week-old snapshot therefore gives current
valuation ratios, built on week-old accounting figures (which change quarterly).
"""

from __future__ import annotations

import json
import math
import os
import threading
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
BUNDLED = HERE / "data" / "fundamentals_snapshot.json"
REMOTE_URL = os.environ.get(
    "FUNDAMENTALS_RAW_URL",
    "https://raw.githubusercontent.com/aarav-afk-bit/Analyser/fundamentals-snapshot/fundamentals_snapshot.json")
CACHE_DIR = Path(os.environ.get("ANALYSER_CACHE_DIR", "/tmp/analyser_cache")) / "info"
MEMORY_TTL = 24 * 3600
REMOTE_TTL = 12 * 3600

# Every `info` key the analysis reads; the snapshot keeps only these.
KEYS = [
    "longName", "shortName", "sector", "industry", "country", "exchange", "website", "currency", "financialCurrency",
    "marketCap", "enterpriseValue", "sharesOutstanding", "floatShares", "beta",
    "trailingPE", "forwardPE", "pegRatio", "trailingPegRatio", "priceToBook", "priceToSalesTrailing12Months",
    "enterpriseToRevenue", "enterpriseToEbitda", "trailingEps", "forwardEps", "bookValue",
    "revenueGrowth", "earningsGrowth", "profitMargins", "operatingMargins", "grossMargins",
    "returnOnEquity", "returnOnAssets", "debtToEquity", "currentRatio", "quickRatio",
    "totalRevenue", "totalDebt", "totalCash", "ebitda", "freeCashflow", "netIncomeToCommon",
    "dividendRate", "dividendYield", "trailingAnnualDividendYield", "payoutRatio",
    "recommendationKey", "numberOfAnalystOpinions", "targetMeanPrice", "targetHighPrice", "targetLowPrice",
    "previousClose", "currentPrice", "fiftyTwoWeekHigh", "fiftyTwoWeekLow", "averageVolume",
]
CORE = ("longName", "sector", "trailingEps", "bookValue", "returnOnEquity", "profitMargins", "revenueGrowth")
PRICE_FIELDS = ("previousClose", "currentPrice", "fiftyTwoWeekHigh", "fiftyTwoWeekLow", "averageVolume", "marketCap")

_mem: dict[str, tuple[float, dict]] = {}
_remote: dict = {"at": 0.0, "data": None}
_lock = threading.Lock()


def _num(x) -> float | None:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def usable(info) -> bool:
    """A real answer, not Yahoo's rate-limit stub: at least three of the core fields."""
    return isinstance(info, dict) and sum(info.get(k) not in (None, "", "N/A") for k in CORE) >= 3


def trim(info: dict) -> dict:
    return {k: info[k] for k in KEYS if info.get(k) is not None}


def _disk_path(ticker: str) -> Path:
    return CACHE_DIR / (ticker.upper().replace("/", "_") + ".json")


def _load_snapshot_file(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def _remote_snapshot(timeout: float = 5.0) -> dict | None:
    with _lock:
        if time.time() - _remote["at"] < REMOTE_TTL:
            return _remote["data"]
    data = None
    try:
        with urllib.request.urlopen(REMOTE_URL, timeout=timeout) as r:
            data = json.loads(r.read().decode())
    except Exception:
        data = None
    with _lock:
        _remote.update(at=time.time(), data=data)
    return data


def _from_snapshot(snap: dict | None, ticker: str) -> tuple[dict, str] | None:
    if not snap:
        return None
    rec = (snap.get("tickers") or {}).get(ticker.upper())
    return (dict(rec), str(snap.get("as_of", ""))) if rec else None


def get_info(ticker: str, live_fn) -> tuple[dict, dict]:
    """(info, meta). meta = {"source": live|memory|disk|snapshot|bundled|none, "as_of": ISO date or None,
    "error": live error text or None}."""
    t = ticker.upper()
    now = time.time()
    hit = _mem.get(t)
    if hit and now - hit[0] < MEMORY_TTL:
        return dict(hit[1]), {"source": "memory", "as_of": time.strftime("%Y-%m-%d", time.gmtime(hit[0])), "error": None}
    err = None
    try:
        info = live_fn()
        if usable(info):
            info = dict(info)
            _mem[t] = (now, info)
            try:
                CACHE_DIR.mkdir(parents=True, exist_ok=True)
                _disk_path(t).write_text(json.dumps({"at": now, "info": trim(info)}))
            except OSError:
                pass
            return info, {"source": "live", "as_of": time.strftime("%Y-%m-%d", time.gmtime(now)), "error": None}
        err = "Yahoo returned no usable company data"
    except Exception as e:                                   # rate limit, network, parse errors
        err = f"{type(e).__name__}: {e}"[:200]
    try:
        d = json.loads(_disk_path(t).read_text())
        if usable(d.get("info")):
            return d["info"], {"source": "disk", "as_of": time.strftime("%Y-%m-%d", time.gmtime(d["at"])), "error": err}
    except (OSError, ValueError, KeyError):
        pass
    for source, snap in (("snapshot", _remote_snapshot()), ("bundled", _load_snapshot_file(BUNDLED))):
        got = _from_snapshot(snap, t)
        if got and usable(got[0]):
            return got[0], {"source": source, "as_of": got[1] or None, "error": err}
    return {}, {"source": "none", "as_of": None, "error": err}


def refresh_price_fields(info: dict, df, meta: dict, shares_fn=None) -> dict:
    """Fill or recompute the price-dependent fields from the daily price history `df` (Open/High/Low/
    Close/Volume). Live Yahoo values are kept where present; cached and snapshot values are replaced, since
    the price has moved since they were taken."""
    info = dict(info)
    if df is None or len(df) == 0:
        return info
    stale = meta.get("source") != "live"
    close = _num(df["Close"].iloc[-1])
    last_year = df.tail(252)

    def put(key, value):
        if value is not None and (stale or info.get(key) is None):
            info[key] = value

    if close:
        put("currentPrice", close)
    if len(df) > 1:
        put("previousClose", _num(df["Close"].iloc[-2]))
    put("fiftyTwoWeekHigh", _num(last_year["High"].max()))
    put("fiftyTwoWeekLow", _num(last_year["Low"].min()))
    put("averageVolume", _num(df["Volume"].tail(63).mean()))
    if not close:
        return info
    shares = _num(info.get("sharesOutstanding"))
    if shares is None and shares_fn is not None and info.get("marketCap") is None:
        try:
            shares = _num(shares_fn())
        except Exception:
            shares = None
        if shares:
            info["sharesOutstanding"] = shares
    if shares and (stale or info.get("marketCap") is None):
        info["marketCap"] = shares * close
    if stale:
        eps, feps, bv, dr = (_num(info.get(k)) for k in ("trailingEps", "forwardEps", "bookValue", "dividendRate"))
        if eps and eps > 0:
            info["trailingPE"] = close / eps
        if feps and feps > 0:
            info["forwardPE"] = close / feps
        if bv and bv > 0:
            info["priceToBook"] = close / bv
        if dr is not None:
            info["dividendYield"] = 100 * dr / close           # yfinance ≥ 0.2.5x reports this in percent
    return info


def describe(meta: dict) -> str | None:
    """One line for the report when the figures are not live."""
    src, as_of = meta.get("source"), meta.get("as_of")
    if src in ("live", "memory"):
        return None
    if src == "none":
        return ("Company fundamentals unavailable: Yahoo refused the request "
                f"({meta.get('error') or 'no data'}) and no saved copy exists for this ticker.")
    where = {"disk": "the last successful fetch on this server", "snapshot": "the weekly fundamentals snapshot",
             "bundled": "the fundamentals snapshot shipped with the app"}[src]
    return (f"Yahoo is rate-limiting company data right now, so fundamentals come from {where} "
            f"(as of {as_of or 'unknown'}). Price-based figures (P/E, P/B, yield, market cap, 52-week range) "
            "are recomputed from today's price.")

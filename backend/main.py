"""
FastAPI backend for the stock analyzer and the NIFTY 50 engine.

  /api/analyze              single-stock analysis (original project)
  /api/nifty                NIFTY 50 analyst note: forecast, Monte Carlo, options desk …
  /api/nifty/backtest       the 10-year walk-forward backtest summary and report
  /api/nifty/overfitting    the overfitting and leakage audit of that backtest
  /api/earnings-call        earnings-call transcript analyser
  /api/nifty/ledger         the live forecast ledger (forecasts recorded before the outcome)
  /api/management/*         Management Watch scoring

Deploy this separately from the Next.js frontend (Render / Railway / Fly.io —
NOT Vercel, since the walk-forward backtest can take longer than Vercel's
serverless function timeout). See ../README.md for deployment steps.
"""

import json
import os
import re
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from analysis import run_analysis
from nifty_engine.analyst import run_nifty_analysis
from nifty_engine.earnings_call import analyze_transcript, to_markdown as transcript_markdown
from nifty_engine.fundamental import load_constituents
from nifty_engine.management import score_company, template as management_template, watchlist
from nifty_engine.utils import to_jsonable
from ttl_cache import TTLCache

app = FastAPI(title="Stock Analyzer API", version="1.1.0")

# ── CORS ──────────────────────────────────────────────────────
# Set FRONTEND_ORIGIN to your deployed Vercel URL in production, e.g.
# https://your-app.vercel.app  (comma-separate multiple origins if needed).
_origins_env = os.environ.get("FRONTEND_ORIGIN", "*")
_allow_origins = [o.strip() for o in _origins_env.split(",")] if _origins_env != "*" else ["*"]

app.add_middleware(
    CORSMiddleware,
    allow_origins=_allow_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

TICKER_RE = re.compile(r"^[A-Za-z0-9\.\-\^=]{1,15}$")

# Small in-memory caches so repeated requests within a few minutes don't re-run the whole (slow) pipeline.
# Entries expire and the number kept is capped, so memory stays bounded. Fine for a single server instance;
# swap for Redis if you scale to multiple instances.
_CACHE = TTLCache(max_entries=int(os.environ.get("ANALYZE_CACHE_ENTRIES", "64")))
_CACHE_TTL_SECONDS = 5 * 60
_STARTED = time.time()
_LAST_NIFTY_RUN: dict = {}


class AnalyzeResponse(BaseModel):
    report_text: str
    data: dict
    error: str | None = None
    cached: bool = False


@app.get("/")
def root():
    return {"status": "ok", "service": "stock-analyzer-api"}


@app.get("/api/analyze", response_model=AnalyzeResponse)
def analyze(
    ticker: str = Query(..., description="Ticker symbol, e.g. AAPL, TCS.NS, RELIANCE.NS"),
    backtest_days: int | None = Query(
        60, ge=10, le=252, description="Walk-forward backtest window (lower = faster)"
    ),
    fresh: bool = Query(False, description="Bypass cache and force a fresh run"),
):
    ticker = ticker.strip().upper()
    if not TICKER_RE.match(ticker):
        raise HTTPException(status_code=400, detail="Invalid ticker format")

    cache_key = f"{ticker}:{backtest_days}"

    cached_result = None if fresh else _CACHE.get(cache_key)
    if cached_result is not None:
        return {**cached_result, "cached": True}

    news_api_key = os.environ.get("NEWS_API_KEY")
    result = run_analysis(ticker, news_api_key=news_api_key, backtest_days=backtest_days)

    if result.get("error"):
        # Still return 200 with the error field populated so the frontend can
        # show the partial report/log — most failures here are bad tickers or
        # upstream (Yahoo Finance) hiccups, not server bugs.
        _CACHE.pop(cache_key, None)
        return {**result, "cached": False}

    _CACHE.set(cache_key, result, _CACHE_TTL_SECONDS)
    return {**result, "cached": False}


@app.get("/api/health")
def health():
    """Liveness plus what an operator needs: uptime, deployed commit, cache use and the last NIFTY run."""
    commit = os.environ.get("RENDER_GIT_COMMIT") or os.environ.get("GIT_COMMIT") or ""
    return {"status": "healthy", "version": app.version, "commit": commit[:12] or None,
            "uptime_seconds": round(time.time() - _STARTED),
            "caches": {"analyze": _CACHE.stats(), "nifty": _NIFTY_CACHE.stats()},
            "nifty_last_run": _LAST_NIFTY_RUN or None,
            "backtest_report": (BACKTEST_DIR / "summary.json").exists()}


# ── NIFTY 50 engine ───────────────────────────────────────────

BACKTEST_DIR = Path(__file__).resolve().parent.parent / "backtest"
_NIFTY_CACHE = TTLCache(max_entries=int(os.environ.get("NIFTY_CACHE_ENTRIES", "16")))
_NIFTY_LOCK = threading.Lock()
MAX_TEXT = 600_000  # characters accepted for transcripts / option-chain CSVs


class NiftyRequest(BaseModel):
    source: str = Field("yahoo", pattern="^(yahoo|synthetic)$")
    mode: str | None = Field(None, pattern="^(eod|pre_open|live)$")
    spot: float | None = Field(None, gt=1000, lt=200000)
    capital: float | None = Field(None, ge=10_000, le=1e10)
    risk_pct: float | None = Field(None, gt=0, le=10)
    max_lots: int | None = Field(None, ge=0, le=500)
    pe: float | None = Field(None, gt=0, lt=200)
    pb: float | None = Field(None, gt=0, lt=50)
    dy: float | None = Field(None, ge=0, lt=20)
    gsec: float | None = Field(None, gt=0, lt=30)
    option_chain_csv: str | None = Field(None, max_length=MAX_TEXT)
    fetch_chain: bool = False
    constituents: bool = False
    fresh: bool = False


class NiftyResponse(BaseModel):
    report_text: str
    data: dict | None = None
    error: str | None = None
    cached: bool = False


def _run_nifty(req: NiftyRequest) -> dict:
    key = json.dumps(req.model_dump(exclude={"fresh"}), sort_keys=True)
    ttl = 60 if req.mode == "live" or req.spot else 5 * 60
    hit = None if req.fresh else _NIFTY_CACHE.get(key, max_age=ttl)
    if hit is not None:
        return {**hit, "cached": True}
    with _NIFTY_LOCK:  # one heavy run at a time; a queued identical request then hits the cache
        hit = None if req.fresh else _NIFTY_CACHE.get(key, max_age=ttl)
        if hit is not None:
            return {**hit, "cached": True}
        t0 = time.time()
        out = run_nifty_analysis(
            req.source, mode=req.mode, spot=req.spot, capital=req.capital, risk_pct=req.risk_pct,
            max_lots=req.max_lots, pe=req.pe, pb=req.pb, dy=req.dy, gsec=req.gsec,
            option_chain_csv=req.option_chain_csv, fetch_chain=req.fetch_chain,
            include_constituents=req.constituents)
        out.pop("trace", None)
        result = {"report_text": out.get("report_text") or "", "data": out.get("data"), "error": out.get("error")}
        _LAST_NIFTY_RUN.clear()
        _LAST_NIFTY_RUN.update({"finished_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                                "seconds": round(time.time() - t0, 1), "source": req.source,
                                "ok": not result["error"], "error": (result["error"] or "")[:300] or None})
        if not result["error"]:
            _NIFTY_CACHE.set(key, result, ttl)
        return {**result, "cached": False}


@app.get("/api/nifty", response_model=NiftyResponse)
def nifty_get(
    source: str = Query("yahoo", pattern="^(yahoo|synthetic)$"),
    mode: str | None = Query(None, pattern="^(eod|pre_open|live)$"),
    spot: float | None = Query(None, gt=1000, lt=200000),
    capital: float | None = Query(None, ge=10_000, le=1e10),
    risk_pct: float | None = Query(None, gt=0, le=10),
    max_lots: int | None = Query(None, ge=0, le=500),
    pe: float | None = Query(None, gt=0, lt=200),
    pb: float | None = Query(None, gt=0, lt=50),
    dy: float | None = Query(None, ge=0, lt=20),
    gsec: float | None = Query(None, gt=0, lt=30),
    fetch_chain: bool = False,
    constituents: bool = False,
    fresh: bool = False,
):
    req = NiftyRequest(source=source, mode=mode, spot=spot, capital=capital, risk_pct=risk_pct, max_lots=max_lots,
                       pe=pe, pb=pb, dy=dy, gsec=gsec, fetch_chain=fetch_chain, constituents=constituents,
                       fresh=fresh)
    return _run_nifty(req)


@app.post("/api/nifty", response_model=NiftyResponse)
def nifty_post(req: NiftyRequest):
    """Same as GET, plus an uploaded NSE option-chain CSV (`option_chain_csv`)."""
    return _run_nifty(req)


@app.get("/api/nifty/backtest")
def nifty_backtest():
    """The 10-year walk-forward backtest: summary statistics and the full markdown report."""
    try:
        summary = json.loads((BACKTEST_DIR / "summary.json").read_text())
    except (OSError, ValueError):
        raise HTTPException(status_code=404, detail="No backtest found. Run: python -m scripts.run_backtest")
    report = (BACKTEST_DIR / "BACKTEST_REPORT.md").read_text() if (BACKTEST_DIR / "BACKTEST_REPORT.md").exists() else ""
    return {"summary": summary, "report_markdown": report}


@app.get("/api/nifty/overfitting")
def nifty_overfitting():
    """The overfitting and leakage audit (scripts/overfit_check.py): summary JSON and the markdown report."""
    d = BACKTEST_DIR / "overfitting"
    try:
        summary = json.loads((d / "overfitting_summary.json").read_text())
    except (OSError, ValueError):
        raise HTTPException(status_code=404, detail="No overfitting audit found. Run: python -m scripts.overfit_check")
    report = (d / "OVERFITTING_REPORT.md").read_text() if (d / "OVERFITTING_REPORT.md").exists() else ""
    out = {"summary": summary, "report_markdown": report, "new_engines": None, "new_engines_markdown": ""}
    try:                                    # scripts/overfit_new_engines.py: KOSPI placebo, EVT grid, smile CV
        ne = json.loads((d / "new_engines_summary.json").read_text())
        if isinstance(ne.get("smile"), dict):
            ne["smile"].pop("rows", None)   # per-chain detail: not needed by the page
        out["new_engines"] = ne
        out["new_engines_markdown"] = (d / "NEW_ENGINES_AUDIT.md").read_text() if (d / "NEW_ENGINES_AUDIT.md").exists() else ""
    except (OSError, ValueError):
        pass
    return out


@app.get("/api/nifty/constituents")
def nifty_constituents():
    return load_constituents()


# ── Earnings calls & Management Watch ─────────────────────────

class TranscriptRequest(BaseModel):
    text: str = Field(..., min_length=200, max_length=MAX_TEXT)
    previous_text: str | None = Field(None, max_length=MAX_TEXT)
    company: str | None = Field(None, max_length=120)
    period: str | None = Field(None, max_length=40)


@app.post("/api/earnings-call")
def earnings_call(req: TranscriptRequest):
    a = analyze_transcript(req.text, previous_text=req.previous_text, company=req.company, period=req.period)
    if "error" in a:
        raise HTTPException(status_code=422, detail=a["error"])
    return {"analysis": to_jsonable(a, 4), "report_markdown": transcript_markdown(a)}


class ManagementRequest(BaseModel):
    record: dict
    transcripts: list[dict] | None = Field(None, max_length=12)
    asof: str | None = Field(None, pattern=r"^\d{4}-\d{2}-\d{2}$")


class WatchlistRequest(BaseModel):
    records: list[dict] = Field(..., max_length=100)


@app.get("/api/management/template")
def management_template_route():
    return management_template()


@app.post("/api/management/score")
def management_score(req: ManagementRequest):
    import datetime as _dt

    for t in req.transcripts or []:
        if len(str(t.get("text", ""))) > MAX_TEXT:
            raise HTTPException(status_code=413, detail="Transcript too long")
    asof = _dt.date.fromisoformat(req.asof) if req.asof else None
    return to_jsonable(score_company(req.record, asof=asof, transcripts=req.transcripts), 4)


@app.post("/api/management/watchlist")
def management_watchlist(req: WatchlistRequest):
    return to_jsonable(watchlist(req.records), 4)


# The live forecast ledger lives on the `forecast-ledger` branch (written by .github/workflows/forecast-ledger.yml).
LEDGER_RAW_BASE = os.environ.get(
    "LEDGER_RAW_BASE", "https://raw.githubusercontent.com/aarav-afk-bit/Analyser/forecast-ledger").rstrip("/")
_LEDGER_CACHE: dict = {}
_LEDGER_TTL = 15 * 60


def _fetch_text(url: str, timeout: float = 8.0) -> str | None:
    """GET a small text file; None on 404. Other failures raise."""
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "analyser-api"}),
                                    timeout=timeout) as r:
            return r.read(2_000_000).decode("utf-8")
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return None
        raise


@app.get("/api/nifty/ledger")
def nifty_ledger():
    """The live forecast ledger: forecasts committed before their outcome, and how they scored."""
    now = time.time()
    if _LEDGER_CACHE and now - _LEDGER_CACHE["at"] < _LEDGER_TTL:
        return _LEDGER_CACHE["body"]
    try:
        summary = _fetch_text(f"{LEDGER_RAW_BASE}/summary.json")
        report = _fetch_text(f"{LEDGER_RAW_BASE}/LEDGER.md") or ""
    except Exception as e:  # network trouble: serve the last good copy if there is one
        if _LEDGER_CACHE:
            return {**_LEDGER_CACHE["body"], "stale": True}
        raise HTTPException(status_code=503, detail=f"Could not reach the ledger: {e}")
    if summary is None:
        raise HTTPException(status_code=404, detail="No forecast ledger yet: the forecast-ledger workflow has not run.")
    try:
        body = {"summary": json.loads(summary), "report_markdown": report, "source": LEDGER_RAW_BASE, "stale": False}
    except ValueError:
        raise HTTPException(status_code=502, detail="The ledger summary is not valid JSON.")
    _LEDGER_CACHE.update(at=now, body=body)
    return body

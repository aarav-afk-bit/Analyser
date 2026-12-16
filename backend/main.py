"""
FastAPI backend for the stock analyzer.

Deploy this separately from the Next.js frontend (Render / Railway / Fly.io —
NOT Vercel, since the walk-forward backtest can take longer than Vercel's
serverless function timeout). See ../README.md for deployment steps.
"""

import os
import re
import time

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from analysis import run_analysis

app = FastAPI(title="Stock Analyzer API", version="1.0.0")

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

# Very small in-memory cache so repeated requests for the same ticker within
# a few minutes don't re-run the whole (slow) pipeline. Fine for a single
# server instance; swap for Redis if you scale to multiple instances.
_CACHE: dict[str, tuple[float, dict]] = {}
_CACHE_TTL_SECONDS = 5 * 60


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
    now = time.time()

    if not fresh and cache_key in _CACHE:
        cached_at, cached_result = _CACHE[cache_key]
        if now - cached_at < _CACHE_TTL_SECONDS:
            return {**cached_result, "cached": True}

    news_api_key = os.environ.get("NEWS_API_KEY")
    result = run_analysis(ticker, news_api_key=news_api_key, backtest_days=backtest_days)

    if result.get("error"):
        # Still return 200 with the error field populated so the frontend can
        # show the partial report/log — most failures here are bad tickers or
        # upstream (Yahoo Finance) hiccups, not server bugs.
        _CACHE.pop(cache_key, None)
        return {**result, "cached": False}

    _CACHE[cache_key] = (now, result)
    return {**result, "cached": False}


@app.get("/api/health")
def health():
    return {"status": "healthy"}

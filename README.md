# Stock Analyzer — Signal Desk


https://stock-price-predictor-single-stock-d4pxle245.vercel.app
A full-stack port of your Colab stock-analysis notebook: technicals, fundamentals,
macro indicators, risk Greeks, and a 13-model ensemble next-day price prediction
with a walk-forward backtest — now a web app instead of a notebook cell.

**What it computes**
- **Technicals (30 signals, grouped by category):** RSI, MACD, CCI, Stochastic, MFI, Williams %R,
  Stochastic RSI, Ultimate Oscillator, ROC, TRIX, ADX/DMI, Ichimoku Cloud, Supertrend, Parabolic SAR,
  Aroon, Donchian breakouts, 12-1M momentum, Bollinger %B/bandwidth, Keltner/TTM squeeze, OBV,
  Chaikin Money Flow, VWAP, relative volume, classic/Camarilla/Fibonacci pivots, Fibonacci retracements.
- **Valuation (blended fair value):** two-stage FCFF DCF with CAPM→WACC and a WACC × terminal-growth
  sensitivity grid, reverse DCF (growth priced in), Earnings Power Value, Graham Number and revised
  Graham formula, Peter Lynch PEGY, two-stage Dividend Discount Model, Ohlson residual income, and
  sector P/E, EV/EBITDA and P/B multiples. Analyst targets are shown separately. Banks skip the
  FCF/EV-based models, and ADR statements are FX-converted.
- **Quality:** Piotroski F-Score (9 tests), Altman Z-Score, ROIC vs WACC, FCF yield, earnings-yield gap
  vs the 10Y bond, interest coverage, and a 0–100 quality score.

Valuation signals are long-term and are kept **out of** the next-day direction verdict.

```
├── backend/                 FastAPI (Python) — deploy to Render/Railway
│   ├── analysis.py          the single-stock engine (Stock desk)
│   ├── nifty_engine/        the NIFTY 50 analyst engine (see below)
│   ├── scripts/run_backtest.py
│   └── tests/               pytest suite
├── backtest/                the 10-year NIFTY backtest: report, summary and every daily forecast
└── frontend/                Next.js (TypeScript) — deploy to Vercel
```

---

## NIFTY 50 analyst engine

A second desk for the index itself, built for options traders. It forecasts the **current or next session and
the one after**, and turns that into option-strategy ideas sized to your capital. Alongside it sit an
**earnings-call analyser**, a **Management Watch** governance scorer, and a **10-year walk-forward backtest**
that shows how well all of this has actually worked.

### Read this first: how accurate is it?

Every number below comes from a strictly out-of-sample walk-forward test on real NIFTY data, covering
2,466 sessions from 2016-12-14 to 2026-12-14. Nothing was tuned on these results. The full report, including
every disclosed change, is in [`backtest/BACKTEST_REPORT.md`](backtest/BACKTEST_REPORT.md). A separate
overfitting and leakage audit (lookahead test, placebo markets, sensitivity grid, PBO, deflated Sharpe) is in
[`backtest/overfitting/OVERFITTING_REPORT.md`](backtest/overfitting/OVERFITTING_REPORT.md).

| What | Result | Baseline | Verdict |
|---|---|---|---|
| Next-day direction, forecast after the close | 53.6% hit rate, AUC 0.501 | 54.0% for always saying "up" | **No edge** |
| Same-day direction, forecast before the open (US markets, USD/INR, Brent, Nikkei, Hang Seng, KOSPI opens) | 62.4%, AUC 0.668 | 54.0% | Real, but most of it is the overnight gap |
| …the tradeable part, open → close | 53.2%, AUC 0.522 | 52.5% for always saying "down" | **Barely any edge** |
| Opening-gap direction | 77.0% (forecast vs actual gap correlation 0.63) | – | Useful for pre-open positioning |
| Close ranges (50 / 80 / 90%) | contained the close 48.2 / 79.5 / 89.7% of the time | target 50 / 80 / 90% | **Well calibrated** |
| Volatility forecast (QLIKE, lower is better) | 1.405 calibrated blend | 1.491 India VIX, 1.460 GARCH, 1.426 HAR-RV-IV | Best QLIKE and the most day-to-day variation explained (R² 0.230 vs 0.215 for India VIX) |
| Intraday high / low (80% band) | high 85.8%, low 81.2%, high−low range 67.3% | target 80% | The high band is too wide and the range band too narrow; treat them with care |
| Long/short NIFTY on the direction call (after costs) | CAGR 1.5%, Sharpe 0.13 | buy and hold: CAGR 12.5%, Sharpe 0.72 | **Do not trade direction off this** |
| Always selling a 1-day ATM straddle at VIX (model-priced) | −3.7 pts/trade, 65% win rate | engine's vol signal: +2.0 pts/trade | The losing days are large; most of the signal's gain is from 97 long-straddle days, a small sample |

**What this means.** The engine does not predict tomorrow's direction better than a coin weighted toward "up".
Its dependable output is the **size of the move**: calibrated ranges, a volatility forecast that beats India VIX
alone, gap direction, and the probability of touching key levels. Those are the inputs option pricing needs.
Use it to choose strikes, widths and position size. Do not use it to bet on direction.

### What it does

- **Forecasts (`eod`, `pre_open`, `live` modes, chosen from the IST clock):** median close, 50 / 80 / 90% ranges,
  P(up), expected high and low for the next two sessions. Before the open it adds the expected gap from
  overnight global markets. During the session it conditions on today's open, high, low and the current price.
- **Quant engines:**
  - Black-Scholes-Merton and Black-76 with Greeks and an implied-vol solver.
  - GJR-GARCH(1,1) with Student-t errors, HAR-RV, and Parkinson, Garman-Klass, Rogers-Satchell and Yang-Zhang
    realised vol.
  - A 5-state Markov chain with a dependence test, and a 3-state hidden Markov model of regimes.
  - Kalman trend, AR(p), ridge logistic regression, and calibrated technical and mean-reversion signals.
  - Filtered-historical-simulation Monte Carlo, with GARCH-consistent paths and Brownian-bridge highs and lows,
    plus Merton jumps.
  - A walk-forward meta-layer that weights each model by its trailing out-of-sample skill (zero weight if the
    skill is negative), shrinks the combination, and uses conformal quantiles for the ranges.
- **Options desk:** builds and ranks 10 strategy types against the simulated distribution to expiry. It reports
  EV after costs, probability of profit, breakevens, a payoff chart and an exit plan, and sizes positions from
  your risk budget and quarter-Kelly. Lot size 65, weekly expiry on Tuesday, strike step 50 (all configurable).
  Upload NSE's option-chain CSV for real premiums, OI, PCR and max pain. Without one, premiums are
  Black-Scholes estimates from India VIX and are labelled as such.
- **Technical analysis:** 19 rules covering trend, momentum, volatility, structure, volume and sentiment;
  pivots, CPR, swing levels and candlestick patterns. Each level shows its Monte Carlo touch probability.
- **Fundamental analysis:** index P/E, P/B and dividend-yield z-scores and the bond/earnings-yield gap (enter
  the current values). There is also an optional scan of the 50 constituents' fundamentals and breadth.
- **Earnings-call analyser (`/earnings`):**
  - Finance word lists (Loughran-McDonald style) with negation handling.
  - Separates prepared remarks from the Q&A; extracts guidance (raised, cut, maintained) and KPIs, including
    ranges such as "13–15%".
  - Scores tone by topic, flags red-flag language (auditor, pledges, write-offs…) and measures Q&A evasiveness.
  - Gives a 0–100 confidence score and compares with last quarter.
- **Management Watch (`/management`):** scores management on five pillars: guidance credibility, promoter
  alignment and pledges, governance events (decayed with a 2-year half-life), capital allocation, and
  communication. A recent severe event caps the grade. You enter the data from filings; a fictional template
  shows the format. Nothing is fetched or invented about real companies.

### Using it

- **Web:** `/nifty` (desk), `/earnings`, `/management`, `/backtest`, all linked from the top navigation.
- **API:**
  - `GET|POST /api/nifty`: forecast and options desk.
  - `GET /api/nifty/backtest`: the report.
  - `GET /api/nifty/constituents`
  - `POST /api/earnings-call`
  - `GET /api/management/template`
  - `POST /api/management/score`
  - `POST /api/management/watchlist`
- **CLI:**
  ```bash
  cd backend
  python -m nifty_engine --capital 500000 --risk-pct 1 --chain-csv option-chain.csv
  python -m nifty_engine --mode live --spot 25650      # during market hours
  python -m nifty_engine --source synthetic             # offline demo on simulated data
  ```
- **Live forecast ledger:** `.github/workflows/forecast-ledger.yml` runs every weekday at 17:17 IST, records
  the forecast for the next session on the `forecast-ledger` branch and scores the earlier ones
  (`LEDGER.md` there). It is the only test on data nobody had seen. To run it by hand:
  ```bash
  cd backend && python -m scripts.record_forecast --ledger-dir ../ledger
  ```
- **Re-run the backtest** (about a minute; writes `backtest/`):
  ```bash
  cd backend && python -m scripts.run_backtest
  ```
- **Re-run the overfitting audit** (about 15 minutes on 4 cores; writes `backtest/overfitting/`). It needs
  the history as CSVs in the same layout `run_backtest --csv-dir` reads, because each worker reloads it:
  ```bash
  cd backend && python -m scripts.overfit_check --csv-dir ./mydata --jobs 4
  ```
- **Tests:**
  ```bash
  cd backend && pip install -r requirements-dev.txt && python -m pytest
  ```

**Data access.** Prices come from Yahoo Finance (`^NSEI`, `^INDIAVIX`, S&P 500, Nasdaq, USD/INR, Brent). The
backend's host must be able to reach `query1.finance.yahoo.com`, `query2.finance.yahoo.com` and `fc.yahoo.com`.
The live NSE option chain (`--fetch-chain`) is best effort, because nseindia.com often blocks servers. Uploading
the CSV from NSE's option-chain page is the reliable route.

**Configuration (environment variables):**

| Variable | Meaning | Default |
|---|---|---|
| `NIFTY_LOT_SIZE` | contract lot size | 65 |
| `NIFTY_STRIKE_STEP` | strike interval | 50 |
| `NIFTY_EXPIRY_WEEKDAY` | weekly expiry weekday (Mon=0) | 1 (Tuesday) |
| `NIFTY_RISK_FREE` | risk-free rate, decimal | 0.055 |
| `NIFTY_DIV_YIELD` | index dividend yield, decimal | 0.012 |
| `NIFTY_HOLIDAYS` | extra NSE holidays, `YYYY-MM-DD,…` | none |

NSE changes lot sizes and expiry days from time to time, so check these against NSE circulars.
The trading calendar uses NSE's published holiday lists (festival holidays included) through the `holidays`
package's XNSE calendar, plus the fixed-date holidays and anything in `NIFTY_HOLIDAYS`. For a year NSE has not
yet published in that package (currently anything after 2026), the analysis warns that festival dates may be
missing or estimated: add them through `NIFTY_HOLIDAYS`, or upgrade `holidays`, once NSE's circular is out.

**Position sizing is deliberately strict.** With the defaults (₹5 lakh capital, 1% risk per trade), one lot of
most spreads risks more than the ₹5,000 budget, so the desk recommends **0 lots**. It also tells you the
capital one lot would need. It will not round up to make a trade fit.

**Limitations.**
- Backtest prices are index levels, not tradeable futures or options.
- There are no historical option quotes, so the options tests use Black-Scholes at India VIX.
- Pre-open mode does not use GIFT Nifty or Asian markets.
- Yahoo sometimes misses days: the desk warns when a bar is missing, as it did for 2026-12-15.

**This is a research tool, not investment advice.** Options can lose 100% of the premium paid, and short options
can lose far more than the credit received.

**Why two services?** Vercel's serverless functions have a hard execution-time
limit (10s on the free plan). The walk-forward backtest in your model runs the
whole 13-model ensemble ~60–250 times, which can take longer than that. Render
and Railway run a persistent Python process with no such limit, so the backend
lives there while Vercel serves the fast, static-ish frontend.

---

## 1. Push this to your GitHub repo

```bash
cd stock-analyzer          # this folder
git init
git add .
git commit -m "Initial commit: stock analyzer web app"
git branch -M main
git remote add origin https://github.com/<your-username>/<your-repo>.git
git push -u origin main
```

If you already have a repo, just copy `backend/` and `frontend/` into it, commit, and push.

---

## 2. Deploy the backend (Render — free tier works)

1. Go to [render.com](https://render.com) → **New → Web Service** → connect your GitHub repo.
2. **Root Directory:** `backend`
3. **Runtime:** Python 3
4. **Build Command:** `pip install -r requirements.txt`
5. **Start Command:** `uvicorn main:app --host 0.0.0.0 --port $PORT`
6. Under **Environment**, add:
   - `NEWS_API_KEY` — get a free one at [newsapi.org](https://newsapi.org) (optional — without it, the news section just says "No news")
   - `FRONTEND_ORIGIN` — leave as `*` for now, you'll tighten this in step 4
7. Deploy. Once live, copy the URL — something like `https://stock-analyzer-api.onrender.com`.
8. Sanity check: visit `https://<your-backend-url>/api/analyze?ticker=AAPL` in a browser. You should get back JSON after a short wait.

> A `render.yaml` is included in `backend/` if you'd rather use Render's "Blueprint" one-click deploy instead of the manual steps above.
>
> **Railway** works the same way if you prefer it: new project → deploy from GitHub → root directory `backend` → it auto-detects the `Procfile`.
>
> ⚠️ **Note on the NewsAPI key:** your original notebook had a NewsAPI key hardcoded in plain text. I removed it from the code — it now reads from the `NEWS_API_KEY` environment variable instead. Since that old key was visible in a file you shared, I'd treat it as compromised and generate a fresh one at newsapi.org rather than reusing it.

---

## 3. Deploy the frontend (Vercel)

1. Go to [vercel.com](https://vercel.com) → **Add New → Project** → import the same GitHub repo.
2. **Root Directory:** `frontend`
3. Framework preset should auto-detect as **Next.js**.
4. Under **Environment Variables**, add:
   - `NEXT_PUBLIC_API_URL` = the backend URL from step 2 (e.g. `https://stock-analyzer-api.onrender.com`) — **no trailing slash**
5. Deploy. Vercel gives you a URL like `https://stock-analyzer.vercel.app`.

---

## 4. Lock down CORS (recommended)

Back in Render, set the backend's `FRONTEND_ORIGIN` env var to your real Vercel URL
(e.g. `https://stock-analyzer.vercel.app`) instead of `*`, then redeploy the backend.
This stops other sites from calling your API directly.

---

## 5. Run it locally (optional, for testing before you deploy)

**Backend:**
```bash
cd backend
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # optionally add your NEWS_API_KEY
uvicorn main:app --reload --port 8000
```

**Frontend** (in a second terminal):
```bash
cd frontend
npm install
cp .env.local.example .env.local   # NEXT_PUBLIC_API_URL=http://localhost:8000
npm run dev
```

Open `http://localhost:3000`, type a ticker (e.g. `AAPL`, `TCS.NS`), hit Analyse.

---

## What changed from the notebook

- **Same math, same models.** The core `analysis.py` is your original logic —
  indicators, fundamentals fetch, signal engine, Greeks/risk metrics, all 13
  prediction models, the walk-forward backtest — wrapped into a function that
  returns JSON instead of printing to a notebook cell. Nothing about *how* it
  computes was changed, only *how the output is delivered*.
- The static `matplotlib` PNG chart was replaced with an interactive chart
  (price/Bollinger/MAs, RSI, MACD, volume) built from the same indicator data,
  since a web app can do more than a saved image.
- The `!pip install` cell isn't needed — dependencies are pinned in `requirements.txt`.
- The backtest window defaults to 60 days instead of 252 for faster page loads;
  the API accepts `?backtest_days=` up to 252 if you want the original depth
  (just note it'll take longer to respond).
- A found bug was fixed: `add_signal`'s `global` statement had to become
  `nonlocal` once the script became a function rather than top-level notebook code.
- There's a 5-minute in-memory cache on the backend so repeat lookups of the
  same ticker are instant; it's per-instance, so if you scale to multiple
  server instances you'd want to swap it for Redis.
- The NIFTY engine keeps the last good Yahoo download of every series on disk
  (`NIFTY_DATA_CACHE`, default: a folder in the system temp directory). If Yahoo
  fails, which happens on cloud IPs, a copy up to 10 days old is used. The note and
  the page then open with a **STALE DATA** warning naming the last bar. On Render's
  free plan the disk is wiped on every deploy and restart, so the cache only
  helps between requests on a running instance.

## Known limitations

- Options/IV data depends on Yahoo Finance having an options chain for the
  ticker — many stocks (especially non-US) won't have one, same as in the notebook.
- Free-tier Render services spin down after inactivity, so the first request
  after a while can take ~30–50s to "wake up" — this is a Render thing, not the app.
- This is not financial advice — same disclaimer as any model output.

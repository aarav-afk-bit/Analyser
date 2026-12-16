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
├── backend/     FastAPI (Python) — the actual analysis engine, deploy to Render/Railway
└── frontend/    Next.js (TypeScript) — the UI, deploy to Vercel
```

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

## Known limitations

- Options/IV data depends on Yahoo Finance having an options chain for the
  ticker — many stocks (especially non-US) won't have one, same as in the notebook.
- Free-tier Render services spin down after inactivity, so the first request
  after a while can take ~30–50s to "wake up" — this is a Render thing, not the app.
- This is not financial advice — same disclaimer as any model output.

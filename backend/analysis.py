"""
analysis.py — Core stock analysis engine.

Ported from the original Google Colab notebook. Runs the full technical +
fundamental + macro + risk (Greeks) + 13-model ensemble prediction pipeline
for a single ticker and returns a JSON-safe result dict, plus the original
human-readable report text (captured exactly as it would have printed in
Colab) for a "raw report" view.
"""

import io
import os
import contextlib
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import yfinance as yf
from scipy import stats as scipy_stats
from datetime import datetime, timedelta

try:
    from newsapi import NewsApiClient
except ImportError:  # optional dependency
    NewsApiClient = None


def run_analysis(ticker_input, news_api_key=None, backtest_days=None):
    """
    Run the full analysis pipeline for a given ticker.

    Args:
        ticker_input: stock ticker, e.g. "TCS.NS", "AAPL", "RELIANCE.NS"
        news_api_key: optional NewsAPI.org key (falls back to NEWS_API_KEY env var)
        backtest_days: optional override for the walk-forward backtest window
                       (the original script uses up to 252 days; on serverless
                       hosts you may want to cap this lower, e.g. 60, for speed)

    Returns:
        dict with keys:
          - "report_text": the full plain-text report, exactly as printed in Colab
          - "data": a structured, JSON-safe dict of every computed metric
          - "error": present (str) only if the pipeline raised before completion
    """
    _stdout_buffer = io.StringIO()
    try:
        with contextlib.redirect_stdout(_stdout_buffer):
            import warnings
            warnings.filterwarnings('ignore')

            import numpy as np
            import pandas as pd
            import yfinance as yf
            from scipy import stats as scipy_stats
            from newsapi import NewsApiClient
            from datetime import datetime, timedelta

            # Yahoo Finance actively blocks/rate-limits requests coming from datacenter
            # IPs (Render, Railway, AWS, etc.) unless they look like a real browser.
            # curl_cffi's browser "impersonation" is yfinance's documented workaround —
            # see https://github.com/ranaroussi/yfinance/wiki (rate limiting section).
            try:
                from curl_cffi import requests as curl_requests
                _YF_SESSION = curl_requests.Session(impersonate="chrome")
            except Exception:
                _YF_SESSION = None  # falls back to yfinance's default session

            import time as _time

            def _yf_call_with_retry(fn, *args, attempts=3, base_delay=4, **kwargs):
                """Retry a yfinance call a few times with backoff if Yahoo rate-limits us
                (common on shared/cloud IPs). Re-raises the last error if all attempts fail."""
                last_err = None
                for i in range(attempts):
                    try:
                        return fn(*args, **kwargs)
                    except Exception as e:
                        last_err = e
                        if "rate" in str(e).lower() or "429" in str(e) or "too many" in str(e).lower():
                            if i < attempts - 1:
                                _time.sleep(base_delay * (i + 1))
                                continue
                        break
                raise last_err

            print(f"✅ numpy {np.__version__}  |  pandas {pd.__version__}")

            # =========================
            # STEP 3: USER INPUT
            # =========================
            ticker = ticker_input.strip().upper()
            if not ticker:
                ticker = "TCS.NS"
            print(f"\n📊 Analysing: {ticker}\n")

            # =========================
            # STEP 4: FETCH PRICE DATA
            # =========================
            try:
                df = _yf_call_with_retry(
                yf.download, ticker, period="2y", interval="1d",
                auto_adjust=True, progress=False, session=_YF_SESSION
            )
                if df.empty:
                    raise ValueError("No data found. Check ticker symbol.")
                if isinstance(df.columns, pd.MultiIndex):
                    df.columns = [col[0] for col in df.columns]
                df = df[['Open','High','Low','Close','Volume']].copy().dropna()
                # Data hygiene: Yahoo occasionally returns a duplicated last bar, unsorted
                # dates, zero prices or bars where High/Low don't envelope Open/Close.
                n_raw = len(df)
                df = df[~df.index.duplicated(keep='last')].sort_index()
                df = df[(df[['Open','High','Low','Close']] > 0).all(axis=1) & (df['Volume'] >= 0)].copy()
                df['High'] = df[['Open','High','Low','Close']].max(axis=1)
                df['Low']  = df[['Open','High','Low','Close']].min(axis=1)
                if df.empty:
                    raise ValueError("No valid price rows after cleaning. Check ticker symbol.")
                dropped = n_raw - len(df)
                print(f"✅ Data: {len(df)} rows  {df.index[0].date()} → {df.index[-1].date()}"
                      + (f"  ({dropped} bad rows removed)" if dropped else ""))
            except Exception as e:
                print(f"❌ {e}"); raise

            # =========================
            # STEP 5: HELPER FUNCTIONS
            # =========================
            def get_val(x):
                if isinstance(x, pd.Series):
                    return float(x.iloc[0]) if not x.empty else np.nan
                if isinstance(x, np.ndarray):
                    arr = np.array(x).flatten()
                    return float(arr[0]) if arr.size > 0 else np.nan
                try:    return float(x)
                except: return np.nan

            def safe_float(x):
                try:    return float(x)
                except: return np.nan

            def fmt_large(n, ticker=ticker):
                try:
                    n = float(n)
                    sym = "₹" if ".NS" in ticker else "$"
                    if n >= 1e12: return f"{sym}{n/1e12:.2f}T"
                    if n >= 1e9:  return f"{sym}{n/1e9:.2f}B"
                    if n >= 1e6:  return f"{sym}{n/1e6:.2f}M"
                    return str(round(n,2))
                except: return "N/A"

            # =========================
            # STEP 6: COMPUTE ALL INDICATORS MANUALLY
            # (no pandas_ta — pure numpy/pandas, works on any numpy version)
            # =========================

            c = df['Close']
            h = df['High']
            l = df['Low']
            v = df['Volume']

            # ── RSI ─────────────────────────────────────────────────────
            def calc_rsi(series, period=14):
                delta = series.diff()
                gain  = delta.clip(lower=0).ewm(com=period-1, adjust=False).mean()
                loss  = (-delta.clip(upper=0)).ewm(com=period-1, adjust=False).mean()
                rs    = gain / loss.replace(0, np.nan)
                return 100 - (100 / (1 + rs))

            df['RSI'] = calc_rsi(c, 14)

            # ── MACD ────────────────────────────────────────────────────
            ema12         = c.ewm(span=12, adjust=False).mean()
            ema26         = c.ewm(span=26, adjust=False).mean()
            df['MACD']    = ema12 - ema26
            df['MACD_sig']= df['MACD'].ewm(span=9, adjust=False).mean()
            df['MACD_hist']= df['MACD'] - df['MACD_sig']

            # ── Bollinger Bands ──────────────────────────────────────────
            sma20         = c.rolling(20).mean()
            std20         = c.rolling(20).std()
            df['BB_mid']  = sma20
            df['BB_upper']= sma20 + 2 * std20
            df['BB_lower']= sma20 - 2 * std20

            # ── Stochastic Oscillator ────────────────────────────────────
            low14         = l.rolling(14).min()
            high14        = h.rolling(14).max()
            df['STOCH_k'] = 100 * (c - low14) / (high14 - low14).replace(0, np.nan)
            df['STOCH_d'] = df['STOCH_k'].rolling(3).mean()

            # ── CCI ──────────────────────────────────────────────────────
            tp            = (h + l + c) / 3
            df['CCI']     = (tp - tp.rolling(20).mean()) / (0.015 * tp.rolling(20).apply(lambda x: np.mean(np.abs(x - np.mean(x)))))

            # ── OBV ──────────────────────────────────────────────────────
            obv           = [0]
            for i in range(1, len(df)):
                if c.iloc[i] > c.iloc[i-1]:   obv.append(obv[-1] + v.iloc[i])
                elif c.iloc[i] < c.iloc[i-1]: obv.append(obv[-1] - v.iloc[i])
                else:                          obv.append(obv[-1])
            df['OBV'] = obv

            # ── Money Flow Index (MFI) ───────────────────────────────────
            def calc_mfi(h, l, c, v, period=14):
                tp  = (h + l + c) / 3
                mf  = tp * v
                pos = mf.where(tp > tp.shift(1), 0)
                neg = mf.where(tp < tp.shift(1), 0)
                pmf = pos.rolling(period).sum()
                nmf = neg.rolling(period).sum()
                mfr = pmf / nmf.replace(0, np.nan)
                return 100 - (100 / (1 + mfr))

            df['MFI'] = calc_mfi(h, l, c, v, 14)

            # ── Aroon ────────────────────────────────────────────────────
            def calc_aroon(h, l, period=14):
                aroon_up   = h.rolling(period+1).apply(lambda x: (np.argmax(x) / period) * 100, raw=True)
                aroon_down = l.rolling(period+1).apply(lambda x: (np.argmin(x) / period) * 100, raw=True)
                return aroon_up, aroon_down

            df['AROON_up'], df['AROON_dn'] = calc_aroon(h, l, 14)

            # ── Supertrend ───────────────────────────────────────────────
            def calc_supertrend(h, l, c, period=7, multiplier=3.0):
                """Standard Supertrend. Returns 1 = uptrend, -1 = downtrend."""
                tr_st    = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
                atr_st   = tr_st.ewm(alpha=1/period, adjust=False).mean().values
                hl2      = ((h + l) / 2).values
                cl       = c.values
                basic_ub = hl2 + multiplier * atr_st
                basic_lb = hl2 - multiplier * atr_st
                final_ub, final_lb = basic_ub.copy(), basic_lb.copy()
                direction = np.ones(len(cl), dtype=int)
                for i in range(1, len(cl)):
                    # bands only ratchet toward price unless price closed through them
                    final_ub[i] = basic_ub[i] if (basic_ub[i] < final_ub[i-1] or cl[i-1] > final_ub[i-1]) else final_ub[i-1]
                    final_lb[i] = basic_lb[i] if (basic_lb[i] > final_lb[i-1] or cl[i-1] < final_lb[i-1]) else final_lb[i-1]
                    if cl[i] > final_ub[i-1]:   direction[i] = 1
                    elif cl[i] < final_lb[i-1]: direction[i] = -1
                    else:                       direction[i] = direction[i-1]
                return pd.Series(direction, index=c.index)

            df['SUPERT_dir'] = calc_supertrend(h, l, c, 7, 3.0)

            # ── Parabolic SAR ────────────────────────────────────────────
            def calc_psar(h, l, af_start=0.02, af_step=0.02, af_max=0.2):
                psar      = l.copy()
                bull      = True
                af        = af_start
                ep        = float(h.iloc[0])
                sar       = float(l.iloc[0])
                direction = []
                for i in range(len(h)):
                    hi, lo = float(h.iloc[i]), float(l.iloc[i])
                    if bull:
                        sar = sar + af * (ep - sar)
                        sar = min(sar, float(l.iloc[i-1]) if i > 0 else sar,
                                      float(l.iloc[i-2]) if i > 1 else sar)
                        if lo < sar:
                            bull, sar, ep, af = False, ep, lo, af_start
                        else:
                            if hi > ep:
                                ep = hi
                                af = min(af + af_step, af_max)
                    else:
                        sar = sar + af * (ep - sar)
                        sar = max(sar, float(h.iloc[i-1]) if i > 0 else sar,
                                      float(h.iloc[i-2]) if i > 1 else sar)
                        if hi > sar:
                            bull, sar, ep, af = True, ep, hi, af_start
                        else:
                            if lo < ep:
                                ep = lo
                                af = min(af + af_step, af_max)
                    psar.iloc[i] = sar
                    direction.append(1 if bull else -1)
                return psar, pd.Series(direction, index=h.index)

            df['PSAR'], df['PSAR_dir'] = calc_psar(h, l)

            # ── Moving Averages ──────────────────────────────────────────
            df['SMA_20']  = c.rolling(20).mean()
            df['SMA_50']  = c.rolling(50).mean()
            df['SMA_200'] = c.rolling(200).mean()
            df['EMA_9']   = c.ewm(span=9,  adjust=False).mean()
            df['EMA_21']  = c.ewm(span=21, adjust=False).mean()

            # ── Advance/Decline proxy ────────────────────────────────────
            df['AD_Line'] = c.diff().apply(lambda x: 1 if x > 0 else -1).cumsum()

            # ── ATR (Wilder, 14) ─────────────────────────────────────────
            true_range    = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
            df['ATR']     = true_range.ewm(alpha=1/14, adjust=False).mean()
            df['ATR_pct'] = df['ATR'] / c * 100

            # ── ADX / Directional Movement (Wilder, 14) ──────────────────
            up_move       = h.diff()
            dn_move       = -l.diff()
            plus_dm       = pd.Series(np.where((up_move > dn_move) & (up_move > 0), up_move, 0.0), index=c.index)
            minus_dm      = pd.Series(np.where((dn_move > up_move) & (dn_move > 0), dn_move, 0.0), index=c.index)
            atr_wilder    = df['ATR'].replace(0, np.nan)
            df['PLUS_DI'] = 100 * plus_dm.ewm(alpha=1/14, adjust=False).mean()  / atr_wilder
            df['MINUS_DI']= 100 * minus_dm.ewm(alpha=1/14, adjust=False).mean() / atr_wilder
            dx            = 100 * (df['PLUS_DI'] - df['MINUS_DI']).abs() / (df['PLUS_DI'] + df['MINUS_DI']).replace(0, np.nan)
            df['ADX']     = dx.ewm(alpha=1/14, adjust=False).mean()

            # ── Ichimoku Cloud (9 / 26 / 52) ─────────────────────────────
            # Spans are shifted forward 26 bars, so today's row holds the cloud
            # that was projected 26 sessions ago (the cloud price trades against).
            ich_tenkan        = (h.rolling(9).max()  + l.rolling(9).min())  / 2
            ich_kijun         = (h.rolling(26).max() + l.rolling(26).min()) / 2
            ich_span_a_raw    = (ich_tenkan + ich_kijun) / 2
            ich_span_b_raw    = (h.rolling(52).max() + l.rolling(52).min()) / 2
            df['ICH_tenkan']  = ich_tenkan
            df['ICH_kijun']   = ich_kijun
            df['ICH_span_a']  = ich_span_a_raw.shift(26)
            df['ICH_span_b']  = ich_span_b_raw.shift(26)

            # ── Williams %R (14) ─────────────────────────────────────────
            df['WILLR']   = -100 * (high14 - c) / (high14 - low14).replace(0, np.nan)

            # ── Rate of Change (12) ──────────────────────────────────────
            df['ROC']     = c.pct_change(12) * 100

            # ── Stochastic RSI (14, smoothed 3) ──────────────────────────
            rsi_lo        = df['RSI'].rolling(14).min()
            rsi_hi        = df['RSI'].rolling(14).max()
            df['STOCHRSI']= (100 * (df['RSI'] - rsi_lo) / (rsi_hi - rsi_lo).replace(0, np.nan)).rolling(3).mean()

            # ── Ultimate Oscillator (7 / 14 / 28) ────────────────────────
            prev_c        = c.shift()
            uo_bp         = c - pd.concat([l, prev_c], axis=1).min(axis=1)
            uo_tr         = pd.concat([h, prev_c], axis=1).max(axis=1) - pd.concat([l, prev_c], axis=1).min(axis=1)
            uo_avg = lambda n: uo_bp.rolling(n).sum() / uo_tr.rolling(n).sum().replace(0, np.nan)
            df['ULTOSC']  = 100 * (4 * uo_avg(7) + 2 * uo_avg(14) + uo_avg(28)) / 7

            # ── TRIX (15) + signal (9) ───────────────────────────────────
            trix_e3       = c.ewm(span=15, adjust=False).mean().ewm(span=15, adjust=False).mean().ewm(span=15, adjust=False).mean()
            df['TRIX']    = trix_e3.pct_change() * 100
            df['TRIX_sig']= df['TRIX'].ewm(span=9, adjust=False).mean()

            # ── Chaikin Money Flow (20) ──────────────────────────────────
            mf_mult       = ((c - l) - (h - c)) / (h - l).replace(0, np.nan)
            df['CMF']     = (mf_mult * v).rolling(20).sum() / v.rolling(20).sum().replace(0, np.nan)

            # ── Rolling VWAP (20) ────────────────────────────────────────
            df['VWAP_20'] = (tp * v).rolling(20).sum() / v.rolling(20).sum().replace(0, np.nan)

            # ── Keltner Channels (EMA20 ± 2×ATR10) & TTM-style squeeze ───
            atr10         = true_range.ewm(alpha=1/10, adjust=False).mean()
            kc_mid        = c.ewm(span=20, adjust=False).mean()
            df['KC_upper']= kc_mid + 2.0 * atr10
            df['KC_lower']= kc_mid - 2.0 * atr10
            df['SQUEEZE'] = ((df['BB_upper'] < kc_mid + 1.5 * atr10) &
                             (df['BB_lower'] > kc_mid - 1.5 * atr10)).astype(float)

            # ── Bollinger %B & Bandwidth ─────────────────────────────────
            df['BB_pctB'] = (c - df['BB_lower']) / (df['BB_upper'] - df['BB_lower']).replace(0, np.nan)
            df['BB_width']= (df['BB_upper'] - df['BB_lower']) / df['BB_mid'] * 100

            # ── Donchian Channel (20, previous bars — breakout reference) ─
            df['DON_high']= h.rolling(20).max().shift(1)
            df['DON_low'] = l.rolling(20).min().shift(1)

            # ── Realised volatility (20d vs 1y) & relative volume ────────
            log_ret       = np.log(c / c.shift())
            df['HV_20']   = log_ret.rolling(20).std()  * np.sqrt(252) * 100
            df['HV_252']  = log_ret.rolling(252, min_periods=120).std() * np.sqrt(252) * 100
            df['RVOL']    = v / v.rolling(20).mean().replace(0, np.nan)

            # ── Support & Resistance ─────────────────────────────────────
            prev   = df.iloc[-2]
            ph, pl, pc = get_val(prev['High']), get_val(prev['Low']), get_val(prev['Close'])
            pivot  = (ph + pl + pc) / 3
            r1     = (2 * pivot) - pl
            r2     = pivot + (ph - pl)
            s1     = (2 * pivot) - ph
            s2     = pivot - (ph - pl)
            swing_high = get_val(h.rolling(20).max().iloc[-1])
            swing_low  = get_val(l.rolling(20).min().iloc[-1])

            # ── Trend Line (linear regression) ──────────────────────────
            close_arr = np.array(c.dropna().values[-20:]).flatten()
            if len(close_arr) >= 10:
                x = np.arange(len(close_arr))
                slope, intercept, r_val, p_val, std_err = scipy_stats.linregress(x, close_arr)
                trend_slope = float(slope)
                trend_r2    = float(r_val ** 2)
                trend_angle = float(np.degrees(np.arctan(trend_slope / np.mean(close_arr) * len(close_arr))))
            else:
                trend_slope = trend_r2 = trend_angle = np.nan

            # ── Camarilla & Fibonacci pivots (from previous session) ─────
            prev_rng     = ph - pl
            cam_r3       = pc + prev_rng * 1.1 / 4
            cam_r4       = pc + prev_rng * 1.1 / 2
            cam_s3       = pc - prev_rng * 1.1 / 4
            cam_s4       = pc - prev_rng * 1.1 / 2
            fibp_r1      = pivot + 0.382 * prev_rng
            fibp_r2      = pivot + 0.618 * prev_rng
            fibp_s1      = pivot - 0.382 * prev_rng
            fibp_s2      = pivot - 0.618 * prev_rng

            # ── Fibonacci retracement over the last ~6 months ────────────
            fib_window   = df.tail(126)
            fib_high     = get_val(fib_window['High'].max())
            fib_low      = get_val(fib_window['Low'].min())
            fib_uptrend  = fib_window['High'].idxmax() > fib_window['Low'].idxmin()   # low came first → retracing an up-leg
            fib_span     = fib_high - fib_low
            fib_levels   = []
            for ratio in [0.0, 0.236, 0.382, 0.5, 0.618, 0.786, 1.0]:
                lvl = fib_high - fib_span * ratio if fib_uptrend else fib_low + fib_span * ratio
                fib_levels.append({"ratio": ratio, "label": f"{ratio*100:.1f}%", "price": round(float(lvl), 4)})
            _cur_px      = get_val(c.iloc[-1])
            fib_nearest  = min(fib_levels, key=lambda x: abs(x["price"] - _cur_px)) if fib_span > 0 else None

            # ── Multi-horizon momentum (classic 12-1 momentum factor) ────
            def _ret_over(n):
                return (get_val(c.iloc[-1]) / get_val(c.iloc[-1 - n]) - 1) * 100 if len(c) > n else np.nan
            ret_1m, ret_3m, ret_6m, ret_12m = _ret_over(21), _ret_over(63), _ret_over(126), _ret_over(252)
            mom_12_1 = ((get_val(c.iloc[-22]) / get_val(c.iloc[-253]) - 1) * 100) if len(c) > 253 else np.nan

            print("✅ All indicators computed successfully")

            # =========================
            # STEP 7: FETCH FUNDAMENTALS + MACRO DATA
            # =========================
            stock = yf.Ticker(ticker, session=_YF_SESSION)
            # Yahoo rate-limits `info` from cloud IPs; fall back to cached / snapshot fundamentals and
            # recompute the price-dependent figures from the history we already have (fundamentals_store.py).
            from fundamentals_store import describe as _fund_describe, get_info as _get_info, \
                refresh_price_fields as _refresh_price_fields
            info, info_meta = _get_info(ticker, lambda: _yf_call_with_retry(lambda: stock.info, attempts=2, base_delay=3))
            info = _refresh_price_fields(info, df, info_meta, shares_fn=lambda: stock.fast_info.shares)
            _fund_note = _fund_describe(info_meta)
            if _fund_note:
                print(f"⚠️  {_fund_note}")

            # ── Implied Volatility ───────────────────────────────────────
            iv_call = iv_put = iv_avg = np.nan
            iv_matrix = []
            try:
                opt_dates = stock.options
                cur_close = get_val(c.iloc[-1])
                if opt_dates:
                    chain    = stock.option_chain(opt_dates[0])
                    calls, puts = chain.calls, chain.puts
                    atm_c    = calls.iloc[(calls['strike'] - cur_close).abs().argsort()[:1]]
                    atm_p    = puts.iloc[(puts['strike']   - cur_close).abs().argsort()[:1]]
                    iv_call  = float(atm_c['impliedVolatility'].values[0]) * 100
                    iv_put   = float(atm_p['impliedVolatility'].values[0]) * 100
                    iv_avg   = (iv_call + iv_put) / 2
                    print(f"✅ IV: Call={iv_call:.1f}%  Put={iv_put:.1f}%  Avg={iv_avg:.1f}%")
                    for exp in opt_dates[:5]:
                        try:
                            ch  = stock.option_chain(exp).calls
                            atm = ch.iloc[(ch['strike'] - cur_close).abs().argsort()[:1]]
                            iv_matrix.append({'expiry': exp, 'iv': round(float(atm['impliedVolatility'].values[0])*100, 2)})
                        except: pass
            except Exception as e:
                print(f"⚠️  Options/IV: {e}")

            # ── Yield Curve (10Y − 3M) ──────────────────────────────────
            # ^IRX is the 13-week T-bill rate, so this is the 10Y−3M spread
            # (the NY Fed's recession-probability spread), not 10Y−2Y.
            yield_spread = np.nan
            yield_signal = "N/A"
            rate_10y = rate_3m = np.nan
            try:
                t10 = yf.download("^TNX", period="5d", interval="1d", progress=False, auto_adjust=True, session=_YF_SESSION)
                t3m = yf.download("^IRX", period="5d", interval="1d", progress=False, auto_adjust=True, session=_YF_SESSION)
                if not t10.empty and not t3m.empty:
                    if isinstance(t10.columns, pd.MultiIndex): t10.columns = [col[0] for col in t10.columns]
                    if isinstance(t3m.columns, pd.MultiIndex): t3m.columns = [col[0] for col in t3m.columns]
                    rate_10y     = float(t10['Close'].iloc[-1])
                    rate_3m      = float(t3m['Close'].iloc[-1])
                    yield_spread = rate_10y - rate_3m
                    yield_signal = "INVERTED ⚠️" if yield_spread < 0 else "NORMAL ✅"
                    print(f"✅ Yield Curve: 10Y={rate_10y:.2f}%  3M={rate_3m:.2f}%  Spread={yield_spread:+.2f}%")
            except Exception as e:
                print(f"⚠️  Yield curve: {e}")

            # ── Credit Spreads ───────────────────────────────────────────
            credit_spread = np.nan
            credit_signal = "N/A"
            try:
                hyg_y = yf.Ticker("HYG", session=_YF_SESSION).info.get("yield", np.nan)
                lqd_y = yf.Ticker("LQD", session=_YF_SESSION).info.get("yield", np.nan)
                if hyg_y and lqd_y:
                    credit_spread = (safe_float(hyg_y) - safe_float(lqd_y)) * 100
                    credit_signal = ("WIDE — risk-off ⚠️" if credit_spread > 3.5
                                     else "MODERATE — caution 🟡" if credit_spread > 2.0
                                     else "TIGHT — risk-on ✅")
                    print(f"✅ Credit Spread ≈ {credit_spread:.2f}  → {credit_signal}")
            except Exception as e:
                print(f"⚠️  Credit spread: {e}")

            # =========================
            # STEP 7B: VALUATION ENGINE
            # (DCF, reverse DCF, EPV, Graham, Lynch, DDM, residual income,
            #  relative multiples, analyst targets + Piotroski / Altman quality)
            # =========================
            is_india = (".NS" in ticker or ".BO" in ticker)

            def first_valid(*vals):
                for x in vals:
                    fx_ = safe_float(x)
                    if not np.isnan(fx_):
                        return fx_
                return np.nan

            def _load_stmt(attr):
                try:
                    st = _yf_call_with_retry(lambda: getattr(stock, attr), attempts=2, base_delay=3)
                    if not isinstance(st, pd.DataFrame) or st.empty:
                        return pd.DataFrame()
                    try:
                        st = st[sorted(st.columns, reverse=True)]   # newest fiscal year first
                    except Exception:
                        pass
                    return st
                except Exception as e:
                    print(f"⚠️  {attr}: {e}")
                    return pd.DataFrame()

            fin_stmt = _load_stmt("financials")
            bs_stmt  = _load_stmt("balance_sheet")
            cf_stmt  = _load_stmt("cashflow")
            print(f"✅ Statements: income={fin_stmt.shape[1]}y  balance={bs_stmt.shape[1]}y  cashflow={cf_stmt.shape[1]}y")

            def stmt_val(stmt, names, col=0):
                if stmt.empty or col >= stmt.shape[1]:
                    return np.nan
                for nm in names:
                    if nm in stmt.index:
                        row = stmt.loc[nm]
                        if isinstance(row, pd.DataFrame):
                            row = row.iloc[0]
                        val = safe_float(row.iloc[col])
                        if not np.isnan(val):
                            return val
                return np.nan

            ROW = {
                "revenue":   ["Total Revenue", "Operating Revenue"],
                "gross":     ["Gross Profit"],
                "ebit":      ["EBIT", "Operating Income"],
                "ebitda":    ["EBITDA", "Normalized EBITDA"],
                "net_inc":   ["Net Income", "Net Income Common Stockholders"],
                "interest":  ["Interest Expense", "Interest Expense Non Operating"],
                "pretax":    ["Pretax Income"],
                "tax":       ["Tax Provision"],
                "assets":    ["Total Assets"],
                "cur_assets":["Current Assets"],
                "cur_liab":  ["Current Liabilities"],
                "liab":      ["Total Liabilities Net Minority Interest", "Total Liabilities"],
                "lt_debt":   ["Long Term Debt", "Long Term Debt And Capital Lease Obligation"],
                "debt":      ["Total Debt"],
                "cash":      ["Cash Cash Equivalents And Short Term Investments", "Cash And Cash Equivalents"],
                "equity":    ["Stockholders Equity", "Common Stock Equity"],
                "retained":  ["Retained Earnings"],
                "work_cap":  ["Working Capital"],
                "shares":    ["Ordinary Shares Number", "Share Issued"],
                "ocf":       ["Operating Cash Flow", "Cash Flow From Continuing Operating Activities"],
                "capex":     ["Capital Expenditure"],
                "fcf":       ["Free Cash Flow"],
            }
            def fin_v(key, col=0):  return stmt_val(fin_stmt, ROW[key], col)
            def bs_v(key, col=0):   return stmt_val(bs_stmt,  ROW[key], col)
            def cf_v(key, col=0):   return stmt_val(cf_stmt,  ROW[key], col)

            val_sector  = info.get("sector", "") or ""
            is_financial= val_sector == "Financial Services"
            price_now   = get_val(c.iloc[-1])

            # ── Currency handling (ADRs report statements in home currency) ─
            px_ccy  = info.get("currency") or ("INR" if is_india else "USD")
            fin_ccy = info.get("financialCurrency") or px_ccy
            fx_rate = 1.0
            if fin_ccy != px_ccy:
                try:
                    fx_df = yf.download(f"{fin_ccy}{px_ccy}=X", period="5d", interval="1d",
                                        progress=False, auto_adjust=True, session=_YF_SESSION)
                    if isinstance(fx_df.columns, pd.MultiIndex):
                        fx_df.columns = [col[0] for col in fx_df.columns]
                    fx_rate = float(fx_df['Close'].dropna().iloc[-1])
                    print(f"✅ FX: statements in {fin_ccy}, price in {px_ccy} → rate {fx_rate:.4f}")
                except Exception as e:
                    fx_rate = np.nan
                    print(f"⚠️  FX {fin_ccy}->{px_ccy} unavailable ({e}) — absolute-value models skipped")

            # ── Inputs (all absolute amounts converted to the price currency) ─
            mcap        = first_valid(info.get("marketCap"))
            # mcap / price gives price-currency-equivalent share count (handles ADR ratios)
            shares_eff  = (mcap / price_now) if (not np.isnan(mcap) and price_now > 0) else first_valid(info.get("sharesOutstanding"), bs_v("shares"))
            if np.isnan(mcap) and not np.isnan(shares_eff):
                mcap = shares_eff * price_now
            total_debt  = first_valid(bs_v("debt"), info.get("totalDebt"), 0.0) * fx_rate
            total_cash  = first_valid(bs_v("cash"), info.get("totalCash"), 0.0) * fx_rate
            net_debt    = total_debt - total_cash
            ebit_v      = fin_v("ebit") * fx_rate
            ebitda_v    = first_valid(fin_v("ebitda"), info.get("ebitda")) * fx_rate
            revenue_v   = first_valid(fin_v("revenue"), info.get("totalRevenue")) * fx_rate
            net_inc_v   = first_valid(fin_v("net_inc"), info.get("netIncomeToCommon")) * fx_rate
            interest_v  = abs(fin_v("interest")) * fx_rate
            equity_v    = bs_v("equity") * fx_rate

            pretax_v, tax_v = fin_v("pretax"), fin_v("tax")
            default_tax = 0.25 if is_india else 0.21
            tax_rate    = float(np.clip(tax_v / pretax_v, 0.0, 0.35)) if (pretax_v and pretax_v > 0 and not np.isnan(tax_v)) else default_tax

            # Normalised FCF = mean of up to the last 3 fiscal years (smooths lumpy capex)
            fcf_hist = []
            for _col in range(min(3, cf_stmt.shape[1])):
                fc = cf_v("fcf", _col)
                if np.isnan(fc):
                    fc = cf_v("ocf", _col) + cf_v("capex", _col)   # capex is reported negative
                if not np.isnan(fc):
                    fcf_hist.append(fc * fx_rate)
            fcf_norm = float(np.mean(fcf_hist)) if fcf_hist else first_valid(info.get("freeCashflow")) * fx_rate
            fcf_ltm  = fcf_hist[0] if fcf_hist else fcf_norm

            if fin_ccy == px_ccy:
                eps_val  = first_valid(info.get("trailingEps"))
                bvps_val = first_valid(info.get("bookValue"))
            else:
                eps_val  = net_inc_v / shares_eff if shares_eff else np.nan
                bvps_val = equity_v / shares_eff if shares_eff else np.nan
            eps_fwd   = first_valid(info.get("forwardEps")) if fin_ccy == px_ccy else np.nan
            roe_val   = first_valid(info.get("returnOnEquity"),
                                    (net_inc_v / equity_v) if equity_v and equity_v > 0 else np.nan)

            # Dividend yield — Yahoo's `dividendYield` switched to percent units in 2025,
            # so derive it from the dividend rate where possible.
            div_rate  = first_valid(info.get("dividendRate"))
            if not np.isnan(div_rate) and price_now > 0 and fin_ccy == px_ccy:
                div_yield = div_rate / price_now
            else:
                div_yield = first_valid(info.get("trailingAnnualDividendYield"))
                if np.isnan(div_yield):
                    dy_raw = first_valid(info.get("dividendYield"))
                    div_yield = dy_raw / 100 if (not np.isnan(dy_raw) and dy_raw > 0.2) else dy_raw
            div_yield = 0.0 if np.isnan(div_yield) else float(div_yield)
            payout    = first_valid(info.get("payoutRatio"))

            # ── Growth estimate (median of available signals, clipped) ─────
            g_inputs = {}
            eg = first_valid(info.get("earningsGrowth"))
            rg = first_valid(info.get("revenueGrowth"))
            if not np.isnan(eg): g_inputs["earnings_growth_yoy"] = eg
            if not np.isnan(rg): g_inputs["revenue_growth_yoy"]  = rg
            n_rev_years = fin_stmt.shape[1] if not fin_stmt.empty else 0
            if n_rev_years >= 3:
                rev_new, rev_old = fin_v("revenue", 0), fin_v("revenue", n_rev_years - 1)
                if rev_new > 0 and rev_old > 0:
                    g_inputs["revenue_cagr"] = (rev_new / rev_old) ** (1 / (n_rev_years - 1)) - 1
            # ROE > 50% usually means buybacks have shrunk equity — not a usable growth signal
            if not np.isnan(roe_val) and roe_val < 0.5 and not np.isnan(payout) and 0 <= payout < 1:
                g_inputs["sustainable_growth"] = roe_val * (1 - payout)
            g_cap   = 0.25 if is_india else 0.20
            g_est   = float(np.clip(np.median([np.clip(x, -0.10, 0.35) for x in g_inputs.values()]), -0.05, g_cap)) if g_inputs else 0.06

            # ── Discount rates: CAPM cost of equity → WACC ─────────────────
            if not is_india and not np.isnan(rate_10y):
                rf_val = rate_10y / 100
            else:
                rf_val = 0.068 if is_india else 0.043
            erp_val   = 0.075 if is_india else 0.055     # equity risk premium (Damodaran-style estimates)
            g_term    = 0.05 if is_india else 0.025      # long-run nominal growth
            beta_val  = float(np.clip(first_valid(info.get("beta"), 1.0), 0.5, 2.5))
            ke_val    = rf_val + beta_val * erp_val
            kd_pre    = float(np.clip(interest_v / total_debt, rf_val, rf_val + 0.08)) if (total_debt > 0 and interest_v > 0) else rf_val + 0.02
            kd_post   = kd_pre * (1 - tax_rate)
            d_weight  = total_debt / (total_debt + mcap) if (not np.isnan(mcap) and mcap > 0) else 0.0
            wacc_val  = max((1 - d_weight) * ke_val + d_weight * kd_post, g_term + 0.02)

            valuation_models = []   # [{method, value, upside_pct, note}]
            def add_model(method, value, note=""):
                if value is None or np.isnan(value) or value <= 0:
                    return
                outlier = not (0.1 * price_now <= value <= 10 * price_now)
                valuation_models.append({
                    "method": method, "value": round(float(value), 2),
                    "upside_pct": round((value / price_now - 1) * 100, 2),
                    "note": note + (" (outlier — excluded from blend)" if outlier else ""),
                    "in_blend": not outlier,
                })

            abs_ok = not np.isnan(fx_rate) and not np.isnan(shares_eff) and shares_eff > 0

            # ── 1. DCF — two-stage FCFF (5y explicit growth, 5y fade, Gordon terminal) ─
            def dcf_per_share(fcff0, g1, wacc_, gT, years=10, high_years=5):
                if wacc_ <= gT:
                    return np.nan
                flow, pv = fcff0, 0.0
                for yr in range(1, years + 1):
                    g_yr = g1 if yr <= high_years else g1 + (gT - g1) * (yr - high_years) / (years - high_years)
                    flow *= (1 + g_yr)
                    pv   += flow / (1 + wacc_) ** yr
                pv_tv = flow * (1 + gT) / (wacc_ - gT) / (1 + wacc_) ** years
                return (pv + pv_tv - net_debt) / shares_eff

            fcff_base = fcf_norm + (interest_v * (1 - tax_rate) if not np.isnan(interest_v) else 0.0)
            dcf_value = implied_growth = np.nan
            dcf_sensitivity = None
            dcf_tv_share = np.nan
            if abs_ok and not is_financial and not np.isnan(fcff_base) and fcff_base > 0:
                dcf_value = dcf_per_share(fcff_base, g_est, wacc_val, g_term)
                # share of value coming from the terminal value
                _flow = fcff_base; _pv = 0.0
                for yr in range(1, 11):
                    _g = g_est if yr <= 5 else g_est + (g_term - g_est) * (yr - 5) / 5
                    _flow *= (1 + _g); _pv += _flow / (1 + wacc_val) ** yr
                _pv_tv = _flow * (1 + g_term) / (wacc_val - g_term) / (1 + wacc_val) ** 10
                dcf_tv_share = _pv_tv / (_pv + _pv_tv) * 100
                add_model("DCF (2-stage FCFF)", dcf_value,
                          f"WACC {wacc_val*100:.1f}%, g {g_est*100:.1f}%→{g_term*100:.1f}%")

                # Sensitivity grid: WACC ±1% × terminal growth ±0.5%
                wacc_axis = [wacc_val - 0.01, wacc_val, wacc_val + 0.01]
                g_axis    = [g_term - 0.005, g_term, g_term + 0.005]
                dcf_sensitivity = {
                    "wacc": [round(w * 100, 2) for w in wacc_axis],
                    "terminal_growth": [round(g * 100, 2) for g in g_axis],
                    "values": [[round(float(dcf_per_share(fcff_base, g_est, w, g)), 2)
                                if w > g + 0.005 else None for g in g_axis] for w in wacc_axis],
                }

                # ── 2. Reverse DCF — growth the market is pricing in ─────────
                lo_g, hi_g = -0.30, 0.60
                if dcf_per_share(fcff_base, lo_g, wacc_val, g_term) > price_now:
                    implied_growth = lo_g
                elif dcf_per_share(fcff_base, hi_g, wacc_val, g_term) < price_now:
                    implied_growth = hi_g
                else:
                    for _ in range(60):
                        mid_g = (lo_g + hi_g) / 2
                        if dcf_per_share(fcff_base, mid_g, wacc_val, g_term) < price_now:
                            lo_g = mid_g
                        else:
                            hi_g = mid_g
                    implied_growth = (lo_g + hi_g) / 2

            # ── 3. Earnings Power Value (Greenwald — zero-growth value) ───
            epv_value = np.nan
            if abs_ok and not is_financial and not np.isnan(ebit_v) and ebit_v > 0:
                epv_value = (ebit_v * (1 - tax_rate) / wacc_val - net_debt) / shares_eff
                add_model("Earnings Power Value", epv_value, "No-growth value of current EBIT")

            # ── 4. Graham Number & revised Graham formula ─────────────────
            graham_number = graham_formula = np.nan
            if not np.isnan(eps_val) and eps_val > 0 and not np.isnan(bvps_val) and bvps_val > 0:
                graham_number = float(np.sqrt(22.5 * eps_val * bvps_val))
                add_model("Graham Number", graham_number, "√(22.5 × EPS × BVPS)")
            if not np.isnan(eps_val) and eps_val > 0:
                aaa_yield      = (rf_val + 0.01) * 100      # AAA corporate yield proxy, in %
                g_graham       = float(np.clip(g_est * 100, 0, 15))
                graham_formula = eps_val * (8.5 + 2 * g_graham) * 4.4 / aaa_yield
                add_model("Graham Formula (revised)", graham_formula, f"EPS×(8.5+2g)×4.4/Y, g={g_graham:.1f}%")

            # ── 5. Peter Lynch fair value (PEGY = 1) ──────────────────────
            lynch_value = np.nan
            if not np.isnan(eps_val) and eps_val > 0 and g_est > 0:
                lynch_value = eps_val * (min(g_est * 100, 25) + div_yield * 100)
                add_model("Peter Lynch (PEGY=1)", lynch_value, "EPS × (growth% + dividend yield%)")

            # ── 6. Dividend Discount Model (two-stage) ────────────────────
            ddm_value = np.nan
            if div_yield > 0.005 and ke_val > g_term + 0.01:
                d0      = div_yield * price_now
                g_div   = float(np.clip(roe_val * (1 - payout), 0.0, 0.10)) if (not np.isnan(roe_val) and not np.isnan(payout) and 0 <= payout < 1) else g_term
                pv_div, d_t = 0.0, d0
                for yr in range(1, 6):
                    d_t *= (1 + g_div)
                    pv_div += d_t / (1 + ke_val) ** yr
                ddm_value = pv_div + d_t * (1 + g_term) / (ke_val - g_term) / (1 + ke_val) ** 5
                add_model("Dividend Discount (2-stage)", ddm_value, f"g {g_div*100:.1f}%→{g_term*100:.1f}%, ke {ke_val*100:.1f}%")

            # ── 7. Residual Income (Ohlson, abnormal-ROE persistence ω=0.62) ─
            ri_value = np.nan
            if not np.isnan(bvps_val) and bvps_val > 0 and not np.isnan(roe_val):
                omega    = 0.62
                ri_1     = (float(np.clip(roe_val, -0.3, 0.4)) - ke_val) * bvps_val
                ri_value = bvps_val + ri_1 / (1 + ke_val - omega)
                add_model("Residual Income", ri_value, f"ROE {roe_val*100:.1f}% vs ke {ke_val*100:.1f}%")

            # ── 8. Relative valuation vs approximate sector multiples ─────
            SECTOR_MULTIPLES = {   # approx. long-run sector medians: (P/E, EV/EBITDA, P/B)
                "Technology": (28, 20, 6.0), "Communication Services": (20, 12, 3.0),
                "Consumer Cyclical": (22, 13, 4.0), "Consumer Defensive": (22, 15, 4.5),
                "Healthcare": (24, 16, 4.0), "Financial Services": (14, None, 1.4),
                "Industrials": (22, 14, 4.0), "Energy": (12, 6, 1.8),
                "Basic Materials": (15, 9, 2.0), "Real Estate": (30, 18, 2.0),
                "Utilities": (18, 11, 1.8),
            }
            sec_pe, sec_ev_ebitda, sec_pb = SECTOR_MULTIPLES.get(val_sector, (18, 12, 3.0))
            pe_ttm_v   = first_valid(info.get("trailingPE"))
            pe_fwd_v   = first_valid(info.get("forwardPE"))
            pb_v       = first_valid(info.get("priceToBook"))
            ev_ebitda_v= first_valid(info.get("enterpriseToEbitda"))
            ev_sales_v = first_valid(info.get("enterpriseToRevenue"))
            ps_v       = first_valid(info.get("priceToSalesTrailing12Months"))
            peg_v      = first_valid(info.get("pegRatio"), info.get("trailingPegRatio"))
            ev_v       = first_valid(info.get("enterpriseValue"))

            pe_for_rel = pe_fwd_v if (not np.isnan(pe_fwd_v) and pe_fwd_v > 0) else pe_ttm_v
            if not np.isnan(pe_for_rel) and pe_for_rel > 0:
                add_model("Sector P/E multiple", price_now * sec_pe / pe_for_rel,
                          f"{'Fwd' if pe_for_rel == pe_fwd_v else 'TTM'} P/E {pe_for_rel:.1f} vs sector ~{sec_pe}")
            if sec_ev_ebitda and not np.isnan(ev_ebitda_v) and ev_ebitda_v > 0 and not np.isnan(ev_v) and not np.isnan(mcap):
                implied_eq = ev_v * sec_ev_ebitda / ev_ebitda_v - (ev_v - mcap)
                add_model("Sector EV/EBITDA multiple", implied_eq / mcap * price_now,
                          f"EV/EBITDA {ev_ebitda_v:.1f} vs sector ~{sec_ev_ebitda}")
            if is_financial and not np.isnan(pb_v) and pb_v > 0:
                add_model("Sector P/B multiple", price_now * sec_pb / pb_v, f"P/B {pb_v:.2f} vs sector ~{sec_pb}")

            # ── Analyst consensus (reported separately, not blended) ──────
            analyst_target  = first_valid(info.get("targetMeanPrice"))
            analyst_low     = first_valid(info.get("targetLowPrice"))
            analyst_high    = first_valid(info.get("targetHighPrice"))
            analyst_count   = first_valid(info.get("numberOfAnalystOpinions"))
            analyst_upside  = (analyst_target / price_now - 1) * 100 if not np.isnan(analyst_target) else np.nan

            # ── Blended fair value (median of intrinsic + relative models) ─
            blend_vals = [m["value"] for m in valuation_models if m["in_blend"]]
            if blend_vals:
                fair_value      = float(np.median(blend_vals))
                fair_value_low  = float(np.percentile(blend_vals, 25))
                fair_value_high = float(np.percentile(blend_vals, 75))
                fv_upside       = (fair_value / price_now - 1) * 100
                margin_safety   = (fair_value - price_now) / fair_value * 100
            else:
                fair_value = fair_value_low = fair_value_high = fv_upside = margin_safety = np.nan

            if np.isnan(fv_upside):       valuation_verdict = "INSUFFICIENT DATA"
            elif fv_upside >= 20:         valuation_verdict = "UNDERVALUED"
            elif fv_upside >= 5:          valuation_verdict = "MODESTLY UNDERVALUED"
            elif fv_upside > -5:          valuation_verdict = "FAIRLY VALUED"
            elif fv_upside > -20:         valuation_verdict = "MODESTLY OVERVALUED"
            else:                         valuation_verdict = "OVERVALUED"

            # ── Valuation & quality ratios ─────────────────────────────────
            earnings_yield = (eps_val / price_now * 100) if (not np.isnan(eps_val) and price_now > 0) else np.nan
            fcf_yield      = (fcf_ltm / mcap * 100) if (not np.isnan(fcf_ltm) and not np.isnan(mcap) and mcap > 0) else np.nan
            bond_yield_pct = rf_val * 100
            yield_gap      = earnings_yield - bond_yield_pct if not np.isnan(earnings_yield) else np.nan   # "Fed model"
            invested_cap   = (total_debt + equity_v - total_cash) if not np.isnan(equity_v) else np.nan
            roic_val       = (ebit_v * (1 - tax_rate) / invested_cap * 100) if (not np.isnan(ebit_v) and invested_cap and invested_cap > 0) else np.nan
            int_coverage   = (ebit_v / interest_v) if (not np.isnan(ebit_v) and interest_v and interest_v > 0) else np.nan
            roic_spread    = roic_val - wacc_val * 100 if not np.isnan(roic_val) else np.nan

            # ── Piotroski F-Score (9 binary tests, latest vs prior fiscal year) ─
            piotroski_tests = []
            def _ptest(name, a, b, cmp):
                if np.isnan(a) or (b is not None and np.isnan(b)):
                    return
                piotroski_tests.append({"test": name, "passed": bool(cmp(a, b))})
            def _ratio(a, b):
                return a / b if (not np.isnan(a) and not np.isnan(b) and b != 0) else np.nan

            ta0, ta1, ta2 = bs_v("assets", 0), bs_v("assets", 1), bs_v("assets", 2)
            ni0, ni1      = fin_v("net_inc", 0), fin_v("net_inc", 1)
            roa0 = _ratio(ni0, ta1 if not np.isnan(ta1) else ta0)
            roa1 = _ratio(ni1, ta2 if not np.isnan(ta2) else ta1)
            cfo0 = cf_v("ocf", 0)
            _ptest("Positive ROA",                     roa0, 0.0, lambda a, b: a > b)
            _ptest("Positive operating cash flow",     cfo0, 0.0, lambda a, b: a > b)
            _ptest("ROA improving",                    roa0, roa1, lambda a, b: a > b)
            _ptest("Cash flow > net income (accruals)", cfo0, ni0, lambda a, b: a > b)
            _ptest("Leverage falling",                 _ratio(bs_v("lt_debt", 0), ta0), _ratio(bs_v("lt_debt", 1), ta1), lambda a, b: a <= b)
            _ptest("Current ratio improving",          _ratio(bs_v("cur_assets", 0), bs_v("cur_liab", 0)),
                                                       _ratio(bs_v("cur_assets", 1), bs_v("cur_liab", 1)), lambda a, b: a > b)
            _ptest("No share dilution",                bs_v("shares", 0), bs_v("shares", 1), lambda a, b: a <= b * 1.005)
            _ptest("Gross margin improving",           _ratio(fin_v("gross", 0), fin_v("revenue", 0)),
                                                       _ratio(fin_v("gross", 1), fin_v("revenue", 1)), lambda a, b: a > b)
            _ptest("Asset turnover improving",         _ratio(fin_v("revenue", 0), ta1 if not np.isnan(ta1) else ta0),
                                                       _ratio(fin_v("revenue", 1), ta2 if not np.isnan(ta2) else ta1), lambda a, b: a > b)
            piotroski_tested = len(piotroski_tests)
            piotroski_score  = sum(t["passed"] for t in piotroski_tests) if piotroski_tested >= 6 else np.nan
            # scale to /9 when some tests couldn't be evaluated
            piotroski_scaled = piotroski_score * 9 / piotroski_tested if not np.isnan(piotroski_score) else np.nan

            # ── Altman Z-Score (original manufacturing model; not for financials) ─
            altman_z = np.nan; altman_zone = "N/A"
            if not is_financial and not np.isnan(ta0) and ta0 > 0 and not np.isnan(fx_rate):
                wc_  = first_valid(bs_v("work_cap"), bs_v("cur_assets") - bs_v("cur_liab"))
                re_  = bs_v("retained")
                eb_  = fin_v("ebit")
                tl_  = bs_v("liab")
                rv_  = fin_v("revenue")
                mve_ = mcap / fx_rate if not np.isnan(mcap) else np.nan
                if not any(np.isnan(x) for x in [wc_, re_, eb_, tl_, rv_, mve_]) and tl_ > 0:
                    altman_z = (1.2 * wc_ / ta0 + 1.4 * re_ / ta0 + 3.3 * eb_ / ta0
                                + 0.6 * mve_ / tl_ + 1.0 * rv_ / ta0)
                    altman_zone = ("SAFE" if altman_z > 2.99 else "GREY" if altman_z > 1.81 else "DISTRESS")

            # ── Quality score 0-100 (profitability, health, cash conversion) ─
            q_points, q_max = 0.0, 0.0
            for cond, wt, available in [
                (roe_val > 0.15 if not np.isnan(roe_val) else False, 15, not np.isnan(roe_val)),
                (roic_spread > 0 if not np.isnan(roic_spread) else False, 20, not np.isnan(roic_spread)),
                (fcf_yield > 0 if not np.isnan(fcf_yield) else False, 15, not np.isnan(fcf_yield)),
                (int_coverage > 5 if not np.isnan(int_coverage) else False, 10, not np.isnan(int_coverage)),
                (piotroski_scaled >= 6 if not np.isnan(piotroski_scaled) else False, 25, not np.isnan(piotroski_scaled)),
                (altman_z > 2.99 if not np.isnan(altman_z) else False, 15, not np.isnan(altman_z)),
            ]:
                if available:
                    q_max += wt
                    q_points += wt if cond else 0.0
            quality_score = q_points / q_max * 100 if q_max > 0 else np.nan

            print(f"✅ Valuation: {len(valuation_models)} models  |  fair value "
                  f"{fair_value:.2f} vs price {price_now:.2f}  →  {valuation_verdict}" if not np.isnan(fair_value)
                  else "⚠️  Valuation: not enough fundamental data for intrinsic models")

            # =========================
            # STEP 8: EXTRACT LATEST VALUES
            # =========================
            latest = df.iloc[-1]

            close      = get_val(latest['Close'])
            rsi        = get_val(latest['RSI'])
            macd       = get_val(latest['MACD'])
            macd_sig   = get_val(latest['MACD_sig'])
            bb_low     = get_val(latest['BB_lower'])
            bb_high    = get_val(latest['BB_upper'])
            cci        = get_val(latest['CCI'])
            stoch      = get_val(latest['STOCH_k'])
            aroon_up   = get_val(latest['AROON_up'])
            aroon_dn   = get_val(latest['AROON_dn'])
            supert_dir = get_val(latest['SUPERT_dir'])   # 1 = uptrend, -1 = downtrend
            psar_dir   = get_val(latest['PSAR_dir'])     # 1 = bull, -1 = bear
            obv_now    = get_val(latest['OBV'])
            obv_prev   = get_val(df.iloc[-5]['OBV'])
            ad_line    = get_val(latest['AD_Line'])
            mfi        = get_val(latest['MFI'])
            sma_20     = get_val(latest['SMA_20'])
            sma_50     = get_val(latest['SMA_50'])
            sma_200    = get_val(latest['SMA_200'])
            ema_9      = get_val(latest['EMA_9'])
            ema_21     = get_val(latest['EMA_21'])
            atr_now    = get_val(latest['ATR'])
            atr_pct    = get_val(latest['ATR_pct'])
            adx        = get_val(latest['ADX'])
            plus_di    = get_val(latest['PLUS_DI'])
            minus_di   = get_val(latest['MINUS_DI'])
            ich_tenkan_v = get_val(latest['ICH_tenkan'])
            ich_kijun_v  = get_val(latest['ICH_kijun'])
            ich_span_a   = get_val(latest['ICH_span_a'])
            ich_span_b   = get_val(latest['ICH_span_b'])
            ich_cloud_top    = np.nanmax([ich_span_a, ich_span_b]) if not (np.isnan(ich_span_a) and np.isnan(ich_span_b)) else np.nan
            ich_cloud_bottom = np.nanmin([ich_span_a, ich_span_b]) if not (np.isnan(ich_span_a) and np.isnan(ich_span_b)) else np.nan
            ich_future_bull  = bool(get_val(ich_span_a_raw.iloc[-1]) > get_val(ich_span_b_raw.iloc[-1]))
            willr      = get_val(latest['WILLR'])
            roc        = get_val(latest['ROC'])
            stoch_rsi  = get_val(latest['STOCHRSI'])
            ult_osc    = get_val(latest['ULTOSC'])
            trix       = get_val(latest['TRIX'])
            trix_sig   = get_val(latest['TRIX_sig'])
            cmf        = get_val(latest['CMF'])
            vwap_20    = get_val(latest['VWAP_20'])
            kc_upper   = get_val(latest['KC_upper'])
            kc_lower   = get_val(latest['KC_lower'])
            squeeze_on = bool(get_val(latest['SQUEEZE']) == 1)
            bb_pctb    = get_val(latest['BB_pctB'])
            bb_width   = get_val(latest['BB_width'])
            bb_width_rank = float((df['BB_width'].tail(120) <= bb_width).mean() * 100) if not np.isnan(bb_width) else np.nan
            don_high   = get_val(latest['DON_high'])
            don_low    = get_val(latest['DON_low'])
            hv_20      = get_val(latest['HV_20'])
            hv_252     = get_val(latest['HV_252'])
            rvol       = get_val(latest['RVOL'])
            day_ret    = (close / get_val(df.iloc[-2]['Close']) - 1) * 100

            pe         = safe_float(info.get('trailingPE', np.nan))
            high_52w   = safe_float(info.get('fiftyTwoWeekHigh', np.nan))
            drawdown_pct = ((close - high_52w) / high_52w * 100) if not np.isnan(high_52w) else np.nan

            print("\n✅ Latest values extracted:")
            print(f"  Close={close:.2f}  RSI={rsi:.1f}  MACD={macd:.3f}  MFI={mfi:.1f}")
            print(f"  SMA20={sma_20:.2f}  SMA50={sma_50:.2f}  SMA200={sma_200:.2f}")

            # =========================
            # STEP 9: SIGNAL ENGINE
            # =========================
            signals       = []
            buy_count     = 0
            sell_count    = 0
            neutral_count = 0

            signals_structured = []
            # Valuation signals describe long-term mispricing, not tomorrow's move,
            # so they are tallied separately and kept out of the next-day verdict.
            valuation_signals = []
            val_buy = val_sell = val_neutral = 0
            category_tally = {}
            _sig_cat = "Momentum"   # set before each group below

            def add_signal(indicator, condition, buy_msg="", sell_msg="", neutral_msg="Neutral"):
                nonlocal buy_count, sell_count, neutral_count, val_buy, val_sell, val_neutral
                if condition not in ('buy', 'sell'):
                    condition = 'neutral'
                detail = {'buy': buy_msg, 'sell': sell_msg, 'neutral': neutral_msg}[condition]
                tag    = {'buy': "🟢 BUY    ", 'sell': "🔴 SELL   ", 'neutral': "🟡 NEUTRAL"}[condition]
                row    = {"indicator": indicator, "signal": condition, "detail": detail, "category": _sig_cat}
                if _sig_cat == "Valuation":
                    valuation_signals.append(row)
                    if condition == 'buy':    val_buy += 1
                    elif condition == 'sell': val_sell += 1
                    else:                     val_neutral += 1
                    return
                signals.append(f"{tag}| {_sig_cat:<10} | {indicator:<26} | {detail}")
                signals_structured.append(row)
                tally = category_tally.setdefault(_sig_cat, {"buy": 0, "sell": 0, "neutral": 0})
                tally[condition] += 1
                if condition == 'buy':    buy_count += 1
                elif condition == 'sell': sell_count += 1
                else:                     neutral_count += 1

            # ── Momentum ─────────────────────────────────────────────────
            _sig_cat = "Momentum"
            if not np.isnan(rsi):
                if rsi < 30:    add_signal("RSI", 'buy',  f"Oversold {rsi:.1f}")
                elif rsi > 70:  add_signal("RSI", 'sell', sell_msg=f"Overbought {rsi:.1f}")
                else:           add_signal("RSI", 'neutral', neutral_msg=f"Neutral {rsi:.1f}")

            if not np.isnan(macd) and not np.isnan(macd_sig):
                hist = macd - macd_sig
                if macd > macd_sig: add_signal("MACD", 'buy',  f"Bullish crossover hist=+{hist:.3f}")
                else:               add_signal("MACD", 'sell', sell_msg=f"Bearish crossover hist={hist:.3f}")

            if not np.isnan(cci):
                if cci < -100:  add_signal("CCI", 'buy',  f"Oversold {cci:.1f}")
                elif cci > 100: add_signal("CCI", 'sell', sell_msg=f"Overbought {cci:.1f}")
                else:           add_signal("CCI", 'neutral', neutral_msg=f"Neutral {cci:.1f}")

            if not np.isnan(stoch):
                if stoch < 20:  add_signal("Stochastic", 'buy',  f"Oversold {stoch:.1f}")
                elif stoch > 80:add_signal("Stochastic", 'sell', sell_msg=f"Overbought {stoch:.1f}")
                else:           add_signal("Stochastic", 'neutral', neutral_msg=f"Neutral {stoch:.1f}")

            if not np.isnan(mfi):
                if mfi < 20:    add_signal("Money Flow Index", 'buy',  f"Oversold MFI={mfi:.1f}")
                elif mfi > 80:  add_signal("Money Flow Index", 'sell', sell_msg=f"Overbought MFI={mfi:.1f}")
                else:           add_signal("Money Flow Index", 'neutral', neutral_msg=f"Neutral MFI={mfi:.1f}")

            # ── Volatility ───────────────────────────────────────────────
            _sig_cat = "Volatility"
            if not np.isnan(bb_low) and not np.isnan(bb_high):
                if close < bb_low:
                    add_signal("Bollinger Bands", 'buy',  f"Below lower band {bb_low:.2f}")
                elif close > bb_high:
                    add_signal("Bollinger Bands", 'sell', sell_msg=f"Above upper band {bb_high:.2f}")
                else:
                    pct = (close - bb_low) / (bb_high - bb_low) * 100
                    add_signal("Bollinger Bands", 'neutral', neutral_msg=f"Inside bands {pct:.0f}% of range")

            # ── Trend ─────────────────────────────────────────────────────
            _sig_cat = "Trend"
            # Supertrend: 1 = uptrend, -1 = downtrend
            if not np.isnan(supert_dir):
                if supert_dir == 1:  add_signal("Supertrend", 'buy',  "Uptrend signal")
                else:                add_signal("Supertrend", 'sell', sell_msg="Downtrend signal")

            # Parabolic SAR: 1=bull, -1=bear
            if not np.isnan(psar_dir):
                if psar_dir == 1: add_signal("Parabolic SAR", 'buy',  "Price above SAR — uptrend")
                else:             add_signal("Parabolic SAR", 'sell', sell_msg="Price below SAR — downtrend")

            if not np.isnan(aroon_up) and not np.isnan(aroon_dn):
                osc = aroon_up - aroon_dn
                if aroon_up > aroon_dn and aroon_up > 70:
                    add_signal("Aroon Oscillator", 'buy',  f"Strong uptrend Up={aroon_up:.0f} Dn={aroon_dn:.0f}")
                elif aroon_dn > aroon_up and aroon_dn > 70:
                    add_signal("Aroon Oscillator", 'sell', sell_msg=f"Strong downtrend Up={aroon_up:.0f} Dn={aroon_dn:.0f}")
                else:
                    add_signal("Aroon Oscillator", 'neutral', neutral_msg=f"Weak trend osc={osc:.0f}")

            if not np.isnan(trend_slope) and not np.isnan(trend_r2):
                strong = trend_r2 > 0.7
                tag    = f"slope={trend_slope:+.2f} R²={trend_r2:.2f}"
                if trend_slope > 0 and strong:    add_signal("Trend Line", 'buy',  f"Strong uptrend {tag}")
                elif trend_slope > 0:             add_signal("Trend Line", 'buy',  f"Weak uptrend {tag}")
                elif trend_slope < 0 and strong:  add_signal("Trend Line", 'sell', sell_msg=f"Strong downtrend {tag}")
                elif trend_slope < 0:             add_signal("Trend Line", 'sell', sell_msg=f"Weak downtrend {tag}")
                else:                             add_signal("Trend Line", 'neutral', neutral_msg=f"Flat R²={trend_r2:.2f}")

            # ── Moving Averages ──────────────────────────────────────────
            _sig_cat = "Trend"
            ma_buy = sum(1 for v in [sma_20, sma_50, sma_200, ema_9, ema_21] if not np.isnan(v) and close > v)
            ma_sell= sum(1 for v in [sma_20, sma_50, sma_200, ema_9, ema_21] if not np.isnan(v) and close < v)

            golden_cross = death_cross = False
            if not np.isnan(sma_50) and not np.isnan(sma_200) and len(df) >= 2:
                p50  = get_val(df['SMA_50'].iloc[-2])
                p200 = get_val(df['SMA_200'].iloc[-2])
                if not np.isnan(p50) and not np.isnan(p200):
                    golden_cross = (p50 < p200) and (sma_50 > sma_200)
                    death_cross  = (p50 > p200) and (sma_50 < sma_200)

            if golden_cross:    add_signal("Moving Averages", 'buy',  "Golden cross SMA50 crossed above SMA200")
            elif death_cross:   add_signal("Moving Averages", 'sell', sell_msg="Death cross SMA50 crossed below SMA200")
            elif ma_buy > ma_sell: add_signal("Moving Averages", 'buy',  f"Above {ma_buy}/5 MAs")
            elif ma_sell > ma_buy: add_signal("Moving Averages", 'sell', sell_msg=f"Below {ma_sell}/5 MAs")
            else:               add_signal("Moving Averages", 'neutral', neutral_msg="Mixed MA signals")

            # ── Volume ────────────────────────────────────────────────────
            _sig_cat = "Volume"
            if not np.isnan(obv_now) and not np.isnan(obv_prev):
                if obv_now > obv_prev: add_signal("On Balance Volume", 'buy',  "Volume supporting upside")
                else:                  add_signal("On Balance Volume", 'sell', sell_msg="Volume supporting downside")

            if not np.isnan(ad_line) and len(df) > 6:
                ad_5d = get_val(df['AD_Line'].iloc[-6])
                if not np.isnan(ad_5d):
                    if ad_line > ad_5d: add_signal("Advance/Decline", 'buy',  "A/D rising — breadth positive")
                    else:               add_signal("Advance/Decline", 'sell', sell_msg="A/D falling — breadth negative")

            # ── Support / Resistance ──────────────────────────────────────
            _sig_cat = "Levels"
            near_sup = abs(close - s1) / close < 0.015
            near_res = abs(close - r1) / close < 0.015
            at_sw_lo = abs(close - swing_low)  / close < 0.02
            at_sw_hi = abs(close - swing_high) / close < 0.02

            if near_sup or at_sw_lo:
                add_signal("Support/Resistance", 'buy',
                           f"Near support S1={s1:.2f}" if near_sup else f"At swing low={swing_low:.2f}")
            elif near_res or at_sw_hi:
                add_signal("Support/Resistance", 'sell', sell_msg=
                           f"Near resistance R1={r1:.2f}" if near_res else f"At swing high={swing_high:.2f}")
            else:
                add_signal("Support/Resistance", 'neutral', neutral_msg=f"Mid-range S1={s1:.2f} R1={r1:.2f}")

            # ── Macro ──────────────────────────────────────────────────────
            _sig_cat = "Macro"
            if not np.isnan(iv_avg):
                if iv_avg > 40:    add_signal("Impl. Volatility", 'sell', sell_msg=f"Very high IV={iv_avg:.1f}% — fear")
                elif iv_avg > 25:  add_signal("Impl. Volatility", 'neutral', neutral_msg=f"Elevated IV={iv_avg:.1f}%")
                else:              add_signal("Impl. Volatility", 'buy',  f"Low IV={iv_avg:.1f}% — calm market")

            if not np.isnan(yield_spread):
                if yield_spread < 0:     add_signal("Yield Curve", 'sell', sell_msg=f"Inverted {yield_spread:.2f}% — recession risk")
                elif yield_spread < 0.5: add_signal("Yield Curve", 'neutral', neutral_msg=f"Near-flat spread={yield_spread:.2f}%")
                else:                    add_signal("Yield Curve", 'buy',  f"Normal spread={yield_spread:.2f}%")

            if not np.isnan(credit_spread):
                if credit_spread > 3.5:   add_signal("Credit Spreads", 'sell', sell_msg=f"Wide {credit_spread:.2f} — risk-off")
                elif credit_spread > 2.0: add_signal("Credit Spreads", 'neutral', neutral_msg=f"Moderate {credit_spread:.2f}")
                else:                     add_signal("Credit Spreads", 'buy',  f"Tight {credit_spread:.2f} — risk-on")

            # ── Extended momentum ─────────────────────────────────────────
            _sig_cat = "Momentum"
            if not np.isnan(willr):
                if willr < -80:   add_signal("Williams %R", 'buy',  f"Oversold {willr:.1f}")
                elif willr > -20: add_signal("Williams %R", 'sell', sell_msg=f"Overbought {willr:.1f}")
                else:             add_signal("Williams %R", 'neutral', neutral_msg=f"Neutral {willr:.1f}")

            if not np.isnan(stoch_rsi):
                if stoch_rsi < 20:   add_signal("Stochastic RSI", 'buy',  f"Oversold {stoch_rsi:.1f}")
                elif stoch_rsi > 80: add_signal("Stochastic RSI", 'sell', sell_msg=f"Overbought {stoch_rsi:.1f}")
                else:                add_signal("Stochastic RSI", 'neutral', neutral_msg=f"Neutral {stoch_rsi:.1f}")

            if not np.isnan(ult_osc):
                if ult_osc < 30:   add_signal("Ultimate Oscillator", 'buy',  f"Oversold {ult_osc:.1f}")
                elif ult_osc > 70: add_signal("Ultimate Oscillator", 'sell', sell_msg=f"Overbought {ult_osc:.1f}")
                else:              add_signal("Ultimate Oscillator", 'neutral', neutral_msg=f"Neutral {ult_osc:.1f}")

            if not np.isnan(roc):
                if roc > 3:    add_signal("Rate of Change (12)", 'buy',  f"Positive momentum {roc:+.2f}%")
                elif roc < -3: add_signal("Rate of Change (12)", 'sell', sell_msg=f"Negative momentum {roc:+.2f}%")
                else:          add_signal("Rate of Change (12)", 'neutral', neutral_msg=f"Flat {roc:+.2f}%")

            if not np.isnan(trix) and not np.isnan(trix_sig):
                if trix > trix_sig: add_signal("TRIX", 'buy',  f"TRIX {trix:+.3f} above signal {trix_sig:+.3f}")
                else:               add_signal("TRIX", 'sell', sell_msg=f"TRIX {trix:+.3f} below signal {trix_sig:+.3f}")

            # ── Extended trend ────────────────────────────────────────────
            _sig_cat = "Trend"
            if not np.isnan(adx) and not np.isnan(plus_di) and not np.isnan(minus_di):
                di_tag = f"ADX={adx:.1f} +DI={plus_di:.1f} -DI={minus_di:.1f}"
                if adx >= 25 and plus_di > minus_di:   add_signal("ADX / DMI", 'buy',  f"Strong uptrend {di_tag}")
                elif adx >= 25:                        add_signal("ADX / DMI", 'sell', sell_msg=f"Strong downtrend {di_tag}")
                elif adx < 20:                         add_signal("ADX / DMI", 'neutral', neutral_msg=f"No trend / range-bound {di_tag}")
                else:                                  add_signal("ADX / DMI", 'neutral', neutral_msg=f"Developing trend {di_tag}")

            if not np.isnan(ich_cloud_top):
                tk_bull = ich_tenkan_v > ich_kijun_v
                if close > ich_cloud_top and tk_bull:
                    add_signal("Ichimoku Cloud", 'buy',  f"Above cloud, Tenkan>Kijun, future cloud {'green' if ich_future_bull else 'red'}")
                elif close < ich_cloud_bottom and not tk_bull:
                    add_signal("Ichimoku Cloud", 'sell', sell_msg=f"Below cloud, Tenkan<Kijun, future cloud {'green' if ich_future_bull else 'red'}")
                elif ich_cloud_bottom <= close <= ich_cloud_top:
                    add_signal("Ichimoku Cloud", 'neutral', neutral_msg="Inside cloud — no edge")
                else:
                    add_signal("Ichimoku Cloud", 'neutral', neutral_msg="Price/TK cross disagree")

            if not np.isnan(don_high) and not np.isnan(don_low):
                if close > don_high:  add_signal("Donchian Breakout (20)", 'buy',  f"Breakout above {don_high:.2f}")
                elif close < don_low: add_signal("Donchian Breakout (20)", 'sell', sell_msg=f"Breakdown below {don_low:.2f}")
                else:                 add_signal("Donchian Breakout (20)", 'neutral', neutral_msg=f"Inside channel {don_low:.2f}–{don_high:.2f}")

            if not np.isnan(mom_12_1):
                if mom_12_1 > 10:    add_signal("12-1M Momentum Factor", 'buy',  f"Winner {mom_12_1:+.1f}%")
                elif mom_12_1 < -10: add_signal("12-1M Momentum Factor", 'sell', sell_msg=f"Loser {mom_12_1:+.1f}%")
                else:                add_signal("12-1M Momentum Factor", 'neutral', neutral_msg=f"Middling {mom_12_1:+.1f}%")

            # ── Extended volatility ───────────────────────────────────────
            _sig_cat = "Volatility"
            if not np.isnan(kc_upper) and not np.isnan(kc_lower):
                if squeeze_on:          add_signal("Keltner / BB Squeeze", 'neutral', neutral_msg="Squeeze ON — volatility coiling, breakout pending")
                elif close > kc_upper:  add_signal("Keltner / BB Squeeze", 'sell', sell_msg=f"Above Keltner upper {kc_upper:.2f} — overextended")
                elif close < kc_lower:  add_signal("Keltner / BB Squeeze", 'buy',  f"Below Keltner lower {kc_lower:.2f} — stretched")
                else:                   add_signal("Keltner / BB Squeeze", 'neutral', neutral_msg="Inside Keltner channel")

            # ── Extended volume ───────────────────────────────────────────
            _sig_cat = "Volume"
            if not np.isnan(cmf):
                if cmf > 0.05:    add_signal("Chaikin Money Flow", 'buy',  f"Accumulation CMF={cmf:+.3f}")
                elif cmf < -0.05: add_signal("Chaikin Money Flow", 'sell', sell_msg=f"Distribution CMF={cmf:+.3f}")
                else:             add_signal("Chaikin Money Flow", 'neutral', neutral_msg=f"Balanced CMF={cmf:+.3f}")

            if not np.isnan(vwap_20):
                if close > vwap_20: add_signal("VWAP (20d)", 'buy',  f"Above VWAP {vwap_20:.2f}")
                else:               add_signal("VWAP (20d)", 'sell', sell_msg=f"Below VWAP {vwap_20:.2f}")

            if not np.isnan(rvol):
                if rvol >= 1.5 and day_ret > 0:   add_signal("Relative Volume", 'buy',  f"{rvol:.1f}× avg volume on up day")
                elif rvol >= 1.5 and day_ret < 0: add_signal("Relative Volume", 'sell', sell_msg=f"{rvol:.1f}× avg volume on down day")
                else:                             add_signal("Relative Volume", 'neutral', neutral_msg=f"{rvol:.2f}× average volume")

            # ── Price structure ───────────────────────────────────────────
            _sig_cat = "Levels"
            if not np.isnan(drawdown_pct):
                if drawdown_pct <= -20:   add_signal("Market Correction", 'buy',  f"Bear market {drawdown_pct:.1f}% off high")
                elif drawdown_pct <= -10: add_signal("Market Correction", 'buy',  f"Correction zone {drawdown_pct:.1f}% off high")
                elif drawdown_pct <= -5:  add_signal("Market Correction", 'neutral', neutral_msg=f"Pullback {drawdown_pct:.1f}% off high")
                else:                     add_signal("Market Correction", 'sell', sell_msg=f"Near 52W high {drawdown_pct:.1f}%")

            # ── Valuation (long-term — tallied separately) ────────────────
            _sig_cat = "Valuation"
            if not np.isnan(pe):
                if pe < 15:   add_signal("P/E Valuation", 'buy',  f"Undervalued PE={pe:.1f}")
                elif pe > 35: add_signal("P/E Valuation", 'sell', sell_msg=f"Overvalued PE={pe:.1f}")
                else:         add_signal("P/E Valuation", 'neutral', neutral_msg=f"Fair value PE={pe:.1f}")

            if not np.isnan(fv_upside):
                tag = f"FV {fair_value:.2f} ({fv_upside:+.1f}%)"
                if fv_upside >= 15:    add_signal("Blended Fair Value", 'buy',  f"Undervalued {tag}")
                elif fv_upside <= -15: add_signal("Blended Fair Value", 'sell', sell_msg=f"Overvalued {tag}")
                else:                  add_signal("Blended Fair Value", 'neutral', neutral_msg=f"Near fair value {tag}")

            if not np.isnan(dcf_value):
                dcf_up = (dcf_value / price_now - 1) * 100
                if dcf_up >= 15:    add_signal("DCF (FCFF)", 'buy',  f"Intrinsic {dcf_value:.2f} ({dcf_up:+.1f}%)")
                elif dcf_up <= -15: add_signal("DCF (FCFF)", 'sell', sell_msg=f"Intrinsic {dcf_value:.2f} ({dcf_up:+.1f}%)")
                else:               add_signal("DCF (FCFF)", 'neutral', neutral_msg=f"Intrinsic {dcf_value:.2f} ({dcf_up:+.1f}%)")

            if not np.isnan(implied_growth):
                tag = f"market implies {implied_growth*100:.1f}% vs est. {g_est*100:.1f}%"
                if implied_growth < g_est - 0.02:   add_signal("Reverse DCF", 'buy',  f"Low expectations — {tag}")
                elif implied_growth > g_est + 0.05: add_signal("Reverse DCF", 'sell', sell_msg=f"Priced for perfection — {tag}")
                else:                               add_signal("Reverse DCF", 'neutral', neutral_msg=f"Expectations reasonable — {tag}")

            if not np.isnan(analyst_upside):
                tag = f"target {analyst_target:.2f} ({analyst_upside:+.1f}%)"
                if analyst_upside >= 10:   add_signal("Analyst Consensus", 'buy',  f"Upside to {tag}")
                elif analyst_upside <= -5: add_signal("Analyst Consensus", 'sell', sell_msg=f"Downside to {tag}")
                else:                      add_signal("Analyst Consensus", 'neutral', neutral_msg=f"Near {tag}")

            if not np.isnan(yield_gap):
                tag = f"EY {earnings_yield:.2f}% vs bond {bond_yield_pct:.2f}%"
                if yield_gap > 2:   add_signal("Earnings Yield Gap", 'buy',  f"Equity cheap vs bonds — {tag}")
                elif yield_gap < 0: add_signal("Earnings Yield Gap", 'sell', sell_msg=f"Bonds yield more — {tag}")
                else:               add_signal("Earnings Yield Gap", 'neutral', neutral_msg=tag)

            if not np.isnan(fcf_yield):
                if fcf_yield >= 6:  add_signal("FCF Yield", 'buy',  f"High FCF yield {fcf_yield:.2f}%")
                elif fcf_yield < 2: add_signal("FCF Yield", 'sell', sell_msg=f"Thin FCF yield {fcf_yield:.2f}%")
                else:               add_signal("FCF Yield", 'neutral', neutral_msg=f"FCF yield {fcf_yield:.2f}%")

            if not np.isnan(piotroski_scaled):
                tag = f"F-Score {piotroski_score}/{piotroski_tested}"
                if piotroski_scaled >= 7:   add_signal("Piotroski F-Score", 'buy',  f"Strong fundamentals {tag}")
                elif piotroski_scaled <= 3: add_signal("Piotroski F-Score", 'sell', sell_msg=f"Weak fundamentals {tag}")
                else:                       add_signal("Piotroski F-Score", 'neutral', neutral_msg=f"Average {tag}")

            if not np.isnan(altman_z):
                if altman_zone == "SAFE":       add_signal("Altman Z-Score", 'buy',  f"Safe zone Z={altman_z:.2f}")
                elif altman_zone == "DISTRESS": add_signal("Altman Z-Score", 'sell', sell_msg=f"Distress zone Z={altman_z:.2f}")
                else:                           add_signal("Altman Z-Score", 'neutral', neutral_msg=f"Grey zone Z={altman_z:.2f}")

            val_total = val_buy + val_sell + val_neutral
            val_score = ((val_buy - val_sell) / val_total * 50 + 50) if val_total else np.nan   # 0 = all sell, 100 = all buy

            # =========================
            # STEP 10: FINAL VERDICT
            # =========================
            total    = buy_count + sell_count + neutral_count
            bull_pct = buy_count  / total * 100 if total else 0
            bear_pct = sell_count / total * 100 if total else 0

            if buy_count > sell_count and bull_pct >= 55:
                verdict = "📈 BULLISH"
                vdetail = f"Higher probability of UPWARD move tomorrow ({bull_pct:.0f}% indicators bullish)"
            elif sell_count > buy_count and bear_pct >= 55:
                verdict = "📉 BEARISH"
                vdetail = f"Higher probability of DOWNWARD move tomorrow ({bear_pct:.0f}% indicators bearish)"
            elif buy_count == sell_count:
                verdict = "⚖️  SIDEWAYS / UNCERTAIN"
                vdetail = "Indicators evenly split — no clear directional edge"
            else:
                lean    = 'bullish' if buy_count > sell_count else 'bearish'
                verdict = "🔶 MIXED / WEAK SIGNAL"
                vdetail = f"Slight {lean} lean — not decisive"

            # =========================
            # STEP 11: NEWS
            # =========================
            NEWS_API_KEY  = news_api_key or os.environ.get("NEWS_API_KEY", "")
            news_articles = []
            try:
                newsapi      = NewsApiClient(api_key=NEWS_API_KEY)
                company_name = info.get("longName", ticker.replace(".NS",""))
                sector       = info.get("sector", "")
                query        = f"{company_name} OR {sector} OR India stock market OR global economy"
                resp         = newsapi.get_everything(
                    q=query, language='en', sort_by='publishedAt', page_size=8,
                    from_param=(datetime.now()-timedelta(days=7)).strftime('%Y-%m-%d'))
                news_articles = resp.get('articles', [])
            except Exception as e:
                print(f"⚠️  News: {e}")




            # =========================
            # STEP 12: PRINT REPORT
            # =========================
            D1 = "=" * 68
            D2 = "-" * 68

            print(f"\n{D1}")
            print(f"  STOCK ANALYSIS REPORT  —  {ticker}")
            print(f"  Generated : {datetime.now().strftime('%d %b %Y, %I:%M %p')}")
            print(D1)

            print("\n📋  COMPANY OVERVIEW")
            print(D2)
            for lbl, key in [("Name","longName"),("Sector","sector"),("Industry","industry"),
                              ("Country","country"),("Exchange","exchange"),("Website","website")]:
                print(f"  {lbl:<12}: {info.get(key,'N/A')}")

            prev_close = safe_float(info.get('previousClose', np.nan))
            try:
                day_chg = ((close - prev_close) / prev_close * 100) if not np.isnan(prev_close) else np.nan
                chg_sym = "▲" if day_chg > 0 else "▼" if day_chg < 0 else "—"
            except: day_chg = np.nan; chg_sym = "—"

            print(f"\n💹  PRICE SUMMARY")
            print(D2)
            print(f"  Current Price  : {close:.2f}")
            print(f"  Prev Close     : {prev_close:.2f}" if not np.isnan(prev_close) else "  Prev Close     : N/A")
            print(f"  Day Change     : {chg_sym} {abs(day_chg):.2f}%" if not np.isnan(day_chg) else "  Day Change     : N/A")
            print(f"  52W High       : {info.get('fiftyTwoWeekHigh','N/A')}")
            print(f"  52W Low        : {info.get('fiftyTwoWeekLow','N/A')}")
            print(f"  Avg Volume     : {fmt_large(info.get('averageVolume',0))}")

            print(f"\n📊  FUNDAMENTAL ANALYSIS")
            print(D2)
            print(f"  Market Cap     : {fmt_large(info.get('marketCap',0))}")
            print(f"  PE (TTM)       : {info.get('trailingPE','N/A')}")
            print(f"  Forward PE     : {info.get('forwardPE','N/A')}")
            print(f"  PEG Ratio      : {info.get('pegRatio','N/A')}")
            print(f"  PB Ratio       : {info.get('priceToBook','N/A')}")
            print(f"  EPS (TTM)      : {info.get('trailingEps','N/A')}")
            for lbl, key in [("Revenue Growth","revenueGrowth"),("Profit Margin","profitMargins"),
                              ("ROE","returnOnEquity")]:
                val = info.get(key)
                print(f"  {lbl:<16}: {f'{val*100:.2f}%' if val else 'N/A'}")
            print(f"  Dividend Yield : {div_yield*100:.2f}%")
            print(f"  Debt/Equity    : {info.get('debtToEquity','N/A')}")
            print(f"  Analyst Rating : {(info.get('recommendationKey') or 'N/A').upper()}")
            print(f"  P/S  |  EV/Sales  |  EV/EBITDA : "
                  f"{ps_v:.2f}  |  {ev_sales_v:.2f}  |  {ev_ebitda_v:.2f}".replace("nan", "N/A"))

            def _f(x, fmt="{:.2f}", na="N/A"):
                try:
                    return na if x is None or np.isnan(x) else fmt.format(x)
                except Exception:
                    return na

            print(f"\n💰  VALUATION MODELS  (price {price_now:.2f} {px_ccy})")
            print(D2)
            print(f"  Cost of capital : rf {rf_val*100:.2f}%  β {beta_val:.2f}  ERP {erp_val*100:.1f}%  →  ke {ke_val*100:.2f}%")
            print(f"                    kd {kd_pre*100:.2f}% pre-tax, tax {tax_rate*100:.0f}%, D/(D+E) {d_weight*100:.1f}%  →  WACC {wacc_val*100:.2f}%")
            print(f"  Growth estimate : {g_est*100:.2f}%  (" +
                  ("median of " + ", ".join(f"{k}={v*100:.1f}%" for k, v in g_inputs.items()) if g_inputs
                   else "default — no growth data") + ")")
            print(f"  Terminal growth : {g_term*100:.2f}%")
            if fin_ccy != px_ccy:
                print(f"  Currency        : statements in {fin_ccy}, converted at {_f(fx_rate, '{:.4f}')}")
            if is_financial:
                print("  Note            : Financial-sector stock — DCF / EPV / EV-multiples / Altman skipped (not meaningful for banks)")
            print(f"\n  {'Method':<28} {'Fair Value':>12} {'Upside':>9}   Notes")
            print(f"  {'-'*76}")
            for m in valuation_models:
                print(f"  {m['method']:<28} {m['value']:>12.2f} {m['upside_pct']:>+8.1f}%   {m['note']}")
            if not valuation_models:
                print("  (no model had enough data)")
            print(f"  {'-'*76}")
            if not np.isnan(fair_value):
                print(f"  {'BLENDED FAIR VALUE (median)':<28} {fair_value:>12.2f} {fv_upside:>+8.1f}%   IQR {fair_value_low:.2f} – {fair_value_high:.2f}")
                print(f"  Margin of Safety : {margin_safety:+.1f}%   →  {valuation_verdict}")
            if not np.isnan(dcf_value):
                print(f"\n  DCF detail       : normalised FCFF {fmt_large(fcff_base)}, terminal value = {dcf_tv_share:.0f}% of EV")
            if not np.isnan(implied_growth):
                print(f"  Reverse DCF      : price implies {implied_growth*100:.1f}% FCF growth for 5y (our estimate {g_est*100:.1f}%)")
            if dcf_sensitivity:
                print(f"\n  DCF sensitivity (rows = WACC, cols = terminal growth):")
                print("  " + " " * 10 + "".join(f"{g:>10.2f}%" for g in dcf_sensitivity["terminal_growth"]))
                for w, row_vals in zip(dcf_sensitivity["wacc"], dcf_sensitivity["values"]):
                    print(f"  {w:>8.2f}% " + "".join(f"{_f(x):>11}" for x in row_vals))
            if not np.isnan(analyst_target):
                print(f"\n  Analyst target   : mean {analyst_target:.2f} ({analyst_upside:+.1f}%)  "
                      f"range {_f(analyst_low)} – {_f(analyst_high)}  from {_f(analyst_count, '{:.0f}')} analysts")

            print(f"\n🏥  QUALITY & FINANCIAL HEALTH")
            print(D2)
            print(f"  Earnings Yield   : {_f(earnings_yield)}%   vs 10Y bond {bond_yield_pct:.2f}%  →  gap {_f(yield_gap, '{:+.2f}')}%")
            print(f"  FCF Yield        : {_f(fcf_yield)}%")
            print(f"  ROIC             : {_f(roic_val)}%   vs WACC {wacc_val*100:.2f}%  →  spread {_f(roic_spread, '{:+.2f}')}%")
            print(f"  Interest Cover   : {_f(int_coverage, '{:.1f}')}×")
            print(f"  Current / Quick  : {_f(first_valid(info.get('currentRatio')))} / {_f(first_valid(info.get('quickRatio')))}")
            print(f"  Gross / Op Margin: {_f(first_valid(info.get('grossMargins'))*100)}% / {_f(first_valid(info.get('operatingMargins'))*100)}%")
            if not np.isnan(piotroski_score):
                print(f"\n  Piotroski F-Score: {piotroski_score}/{piotroski_tested} tests passed (≈{piotroski_scaled:.1f}/9)")
                for t in piotroski_tests:
                    print(f"    {'✅' if t['passed'] else '❌'} {t['test']}")
            else:
                print(f"\n  Piotroski F-Score: insufficient statement history ({piotroski_tested} tests computable)")
            print(f"  Altman Z-Score   : {_f(altman_z)}  →  {altman_zone}")
            print(f"  Quality Score    : {_f(quality_score, '{:.0f}')}/100")

            print(f"\n🌐  MACRO RISK INDICATORS")
            print(D2)
            print(f"  Yield Curve (10Y-3M) : {f'{yield_spread:+.2f}%  →  {yield_signal}' if not np.isnan(yield_spread) else 'Unavailable'}")
            print(f"  Credit Spread (proxy): {f'{credit_spread:.2f}  →  {credit_signal}' if not np.isnan(credit_spread) else 'Unavailable'}")
            print(f"  Implied Volatility   : {'Avg='+f'{iv_avg:.1f}%  Call={iv_call:.1f}%  Put={iv_put:.1f}%' if not np.isnan(iv_avg) else 'Options data unavailable'}")
            if iv_matrix:
                print(f"\n  IV Term Structure ({len(iv_matrix)} expiries):")
                for row in iv_matrix:
                    bar = "█" * min(int(row['iv']/3), 20)
                    print(f"    {row['expiry']}  →  {row['iv']:5.1f}%  {bar}")
            if not np.isnan(drawdown_pct):
                print(f"\n  52W High        : {high_52w:.2f}")
                print(f"  Current Drawdown: {drawdown_pct:+.1f}% from 52W high")

            print(f"\n📐  TREND & STRUCTURE ANALYSIS")
            print(D2)
            print(f"  {'MA':<10} {'Value':>10}   {'vs Close':>12}")
            print(f"  {'-'*36}")
            for lbl, val in [('EMA 9',ema_9),('EMA 21',ema_21),('SMA 20',sma_20),('SMA 50',sma_50),('SMA 200',sma_200)]:
                if not np.isnan(val):
                    diff = close - val
                    sym  = "▲" if diff > 0 else "▼"
                    print(f"  {lbl:<10} {val:>10.2f}   {sym} {abs(diff):>7.2f} ({abs(diff/val*100):.1f}%)")
                else:
                    print(f"  {lbl:<10} {'N/A':>10}")
            if golden_cross: print(f"\n   GOLDEN CROSS — SMA50 crossed above SMA200 today")
            elif death_cross:print(f"\n   DEATH CROSS  — SMA50 crossed below SMA200 today")

            print(f"\n  Trend Line (last 20 bars):")
            if not np.isnan(trend_slope):
                strength = "strong" if trend_r2 > 0.7 else "moderate" if trend_r2 > 0.4 else "weak"
                direction= "UP" if trend_slope > 0 else "DOWN"
                print(f"    Direction={direction}  Slope={trend_slope:+.3f}/bar  Angle={trend_angle:+.1f}°  R²={trend_r2:.3f} ({strength})")
            else:
                print("    Insufficient data")

            print(f"\n  Pivot Points  R2={r2:.2f}  R1={r1:.2f}  Pivot={pivot:.2f}  S1={s1:.2f}  S2={s2:.2f}")
            print(f"  Swing Range   High={swing_high:.2f}  Low={swing_low:.2f}")
            if (r2 - s2) > 0:
                pos     = max(0, min(100, (close - s2) / (r2 - s2) * 100))
                bp      = int(pos / 5)
                bar_str = "─" * bp + "│" + "─" * (20 - bp)
                print(f"  Price pos     S2 [{bar_str}] R2  ({pos:.0f}%)")
            if not np.isnan(mfi):
                mb  = min(int(mfi/5), 20)
                ms  = "─" * mb + "●" + "─" * (20 - mb)
                print(f"  MFI           [OS]─[{ms}]─[OB]  = {mfi:.1f}")
            print(f"  Camarilla     R4={cam_r4:.2f}  R3={cam_r3:.2f}  S3={cam_s3:.2f}  S4={cam_s4:.2f}")
            print(f"  Fib pivots    R2={fibp_r2:.2f}  R1={fibp_r1:.2f}  S1={fibp_s1:.2f}  S2={fibp_s2:.2f}")
            if fib_span > 0:
                print(f"\n  Fibonacci retracement (6M {'up-leg' if fib_uptrend else 'down-leg'}, {fib_low:.2f} → {fib_high:.2f}):")
                for lvl in fib_levels:
                    mark = "  ◀ nearest" if fib_nearest and lvl is fib_nearest else ""
                    print(f"    {lvl['label']:>6}  {lvl['price']:>10.2f}{mark}")

            print(f"\n🧭  EXTENDED TECHNICALS")
            print(D2)
            print(f"  ADX / +DI / -DI  : {adx:.1f} / {plus_di:.1f} / {minus_di:.1f}   "
                  f"({'trending' if adx >= 25 else 'range-bound' if adx < 20 else 'developing'})")
            print(f"  Ichimoku         : Tenkan {ich_tenkan_v:.2f}  Kijun {ich_kijun_v:.2f}  Cloud {ich_cloud_bottom:.2f}–{ich_cloud_top:.2f}  "
                  f"future cloud {'bullish' if ich_future_bull else 'bearish'}")
            print(f"  Williams %R      : {willr:.1f}      Stoch RSI : {stoch_rsi:.1f}      Ultimate Osc : {ult_osc:.1f}")
            print(f"  ROC(12)          : {roc:+.2f}%     TRIX : {trix:+.4f} (sig {trix_sig:+.4f})")
            print(f"  ATR(14)          : {atr_now:.2f}  ({atr_pct:.2f}% of price)")
            print(f"  Bollinger %B     : {bb_pctb:.2f}   Bandwidth {bb_width:.2f}% (pctile {bb_width_rank:.0f} of 120d)   Squeeze {'ON' if squeeze_on else 'off'}")
            print(f"  Keltner (2×ATR)  : {kc_lower:.2f} – {kc_upper:.2f}      Donchian(20) : {don_low:.2f} – {don_high:.2f}")
            print(f"  Chaikin MF (20)  : {cmf:+.3f}     VWAP(20) : {vwap_20:.2f}     Rel. Volume : {rvol:.2f}×")
            print(f"  Realised Vol     : 20d {hv_20:.1f}%  vs  1y {hv_252:.1f}%  →  "
                  f"{'expanding' if hv_20 > hv_252 * 1.2 else 'contracting' if hv_20 < hv_252 * 0.8 else 'normal'} regime")
            print(f"  Returns          : 1M {ret_1m:+.1f}%  3M {ret_3m:+.1f}%  6M {ret_6m:+.1f}%  12M {ret_12m:+.1f}%  12-1M {mom_12_1:+.1f}%")

            print(f"\n📉  TECHNICAL INDICATOR SIGNALS  ({total} total)")
            print(D2)
            print(f"  {'SIGNAL':<8} | {'CATEGORY':<10} | {'INDICATOR':<26} | DETAIL")
            print(D2)
            for s in signals:
                print(f"  {s}")
            print(D2)
            print(f"  🟢 BUY {buy_count:>2}   🔴 SELL {sell_count:>2}   🟡 NEUTRAL {neutral_count:>2}   Total {total}")
            print(f"\n  By category:")
            for cat_name, t in category_tally.items():
                print(f"    {cat_name:<11} 🟢 {t['buy']:>2}  🔴 {t['sell']:>2}  🟡 {t['neutral']:>2}")

            print(f"\n💎  VALUATION SIGNALS  (long-term — not part of tomorrow's verdict)")
            print(D2)
            for vs in valuation_signals:
                tag = {'buy': "🟢 BUY    ", 'sell': "🔴 SELL   ", 'neutral': "🟡 NEUTRAL"}[vs['signal']]
                print(f"  {tag}| {vs['indicator']:<26} | {vs['detail']}")
            print(D2)
            print(f"  🟢 BUY {val_buy:>2}   🔴 SELL {val_sell:>2}   🟡 NEUTRAL {val_neutral:>2}   "
                  f"Valuation score {_f(val_score, '{:.0f}')}/100  →  {valuation_verdict}")

            print(f"\n🎯  TOMORROW'S EXPECTED DIRECTION")
            print(D2)
            print(f"  Verdict : {verdict}")
            print(f"  Detail  : {vdetail}")

            # =========================
            # STEP 12B: STOCK GREEKS & RISK METRICS
            # =========================

            print(f"\n⚗️   STOCK GREEKS & RISK METRICS")
            print(D2)

            try:
                import warnings
                from scipy.stats import norm, skew, kurtosis, jarque_bera
                from scipy.signal import argrelextrema
                warnings.filterwarnings('ignore')

                # ════════════════════════════════════════════════════════
                # BLOCK A — FETCH BENCHMARK DATA
                # ════════════════════════════════════════════════════════

                if ".NS" in ticker or ".BO" in ticker:
                    benchmark_sym  = "^NSEI"
                    bench_name     = "Nifty 50"
                    rf_sym         = None
                    rf_rate_annual = 0.065
                else:
                    benchmark_sym  = "^GSPC"
                    bench_name     = "S&P 500"
                    rf_sym         = "^IRX"
                    rf_rate_annual = 0.05

                print(f"  Benchmark : {bench_name} ({benchmark_sym})")

                bm_df = yf.download(benchmark_sym, period="12mo", interval="1d",
                                    auto_adjust=True, progress=False, session=_YF_SESSION)
                if isinstance(bm_df.columns, pd.MultiIndex):
                    bm_df.columns = [col[0] for col in bm_df.columns]
                bm_close = bm_df['Close'].dropna()

                if rf_sym:
                    try:
                        rf_df = yf.download(rf_sym, period="5d", interval="1d",
                                            auto_adjust=True, progress=False, session=_YF_SESSION)
                        if isinstance(rf_df.columns, pd.MultiIndex):
                            rf_df.columns = [col[0] for col in rf_df.columns]
                        rf_rate_annual = float(rf_df['Close'].iloc[-1]) / 100
                    except:
                        pass

                rf_rate_daily = (1 + rf_rate_annual) ** (1 / 252) - 1
                print(f"  Risk-Free : {rf_rate_annual*100:.2f}% p.a.  ({rf_rate_daily*100:.4f}% daily)")

                # ════════════════════════════════════════════════════════
                # BLOCK B — ALIGN RETURNS
                # ════════════════════════════════════════════════════════

                stock_ret = c.pct_change().dropna()
                bm_ret    = bm_close.pct_change().dropna()

                # flatten MultiIndex on bm_ret if present
                if isinstance(bm_ret.index, pd.MultiIndex):
                    bm_ret = bm_ret.reset_index(level=0, drop=True)

                common_idx  = stock_ret.index.intersection(bm_ret.index)
                if len(common_idx) < 30:
                    raise ValueError(f"Only {len(common_idx)} overlapping days — not enough data.")

                stock_ret_a = stock_ret.loc[common_idx].values.flatten().astype(float)
                bm_ret_a    = bm_ret.loc[common_idx].values.flatten().astype(float)

                # remove any NaN rows
                mask        = ~(np.isnan(stock_ret_a) | np.isnan(bm_ret_a))
                stock_ret_a = stock_ret_a[mask]
                bm_ret_a    = bm_ret_a[mask]

                n_obs        = len(stock_ret_a)
                excess_stock = stock_ret_a - rf_rate_daily
                excess_bm    = bm_ret_a    - rf_rate_daily

                print(f"  Aligned   : {n_obs} overlapping trading days\n")

                # ════════════════════════════════════════════════════════
                # BLOCK C — CORE GREEKS
                # ════════════════════════════════════════════════════════

                # ── Beta ─────────────────────────────────────────────────
                cov_matrix = np.cov(stock_ret_a, bm_ret_a)
                beta       = float(cov_matrix[0, 1] / (cov_matrix[1, 1] + 1e-12))

                # Rolling 30-day beta (last 6 windows, ~1 month apart)
                rolling_betas = []
                for i in range(6):
                    end   = n_obs - i * 21
                    start = end - 30
                    if start < 0:
                        break
                    cv = np.cov(stock_ret_a[start:end], bm_ret_a[start:end])
                    rolling_betas.append(float(cv[0, 1] / (cv[1, 1] + 1e-12)))
                rolling_betas.reverse()

                # ── Alpha (Jensen's, annualised) ──────────────────────────
                expected_ret_daily = rf_rate_daily + beta * (np.mean(bm_ret_a) - rf_rate_daily)
                alpha_daily        = np.mean(stock_ret_a) - expected_ret_daily
                alpha_annual       = float((1 + alpha_daily) ** 252 - 1)

                # ── R-Squared & Correlation ───────────────────────────────
                corr_matrix = np.corrcoef(stock_ret_a, bm_ret_a)
                correlation = float(corr_matrix[0, 1])
                r_squared   = float(correlation ** 2)

                # ── Volatility ────────────────────────────────────────────
                daily_vol     = float(np.std(stock_ret_a, ddof=1))
                annual_vol    = daily_vol * np.sqrt(252)
                bm_daily_vol  = float(np.std(bm_ret_a, ddof=1))
                bm_annual_vol = bm_daily_vol * np.sqrt(252)

                # ── Sharpe ────────────────────────────────────────────────
                sharpe_ratio = float(np.mean(excess_stock) /
                                     (np.std(excess_stock, ddof=1) + 1e-12) * np.sqrt(252))

                # ── Sortino ───────────────────────────────────────────────
                # Target downside deviation: RMS of shortfalls below 0 over *all* days
                # (not the std of the negative days around their own mean).
                downside_dev  = float(np.sqrt(np.mean(np.minimum(excess_stock, 0.0) ** 2)))
                sortino_ratio = float(np.mean(excess_stock) / (downside_dev + 1e-12) * np.sqrt(252))

                # ── Treynor ───────────────────────────────────────────────
                treynor_ratio = float(np.mean(excess_stock) * 252 / (abs(beta) + 1e-12))

                # ── Information Ratio ─────────────────────────────────────
                active_ret     = stock_ret_a - bm_ret_a
                tracking_error = float(np.std(active_ret, ddof=1) * np.sqrt(252))
                info_ratio     = float(np.mean(active_ret) * 252 / (tracking_error + 1e-12))

                # ── Calmar & Drawdowns ────────────────────────────────────
                cum_ret    = np.cumprod(1 + stock_ret_a)
                # Realised CAGR. (1 + mean daily)^252 ignores volatility drag and
                # overstates the return of volatile stocks by several points.
                annual_ret = float(cum_ret[-1] ** (252 / len(cum_ret)) - 1)
                roll_max   = np.maximum.accumulate(cum_ret)
                drawdowns  = (cum_ret - roll_max) / (roll_max + 1e-12)
                max_dd     = float(np.min(drawdowns))
                calmar     = float(annual_ret / (abs(max_dd) + 1e-12))

                # ── VaR (Historical & Parametric) ────────────────────────
                cur_price    = float(c.iloc[-1])
                position_val = cur_price

                var_95_daily = float(np.percentile(stock_ret_a, 5))
                var_99_daily = float(np.percentile(stock_ret_a, 1))
                var_95_amt   = abs(var_95_daily) * position_val
                var_99_amt   = abs(var_99_daily) * position_val
                var_95_param = float(norm.ppf(0.05, np.mean(stock_ret_a), daily_vol))
                var_99_param = float(norm.ppf(0.01, np.mean(stock_ret_a), daily_vol))

                # ── CVaR / Expected Shortfall ─────────────────────────────
                cvar_95     = float(np.mean(stock_ret_a[stock_ret_a <= var_95_daily]))
                cvar_99     = float(np.mean(stock_ret_a[stock_ret_a <= var_99_daily]))
                cvar_95_amt = abs(cvar_95) * position_val
                cvar_99_amt = abs(cvar_99) * position_val

                # ── Skewness, Kurtosis, Jarque-Bera ──────────────────────
                ret_skew        = float(skew(stock_ret_a))
                ret_kurt        = float(kurtosis(stock_ret_a, fisher=True))
                jb_stat, jb_p  = jarque_bera(stock_ret_a)
                jb_p            = float(jb_p)

                # ── Upside / Downside Capture ─────────────────────────────
                up_days = bm_ret_a > 0
                dn_days = bm_ret_a < 0
                up_cap  = float(np.mean(stock_ret_a[up_days])  / (np.mean(bm_ret_a[up_days])  + 1e-12) * 100) if up_days.sum() > 0 else np.nan
                dn_cap  = float(np.mean(stock_ret_a[dn_days])  / (np.mean(bm_ret_a[dn_days])  + 1e-12) * 100) if dn_days.sum() > 0 else np.nan
                capture_ratio = float(up_cap / (dn_cap + 1e-12)) if not (np.isnan(up_cap) or np.isnan(dn_cap)) else np.nan

                # ── Win Rate & Profit Factor ──────────────────────────────
                wins       = stock_ret_a[stock_ret_a > 0]
                losses     = stock_ret_a[stock_ret_a < 0]
                win_rate   = float(len(wins) / (len(wins) + len(losses) + 1e-12) * 100)
                avg_win    = float(np.mean(wins))   if len(wins)   > 0 else 0.0
                avg_loss   = float(np.mean(losses)) if len(losses) > 0 else 0.0
                profit_fac = float(abs(avg_win * len(wins)) / (abs(avg_loss * len(losses)) + 1e-12))

                # ── Omega Ratio ───────────────────────────────────────────
                threshold   = rf_rate_daily
                gains_above = float(np.sum(np.maximum(stock_ret_a - threshold, 0)))
                losses_below= float(np.sum(np.maximum(threshold - stock_ret_a, 0)))
                omega_ratio = float(gains_above / (losses_below + 1e-12))

                # ── Semi-Variance / Downside Dev ──────────────────────────
                below_mean    = stock_ret_a[stock_ret_a < np.mean(stock_ret_a)]
                semi_variance = float(np.var(below_mean)) if len(below_mean) > 1 else np.nan
                semi_dev      = float(np.sqrt(semi_variance) * np.sqrt(252)) if not np.isnan(semi_variance) else np.nan

                # ── Pain Index & Ulcer Index ──────────────────────────────
                pain_index  = float(np.mean(np.abs(drawdowns)) * 100)
                pain_ratio  = float(annual_ret / (pain_index / 100 + 1e-12))
                ulcer_index = float(np.sqrt(np.mean(drawdowns ** 2)) * 100)

                # ── Modigliani M² ─────────────────────────────────────────
                m2 = float(sharpe_ratio * bm_annual_vol + rf_rate_annual)

                # ── Burke Ratio ───────────────────────────────────────────
                dd_series  = pd.Series(drawdowns)
                top_dd_sq  = dd_series.nsmallest(5).values ** 2
                burke_denom= float(np.sqrt(np.sum(top_dd_sq)) + 1e-12)
                burke_ratio= float(annual_ret / burke_denom)

                # ── Tail Ratio ────────────────────────────────────────────
                tail_ratio = float(abs(np.percentile(stock_ret_a, 95)) /
                                   (abs(np.percentile(stock_ret_a, 5)) + 1e-12))

                # ── CDaR (Conditional Drawdown at Risk 95%) ───────────────
                dd_sorted = np.sort(drawdowns)
                cdar_95   = float(np.mean(dd_sorted[:max(1, int(len(dd_sorted) * 0.05))])) * 100

                # ════════════════════════════════════════════════════════
                # BLOCK D — OPTIONS GREEKS (Black-Scholes)
                # ════════════════════════════════════════════════════════

                opt_greeks = {}
                try:
                    opt_dates_g = stock.options
                    if opt_dates_g:
                        chain_g = stock.option_chain(opt_dates_g[0])
                        calls_g = chain_g.calls
                        cur_c   = float(c.iloc[-1])

                        atm_row = calls_g.iloc[(calls_g['strike'] - cur_c).abs().argsort()[:1]]
                        K       = float(atm_row['strike'].values[0])
                        T_days  = max((pd.to_datetime(opt_dates_g[0]) - pd.Timestamp.now()).days, 1)
                        T       = T_days / 365.0
                        IV      = float(atm_row['impliedVolatility'].values[0])
                        if IV <= 0:
                            raise ValueError("IV is zero or negative")
                        S = cur_c
                        r = rf_rate_annual

                        d1 = (np.log(S / K) + (r + 0.5 * IV ** 2) * T) / (IV * np.sqrt(T))
                        d2 = d1 - IV * np.sqrt(T)

                        bs_delta = float(norm.cdf(d1))
                        bs_gamma = float(norm.pdf(d1) / (S * IV * np.sqrt(T) + 1e-12))
                        bs_theta = float((-(S * norm.pdf(d1) * IV) / (2 * np.sqrt(T) + 1e-12)
                                          - r * K * np.exp(-r * T) * norm.cdf(d2)) / 365)
                        bs_vega  = float(S * norm.pdf(d1) * np.sqrt(T) / 100)
                        bs_rho   = float(K * T * np.exp(-r * T) * norm.cdf(d2) / 100)
                        bs_vanna = float(-norm.pdf(d1) * d2 / (IV + 1e-12))
                        bs_charm = float(-norm.pdf(d1) * (2 * r * T - d2 * IV * np.sqrt(T)) /
                                         (2 * T * IV * np.sqrt(T) + 1e-12) / 365)
                        bs_vomma = float(bs_vega * d1 * d2 / (IV + 1e-12))
                        bs_speed = float(-bs_gamma / (S + 1e-12) * (d1 / (IV * np.sqrt(T) + 1e-12) + 1))

                        opt_greeks = {
                            'Strike': K, 'Expiry': opt_dates_g[0], 'T_days': T_days,
                            'IV_used': IV * 100,
                            'Delta': bs_delta, 'Gamma': bs_gamma, 'Theta': bs_theta,
                            'Vega': bs_vega,   'Rho': bs_rho,
                            'Vanna': bs_vanna, 'Charm': bs_charm,
                            'Vomma': bs_vomma, 'Speed': bs_speed,
                        }
                        print(f"  ✅ Options Greeks computed (ATM Call, expiry {opt_dates_g[0]})")
                    else:
                        print(f"  ⚠️  No options chain available for {ticker}")
                except Exception as e:
                    print(f"  ⚠️  Options Greeks skipped: {e}")

                # ════════════════════════════════════════════════════════
                # BLOCK E — PRINT REPORT
                # ════════════════════════════════════════════════════════

                sym  = "₹" if (".NS" in ticker or ".BO" in ticker) else "$"
                SEP  = "─" * 67

                def ratio_grade(val, good, great):
                    if   val >= great: return "Excellent ✅"
                    elif val >= good:  return "Good"
                    elif val >= 0:     return "Below avg"
                    else:              return "Poor ⚠️"

                # ── Core Greeks ───────────────────────────────────────────
                print(f"\n  ┌─ CORE MARKET GREEKS ─────────────────────────────────────────────┐")
                beta_lbl = ("Aggressive (>1.2×)"  if beta > 1.2  else
                            "Moderate (0.8–1.2×)" if beta > 0.8  else
                            "Defensive (<0.8×)"   if beta > 0    else
                            "Inverse / hedge")
                print(f"  │  Beta                : {beta:+.4f}   → {beta_lbl}")

                alpha_lbl = ("Significant outperformance ✅" if alpha_annual >  0.05 else
                             "Slight outperformance"          if alpha_annual >  0    else
                             "Underperformance ⚠️")
                print(f"  │  Alpha (annualised)  : {alpha_annual*100:+.2f}%  → {alpha_lbl}")
                print(f"  │  R-Squared           : {r_squared:.4f}  ({r_squared*100:.1f}% of moves explained by {bench_name})")
                print(f"  │  Correlation         : {correlation:+.4f}")

                b_norm = int(np.clip((beta + 2) / 4 * 20, 0, 20))
                b_bar  = "░" * b_norm + "│" + "░" * (20 - b_norm)
                print(f"  │  Beta gauge : [-2  {b_bar}  +2]  β={beta:.2f}")
                print(f"  └{SEP}┘")

                # ── Volatility ────────────────────────────────────────────
                print(f"\n  ┌─ VOLATILITY ─────────────────────────────────────────────────────┐")
                print(f"  │  Daily Vol           : {daily_vol*100:.3f}%")
                print(f"  │  Annual Vol          : {annual_vol*100:.2f}%   (vs {bench_name}: {bm_annual_vol*100:.2f}%)")
                rel_vol = annual_vol / (bm_annual_vol + 1e-12)
                print(f"  │  Relative Vol        : {rel_vol:.2f}×  ({'more' if rel_vol > 1 else 'less'} volatile than benchmark)")
                if not np.isnan(semi_dev):
                    print(f"  │  Downside Dev (ann)  : {semi_dev*100:.2f}%")
                print(f"  └{SEP}┘")

                # ── Risk-Adjusted Ratios ──────────────────────────────────
                print(f"\n  ┌─ RISK-ADJUSTED RETURN RATIOS ─────────────────────────────────────┐")
                print(f"  │  Sharpe Ratio        : {sharpe_ratio:+.4f}   → {ratio_grade(sharpe_ratio, 1.0, 2.0)}")
                print(f"  │  Sortino Ratio       : {sortino_ratio:+.4f}   → {ratio_grade(sortino_ratio, 1.0, 2.0)}")
                print(f"  │  Treynor Ratio       : {treynor_ratio:+.6f} → {ratio_grade(treynor_ratio, 0.05, 0.15)}")
                print(f"  │  Information Ratio   : {info_ratio:+.4f}   → {ratio_grade(info_ratio, 0.5, 1.0)}")
                print(f"  │  Calmar Ratio        : {calmar:+.4f}   → {ratio_grade(calmar, 1.0, 3.0)}")
                print(f"  │  Omega Ratio         : {omega_ratio:+.4f}   → {ratio_grade(omega_ratio, 1.0, 1.5)}")
                print(f"  │  Burke Ratio         : {burke_ratio:+.4f}")
                print(f"  │  M² (Modigliani)     : {m2*100:+.2f}%  (risk-adj return vs benchmark)")
                print(f"  │  Pain Ratio          : {pain_ratio:+.4f}")
                print(f"  └{SEP}┘")

                # ── Drawdown ──────────────────────────────────────────────
                print(f"\n  ┌─ DRAWDOWN ANALYSIS ───────────────────────────────────────────────┐")
                print(f"  │  Max Drawdown        : {max_dd*100:.2f}%")
                print(f"  │  CDaR (95%)          : {cdar_95:.2f}%  (avg of worst 5% drawdown periods)")
                print(f"  │  Pain Index          : {pain_index:.2f}%")
                print(f"  │  Ulcer Index         : {ulcer_index:.2f}%")
                dd_pct  = drawdowns[-60:] * 100
                dd_norm = (dd_pct - dd_pct.min()) / (dd_pct.max() - dd_pct.min() + 1e-9)
                bars_sp = " ▁▂▃▄▅▆▇█"
                spark   = "".join(bars_sp[min(int(x * 8), 8)] for x in 1 - dd_norm)
                print(f"  │  DD sparkline (60d)  : {spark}")
                print(f"  └{SEP}┘")

                # ── VaR ───────────────────────────────────────────────────
                print(f"\n  ┌─ VALUE AT RISK  (1-day, per share) ───────────────────────────────┐")
                print(f"  │  {'Level':<12}  {'Historical':>14}  {'Parametric':>14}")
                print(f"  │  {'─'*44}")
                print(f"  │  {'VaR  95%':<12}  {sym}{var_95_amt:>12.2f}  {sym}{abs(var_95_param)*position_val:>12.2f}")
                print(f"  │  {'VaR  99%':<12}  {sym}{var_99_amt:>12.2f}  {sym}{abs(var_99_param)*position_val:>12.2f}")
                print(f"  │  {'CVaR 95%':<12}  {sym}{cvar_95_amt:>12.2f}  (Expected Shortfall)")
                print(f"  │  {'CVaR 99%':<12}  {sym}{cvar_99_amt:>12.2f}  (Expected Shortfall)")
                print(f"  └{SEP}┘")

                # ── Return Distribution ───────────────────────────────────
                print(f"\n  ┌─ RETURN DISTRIBUTION & TAIL RISK ─────────────────────────────────┐")
                skew_lbl = ("Left-skewed — more large down-days ⚠️" if ret_skew < -0.5 else
                            "Right-skewed — more large up-days ✅"  if ret_skew >  0.5 else
                            "Roughly symmetric")
                kurt_lbl = ("Fat tails — extreme moves likely ⚠️"  if ret_kurt >  1   else
                            "Thin tails — fewer extremes ✅"         if ret_kurt < -0.5 else
                            "Near-normal tails")
                jb_lbl   = "NOT normal ⚠️" if jb_p < 0.05 else "Approx. normal ✅"
                print(f"  │  Skewness            : {ret_skew:+.4f}   → {skew_lbl}")
                print(f"  │  Excess Kurtosis     : {ret_kurt:+.4f}   → {kurt_lbl}")
                print(f"  │  Jarque-Bera p-val   : {jb_p:.4f}   → {jb_lbl}")
                print(f"  │  Tail Ratio (95/5)   : {tail_ratio:.4f}   (>1 = right tail fatter)")
                print(f"  └{SEP}┘")

                # ── Capture Ratios ────────────────────────────────────────
                print(f"\n  ┌─ MARKET CAPTURE RATIOS ───────────────────────────────────────────┐")
                if not np.isnan(up_cap):
                    up_lbl = "Amplifies gains ✅"   if up_cap > 100 else "Mutes gains"
                    dn_lbl = "Amplifies losses ⚠️"  if dn_cap > 100 else "Cushions losses ✅"
                    print(f"  │  Upside Capture      : {up_cap:.1f}%   → {up_lbl}")
                    print(f"  │  Downside Capture    : {dn_cap:.1f}%   → {dn_lbl}")
                    if not np.isnan(capture_ratio):
                        cr_lbl = "Favourable ✅" if capture_ratio > 1 else "Unfavourable"
                        print(f"  │  Capture Ratio       : {capture_ratio:.2f}   → {cr_lbl}")
                else:
                    print(f"  │  Capture data unavailable")
                print(f"  └{SEP}┘")

                # ── Win/Loss ──────────────────────────────────────────────
                print(f"\n  ┌─ WIN / LOSS STATISTICS ───────────────────────────────────────────┐")
                pf_lbl = "Good ✅" if profit_fac > 1.5 else "Marginal" if profit_fac > 1.0 else "Poor ⚠️"
                print(f"  │  Win Rate            : {win_rate:.1f}%  ({len(wins)} up-days / {len(losses)} down-days)")
                print(f"  │  Avg Winning Day     : {avg_win*100:+.3f}%")
                print(f"  │  Avg Losing Day      : {avg_loss*100:+.3f}%")
                print(f"  │  Profit Factor       : {profit_fac:.4f}   → {pf_lbl}")
                print(f"  └{SEP}┘")

                # ── Rolling Beta Trend ────────────────────────────────────
                if rolling_betas:
                    print(f"\n  ┌─ ROLLING 30-DAY BETA TREND ───────────────────────────────────────┐")
                    b_min   = min(rolling_betas)
                    b_max   = max(rolling_betas)
                    b_range = b_max - b_min + 1e-9
                    for idx_b, rb in enumerate(rolling_betas):
                        months_ago = len(rolling_betas) - 1 - idx_b
                        label      = "Now    " if months_ago == 0 else f"{months_ago}mo ago"
                        norm_b     = (rb - b_min) / b_range
                        bar_b      = "█" * int(norm_b * 20) + "░" * (20 - int(norm_b * 20))
                        arrow      = (" ▲" if rb > rolling_betas[idx_b - 1] else " ▼") if idx_b > 0 else ""
                        print(f"  │  {label}  [{bar_b}]  β={rb:+.3f}{arrow}")
                    print(f"  └{SEP}┘")

                # ── Options Greeks ────────────────────────────────────────
                if opt_greeks:
                    print(f"\n  ┌─ OPTIONS GREEKS  ATM Call · expiry {opt_greeks['Expiry']} · {opt_greeks['T_days']}d ──────────────┐")
                    print(f"  │  IV Used : {opt_greeks['IV_used']:.1f}%   Strike : {sym}{opt_greeks['Strike']:.2f}")
                    print(f"  │")
                    print(f"  │  — First Order ─────────────────────────────────────────────────")
                    print(f"  │  Delta  (dP/dS)   : {opt_greeks['Delta']:+.4f}   (≈{opt_greeks['Delta']*100:.0f}% prob ITM)")
                    print(f"  │  Gamma  (dΔ/dS)   : {opt_greeks['Gamma']:+.6f}  (delta change per {sym}1 move)")
                    print(f"  │  Theta  (dP/dt)   : {opt_greeks['Theta']:+.4f}   (time decay per day)")
                    print(f"  │  Vega   (dP/dIV)  : {opt_greeks['Vega']:+.4f}   (per 1% IV move)")
                    print(f"  │  Rho    (dP/dr)   : {opt_greeks['Rho']:+.4f}   (per 1% rate move)")
                    print(f"  │")
                    print(f"  │  — Second Order ────────────────────────────────────────────────")
                    print(f"  │  Vanna  (dΔ/dIV)  : {opt_greeks['Vanna']:+.6f}  (delta sensitivity to vol)")
                    print(f"  │  Charm  (dΔ/dt)   : {opt_greeks['Charm']:+.6f}  (delta decay per day)")
                    print(f"  │  Vomma  (dV/dIV)  : {opt_greeks['Vomma']:+.6f}  (vega sensitivity to vol)")
                    print(f"  │  Speed  (dΓ/dS)   : {opt_greeks['Speed']:+.8f} (gamma sensitivity to price)")
                    print(f"  └{SEP}┘")

                # ── Overall Risk Rating ───────────────────────────────────
                print(f"\n  ┌─ OVERALL RISK RATING ─────────────────────────────────────────────┐")
                risk_score = 0
                if abs(beta)     > 1.2:              risk_score += 2
                elif abs(beta)   > 1.0:              risk_score += 1
                if annual_vol    > 0.35:             risk_score += 2
                elif annual_vol  > 0.20:             risk_score += 1
                if max_dd        < -0.30:            risk_score += 2
                elif max_dd      < -0.15:            risk_score += 1
                if ret_kurt      > 2:                risk_score += 1
                if ret_skew      < -1:               risk_score += 1
                if var_99_amt    > cur_price * 0.05: risk_score += 1

                risk_lbl = ("🔴 VERY HIGH RISK" if risk_score >= 7 else
                            "🟠 HIGH RISK"      if risk_score >= 5 else
                            "🟡 MODERATE RISK"  if risk_score >= 3 else
                            "🟢 LOW RISK")

                print(f"  │  Risk Score          : {risk_score}/10")
                print(f"  │  Rating              : {risk_lbl}")
                print(f"  │")
                print(f"  │  Beta {beta:+.2f}  │  Alpha {alpha_annual*100:+.1f}%pa  │  Vol {annual_vol*100:.1f}%pa  │  MaxDD {max_dd*100:.1f}%")
                print(f"  │  Sharpe {sharpe_ratio:.2f}  │  Sortino {sortino_ratio:.2f}  │  WinRate {win_rate:.0f}%  │  PF {profit_fac:.2f}")
                print(f"  └{SEP}┘")

                print(f"\n  ⚠️  Greeks computed on 12-month daily data vs {bench_name}.")
                print(f"     Options Greeks use Black-Scholes (European-style approximation).")

            except Exception as e:
                print(f"\n  ❌ Greeks error: {e}")
                import traceback; traceback.print_exc()



            # =========================
            # STEP 13: NEXT-DAY PRICE PREDICTION (ADVANCED ENSEMBLE v2)
            # =========================

            print(f"\n🔮  NEXT-DAY PRICE PREDICTION  (Advanced Ensemble v2)")
            print(D2)

            try:
                from scipy.stats import linregress
                from scipy.signal import argrelextrema

                close_np = np.array(c.dropna().values).flatten().astype(float)
                high_np  = np.array(h.dropna().values).flatten().astype(float)
                low_np   = np.array(l.dropna().values).flatten().astype(float)
                vol_np   = np.array(v.dropna().values).flatten().astype(float)
                N        = len(close_np)

                # ════════════════════════════════════════════════════════
                # BLOCK A — ORIGINAL 5 MODELS (v1)
                # ════════════════════════════════════════════════════════

                def model_linreg(prices, n=20):
                    seg = prices[-n:]
                    x   = np.arange(len(seg))
                    sl, ic, _, _, _ = linregress(x, seg)
                    return ic + sl * len(seg)

                def model_momentum(prices, n=10):
                    returns  = np.diff(prices[-n:]) / prices[-n:-1]
                    weights  = np.exp(np.linspace(0, 1, len(returns)))
                    weights /= weights.sum()
                    avg_ret  = np.dot(weights, returns) * 0.6
                    return prices[-1] * (1 + avg_ret)

                def model_ar5(prices, order=5, window=120):
                    """AR(order) fitted on log returns (stationary), not on price levels."""
                    r = np.diff(np.log(prices[-(window + 1):]))
                    if len(r) < order + 20: return prices[-1]
                    try:
                        X = np.column_stack([r[order - 1 - k:len(r) - 1 - k] for k in range(order)])  # lags 1..order
                        y = r[order:]
                        beta   = np.linalg.lstsq(np.column_stack([np.ones(len(X)), X]), y, rcond=None)[0]
                        r_next = beta[0] + np.dot(beta[1:], r[::-1][:order])
                        r_next = np.clip(r_next, -3 * np.std(r), 3 * np.std(r))
                        return float(prices[-1] * np.exp(r_next))
                    except: return prices[-1]

                def model_vwap_proj(prices, volumes, highs, lows, n=5):
                    seg_p, seg_v = prices[-n:], volumes[-n:]
                    seg_h, seg_l = highs[-n:], lows[-n:]
                    vwap    = np.sum(seg_p * seg_v) / (np.sum(seg_v) + 1e-9)
                    avg_rng = np.mean(seg_h - seg_l)
                    drift   = (prices[-1] - vwap) / (avg_rng + 1e-9)
                    return prices[-1] + drift * avg_rng * 0.3

                def model_mean_rev(prices, n=20):
                    mu    = np.mean(prices[-n:])
                    sigma = np.std(prices[-n:]) + 1e-9
                    z     = (prices[-1] - mu) / sigma
                    return prices[-1] + (-z * sigma * 0.15)

                # ════════════════════════════════════════════════════════
                # BLOCK B — 8 NEW MODELS
                # ════════════════════════════════════════════════════════

                # ── B1: Kalman Filter (recursive price tracker) ──────────
                def model_kalman(prices):
                    """
                    1-D constant-velocity Kalman filter.
                    State = [price, velocity]. Predicts one step ahead.
                    """
                    n   = len(prices)
                    x   = np.array([prices[0], 0.0])          # [price, vel]
                    P   = np.eye(2) * 1.0
                    F   = np.array([[1, 1], [0, 1]])           # state transition
                    H   = np.array([[1, 0]])                   # observation
                    Q   = np.array([[1e-4, 0], [0, 1e-4]])     # process noise
                    R   = np.array([[1e-2]])                   # measurement noise
                    for z in prices[1:]:
                        x = F @ x
                        P = F @ P @ F.T + Q
                        S = H @ P @ H.T + R
                        K = P @ H.T @ np.linalg.inv(S)
                        x = x + K @ (np.array([[z]]) - H @ x.reshape(-1,1)).flatten()
                        P = (np.eye(2) - K @ H) @ P
                    x_pred = F @ x
                    return float(x_pred[0])

                # ── B2: Holt-Winters Double Exponential Smoothing ─────────
                def model_holt_winters(prices, alpha=0.3, beta=0.1):
                    """
                    Double exponential smoothing — captures level + trend.
                    """
                    l = prices[0]
                    b = prices[1] - prices[0]
                    for p in prices[1:]:
                        l_prev, b_prev = l, b
                        l = alpha * p + (1 - alpha) * (l_prev + b_prev)
                        b = beta * (l - l_prev) + (1 - beta) * b_prev
                    return l + b     # one-step forecast

                # ── B3: Fourier Cycle Decomposition ──────────────────────
                def model_fourier(prices, n_harmonics=5, window=60):
                    """
                    Fits dominant Fourier cycles on the last `window` bars,
                    extrapolates one bar forward.
                    """
                    seg = prices[-window:] if len(prices) >= window else prices
                    n   = len(seg)
                    t   = np.arange(n)
                    t_next = n          # next bar index

                    # detrend
                    sl, ic, _, _, _ = linregress(t, seg)
                    detrended = seg - (sl * t + ic)

                    # top N frequency components
                    fft_vals = np.fft.rfft(detrended)
                    freqs    = np.fft.rfftfreq(n)
                    power    = np.abs(fft_vals)
                    # Exclude DC (≈0 after detrending) and the 2-bar Nyquist bin explicitly.
                    # Slicing [1:] off the power ranking dropped the *strongest* cycle instead.
                    power[0] = 0.0
                    if n % 2 == 0:
                        power[-1] = 0.0
                    top_idx  = np.argsort(power)[::-1][:n_harmonics]

                    recon = 0.0
                    for idx in top_idx:
                        amp   = 2.0 * np.abs(fft_vals[idx]) / n
                        phase = np.angle(fft_vals[idx])
                        recon += amp * np.cos(2 * np.pi * freqs[idx] * t_next + phase)

                    trend_next = sl * t_next + ic
                    return float(trend_next + recon)

                # ── B4: Pattern Recognition (candlestick + range) ─────────
                def model_pattern(prices, highs, lows, n=5):
                    """
                    Scores the last 5 bars for classic reversal/continuation
                    patterns and projects a % move from the average range.
                    """
                    seg_c = prices[-n:]
                    seg_h = highs[-n:]
                    seg_l = lows[-n:]
                    avg_range = np.mean(seg_h - seg_l) + 1e-9
                    score = 0.0

                    # Hammer / Shooting Star
                    body   = abs(seg_c[-1] - seg_c[-2])
                    upper  = seg_h[-1] - max(seg_c[-1], seg_c[-2])
                    lower  = min(seg_c[-1], seg_c[-2]) - seg_l[-1]
                    if lower > 2 * body and seg_c[-1] > seg_c[-2]: score += 0.6   # hammer → bullish
                    if upper > 2 * body and seg_c[-1] < seg_c[-2]: score -= 0.6   # shooting star → bearish

                    # Engulfing
                    if (seg_c[-1] > seg_c[-2] and
                        seg_c[-1] > seg_c[-2] + avg_range * 0.5): score += 0.4
                    if (seg_c[-1] < seg_c[-2] and
                        seg_c[-2] - seg_c[-1] > avg_range * 0.5): score -= 0.4

                    # Three-bar momentum
                    if seg_c[-1] > seg_c[-2] > seg_c[-3]: score += 0.3
                    if seg_c[-1] < seg_c[-2] < seg_c[-3]: score -= 0.3

                    # Doji (indecision)
                    if body < avg_range * 0.1: score *= 0.5

                    return prices[-1] + score * avg_range * 0.5

                # ── B5: Volatility-Regime Adaptive Model ──────────────────
                def model_vol_regime(prices, n_short=5, n_long=20):
                    """
                    Detects low / high volatility regime.
                    - Low vol  → trend-following (extrapolate momentum)
                    - High vol → mean-reversion (pull harder to mean)
                    """
                    ret_short = np.diff(prices[-n_short:]) / prices[-n_short:-1]
                    ret_long  = np.diff(prices[-n_long:])  / prices[-n_long:-1]
                    vol_short = np.std(ret_short) + 1e-9
                    vol_long  = np.std(ret_long)  + 1e-9
                    ratio     = vol_short / vol_long          # >1 → high vol regime

                    mu_long   = np.mean(prices[-n_long:])
                    mom_ret   = np.mean(ret_short[-3:])

                    if ratio < 0.8:      # low-vol: trend following
                        return prices[-1] * (1 + mom_ret * 0.7)
                    elif ratio > 1.3:    # high-vol: mean reversion
                        z    = (prices[-1] - mu_long) / (vol_long * mu_long + 1e-9)
                        pull = -z * vol_long * prices[-1] * 0.25
                        return prices[-1] + pull
                    else:                # mixed: blend
                        trend = prices[-1] * (1 + mom_ret * 0.4)
                        rev   = prices[-1] - (prices[-1] - mu_long) * 0.1
                        return 0.5 * trend + 0.5 * rev

                # ── B6: Support / Resistance Magnet ───────────────────────
                def model_sr_magnet(prices, highs, lows, n=20):
                    """
                    Finds recent swing highs/lows as S/R levels.
                    Predicts price gravitates toward nearest level.
                    """
                    seg_h = highs[-n:]
                    seg_l = lows[-n:]

                    try:
                        peak_idx = argrelextrema(seg_h, np.greater, order=3)[0]
                        trou_idx = argrelextrema(seg_l, np.less,    order=3)[0]
                    except:
                        return prices[-1]

                    levels = []
                    if len(peak_idx) > 0: levels += list(seg_h[peak_idx])
                    if len(trou_idx) > 0: levels += list(seg_l[trou_idx])
                    if not levels: return prices[-1]

                    cur = prices[-1]
                    nearest = min(levels, key=lambda lvl: abs(lvl - cur))
                    dist    = nearest - cur
                    pull    = dist * 0.20    # 20% gravitation toward nearest S/R
                    return cur + pull

                # ── B7: RSI-Divergence Predictive Model ───────────────────
                def model_rsi_divergence(prices, n=14, lookback=5):
                    """
                    Detects bullish/bearish RSI divergence over last `lookback`
                    bars and applies a proportional price adjustment.
                    """
                    def _rsi(p, period=14):
                        delta = np.diff(p)
                        gain  = np.where(delta > 0, delta, 0.0)
                        loss  = np.where(delta < 0, -delta, 0.0)
                        avg_g = np.convolve(gain, np.ones(period)/period, mode='valid')
                        avg_l = np.convolve(loss, np.ones(period)/period, mode='valid')
                        rs    = avg_g / (avg_l + 1e-9)
                        return 100 - 100 / (1 + rs)

                    if len(prices) < n + lookback + 5:
                        return prices[-1]

                    rsi_vals = _rsi(prices, n)
                    price_window = prices[-(lookback+1):]
                    rsi_window   = rsi_vals[-(lookback+1):]

                    price_dir = price_window[-1] - price_window[0]
                    rsi_dir   = rsi_window[-1]   - rsi_window[0]

                    atr_est = np.mean(np.abs(np.diff(prices[-20:])))
                    bias    = 0.0

                    # Bullish divergence: price down, RSI up → reversal up
                    if price_dir < 0 and rsi_dir > 2:
                        bias = +atr_est * 0.4
                    # Bearish divergence: price up, RSI down → reversal down
                    elif price_dir > 0 and rsi_dir < -2:
                        bias = -atr_est * 0.4
                    # Confirm continuation
                    elif price_dir > 0 and rsi_dir > 0:
                        bias = +atr_est * 0.15
                    elif price_dir < 0 and rsi_dir < 0:
                        bias = -atr_est * 0.15

                    return prices[-1] + bias

                # ── B8: GARCH-Inspired Volatility-Adjusted Forecast ───────
                def model_garch_inspired(prices, p=1, q=1, n=50):
                    """
                    Simplified GARCH(1,1)-style variance forecast.
                    Uses conditional variance to scale the momentum signal:
                    higher predicted vol → shrink the forecast toward mean.
                    """
                    rets = np.diff(prices[-n:]) / prices[-n:-1]
                    omega = 1e-6
                    alpha = 0.10
                    beta  = 0.85
                    var_t = np.var(rets)
                    for r in rets:
                        var_t = omega + alpha * r**2 + beta * var_t
                    pred_vol = np.sqrt(var_t)   # predicted 1-day vol

                    # Momentum signal
                    recent_ret = np.mean(rets[-5:])
                    # Scale momentum by inverse of predicted vol
                    # (high vol → less aggressive bet)
                    scaling = np.clip(0.005 / (pred_vol + 1e-9), 0.1, 1.5)
                    return prices[-1] * (1 + recent_ret * scaling)

                # ════════════════════════════════════════════════════════
                # BLOCK C — WALK-FORWARD WEIGHTING (shared utility)
                # ════════════════════════════════════════════════════════

                def walk_mae(fn, prices, *extra, test_days=10, **kw):
                    errors = []
                    for i in range(test_days, 0, -1):
                        train = prices[:-(i)]
                        if len(train) < 30: continue
                        ex_sl = [e[:-(i)] for e in extra]
                        try:
                            pred   = fn(train, *ex_sl, **kw)
                            actual = prices[-(i)]
                            errors.append(abs(pred - actual))
                        except:
                            errors.append(np.nan)
                    errs = [e for e in errors if not np.isnan(e)]
                    return np.mean(errs) if errs else float(prices[-1] * 0.02)

                # ════════════════════════════════════════════════════════
                # BLOCK D — RUN ALL 13 MODELS
                # ════════════════════════════════════════════════════════

                model_specs = [
                    ("Lin. Regression",    lambda p: model_linreg(p)),
                    ("Momentum Decay",     lambda p: model_momentum(p)),
                    ("AR(5)",              lambda p: model_ar5(p)),
                    ("VWAP Projection",    lambda p: model_vwap_proj(p, vol_np[:len(p)], high_np[:len(p)], low_np[:len(p)])),
                    ("Mean Reversion",     lambda p: model_mean_rev(p)),
                    ("Kalman Filter",      lambda p: model_kalman(p)),
                    ("Holt-Winters",       lambda p: model_holt_winters(p)),
                    ("Fourier Cycles",     lambda p: model_fourier(p)),
                    ("Pattern Recogn.",    lambda p: model_pattern(p, high_np[:len(p)], low_np[:len(p)])),
                    ("Vol Regime",         lambda p: model_vol_regime(p)),
                    ("S/R Magnet",         lambda p: model_sr_magnet(p, high_np[:len(p)], low_np[:len(p)])),
                    ("RSI Divergence",     lambda p: model_rsi_divergence(p)),
                    ("GARCH-Inspired",     lambda p: model_garch_inspired(p)),
                ]

                print("\n  Computing models & walk-forward MAE weights...")
                all_preds = []
                all_maes  = []
                all_names = []

                for name, fn in model_specs:
                    try:
                        pred = fn(close_np)
                        mae  = walk_mae(fn, close_np, test_days=10)
                        all_preds.append(float(pred))
                        all_maes.append(float(mae))
                        all_names.append(name)
                    except Exception as ex:
                        print(f"    ⚠️  {name} skipped: {ex}")

                all_preds = np.array(all_preds)
                all_maes  = np.array(all_maes)

                # ── Trim outlier predictions (beyond 3× ATR from median) ──
                atr_vals = pd.concat([
                    pd.Series(high_np) - pd.Series(low_np),
                    (pd.Series(high_np) - pd.Series(close_np).shift()).abs(),
                    (pd.Series(low_np)  - pd.Series(close_np).shift()).abs()
                ], axis=1).max(axis=1)
                avg_atr = float(atr_vals.rolling(14).mean().iloc[-1])

                median_pred = np.median(all_preds)
                valid_mask  = np.abs(all_preds - median_pred) < 3 * avg_atr
                if valid_mask.sum() < 3:
                    valid_mask = np.ones(len(all_preds), dtype=bool)

                preds_v = all_preds[valid_mask]
                maes_v  = all_maes[valid_mask]
                names_v = [all_names[i] for i in range(len(all_names)) if valid_mask[i]]

                # Inverse-MAE weighting
                inv_w  = 1.0 / (maes_v + 1e-9)
                weights = inv_w / inv_w.sum()

                ensemble_pred = float(np.dot(weights, preds_v))

                # ── Confidence interval via weighted bootstrap ─────────────
                np.random.seed(42)
                boot_preds = []
                for _ in range(2000):
                    idx   = np.random.choice(len(preds_v), len(preds_v), replace=True, p=weights)
                    boot_preds.append(np.mean(preds_v[idx]))
                # Bootstrap spread = how much the models disagree (feeds the confidence score)
                model_band_low  = float(np.percentile(boot_preds, 10))
                model_band_high = float(np.percentile(boot_preds, 90))
                model_std = float(np.std(boot_preds))

                # ── 80% prediction interval for tomorrow's close ───────────
                # Uses RiskMetrics EWMA volatility (λ=0.94) of daily log returns, so the
                # band reflects how far the price can actually move, not model disagreement.
                log_r_pi  = np.diff(np.log(close_np))
                ewma_w    = 0.94 ** np.arange(len(log_r_pi))[::-1]
                sigma_1d  = float(np.sqrt(np.sum(ewma_w * log_r_pi ** 2) / ewma_w.sum()))
                ci_low    = float(ensemble_pred * np.exp(-1.2816 * sigma_1d))
                ci_high   = float(ensemble_pred * np.exp(+1.2816 * sigma_1d))

                # ── ATR-based predicted range ──────────────────────────────
                pred_low_atr  = ensemble_pred - avg_atr * 0.6
                pred_high_atr = ensemble_pred + avg_atr * 0.6

                chg      = ensemble_pred - close_np[-1]
                chg_pct  = chg / close_np[-1] * 100
                dir_sym  = "UP ▲" if chg > 0 else "DOWN ▼"
                sym      = "₹" if ".NS" in ticker else "$"

             # ── Historical prediction accuracy (last 1 year) ────────────
                BACKTEST_DAYS = min(252, len(close_np) - 40)  # cap so there's still enough
                if backtest_days is not None:
                    BACKTEST_DAYS = max(10, min(int(backtest_days), BACKTEST_DAYS))
                                                                # training data (models need 30+ bars)

                print(f"\n  Running {BACKTEST_DAYS}-day walk-forward backtest (this may take a bit)...")

                ensemble_errors = []
                # Each model's weight comes from its errors on *earlier* backtest days only.
                # (Previously the weight used the error on the very price being predicted —
                # look-ahead bias that made the reported accuracy look better than it is.)
                past_errs = {name: [] for name, _ in model_specs}
                for i in range(BACKTEST_DAYS, 0, -1):
                    try:
                        actual = close_np[-(i)]
                        sub_preds, sub_maes, sub_names = [], [], []
                        for name, fn in model_specs:
                            try:
                                sub_p = fn(close_np[:-(i)])
                                if abs(sub_p - close_np[-(i+1)]) < 3 * avg_atr:
                                    track = past_errs[name][-10:]
                                    sub_preds.append(sub_p)
                                    sub_maes.append(np.mean(track) if track else np.nan)
                                    sub_names.append(name)
                            except: pass
                        if sub_preds:
                            maes_arr = np.array(sub_maes, dtype=float)
                            # no track record yet → median MAE (equal weights on the first day)
                            fill     = np.nanmedian(maes_arr) if not np.all(np.isnan(maes_arr)) else 1.0
                            maes_arr = np.where(np.isnan(maes_arr), fill, maes_arr)
                            sub_inv = 1.0 / (maes_arr + 1e-9)
                            sub_w   = sub_inv / sub_inv.sum()
                            sub_ens = float(np.dot(sub_w, sub_preds))
                            err_pct = abs(sub_ens - actual) / actual * 100
                            ensemble_errors.append(err_pct)
                            # only now, after the prediction is made, record each model's error
                            for name, p in zip(sub_names, sub_preds):
                                past_errs[name].append(abs(p - actual))
                    except: pass

                    # progress ping every 50 days so you know it's alive
                    if i % 50 == 0:
                        print(f"    ...{BACKTEST_DAYS - i}/{BACKTEST_DAYS} days processed")

                avg_hist_err = np.mean(ensemble_errors) if ensemble_errors else np.nan
                accuracy_pct = max(0, 100 - avg_hist_err) if not np.isnan(avg_hist_err) else np.nan
                accuracy_std = np.std(ensemble_errors) if ensemble_errors else np.nan

                print(f"  ✅ Backtest complete: {len(ensemble_errors)} valid days  |  "
                      f"Avg error: {avg_hist_err:.2f}%  |  Accuracy: {accuracy_pct:.1f}%")

                # ════════════════════════════════════════════════════════
                # BLOCK E — PRINT RESULTS
                # ════════════════════════════════════════════════════════

                print(f"\n  ╔══════════════════════════════════════════════════════                         ╗")
                print(f"  ║  ENSEMBLE PREDICTION  ({len(names_v)} models)                                   ║")
                print(f"  ╠══════════════════════════════════════════════════════                           ╣")
                print(f"  ║  Predicted Close    : {sym}{ensemble_pred:<10.2f}                               ║")
                print(f"  ║  Expected Move      : {dir_sym} {abs(chg):.2f} ({chg_pct:+.2f}%)                ║")
                print(f"  ║  80% Prediction Band: {sym}{ci_low:.2f}  –  {sym}{ci_high:.2f}                  ║")
                print(f"  ║  ATR-Range (±0.6×)  : {sym}{pred_low_atr:.2f}  –  {sym}{pred_high_atr:.2f}      ║")
                print(f"  ║  Model Uncertainty  : ±{model_std:.2f}                                          ║")
                if not np.isnan(accuracy_pct):
                    print(f"  ║  Backtest Accuracy  : {accuracy_pct:.1f}% (last 1 year avg)                ║")
                print(f"  ╚══════════════════════════════════════════════════════                           ╝")

                print(f"\n  {'Model':<20} {'Prediction':>12}  {'MAE':>8}  {'Weight':>7}  Contribution")
                print(f"  {'-'*68}")
                for name, pred, mae, wt in sorted(
                        zip(names_v, preds_v, maes_v, weights), key=lambda x: -x[3]):
                    bar   = "█" * max(1, int(wt * 50))
                    arrow = "▲" if pred > close_np[-1] else "▼"
                    print(f"  {name:<20} {sym}{pred:>10.2f} {arrow}  {mae:>7.2f}  {wt:>6.2%}  {bar}")

                ensemble_models_table = [
                    {
                        "name": name,
                        "prediction": float(pred),
                        "mae": float(mae),
                        "weight": float(wt),
                        "direction": "up" if pred > close_np[-1] else "down",
                    }
                    for name, pred, mae, wt in sorted(
                        zip(names_v, preds_v, maes_v, weights), key=lambda x: -x[3])
                ]

                # ── Model agreement ────────────────────────────────────────
                up_models   = [(n, p) for n, p in zip(names_v, preds_v) if p > close_np[-1]]
                down_models = [(n, p) for n, p in zip(names_v, preds_v) if p <= close_np[-1]]
                print(f"\n  Agreement  : {len(up_models)} UP  vs  {len(down_models)} DOWN  (of {len(names_v)} models)")

                # Weighted agreement score
                up_weight   = sum(w for (n,p), w in zip(zip(names_v, preds_v), weights) if p > close_np[-1])
                down_weight = 1.0 - up_weight
                print(f"  Weighted   : {up_weight*100:.1f}% bullish weight  vs  {down_weight*100:.1f}% bearish weight")

                # ── Composite score blending technicals + models ───────────
                # Net buy/sell balance mapped to 0–1: all-buy → 1, all-sell → 0, and
                # neutral signals pull toward 0.5 instead of counting as bearish.
                tech_bull_pct = 0.5 + (buy_count - sell_count) / (2 * total) if total else 0.5
                model_bull    = up_weight
                composite     = (tech_bull_pct * 0.45) + (model_bull * 0.55)
                comp_score    = int(round(composite * 100))

                grade = ("A — Very High Conviction BULL" if comp_score >= 78 else
                         "B — High Conviction BULL"      if comp_score >= 63 else
                         "C — Mild BULL lean"            if comp_score >= 53 else
                         "D — Neutral / Uncertain"       if comp_score >= 45 else
                         "E — Mild BEAR lean"            if comp_score >= 35 else
                         "F — High Conviction BEAR"      if comp_score >= 22 else
                         "G — Very High Conviction BEAR")

                # Composite bar
                filled = int(comp_score / 5)
                bar_c  = "█" * filled + "░" * (20 - filled)
                print(f"\n  Composite Score : [{bar_c}]  {comp_score}/100")
                print(f"  Grade           : {grade}")

                # ── Key price levels for tomorrow ──────────────────────────
                print(f"\n  Key levels for tomorrow:")
                print(f"    Strong Resistance : {sym}{max(r1, r2):.2f}")
                print(f"    Light Resistance  : {sym}{min(r1, r2):.2f}")
                print(f"    Predicted Target  : {sym}{ensemble_pred:.2f}  ← Ensemble")
                print(f"    Light Support     : {sym}{max(s1, s2):.2f}")
                print(f"    Strong Support    : {sym}{min(s1, s2):.2f}")
                if not np.isnan(avg_atr):
                    print(f"    Stop-Loss Hint    : {sym}{close_np[-1] - 1.5 * avg_atr:.2f}  (1.5× ATR below close)")


            except Exception as e:
                print(f"   Prediction error: {e}")
                import traceback; traceback.print_exc()

                # =========================
            # STEP 13C: FINALIZED PRICE TARGET
            # =========================

            print(f"\n🎯  FINALIZED PRICE TARGET")
            print(D2)

            try:
                sym = "₹" if (".NS" in ticker or ".BO" in ticker) else "$"
                cur_price = close_np[-1]

                # ── Confidence score (0-100) built from 3 factors ─────────
                # 1. How tight is the confidence band vs price (tighter = more confident)
                band_width_pct = (model_band_high - model_band_low) / cur_price * 100
                band_score = max(0, 100 - band_width_pct * 15)   # tighter band -> higher score

                # 2. How much do models agree on direction
                agreement_score = max(up_weight, 1 - up_weight) * 100   # 50%=split, 100%=unanimous

                # 3. Historical backtest accuracy (if available)
                accuracy_score = accuracy_pct if not np.isnan(accuracy_pct) else 50

                confidence = (band_score * 0.35) + (agreement_score * 0.35) + (accuracy_score * 0.30)
                confidence = float(np.clip(confidence, 0, 100))

                # ── Final price = ensemble prediction, nudged toward the ──
                # ── side the composite score favors, then clipped to      ──
                # ── the 80% confidence band so it never overshoots it     ──
                bias_pull = (comp_score - 50) / 50 * (model_std * 0.3)   # small nudge from composite conviction
                final_price = ensemble_pred + bias_pull
                final_price = float(np.clip(final_price, ci_low, ci_high))

                final_chg     = final_price - cur_price
                final_chg_pct = final_chg / cur_price * 100
                direction     = "UP ▲" if final_chg > 0 else "DOWN ▼" if final_chg < 0 else "FLAT ─"

                if confidence >= 75:   conf_label = "HIGH confidence ✅"
                elif confidence >= 55: conf_label = "MODERATE confidence 🟡"
                else:                  conf_label = "LOW confidence ⚠️"

                # ── Print ───────────────────────────────────────────────
                SEP2 = "─" * 60
                print(f"\n  ┌{SEP2}┐")
                print(f"  │  FINAL PRICE TARGET FOR TOMORROW")
                print(f"  ├{SEP2}┤")
                print(f"  │  Current Price     : {sym}{cur_price:.2f}")
                print(f"  │  Final Target      : {sym}{final_price:.2f}")
                print(f"  │  Expected Move     : {direction}  {sym}{abs(final_chg):.2f}  ({final_chg_pct:+.2f}%)")
                print(f"  │  Confidence        : {confidence:.0f}/100  → {conf_label}")
                print(f"  │  Valid Range       : {sym}{ci_low:.2f}  –  {sym}{ci_high:.2f}  (80% band)")
                print(f"  │  Composite Grade   : {grade}")
                print(f"  └{SEP2}┘")

                print(f"\n  How this was derived:")
                print(f"    • Ensemble of {len(names_v)} models weighted by inverse walk-forward MAE  →  {sym}{ensemble_pred:.2f}")
                print(f"    • Nudged by composite technical+model score ({comp_score}/100)")
                print(f"    • Clipped to stay within the 80% EWMA-volatility prediction band")
                print(f"    • Confidence blends: band tightness, model agreement ({agreement_score:.0f}%), "
                      f"backtest accuracy ({accuracy_score:.0f}%)")

                if confidence < 55:
                    print(f"\n  ⚠️  Note: Confidence is low — models disagree or historical accuracy is weak.")
                    print(f"     Treat {sym}{final_price:.2f} as a rough directional guide, not a precise target.")

            except Exception as e:
                print(f"   Final target error: {e}")
                import traceback; traceback.print_exc()


            print(f"\n RECENT NEWS (Last 7 Days)")
            print(D2)
            if news_articles:
                for i, a in enumerate(news_articles[:6], 1):
                    pub  = a.get('publishedAt','')[:10]
                    desc = (a.get('description') or '')[:120]
                    print(f"\n  {i}. [{pub}] {a['title']}")
                    print(f"     Source : {a['source']['name']}")
                    if desc: print(f"     {desc}{'...' if len(a.get('description',''))>120 else ''}")
            else:
                print("  No news.") # NewsAPI key (https://newsapi.org) at NEWS_API_KEY above.

                # =========================
            # STEP 14: PRICE CHART WITH INDICATORS
            # =========================

            # =========================
            # STEP 14: CHART DATA (for frontend rendering — no matplotlib needed)
            # =========================
            try:
                plot_df = df.tail(180).copy()
                chart_cols = ['Open', 'High', 'Low', 'Close', 'Volume', 'RSI', 'MACD', 'MACD_sig',
                              'MACD_hist', 'BB_upper', 'BB_mid', 'BB_lower', 'SMA_20', 'SMA_50',
                              'SMA_200', 'EMA_9', 'EMA_21']
                chart_cols = [col for col in chart_cols if col in plot_df.columns]
                chart_data = []
                for idx, row in plot_df.iterrows():
                    rec = {"date": idx.strftime("%Y-%m-%d")}
                    for col in chart_cols:
                        val = row[col]
                        try:
                            fval = float(val)
                            rec[col] = None if (fval != fval) else round(fval, 4)
                        except Exception:
                            rec[col] = None
                    chart_data.append(rec)
            except Exception as e:
                chart_data = []
                print(f"⚠️  Chart data: {e}")

            # =========================
            # STEP 15: BUILD JSON-SAFE RESULT PAYLOAD
            # =========================
            import numpy as _np


            def _is_jsonable(v, _depth=0):
                if _depth > 3:
                    return False
                if v is None or isinstance(v, (str, bool)):
                    return True
                if isinstance(v, (int, float, _np.integer, _np.floating)):
                    return True
                if isinstance(v, _np.ndarray):
                    return v.size < 1000
                if isinstance(v, (list, tuple)):
                    return len(v) < 1000 and all(_is_jsonable(x, _depth + 1) for x in v)
                if isinstance(v, dict):
                    return len(v) < 1000 and all(
                        isinstance(k, str) and _is_jsonable(x, _depth + 1) for k, x in v.items()
                    )
                return False


            def _clean(v):
                if isinstance(v, _np.integer):
                    return int(v)
                if isinstance(v, (_np.floating, float)):
                    f = float(v)
                    return None if f != f else f
                if isinstance(v, _np.ndarray):
                    return [_clean(x) for x in v.tolist()]
                if isinstance(v, (list, tuple)):
                    return [_clean(x) for x in v]
                if isinstance(v, dict):
                    return {k: _clean(x) for k, x in v.items()}
                return v


            # Objects we never want to leak into the JSON payload (dataframes, modules, functions, etc.)
            _EXCLUDE_NAMES = {
                "df", "bm_df", "t10", "t3m", "rf_df", "stock", "info", "plot_df", "latest",
                "c", "h", "l", "v", "tp", "obv", "chain", "calls", "puts", "atm_c", "atm_p",
                "resp", "newsapi", "hist", "boot_preds", "model_specs", "atr_vals",
            }

            data = {}
            for _name, _val in list(locals().items()):
                if _name.startswith("_"):
                    continue
                if _name in _EXCLUDE_NAMES:
                    continue
                if _name in ("ticker_input", "news_api_key", "data"):
                    continue
                if callable(_val):
                    continue
                try:
                    import types
                    if isinstance(_val, types.ModuleType):
                        continue
                except Exception:
                    pass
                try:
                    if _is_jsonable(_val):
                        data[_name] = _clean(_val)
                except Exception:
                    pass

            # A few explicit, nicer-named aliases the frontend can rely on without guessing
            data["chart_data"] = chart_data
            data["signals_structured"] = locals().get("signals_structured", [])
            data["ensemble_models_table"] = locals().get("ensemble_models_table", [])
            data["company"] = {
                "name": info.get("longName", "N/A"),
                "sector": info.get("sector", "N/A"),
                "industry": info.get("industry", "N/A"),
                "country": info.get("country", "N/A"),
                "exchange": info.get("exchange", "N/A"),
                "website": info.get("website", "N/A"),
            }
            data["fundamentals_source"] = {**info_meta, "note": _fund_note}
            data["fundamentals"] = {
                "market_cap": info.get("marketCap"),
                "market_cap_fmt": fmt_large(info.get("marketCap", 0)),
                "pe_ttm": info.get("trailingPE"),
                "forward_pe": info.get("forwardPE"),
                "peg_ratio": info.get("pegRatio"),
                "pb_ratio": info.get("priceToBook"),
                "eps_ttm": info.get("trailingEps"),
                "revenue_growth": info.get("revenueGrowth"),
                "profit_margin": info.get("profitMargins"),
                "roe": info.get("returnOnEquity"),
                "dividend_yield": info.get("dividendYield"),
                "debt_to_equity": info.get("debtToEquity"),
                "analyst_rating": (info.get("recommendationKey") or "N/A").upper(),
            }
            data["price_summary"] = {
                "current_price": _clean(close),
                "prev_close": _clean(prev_close) if "prev_close" in locals() else None,
                "day_change_pct": _clean(day_chg) if "day_chg" in locals() else None,
                "week52_high": info.get("fiftyTwoWeekHigh"),
                "week52_low": info.get("fiftyTwoWeekLow"),
                "avg_volume": info.get("averageVolume"),
            }
            data["signals_structured"] = signals_structured
            data["category_tally"] = category_tally
            data["technicals_ext"] = _clean({
                "atr": atr_now, "atr_pct": atr_pct,
                "adx": adx, "plus_di": plus_di, "minus_di": minus_di,
                "ichimoku": {
                    "tenkan": ich_tenkan_v, "kijun": ich_kijun_v,
                    "cloud_top": ich_cloud_top, "cloud_bottom": ich_cloud_bottom,
                    "future_cloud_bullish": ich_future_bull,
                },
                "williams_r": willr, "stoch_rsi": stoch_rsi, "ultimate_osc": ult_osc,
                "roc": roc, "trix": trix, "trix_signal": trix_sig,
                "cmf": cmf, "vwap_20": vwap_20, "rvol": rvol,
                "keltner_upper": kc_upper, "keltner_lower": kc_lower, "squeeze_on": squeeze_on,
                "bb_pct_b": bb_pctb, "bb_width": bb_width, "bb_width_rank": bb_width_rank,
                "donchian_high": don_high, "donchian_low": don_low,
                "hv_20": hv_20, "hv_252": hv_252,
                "returns": {"1m": ret_1m, "3m": ret_3m, "6m": ret_6m, "12m": ret_12m, "12_1m": mom_12_1},
                "pivots": {
                    "classic": {"r2": r2, "r1": r1, "pivot": pivot, "s1": s1, "s2": s2},
                    "camarilla": {"r4": cam_r4, "r3": cam_r3, "s3": cam_s3, "s4": cam_s4},
                    "fibonacci": {"r2": fibp_r2, "r1": fibp_r1, "s1": fibp_s1, "s2": fibp_s2},
                },
                "fib_retracement": {
                    "high": fib_high, "low": fib_low, "uptrend": bool(fib_uptrend),
                    "levels": fib_levels,
                    "nearest": fib_nearest,
                },
            })
            data["valuation"] = _clean({
                "price": price_now,
                "currency": px_ccy,
                "financial_currency": fin_ccy,
                "is_financial": is_financial,
                "models": valuation_models,
                "fair_value": fair_value,
                "fair_value_low": fair_value_low,
                "fair_value_high": fair_value_high,
                "upside_pct": fv_upside,
                "margin_of_safety": margin_safety,
                "verdict": valuation_verdict,
                "score": val_score,
                "signals": valuation_signals,
                "signal_counts": {"buy": val_buy, "sell": val_sell, "neutral": val_neutral},
                "assumptions": {
                    "risk_free": rf_val, "beta": beta_val, "equity_risk_premium": erp_val,
                    "cost_of_equity": ke_val, "cost_of_debt_pre_tax": kd_pre, "tax_rate": tax_rate,
                    "debt_weight": d_weight, "wacc": wacc_val,
                    "growth_estimate": g_est, "growth_inputs": g_inputs, "terminal_growth": g_term,
                },
                "dcf": {
                    "value": dcf_value, "fcff_base": fcff_base, "terminal_value_share": dcf_tv_share,
                    "implied_growth": implied_growth, "sensitivity": dcf_sensitivity,
                },
                "analyst": {
                    "target_mean": analyst_target, "target_low": analyst_low,
                    "target_high": analyst_high, "count": analyst_count, "upside_pct": analyst_upside,
                },
                "multiples": {
                    "pe_ttm": pe_ttm_v, "pe_fwd": pe_fwd_v, "pb": pb_v, "ps": ps_v, "peg": peg_v,
                    "ev_ebitda": ev_ebitda_v, "ev_sales": ev_sales_v,
                    "sector": val_sector or "N/A",
                    "sector_pe": sec_pe, "sector_ev_ebitda": sec_ev_ebitda, "sector_pb": sec_pb,
                },
            })
            data["quality"] = _clean({
                "earnings_yield": earnings_yield, "fcf_yield": fcf_yield,
                "bond_yield": bond_yield_pct, "yield_gap": yield_gap,
                "roic": roic_val, "roic_spread": roic_spread, "interest_coverage": int_coverage,
                "current_ratio": first_valid(info.get("currentRatio")),
                "quick_ratio": first_valid(info.get("quickRatio")),
                "gross_margin": first_valid(info.get("grossMargins")),
                "operating_margin": first_valid(info.get("operatingMargins")),
                "roa": first_valid(info.get("returnOnAssets")),
                "roe": roe_val,
                "piotroski_score": piotroski_score, "piotroski_tested": piotroski_tested,
                "piotroski_scaled": piotroski_scaled, "piotroski_tests": piotroski_tests,
                "altman_z": altman_z, "altman_zone": altman_zone,
                "quality_score": quality_score,
            })
            data["fundamentals"]["dividend_yield"] = div_yield

            print(f"\n{D1}")
            print("  END OF REPORT")
            print(D1)

        return {"report_text": _stdout_buffer.getvalue(), "data": data, "error": None}
    except Exception as _fatal_err:
        import traceback
        return {
            "report_text": _stdout_buffer.getvalue() + f"\n\nFATAL ERROR: {_fatal_err}\n" + traceback.format_exc(),
            "data": {},
            "error": str(_fatal_err),
        }

"use client";

import { useState } from "react";
import { Panel, Stat } from "./components/Panel";
import { RangeGauge, ScoreBar, SplitBar } from "./components/Gauge";
import { GroupedSignals } from "./components/SignalBadge";
import { PriceChart } from "./components/PriceChart";
import { QualityPanel, ValuationPanel } from "./components/ValuationPanel";
import { ExtendedTechnicalsPanel, LevelsPanel } from "./components/TechnicalsPanel";
import { fmt, fracPct, isNum, pct, tone } from "./format";
import type { AnalyzeResponse, AnalysisData } from "./types";

const API_URL = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";

export default function Home() {
  const [ticker, setTicker] = useState("");
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState<AnalyzeResponse | null>(null);
  const [showRaw, setShowRaw] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  async function runAnalysis(sym: string) {
    if (!sym.trim()) return;
    setLoading(true);
    setErrorMsg(null);
    setResult(null);
    try {
      const res = await fetch(
        `${API_URL}/api/analyze?ticker=${encodeURIComponent(sym.trim().toUpperCase())}&backtest_days=60`
      );
      if (!res.ok) {
        const body = await res.json().catch(() => ({}));
        throw new Error(body.detail || `Request failed (${res.status})`);
      }
      const json: AnalyzeResponse = await res.json();
      if (json.error) {
        setErrorMsg(json.error);
      }
      setResult(json);
    } catch (e: any) {
      setErrorMsg(e.message || "Something went wrong reaching the analysis API.");
    } finally {
      setLoading(false);
    }
  }

  const d: AnalysisData | undefined = result?.data;

  return (
    <main className="min-h-screen pb-20">
      {/* ── Header / command bar ───────────────────────────── */}
      <header className="border-b border-line bg-panel/60 backdrop-blur sticky top-0 z-10">
        <div className="max-w-6xl mx-auto px-4 py-4">
          <div className="flex items-center gap-3 mb-1">
            <span className="w-2 h-2 rounded-full bg-bull shadow-[0_0_8px_rgba(61,220,138,0.8)]" />
            <h1 className="font-mono text-sm tracking-widest text-ink uppercase">
              Signal Desk
            </h1>
            <span className="text-faint text-xs">/ stock analysis terminal</span>
          </div>
          <form
            onSubmit={(e) => {
              e.preventDefault();
              runAnalysis(ticker);
            }}
            className="flex gap-2 mt-3"
          >
            <div className="flex-1 flex items-center bg-panel2 border border-line rounded-md px-3 focus-within:border-amber transition-colors">
              <span className="text-amber font-mono text-sm mr-2">$</span>
              <input
                value={ticker}
                onChange={(e) => setTicker(e.target.value)}
                placeholder="Enter ticker — TCS.NS, RELIANCE.NS, AAPL…"
                className="flex-1 bg-transparent py-2.5 text-sm font-mono text-ink placeholder:text-faint outline-none"
                autoFocus
              />
            </div>
            <button
              type="submit"
              disabled={loading}
              className="px-5 py-2.5 rounded-md bg-amber text-base font-mono text-sm font-medium tracking-wide hover:brightness-110 disabled:opacity-50 disabled:cursor-not-allowed transition"
            >
              {loading ? "Analysing…" : "Analyse"}
            </button>
          </form>
        </div>
      </header>

      <div className="max-w-6xl mx-auto px-4">
        {/* ── Empty state ───────────────────────────────────── */}
        {!result && !loading && !errorMsg && (
          <div className="py-24 text-center text-muted">
            <p className="font-mono text-sm">Enter a ticker above to run the full analysis.</p>
            <p className="text-xs text-faint mt-2">
              Technicals · Valuation (DCF, Graham, DDM, RI…) · Quality scores · Macro · Risk Greeks · 13-model ensemble
            </p>
          </div>
        )}

        {loading && (
          <div className="py-24 text-center">
            <div className="inline-block w-6 h-6 border-2 border-amber border-t-transparent rounded-full animate-spin mb-3" />
            <p className="font-mono text-xs text-muted">
              Fetching data, computing indicators, running ensemble backtest…
            </p>
          </div>
        )}

        {errorMsg && !loading && (
          <div className="mt-6 bg-bear/10 border border-bear/30 rounded-lg px-4 py-3 text-sm text-bear font-mono">
            ⚠ {errorMsg}
          </div>
        )}

        {d && !loading && (
          <div className="py-6 space-y-4">
            {/* Meta row */}
            <div className="flex items-center justify-between text-xs font-mono text-faint">
              <span>
                {d.company?.name} · {String(d.ticker || ticker.toUpperCase())}
                {result?.cached && <span className="text-amber ml-2">· cached</span>}
              </span>
              <button
                onClick={() => setShowRaw((s) => !s)}
                className="text-muted hover:text-ink underline underline-offset-2"
              >
                {showRaw ? "Hide raw report" : "View raw report"}
              </button>
            </div>

            {showRaw && (
              <Panel title="Raw Report (original Colab-style output)" eyebrow="Full text">
                <pre className="text-[11px] leading-relaxed font-mono text-muted whitespace-pre-wrap overflow-x-auto scrollbar-thin max-h-[500px] overflow-y-auto">
                  {result?.report_text}
                </pre>
              </Panel>
            )}

            {/* Verdict banner */}
            <div
              className={`rounded-lg border px-5 py-4 flex flex-wrap items-center justify-between gap-4 ${
                tone(d.buy_count ? (d.buy_count as number) - (d.sell_count as number) : 0) === "bull"
                  ? "border-bull/30 bg-bull/5"
                  : "border-bear/30 bg-bear/5"
              }`}
            >
              <div>
                <div className="text-[10px] font-mono text-faint uppercase tracking-widest mb-1">
                  Tomorrow&apos;s Expected Direction
                </div>
                <div className="text-lg font-medium text-ink">{d.verdict}</div>
                <div className="text-xs text-muted mt-0.5">{d.vdetail}</div>
              </div>
              <div className="w-full sm:w-64">
                <SplitBar
                  buy={(d.buy_count as number) || 0}
                  sell={(d.sell_count as number) || 0}
                  neutral={(d.neutral_count as number) || 0}
                />
              </div>
            </div>

            {/* Grid of panels */}
            <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
              <Panel title="Company Overview" eyebrow="Profile">
                <Stat label="Name" value={d.company?.name} />
                <Stat label="Sector" value={d.company?.sector} />
                <Stat label="Industry" value={d.company?.industry} />
                <Stat label="Country" value={d.company?.country} />
                <Stat label="Exchange" value={d.company?.exchange} />
              </Panel>

              <Panel title="Price Summary" eyebrow="Live">
                <Stat
                  label="Current Price"
                  value={fmt(d.price_summary?.current_price)}
                  tone="amber"
                />
                <Stat label="Prev Close" value={fmt(d.price_summary?.prev_close)} />
                <Stat
                  label="Day Change"
                  value={pct(d.price_summary?.day_change_pct)}
                  tone={tone(d.price_summary?.day_change_pct)}
                />
                <Stat label="52W High" value={fmt(d.price_summary?.week52_high)} />
                <Stat label="52W Low" value={fmt(d.price_summary?.week52_low)} />
                <Stat
                  label="Avg Volume"
                  value={
                    d.price_summary?.avg_volume
                      ? Math.round(d.price_summary.avg_volume).toLocaleString()
                      : "N/A"
                  }
                />
              </Panel>

              <Panel title="Fundamental Analysis" eyebrow="Company">
                <Stat label="Market Cap" value={d.fundamentals?.market_cap_fmt} />
                <Stat label="PE (TTM)" value={fmt(d.fundamentals?.pe_ttm)} />
                <Stat label="Forward PE" value={fmt(d.fundamentals?.forward_pe)} />
                <Stat label="PB Ratio" value={fmt(d.fundamentals?.pb_ratio)} />
                <Stat label="EPS (TTM)" value={fmt(d.fundamentals?.eps_ttm)} />
                <Stat label="Revenue Growth" value={fracPct(d.fundamentals?.revenue_growth)} />
                <Stat label="Profit Margin" value={fracPct(d.fundamentals?.profit_margin)} />
                <Stat label="ROE" value={fracPct(d.fundamentals?.roe)} />
                <Stat label="Dividend Yield" value={fracPct(d.fundamentals?.dividend_yield)} />
                <Stat label="Debt/Equity" value={fmt(d.fundamentals?.debt_to_equity)} />
                <Stat label="Analyst Rating" value={d.fundamentals?.analyst_rating} tone="amber" />
                {d.fundamentals_source?.note && (
                  <p className="text-xs text-amber mt-3">{d.fundamentals_source.note}</p>
                )}
              </Panel>

              <Panel title="Macro Risk Indicators" eyebrow="Environment">
                <Stat
                  label="Yield Curve (10Y-3M)"
                  value={typeof d.yield_spread === "number" ? pct(d.yield_spread) : "N/A"}
                />
                <Stat label="Signal" value={d.yield_signal} />
                <Stat label="Credit Spread" value={fmt(d.credit_spread)} />
                <Stat label="Signal" value={d.credit_signal} />
              </Panel>

              <Panel title="Trend & Structure" eyebrow="Moving Averages">
                <Stat label="EMA 9" value={fmt(d.ema_9)} />
                <Stat label="EMA 21" value={fmt(d.ema_21)} />
                <Stat label="SMA 20" value={fmt(d.sma_20)} />
                <Stat label="SMA 50" value={fmt(d.sma_50)} />
                <Stat label="SMA 200" value={fmt(d.sma_200)} />
                <div className="mt-3 space-y-3">
                  {typeof d.close === "number" &&
                    typeof d.s2 === "number" &&
                    typeof d.r2 === "number" && (
                      <RangeGauge
                        low={d.s2}
                        high={d.r2}
                        value={d.close}
                        leftLabel={`S2 ${fmt(d.s2)}`}
                        rightLabel={`R2 ${fmt(d.r2)}`}
                      />
                    )}
                  {typeof d.mfi === "number" && (
                    <RangeGauge
                      low={0}
                      high={100}
                      value={d.mfi}
                      leftLabel="MFI Oversold"
                      rightLabel="Overbought"
                      zoneLow={20}
                      zoneHigh={80}
                    />
                  )}
                </div>
              </Panel>

              <Panel title="Risk & Greeks" eyebrow="vs Benchmark">
                <Stat label="Beta" value={fmt(d.beta, 3)} />
                <Stat label="Alpha (ann.)" value={fracPct(d.alpha_annual)} tone={tone(d.alpha_annual)} />
                <Stat label="Annual Volatility" value={fracPct(d.annual_vol)} />
                <Stat label="Sharpe Ratio" value={fmt(d.sharpe_ratio, 3)} tone={tone(d.sharpe_ratio)} />
                <Stat label="Sortino Ratio" value={fmt(d.sortino_ratio, 3)} tone={tone(d.sortino_ratio)} />
                <Stat label="Calmar Ratio" value={fmt(d.calmar, 3)} tone={tone(d.calmar)} />
                <Stat label="Max Drawdown" value={fracPct(d.max_dd)} tone="bear" />
                <Stat label="1-day VaR / CVaR (95%)" value={`${fracPct(d.var_95_daily)} / ${fracPct(d.cvar_95)}`} tone="bear" />
                {isNum(d.risk_score) && <Stat label="Risk Score" value={`${d.risk_score}/10 ${d.risk_lbl ?? ""}`} />}
              </Panel>
            </div>

            {/* Valuation + quality */}
            {d.valuation && (
              <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
                <ValuationPanel v={d.valuation} />
                {d.quality && <QualityPanel q={d.quality} v={d.valuation} />}
              </div>
            )}

            {/* Extended technicals + levels */}
            {d.technicals_ext && (
              <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
                <ExtendedTechnicalsPanel t={d.technicals_ext} close={d.close} />
                <LevelsPanel t={d.technicals_ext} close={d.close} />
              </div>
            )}

            {/* Signals table */}
            <Panel title={`Technical Indicator Signals (${d.signals_structured?.length ?? 0})`} eyebrow="Engine">
              <GroupedSignals signals={d.signals_structured || []} />
            </Panel>

            {/* Prediction */}
            <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
              <Panel title="Finalized Price Target" eyebrow="Tomorrow" className="lg:col-span-1">
                <div className="text-center py-2">
                  <div className="text-[10px] font-mono text-faint uppercase tracking-widest">
                    Final Target
                  </div>
                  <div className="text-3xl font-mono text-amber mt-1">{fmt(d.final_price)}</div>
                  <div className={`text-sm font-mono mt-1 ${tone(d.final_chg) === "bull" ? "text-bull" : "text-bear"}`}>
                    {pct(d.final_chg_pct)}
                  </div>
                </div>
                <Stat label="Confidence" value={`${Math.round((d.confidence as number) || 0)}/100`} />
                <div className="my-2">
                  <ScoreBar score={(d.confidence as number) || 0} tone="amber" />
                </div>
                <Stat label="Valid Range" value={`${fmt(d.ci_low)} – ${fmt(d.ci_high)}`} />
                <Stat label="Composite Grade" value={d.grade} />
              </Panel>

              <Panel title="Ensemble Model Breakdown" eyebrow="13 Models" className="lg:col-span-2">
                <div className="overflow-x-auto scrollbar-thin">
                  <table className="w-full text-xs font-mono">
                    <thead>
                      <tr className="text-faint text-left border-b border-line">
                        <th className="py-1.5 pr-3 font-normal">Model</th>
                        <th className="py-1.5 pr-3 font-normal text-right">Prediction</th>
                        <th className="py-1.5 pr-3 font-normal text-right">MAE</th>
                        <th className="py-1.5 font-normal text-right">Weight</th>
                      </tr>
                    </thead>
                    <tbody>
                      {(d.ensemble_models_table || []).map((m, i) => (
                        <tr key={i} className="border-b border-line/60 last:border-b-0">
                          <td className="py-1.5 pr-3 text-ink">{m.name}</td>
                          <td
                            className={`py-1.5 pr-3 text-right ${
                              m.direction === "up" ? "text-bull" : "text-bear"
                            }`}
                          >
                            {fmt(m.prediction)} {m.direction === "up" ? "▲" : "▼"}
                          </td>
                          <td className="py-1.5 pr-3 text-right text-muted">{fmt(m.mae)}</td>
                          <td className="py-1.5 text-right text-muted">{fracPct(m.weight)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </Panel>
            </div>

            {/* Chart */}
            <Panel title="Price Chart" eyebrow="Last 180 sessions">
              <PriceChart data={d.chart_data || []} />
            </Panel>

            {/* News */}
            {d.news_articles && d.news_articles.length > 0 && (
              <Panel title="Recent News" eyebrow="Last 7 days">
                <ul className="space-y-3">
                  {d.news_articles.slice(0, 6).map((a, i) => (
                    <li key={i} className="border-b border-line/60 last:border-b-0 pb-3 last:pb-0">
                      <a
                        href={a.url}
                        target="_blank"
                        rel="noreferrer"
                        className="text-sm text-ink hover:text-amber transition-colors"
                      >
                        {a.title}
                      </a>
                      <div className="text-[11px] font-mono text-faint mt-1">
                        {a.source?.name} · {a.publishedAt?.slice(0, 10)}
                      </div>
                    </li>
                  ))}
                </ul>
              </Panel>
            )}

            <p className="text-center text-[11px] text-faint font-mono pt-4">
              Not financial advice. Model output is probabilistic and can be wrong.
            </p>
          </div>
        )}
      </div>
    </main>
  );
}

"use client";

import { useState } from "react";
import { Panel, Stat } from "../components/Panel";
import { GroupedSignals } from "../components/SignalBadge";
import { Markdown } from "../components/Markdown";
import { fmt, isNum, pts } from "../format";
import {
  DistributionChart,
  ForecastCard,
  LevelsTable,
  ModelTable,
  NiftyChart,
  OptionsDesk,
  StrikeLadder,
  Regimes,
  TrackRecord,
  VolDesk,
} from "./components";
import { RiskNeutralPanel } from "./RiskNeutral";
import type { NiftyData, NiftyResponse } from "./types";
import { TailRiskPanel } from "./TailRisk";

const API_URL = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";

const MODE_LABEL: Record<string, string> = {
  eod: "End of day — forecasting the next two sessions",
  pre_open: "Pre-open — overnight global cues included",
  live: "Live session — conditioned on today's price action",
};

type Form = {
  source: "yahoo" | "synthetic";
  mode: "" | "eod" | "pre_open" | "live";
  capital: string;
  risk_pct: string;
  max_lots: string;
  spot: string;
  pe: string;
  pb: string;
  dy: string;
  gsec: string;
};

const NUMERIC: (keyof Form)[] = ["capital", "risk_pct", "max_lots", "spot", "pe", "pb", "dy", "gsec"];

function Field({ label, value, onChange, placeholder, hint }: { label: string; value: string; onChange: (v: string) => void; placeholder?: string; hint?: string }) {
  return (
    <label className="block">
      <span className="text-[10px] font-mono text-faint uppercase tracking-widest">{label}</span>
      <input
        value={value}
        onChange={(e) => onChange(e.target.value)}
        placeholder={placeholder}
        inputMode="decimal"
        title={hint}
        className="mt-1 w-full bg-panel2 border border-line rounded-md px-2.5 py-1.5 text-sm font-mono text-ink placeholder:text-faint outline-none focus:border-amber"
      />
    </label>
  );
}

export default function NiftyPage() {
  const [form, setForm] = useState<Form>({ source: "yahoo", mode: "", capital: "500000", risk_pct: "1", max_lots: "10", spot: "", pe: "", pb: "", dy: "", gsec: "" });
  const [chainCsv, setChainCsv] = useState<string | null>(null);
  const [chainName, setChainName] = useState<string>("");
  const [constituents, setConstituents] = useState(false);
  const [loading, setLoading] = useState(false);
  const [res, setRes] = useState<NiftyResponse | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const [showNote, setShowNote] = useState(false);
  const set = (k: keyof Form) => (v: string) => setForm((f) => ({ ...f, [k]: v }));

  async function run(fresh = false) {
    setLoading(true);
    setErr(null);
    try {
      const body: Record<string, unknown> = { source: form.source, constituents, fresh };
      if (form.mode) body.mode = form.mode;
      for (const k of NUMERIC) {
        const v = form[k].trim();
        if (v) {
          const n = Number(v.replace(/,/g, ""));
          if (!Number.isFinite(n)) throw new Error(`${k} must be a number`);
          body[k] = n;
        }
      }
      if (chainCsv) body.option_chain_csv = chainCsv;
      const r = await fetch(`${API_URL}/api/nifty`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
      if (!r.ok) {
        const j = await r.json().catch(() => ({}));
        const detail = Array.isArray(j.detail) ? j.detail.map((x: any) => `${x.loc?.slice(-1)[0]}: ${x.msg}`).join("; ") : j.detail;
        throw new Error(detail || `Request failed (${r.status})`);
      }
      const j: NiftyResponse = await r.json();
      if (j.error) setErr(j.error);
      setRes(j);
    } catch (e: any) {
      setErr(e.message || "Could not reach the analysis API.");
    } finally {
      setLoading(false);
    }
  }

  async function onFile(f: File | undefined) {
    if (!f) return;
    if (f.size > 600_000) {
      setErr("Option-chain file is too large (max 600 KB).");
      return;
    }
    setChainCsv(await f.text());
    setChainName(f.name);
  }

  const d: NiftyData | null | undefined = res?.data;
  const s1 = d?.forecast.session1;
  const s2 = d?.forecast.session2;
  const lo = s1 && s2 ? Math.min(s1.range_90[0], s2.range_90[0], d!.context.prev_close) : 0;
  const hi = s1 && s2 ? Math.max(s1.range_90[1], s2.range_90[1], d!.context.prev_close) : 1;
  const pad = (hi - lo) * 0.04;

  return (
    <main className="min-h-screen pb-20">
      <header className="border-b border-line bg-panel/60 backdrop-blur">
        <div className="max-w-6xl mx-auto px-4 py-4">
          <div className="flex items-center gap-3">
            <span className="w-2 h-2 rounded-full bg-amber shadow-[0_0_8px_rgba(242,169,60,0.8)]" />
            <h1 className="font-mono text-sm tracking-widest text-ink uppercase">NIFTY 50 Desk</h1>
            <span className="text-faint text-xs">/ forecast · Monte Carlo · options · regimes</span>
          </div>
          <form
            className="mt-4 grid grid-cols-2 sm:grid-cols-4 lg:grid-cols-8 gap-3 items-end"
            onSubmit={(e) => {
              e.preventDefault();
              run(false);
            }}
          >
            <label className="block">
              <span className="text-[10px] font-mono text-faint uppercase tracking-widest">Data</span>
              <select value={form.source} onChange={(e) => set("source")(e.target.value)} className="mt-1 w-full bg-panel2 border border-line rounded-md px-2 py-1.5 text-sm font-mono text-ink outline-none focus:border-amber">
                <option value="yahoo">Live (Yahoo)</option>
                <option value="synthetic">Synthetic demo</option>
              </select>
            </label>
            <label className="block">
              <span className="text-[10px] font-mono text-faint uppercase tracking-widest">Mode</span>
              <select value={form.mode} onChange={(e) => set("mode")(e.target.value)} className="mt-1 w-full bg-panel2 border border-line rounded-md px-2 py-1.5 text-sm font-mono text-ink outline-none focus:border-amber">
                <option value="">Auto (IST clock)</option>
                <option value="eod">End of day</option>
                <option value="pre_open">Pre-open</option>
                <option value="live">Live</option>
              </select>
            </label>
            <Field label="Capital ₹" value={form.capital} onChange={set("capital")} />
            <Field label="Risk / trade %" value={form.risk_pct} onChange={set("risk_pct")} />
            <Field label="Max lots" value={form.max_lots} onChange={set("max_lots")} />
            <Field label="Spot (live)" value={form.spot} onChange={set("spot")} placeholder="optional" hint="Current NIFTY price, to condition a live forecast" />
            <label className="block col-span-2">
              <span className="text-[10px] font-mono text-faint uppercase tracking-widest">NSE option chain CSV</span>
              <input type="file" accept=".csv,text/csv" onChange={(e) => onFile(e.target.files?.[0])} className="mt-1 block w-full text-xs text-muted file:mr-2 file:rounded file:border-0 file:bg-panel2 file:px-2 file:py-1.5 file:text-ink file:font-mono" />
              {chainName && (
                <span className="text-[10px] text-bull font-mono">
                  {chainName} loaded ·{" "}
                  <button type="button" className="underline" onClick={() => { setChainCsv(null); setChainName(""); }}>remove</button>
                </span>
              )}
            </label>
            <Field label="Index P/E" value={form.pe} onChange={set("pe")} placeholder="e.g. 22.1" />
            <Field label="Index P/B" value={form.pb} onChange={set("pb")} placeholder="e.g. 3.5" />
            <Field label="Div. yield %" value={form.dy} onChange={set("dy")} placeholder="e.g. 1.3" />
            <Field label="10Y G-sec %" value={form.gsec} onChange={set("gsec")} placeholder="e.g. 6.4" />
            <label className="flex items-center gap-2 text-xs text-muted col-span-2">
              <input type="checkbox" checked={constituents} onChange={(e) => setConstituents(e.target.checked)} className="accent-amber" />
              Scan 50 constituents&apos; fundamentals (slow)
            </label>
            <div className="col-span-2 flex gap-2">
              <button type="submit" disabled={loading} className="flex-1 px-4 py-2 rounded-md bg-amber text-base font-mono text-sm font-medium hover:brightness-110 disabled:opacity-50">
                {loading ? "Running…" : "Run analysis"}
              </button>
              {res && (
                <button type="button" disabled={loading} onClick={() => run(true)} className="px-3 py-2 rounded-md border border-line text-xs font-mono text-muted hover:text-ink disabled:opacity-50">
                  Refresh
                </button>
              )}
            </div>
          </form>
        </div>
      </header>

      <div className="max-w-6xl mx-auto px-4">
        {!res && !loading && !err && (
          <div className="py-20 text-center text-muted max-w-2xl mx-auto">
            <p className="font-mono text-sm">Run the desk to get the analyst note for the next two NIFTY 50 sessions.</p>
            <p className="text-xs text-faint mt-3 leading-relaxed">
              Walk-forward model stack (Markov chain, hidden Markov regimes, GJR-GARCH-t, Kalman trend, AR, logistic, technical, mean reversion, overnight global cues) weighted by
              out-of-sample skill · filtered-historical-simulation Monte Carlo · Black-Scholes options lab with costs, sizing and exit plans · validated against 10 years of daily data.
            </p>
          </div>
        )}
        {loading && (
          <div className="py-24 text-center">
            <div className="inline-block w-6 h-6 border-2 border-amber border-t-transparent rounded-full animate-spin mb-3" />
            <p className="font-mono text-xs text-muted">Fetching NIFTY, India VIX and global markets; refitting models; simulating paths… (10–30 s)</p>
          </div>
        )}
        {err && !loading && <div className="mt-6 bg-bear/10 border border-bear/30 rounded-lg px-4 py-3 text-sm text-bear font-mono">⚠ {err}</div>}

        {d && s1 && s2 && !loading && (
          <div className="py-6 space-y-4">
            {d.data.is_synthetic && (
              <div className="rounded-lg border border-amber/40 bg-amber/10 px-4 py-2 text-xs text-amber font-mono">SYNTHETIC DEMO DATA — simulated prices, not the real NIFTY 50.</div>
            )}
            {d.context.warnings.map((w, i) => (
              <div key={i} className="rounded-lg border border-amber/30 bg-amber/5 px-4 py-2 text-xs text-amber">⚠ {w}</div>
            ))}

            <div className="rounded-lg border border-line bg-panel px-5 py-4">
              <div className="flex flex-wrap items-baseline justify-between gap-2">
                <div className="text-[10px] font-mono text-faint uppercase tracking-widest">{MODE_LABEL[d.context.mode]}</div>
                <div className="text-[11px] font-mono text-faint">
                  Data to {d.context.origin_date} · close {pts(d.context.prev_close, 2)} · spot {pts(d.context.spot, 2)} · {d.context.generated_at.slice(0, 16).replace("T", " ")} IST
                  {res?.cached && <span className="text-amber"> · cached</span>}
                </div>
              </div>
              <ul className="mt-3 space-y-1.5">
                {d.bottom_line.map((b, i) => (
                  <li key={i} className="text-sm text-ink leading-snug">
                    <Markdown text={b} />
                  </li>
                ))}
              </ul>
              {d.forecast.gap && isNum(d.forecast.gap.expected_open) && (
                <div className="mt-3 text-xs font-mono text-muted">
                  Expected open {pts(d.forecast.gap.expected_open)} ({fmt(d.forecast.gap.expected_gap_pct, 2)}%), 80% range {pts(d.forecast.gap.open_range_80?.[0])}–{pts(d.forecast.gap.open_range_80?.[1])}
                  {d.forecast.gap.cues && (
                    <span className="text-faint">
                      {" "}· cues:{" "}
                      {Object.entries(d.forecast.gap.cues)
                        .filter(([, v]) => isNum(v))
                        .map(([k, v]) => `${{ g_sp: "S&P", g_nq: "Nasdaq", g_fx: "USD/INR", g_oil: "Brent", a_nk: "Nikkei open", a_hs: "Hang Seng open" }[k] ?? k} ${((v as number) * 100).toFixed(2)}%`)
                        .join(", ")}
                    </span>
                  )}
                </div>
              )}
            </div>

            <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
              <ForecastCard s={s1} d={d} title="Session 1 — today / next session" lo={lo - pad} hi={hi + pad} />
              <ForecastCard s={s2} d={d} title="Session 2 — next day (cumulative)" lo={lo - pad} hi={hi + pad} />
            </div>

            <Panel title="Simulated closing distribution" eyebrow="Monte Carlo">
              <DistributionChart s1={s1} s2={s2} refClose={d.context.prev_close} />
            </Panel>

            <Panel title="Key levels & touch probabilities" eyebrow="From simulated paths">
              <LevelsTable rows={d.levels.touch} spot={d.context.spot} />
              <p className="text-[11px] text-muted mt-2">{d.levels.cpr_read} (CPR width percentile {fmt(d.levels.cpr_width_percentile, 0)}).</p>
            </Panel>

            <OptionsDesk d={d} />
            <StrikeLadder d={d} />
            <RiskNeutralPanel d={d} />
            <VolDesk d={d} />
            <TailRiskPanel d={d} />
            <Regimes d={d} />

            <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
              <Panel title="Price & indicators" eyebrow="Last 180 sessions" className="lg:col-span-2">
                <NiftyChart data={d.chart} />
              </Panel>
              <Panel title="Technical composite" eyebrow={d.technical.bias}>
                <Stat label="Score (−1…+1)" value={fmt(d.technical.score, 2)} tone={d.technical.score > 0.08 ? "bull" : d.technical.score < -0.08 ? "bear" : "default"} />
                <Stat label="Buy / sell / neutral" value={`${d.technical.buy} / ${d.technical.sell} / ${d.technical.neutral}`} />
                {(["RSI", "ADX", "MACD", "ATR", "BB_pctb", "CCI", "ROC_10"] as const).map((k) => (
                  <Stat key={k} label={k} value={fmt(d.technical.values[k], k === "BB_pctb" ? 2 : 1)} />
                ))}
                <Stat label="Squeeze / NR7" value={`${d.technical.squeeze_on ? "ON" : "off"} / ${d.technical.nr7 ? "yes" : "no"}`} />
                {d.patterns.map((p) => (
                  <p key={p.pattern} className="text-[11px] text-muted mt-1">
                    <span className={p.bias === "bullish" ? "text-bull" : p.bias === "bearish" ? "text-bear" : "text-amber"}>{p.pattern}</span> — {p.note}
                  </p>
                ))}
                <p className="text-[11px] text-faint mt-2">The calibrated technical composite showed slightly negative out-of-sample skill over 10 years; the meta-layer down-weights it when that persists.</p>
              </Panel>
            </div>

            <Panel title={`Technical signals (${d.technical.signals.length})`} eyebrow="Rules">
              <GroupedSignals signals={d.technical.signals} />
            </Panel>

            <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
              <ModelTable d={d} />
              <Panel title="Fundamentals" eyebrow="Index valuation">
                <Stat label="Verdict" value={d.fundamentals.index.verdict} tone="amber" />
                {d.fundamentals.index.signals.map((s) => (
                  <Stat key={s.metric} label={s.metric} value={`${fmt(s.value, 2)}${isNum(s.z) ? ` (z ${s.z >= 0 ? "+" : ""}${s.z.toFixed(2)})` : ""}`} />
                ))}
                {isNum(d.fundamentals.index.equity_risk_premium_pct) && <Stat label="Earnings yield − G-sec" value={`${fmt(d.fundamentals.index.equity_risk_premium_pct, 2)} pp`} />}
                <p className="text-[11px] text-muted mt-2">{d.fundamentals.index.note}</p>
                {d.fundamentals.constituents && isNum(d.fundamentals.constituents.count) && (
                  <div className="mt-3">
                    <Stat label="Constituents scanned" value={d.fundamentals.constituents.count} />
                    <Stat label="Approx. index P/E (mcap-weighted)" value={fmt(d.fundamentals.constituents.approx_index_pe, 1)} />
                    <Stat label="Weighted ROE" value={isNum(d.fundamentals.constituents.weighted_roe) ? `${(d.fundamentals.constituents.weighted_roe * 100).toFixed(1)}%` : "N/A"} />
                    <Stat label="Weighted quality / value / growth" value={["weighted_quality", "weighted_value", "weighted_growth"].map((k) => fmt(d.fundamentals.constituents?.[k], 0)).join(" / ")} />
                  </div>
                )}
              </Panel>
            </div>

            <TrackRecord d={d} />

            <div className="flex justify-end">
              <button onClick={() => setShowNote((s) => !s)} className="text-xs text-muted hover:text-ink underline underline-offset-2">
                {showNote ? "Hide the full analyst note" : "Show the full analyst note"}
              </button>
            </div>
            {showNote && res?.report_text && (
              <Panel title="Analyst note" eyebrow="Markdown">
                <Markdown text={res.report_text} />
              </Panel>
            )}

            <p className="text-center text-[11px] text-faint font-mono pt-4 max-w-3xl mx-auto">{d.disclaimer}</p>
          </div>
        )}
      </div>
    </main>
  );
}

"use client";

import { useEffect, useState } from "react";
import { Panel, Stat } from "../components/Panel";
import { ScoreBar } from "../components/Gauge";
import { fmt, fracPct, isNum } from "../format";

const API_URL = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";
const STORE = "mgmt-watchlist-v1";

type Pillar = { score: number | null; note?: string; alerts?: { severity: string; text: string }[]; [k: string]: any };
type Scored = {
  company: string;
  ticker: string;
  is_template: boolean;
  composite: number | null;
  grade: string;
  verdict: string;
  cap_note: string | null;
  coverage: number;
  weights: Record<string, number>;
  pillars: Record<string, Pillar>;
  alerts: { severity: string; text: string; pillar: string }[];
};
type Row = { company: string; ticker: string; grade: string; composite: number | null; alerts: number; top_alert: string; is_template: boolean; [k: string]: any };

const PILLAR_LABEL: Record<string, string> = {
  credibility: "Credibility (guidance vs delivery)",
  alignment: "Alignment (promoter, pledge, insiders)",
  governance: "Governance events",
  capital_allocation: "Capital allocation",
  communication: "Communication (call tone)",
};

function gradeTone(g: string): string {
  return g === "A" || g === "B" ? "text-bull" : g === "C" ? "text-amber" : g === "n/a" ? "text-muted" : "text-bear";
}

export default function ManagementPage() {
  const [json, setJson] = useState("");
  const [scored, setScored] = useState<Scored | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const [saved, setSaved] = useState<Record<string, unknown>[]>([]);
  const [rows, setRows] = useState<Row[]>([]);

  useEffect(() => {
    fetch(`${API_URL}/api/management/template`)
      .then((r) => r.json())
      .then((t) => setJson((cur) => cur || JSON.stringify(t, null, 2)))
      .catch(() => setErr("Could not load the template from the API."));
    try {
      const s = JSON.parse(localStorage.getItem(STORE) || "[]");
      if (Array.isArray(s)) setSaved(s);
    } catch {
      /* ignore corrupt storage */
    }
  }, []);

  useEffect(() => {
    if (!saved.length) {
      setRows([]);
      return;
    }
    fetch(`${API_URL}/api/management/watchlist`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ records: saved }) })
      .then((r) => r.json())
      .then((j) => setRows(j.rows || []))
      .catch(() => undefined);
  }, [saved]);

  function parse(): Record<string, unknown> | null {
    try {
      const o = JSON.parse(json);
      if (typeof o !== "object" || Array.isArray(o) || o === null) throw new Error("The record must be a JSON object.");
      return o;
    } catch (e: any) {
      setErr(`Invalid JSON: ${e.message}`);
      return null;
    }
  }

  async function score() {
    setErr(null);
    const rec = parse();
    if (!rec) return;
    setLoading(true);
    try {
      const r = await fetch(`${API_URL}/api/management/score`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ record: rec }) });
      const j = await r.json();
      if (!r.ok) throw new Error(typeof j.detail === "string" ? j.detail : "Scoring failed");
      setScored(j);
    } catch (e: any) {
      setErr(e.message);
    } finally {
      setLoading(false);
    }
  }

  function persist(next: Record<string, unknown>[]) {
    setSaved(next);
    localStorage.setItem(STORE, JSON.stringify(next));
  }

  function addToWatchlist() {
    const rec = parse();
    if (!rec) return;
    const key = String(rec.ticker || rec.company || "");
    persist([...saved.filter((s) => String(s.ticker || s.company || "") !== key), rec]);
  }

  return (
    <main className="min-h-screen pb-20">
      <div className="max-w-6xl mx-auto px-4 py-6 space-y-4">
        <div>
          <h1 className="font-mono text-sm tracking-widest text-ink uppercase">Management watch</h1>
          <p className="text-xs text-muted mt-1 max-w-3xl">
            Score the people running a company on five pillars: whether they deliver what they guide, whether their money is aligned with yours, governance events, how they allocate capital,
            and how they communicate. Fill the JSON from annual reports, exchange filings (shareholding pattern, SAST / insider disclosures) and call transcripts. The template is a fictional
            company. Nothing is fetched or invented about real companies. Records you add to the watchlist stay in this browser.
          </p>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
          <Panel title="Company record" eyebrow="JSON">
            <textarea
              value={json}
              onChange={(e) => setJson(e.target.value)}
              rows={28}
              spellCheck={false}
              aria-label="Company record JSON"
              className="w-full bg-panel2 border border-line rounded-md px-3 py-2 text-[11px] font-mono text-ink outline-none focus:border-amber scrollbar-thin"
            />
            <div className="flex flex-wrap gap-2 mt-2">
              <button onClick={score} disabled={loading} className="px-4 py-2 rounded-md bg-amber text-base font-mono text-sm font-medium hover:brightness-110 disabled:opacity-50">
                {loading ? "Scoring…" : "Score management"}
              </button>
              <button onClick={addToWatchlist} className="px-3 py-2 rounded-md border border-line text-xs font-mono text-muted hover:text-ink">
                Save to watchlist
              </button>
              <button
                onClick={() =>
                  fetch(`${API_URL}/api/management/template`)
                    .then((r) => r.json())
                    .then((t) => setJson(JSON.stringify(t, null, 2)))
                }
                className="px-3 py-2 rounded-md border border-line text-xs font-mono text-muted hover:text-ink"
              >
                Reset to template
              </button>
            </div>
            <p className="text-[11px] text-faint mt-2">
              Event types: auditor_resignation, qualified_opinion, fraud_allegation, sebi_order, default, rating_downgrade, cfo_exit, ceo_change, kmp_exit, independent_director_exit,
              related_party, tax_demand, pledge_increase, equity_dilution, large_acquisition, restatement, whistleblower, promoter_sale, delayed_results, rating_upgrade, buyback, promoter_buy,
              dividend_increase, pledge_release.
            </p>
          </Panel>

          <div className="space-y-4">
            {err && <div className="bg-bear/10 border border-bear/30 rounded-lg px-4 py-3 text-sm text-bear font-mono">⚠ {err}</div>}
            {scored ? (
              <>
                <Panel title={scored.company || "Company"} eyebrow={scored.is_template ? "Template (fictional)" : scored.ticker}>
                  <div className="flex items-center gap-4">
                    <div className={`text-5xl font-mono ${gradeTone(scored.grade)}`}>{scored.grade}</div>
                    <div className="flex-1">
                      <ScoreBar score={scored.composite ?? 0} tone={(scored.composite ?? 0) >= 65 ? "bull" : (scored.composite ?? 0) >= 50 ? "amber" : "bear"} />
                      <p className="text-xs text-ink mt-1">{scored.verdict}</p>
                      {scored.cap_note && <p className="text-[11px] text-bear mt-1">{scored.cap_note}</p>}
                      <p className="text-[11px] text-faint mt-1">Data coverage {fracPct(scored.coverage, 0)} of pillars.</p>
                    </div>
                  </div>
                  <div className="mt-3 space-y-2">
                    {Object.entries(scored.pillars).map(([k, p]) => (
                      <div key={k}>
                        <div className="flex justify-between text-xs">
                          <span className="text-muted">{PILLAR_LABEL[k] ?? k}</span>
                          <span className="text-faint font-mono">weight {fracPct(scored.weights[k], 0)}</span>
                        </div>
                        {isNum(p.score) ? <ScoreBar score={p.score} tone={p.score >= 65 ? "bull" : p.score >= 45 ? "amber" : "bear"} /> : <div className="text-[11px] text-faint">{p.note || "No data"}</div>}
                      </div>
                    ))}
                  </div>
                </Panel>
                <Panel title={`Alerts (${scored.alerts.length})`} eyebrow="Watch">
                  {scored.alerts.length === 0 && <p className="text-xs text-muted">No alerts.</p>}
                  <ul className="space-y-1.5">
                    {scored.alerts.map((a, i) => (
                      <li key={i} className="text-xs flex gap-2">
                        <span className={`font-mono text-[10px] uppercase ${a.severity === "high" ? "text-bear" : "text-amber"}`}>{a.severity}</span>
                        <span className="text-muted">{a.text}</span>
                      </li>
                    ))}
                  </ul>
                </Panel>
                {scored.pillars.credibility?.rows?.length > 0 && (
                  <Panel title="Guidance track record" eyebrow={scored.pillars.credibility.style}>
                    <table className="w-full text-xs font-mono">
                      <thead>
                        <tr className="text-faint text-left border-b border-line">
                          <th className="py-1 pr-2 font-normal">Period</th>
                          <th className="py-1 pr-2 font-normal">Metric</th>
                          <th className="py-1 pr-2 font-normal text-right">Guided</th>
                          <th className="py-1 pr-2 font-normal text-right">Actual</th>
                          <th className="py-1 font-normal">Outcome</th>
                        </tr>
                      </thead>
                      <tbody>
                        {scored.pillars.credibility.rows.map((r: any, i: number) => (
                          <tr key={i} className="border-b border-line/60 last:border-b-0">
                            <td className="py-1 pr-2 text-muted">{r.period}</td>
                            <td className="py-1 pr-2 text-ink">{r.metric}</td>
                            <td className="py-1 pr-2 text-right text-muted">{fmt(r.guided_low, 1)}–{fmt(r.guided_high, 1)}</td>
                            <td className="py-1 pr-2 text-right text-ink">{fmt(r.actual, 1)}</td>
                            <td className={`py-1 ${r.outcome === "missed" ? "text-bear" : r.outcome === "beat" ? "text-bull" : "text-muted"}`}>{r.outcome}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                    <p className="text-[11px] text-muted mt-2">{scored.pillars.credibility.note}</p>
                  </Panel>
                )}
                {scored.pillars.governance?.events?.length > 0 && (
                  <Panel title="Governance events" eyebrow="Decayed impact">
                    {scored.pillars.governance.events.map((e: any, i: number) => (
                      <Stat key={i} label={`${e.date} · ${e.label ?? e.type}`} value={isNum(e.impact) ? (e.impact >= 0 ? `+${e.impact.toFixed(1)}` : e.impact.toFixed(1)) : "—"} tone={(e.impact ?? 0) < 0 ? "bear" : "bull"} />
                    ))}
                    <p className="text-[11px] text-faint mt-2">{scored.pillars.governance.note}</p>
                  </Panel>
                )}
              </>
            ) : (
              <Panel title="Score" eyebrow="Result">
                <p className="text-xs text-muted">Edit the record (or keep the fictional template) and press “Score management”.</p>
              </Panel>
            )}
          </div>
        </div>

        <Panel title={`Watchlist (${rows.length})`} eyebrow="Saved in this browser">
          {rows.length === 0 ? (
            <p className="text-xs text-muted">No companies saved yet.</p>
          ) : (
            <div className="overflow-x-auto scrollbar-thin">
              <table className="w-full text-xs font-mono">
                <thead>
                  <tr className="text-faint text-left border-b border-line">
                    {["Company", "Grade", "Score", "Cred.", "Align.", "Gov.", "Cap. alloc.", "Comms", "Top alert", ""].map((h) => (
                      <th key={h} className="py-1.5 pr-3 font-normal">{h}</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {rows.map((r) => (
                    <tr key={r.ticker + r.company} className="border-b border-line/60 last:border-b-0">
                      <td className="py-1.5 pr-3 text-ink">{r.company}{r.is_template && !/template/i.test(r.company) ? " (template)" : ""}</td>
                      <td className={`py-1.5 pr-3 ${gradeTone(r.grade)}`}>{r.grade}</td>
                      <td className="py-1.5 pr-3">{fmt(r.composite, 0)}</td>
                      {["credibility", "alignment", "governance", "capital_allocation", "communication"].map((k) => (
                        <td key={k} className="py-1.5 pr-3 text-muted">{fmt(r[k], 0)}</td>
                      ))}
                      <td className="py-1.5 pr-3 text-muted font-sans">{r.top_alert}</td>
                      <td className="py-1.5">
                        <button
                          className="text-faint hover:text-bear"
                          aria-label={`Remove ${r.company}`}
                          onClick={() => persist(saved.filter((s) => String(s.ticker || s.company || "") !== String(r.ticker || r.company || "")))}
                        >
                          ✕
                        </button>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </Panel>
      </div>
    </main>
  );
}

"use client";

import { useState } from "react";
import { Panel, Stat } from "../components/Panel";
import { ScoreBar } from "../components/Gauge";
import { fmt, fracPct, isNum } from "../format";

function clip(t: string, n: number): string {
  if (t.length <= n) return t;
  return t.slice(0, n).replace(/\s+\S*$/, "") + "…";
}

const API_URL = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";

type Analysis = {
  company?: string;
  period?: string;
  summary: string[];
  confidence: { score: number; band: string; components: Record<string, number> };
  tone: {
    overall: Record<string, number>;
    prepared: Record<string, number>;
    qa: Record<string, number> | null;
    top_positive: [string, number][];
    top_negative: [string, number][];
  };
  readability: { fog_index: number; numbers_per_1k_words: number; read: string };
  guidance: { sentence: string; stance: string; numbers: string[]; kpis: string[]; hedged: boolean }[];
  guidance_summary: Record<string, number>;
  kpis: { kpi: string; value: number; low?: number; high?: number; unit: string; direction: string; sentence: string }[];
  topics: { topic: string; mentions: number; net_tone: number; read: string; examples: string[] }[];
  red_flags: { flag: string; mentions: number; examples: string[] }[];
  qa: {
    n_questions: number;
    evasiveness: number | null;
    deflection_rate?: number;
    short_answer_rate?: number;
    answer_hedge_per_1k?: number;
    most_evasive?: {
      analyst: string;
      question: string;
      answer_excerpt: string;
      deflection: boolean;
      evasion_score?: number;
      reasons?: string[];
    }[];
    numbers_requested?: number;
    numbers_withheld_rate?: number | null;
    off_topic_rate?: number;
    method?: string;
    note?: string;
  };
  structure: { structured: boolean; qa_found: boolean; management_words: number; speakers: { name: string; role: string; kind: string; words: number; firm?: string | null }[] };
  comparison?: {
    confidence_change: number | null;
    net_tone_change: number | null;
    uncertainty_change_per_1k: number | null;
    evasiveness_change: number | null;
    topic_shifts: { topic: string; now: number; before: number; change: number }[];
    new_red_flags: string[];
    dropped_red_flags: string[];
    kpis_no_longer_discussed: string[];
    new_kpis_discussed: string[];
    note: string;
  };
  method_note: string;
};

const COMPONENT_LABELS: Record<string, string> = {
  tone: "Net tone",
  conviction: "Conviction vs hedging",
  uncertainty: "Uncertainty language",
  red_flags: "Red-flag density",
  guidance: "Guidance raised / cut",
  qa_evasiveness: "Q&A evasiveness",
  qa_tone_gap: "Tone drop in Q&A",
};

function TextArea({ label, value, onChange, rows = 10, placeholder }: { label: string; value: string; onChange: (v: string) => void; rows?: number; placeholder?: string }) {
  return (
    <label className="block">
      <span className="text-[10px] font-mono text-faint uppercase tracking-widest">{label}</span>
      <textarea
        value={value}
        onChange={(e) => onChange(e.target.value)}
        rows={rows}
        placeholder={placeholder}
        className="mt-1 w-full bg-panel2 border border-line rounded-md px-3 py-2 text-xs font-mono text-ink placeholder:text-faint outline-none focus:border-amber scrollbar-thin"
      />
    </label>
  );
}

export default function EarningsPage() {
  const [text, setText] = useState("");
  const [prev, setPrev] = useState("");
  const [company, setCompany] = useState("");
  const [period, setPeriod] = useState("");
  const [loading, setLoading] = useState(false);
  const [a, setA] = useState<Analysis | null>(null);
  const [err, setErr] = useState<string | null>(null);

  async function run() {
    setLoading(true);
    setErr(null);
    try {
      const r = await fetch(`${API_URL}/api/earnings-call`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text, previous_text: prev || null, company: company || null, period: period || null }),
      });
      const j = await r.json();
      if (!r.ok) throw new Error(Array.isArray(j.detail) ? j.detail.map((x: any) => x.msg).join("; ") : j.detail || `Request failed (${r.status})`);
      setA(j.analysis);
    } catch (e: any) {
      setErr(e.message);
    } finally {
      setLoading(false);
    }
  }

  async function loadFile(f: File | undefined, which: "cur" | "prev") {
    if (!f) return;
    const t = await f.text();
    (which === "cur" ? setText : setPrev)(t);
  }

  const c = a?.confidence;
  return (
    <main className="min-h-screen pb-20">
      <div className="max-w-6xl mx-auto px-4 py-6 space-y-4">
        <div>
          <h1 className="font-mono text-sm tracking-widest text-ink uppercase">Earnings-call analyser</h1>
          <p className="text-xs text-muted mt-1 max-w-3xl">
            Paste a conference-call transcript (the text companies file with NSE/BSE). The analyser separates prepared remarks from the Q&amp;A, measures tone with finance-specific word lists and
            negation handling, extracts guidance and KPIs, scores topics, flags red-flag language and measures how evasive the answers were. Add last quarter&apos;s transcript to see what changed.
          </p>
        </div>
        <Panel title="Transcript" eyebrow="Input">
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 mb-3">
            <label className="block">
              <span className="text-[10px] font-mono text-faint uppercase tracking-widest">Company</span>
              <input value={company} onChange={(e) => setCompany(e.target.value)} className="mt-1 w-full bg-panel2 border border-line rounded-md px-2.5 py-1.5 text-sm font-mono text-ink outline-none focus:border-amber" />
            </label>
            <label className="block">
              <span className="text-[10px] font-mono text-faint uppercase tracking-widest">Quarter</span>
              <input value={period} onChange={(e) => setPeriod(e.target.value)} placeholder="Q3 FY27" className="mt-1 w-full bg-panel2 border border-line rounded-md px-2.5 py-1.5 text-sm font-mono text-ink placeholder:text-faint outline-none focus:border-amber" />
            </label>
          </div>
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-3">
            <div>
              <TextArea label="This quarter's transcript" value={text} onChange={setText} rows={12} placeholder={"Moderator: Good day and welcome…\nCEO Name - Managing Director: Thank you…"} />
              <input type="file" accept=".txt,text/plain" onChange={(e) => loadFile(e.target.files?.[0], "cur")} className="mt-1 text-xs text-muted" aria-label="Load this quarter's transcript from a text file" />
            </div>
            <div>
              <TextArea label="Previous quarter (optional)" value={prev} onChange={setPrev} rows={12} />
              <input type="file" accept=".txt,text/plain" onChange={(e) => loadFile(e.target.files?.[0], "prev")} className="mt-1 text-xs text-muted" aria-label="Load the previous quarter's transcript from a text file" />
            </div>
          </div>
          <div className="flex items-center gap-3 mt-3">
            <button onClick={run} disabled={loading || text.length < 200} className="px-5 py-2 rounded-md bg-amber text-base font-mono text-sm font-medium hover:brightness-110 disabled:opacity-50">
              {loading ? "Analysing…" : "Analyse call"}
            </button>
            <span className="text-[11px] text-faint font-mono">{text.length.toLocaleString()} characters{text.length > 0 && text.length < 200 ? " — need at least 200" : ""}</span>
          </div>
          <p className="text-[11px] text-faint mt-2">PDF transcripts: copy the text out of the PDF (or save it as .txt) and paste it here.</p>
        </Panel>

        {err && <div className="bg-bear/10 border border-bear/30 rounded-lg px-4 py-3 text-sm text-bear font-mono">⚠ {err}</div>}

        {a && c && (
          <>
            <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
              <Panel title="Management confidence" eyebrow={c.band}>
                <div className="text-4xl font-mono text-amber text-center">{Math.round(c.score)}</div>
                <div className="my-2">
                  <ScoreBar score={c.score} tone={c.score >= 55 ? "bull" : c.score < 45 ? "bear" : "amber"} />
                </div>
                {Object.entries(c.components).map(([k, v]) => (
                  <Stat key={k} label={COMPONENT_LABELS[k] ?? k} value={`${v >= 0 ? "+" : ""}${v.toFixed(2)}`} tone={v > 0.05 ? "bull" : v < -0.05 ? "bear" : "default"} />
                ))}
                <p className="text-[11px] text-faint mt-2">Components are added on a logistic scale (0 = a typical call). Weights are judgement-based, not fitted to returns.</p>
              </Panel>
              <Panel title="Summary" eyebrow={[a.company, a.period].filter(Boolean).join(" · ") || "Call"} className="lg:col-span-2">
                <ul className="list-disc pl-5 space-y-1 text-sm text-muted">
                  {a.summary.map((s, i) => <li key={i}>{s}</li>)}
                </ul>
                <div className="grid grid-cols-1 sm:grid-cols-3 gap-x-4 mt-3">
                  <Stat label="Net tone (all)" value={fmt(a.tone.overall.net_tone, 2)} tone={a.tone.overall.net_tone >= 0 ? "bull" : "bear"} />
                  <Stat label="Net tone prepared / Q&A" value={`${fmt(a.tone.prepared.net_tone, 2)} / ${a.tone.qa ? fmt(a.tone.qa.net_tone, 2) : "—"}`} />
                  <Stat label="Uncertainty / 1k words" value={fmt(a.tone.overall.uncertainty_per_1k, 1)} />
                  <Stat label="Hedging / 1k words" value={fmt(a.tone.overall.hedging_per_1k, 1)} />
                  <Stat label="Specificity" value={`${fmt(a.readability.numbers_per_1k_words, 1)} nums/1k`} />
                  <Stat label="Fog index" value={fmt(a.readability.fog_index, 1)} />
                </div>
                <div className="text-[11px] text-muted mt-2">
                  Top positive: {a.tone.top_positive.map(([w, n]) => `${w} (${n})`).join(", ") || "—"} · Top negative: {a.tone.top_negative.map(([w, n]) => `${w} (${n})`).join(", ") || "—"}
                </div>
              </Panel>
            </div>

            <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
              <Panel title={`Guidance statements (${a.guidance.length})`} eyebrow={Object.entries(a.guidance_summary).map(([k, v]) => `${k} ×${v}`).join(" · ") || "None"}>
                {a.guidance.length === 0 && <p className="text-xs text-muted">No forward-looking statements with numbers were found.</p>}
                <ul className="space-y-2">
                  {a.guidance.slice(0, 12).map((g, i) => (
                    <li key={i} className="text-xs text-muted border-b border-line/60 pb-2 last:border-b-0">
                      <span className={`font-mono uppercase text-[10px] mr-2 ${g.stance === "raised" ? "text-bull" : g.stance === "lowered" ? "text-bear" : "text-amber"}`}>{g.stance}</span>
                      {g.hedged && <span className="font-mono text-[10px] text-faint mr-2">hedged</span>}
                      {g.sentence}
                    </li>
                  ))}
                </ul>
              </Panel>
              <Panel title={`KPIs mentioned (${a.kpis.length})`} eyebrow="Extracted">
                <div className="overflow-x-auto scrollbar-thin max-h-80">
                  <table className="w-full text-xs font-mono">
                    <thead>
                      <tr className="text-faint text-left border-b border-line">
                        <th className="py-1.5 pr-3 font-normal">KPI</th>
                        <th className="py-1.5 pr-3 font-normal text-right">Value</th>
                        <th className="py-1.5 font-normal">Context</th>
                      </tr>
                    </thead>
                    <tbody>
                      {a.kpis.map((k, i) => (
                        <tr key={i} className="border-b border-line/60 last:border-b-0 align-top">
                          <td className="py-1.5 pr-3 text-ink whitespace-nowrap">{k.kpi}</td>
                          <td className={`py-1.5 pr-3 text-right whitespace-nowrap ${k.direction === "up" ? "text-bull" : k.direction === "down" ? "text-bear" : "text-muted"}`}>
                            {isNum(k.low) && isNum(k.high) ? `${k.low.toLocaleString("en-IN")}–${k.high.toLocaleString("en-IN")}` : k.value.toLocaleString("en-IN")} {k.unit}
                          </td>
                          <td className="py-1.5 text-muted font-sans">{clip(k.sentence, 140)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </Panel>
            </div>

            <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
              <Panel title="Topic tone" eyebrow="Net tone by theme">
                {a.topics.map((t) => (
                  <div key={t.topic} className="flex items-center gap-2 text-xs font-mono mb-1.5">
                    <span className="w-44 text-muted truncate" title={t.examples.join(" | ")}>{t.topic}</span>
                    <div className="flex-1 h-2 bg-panel2 rounded-full relative border border-line">
                      <div className="absolute top-0 bottom-0 left-1/2 w-px bg-faint" />
                      <div
                        className={`absolute top-0 bottom-0 ${t.net_tone >= 0 ? "bg-bull/70 left-1/2" : "bg-bear/70 right-1/2"}`}
                        style={{ width: `${Math.abs(t.net_tone) * 50}%` }}
                      />
                    </div>
                    <span className="w-12 text-right text-ink">{t.net_tone >= 0 ? "+" : ""}{t.net_tone.toFixed(2)}</span>
                    <span className="w-8 text-right text-faint">{t.mentions}</span>
                  </div>
                ))}
              </Panel>
              <Panel title="Red flags & Q&A behaviour" eyebrow={`${a.qa.n_questions} questions`}>
                {a.red_flags.length === 0 && <p className="text-xs text-muted">No red-flag language found.</p>}
                <ul className="space-y-1.5 mb-3">
                  {a.red_flags.map((f) => (
                    <li key={f.flag} className="text-xs">
                      <span className="text-bear font-mono">{f.flag}</span> <span className="text-faint">×{f.mentions}</span>
                      <div className="text-muted text-[11px]">“{f.examples[0]}”</div>
                    </li>
                  ))}
                </ul>
                {isNum(a.qa.evasiveness) ? (
                  <>
                    <Stat label="Evasiveness (0–1)" value={fmt(a.qa.evasiveness, 2)} tone={a.qa.evasiveness! > 0.35 ? "bear" : "default"} />
                    <Stat label="Answers with deflection" value={fracPct(a.qa.deflection_rate, 0)} />
                    <Stat label="Very short answers" value={fracPct(a.qa.short_answer_rate, 0)} />
                    {isNum(a.qa.numbers_withheld_rate) && (
                      <Stat
                        label={`Number asked for, none given (${a.qa.numbers_requested} asked)`}
                        value={fracPct(a.qa.numbers_withheld_rate, 0)}
                        tone={a.qa.numbers_withheld_rate! > 0.5 ? "bear" : "default"}
                      />
                    )}
                    {isNum(a.qa.off_topic_rate) && <Stat label="Answers that skip the question's subject" value={fracPct(a.qa.off_topic_rate, 0)} />}
                    {a.qa.most_evasive
                      ?.filter((p) => (p.evasion_score ?? (p.deflection ? 1 : 0)) >= 0.3)
                      .slice(0, 2)
                      .map((p, i) => (
                        <div key={i} className="text-[11px] text-muted mt-2 border-l-2 border-bear/50 pl-2">
                          <span className="text-ink">{p.analyst}:</span> {clip(p.question, 160)}
                          <div className="text-faint mt-0.5">→ {clip(p.answer_excerpt, 220)}</div>
                          {p.reasons && p.reasons.length > 0 && (
                            <div className="text-bear/80 mt-0.5">
                              {isNum(p.evasion_score) ? `${fmt(p.evasion_score, 2)} · ` : ""}
                              {p.reasons.join(" · ")}
                            </div>
                          )}
                        </div>
                      ))}
                    {a.qa.method && <p className="text-[10px] text-faint mt-2">{a.qa.method}</p>}
                  </>
                ) : (
                  <p className="text-xs text-faint">{a.qa.note}</p>
                )}
              </Panel>
            </div>

            {a.comparison && (
              <Panel title="Versus the previous call" eyebrow="Change">
                <div className="grid grid-cols-1 sm:grid-cols-4 gap-x-4">
                  <Stat label="Confidence" value={fmt(a.comparison.confidence_change, 1)} tone={(a.comparison.confidence_change ?? 0) >= 0 ? "bull" : "bear"} />
                  <Stat label="Net tone" value={fmt(a.comparison.net_tone_change, 2)} tone={(a.comparison.net_tone_change ?? 0) >= 0 ? "bull" : "bear"} />
                  <Stat label="Uncertainty / 1k" value={fmt(a.comparison.uncertainty_change_per_1k, 1)} />
                  <Stat label="Evasiveness" value={fmt(a.comparison.evasiveness_change, 2)} />
                </div>
                <div className="grid grid-cols-1 sm:grid-cols-2 gap-4 mt-3 text-xs text-muted">
                  <div>
                    <div className="text-faint font-mono text-[10px] uppercase tracking-widest mb-1">Biggest topic shifts</div>
                    {a.comparison.topic_shifts.map((t) => (
                      <div key={t.topic}>
                        {t.topic}: {t.before.toFixed(2)} → {t.now.toFixed(2)} <span className={t.change >= 0 ? "text-bull" : "text-bear"}>({t.change >= 0 ? "+" : ""}{t.change.toFixed(2)})</span>
                      </div>
                    ))}
                  </div>
                  <div className="space-y-1">
                    <div>New red flags: <span className="text-bear">{a.comparison.new_red_flags.join(", ") || "none"}</span></div>
                    <div>Red flags no longer mentioned: {a.comparison.dropped_red_flags.join(", ") || "none"}</div>
                    <div>KPIs no longer discussed: <span className="text-amber">{a.comparison.kpis_no_longer_discussed.join(", ") || "none"}</span></div>
                    <div>New KPIs: {a.comparison.new_kpis_discussed.join(", ") || "none"}</div>
                    <p className="text-faint text-[11px]">{a.comparison.note}</p>
                  </div>
                </div>
              </Panel>
            )}

            <Panel title="Speakers" eyebrow={a.structure.qa_found ? "Q&A detected" : "No Q&A section found"}>
              <div className="flex flex-wrap gap-2">
                {a.structure.speakers.map((s) => (
                  <span key={s.name} className={`text-[11px] font-mono px-2 py-1 rounded border ${s.kind === "management" ? "border-amber/40 text-amber" : s.kind === "analyst" ? "border-line text-muted" : "border-line text-faint"}`}>
                    {s.name}
                    {s.role ? ` · ${s.role}` : ""}
                    {s.firm ? ` · ${s.firm}` : ""} · {s.words}w
                  </span>
                ))}
              </div>
            </Panel>
            <p className="text-[11px] text-faint text-center max-w-3xl mx-auto">{a.method_note}</p>
          </>
        )}
      </div>
    </main>
  );
}

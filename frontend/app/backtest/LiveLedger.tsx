"use client";

import { useEffect, useState } from "react";
import { Panel, Stat } from "../components/Panel";
import { Markdown } from "../components/Markdown";
import { prob } from "../format";

const API_URL = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";

type Ledger = { summary: any; report_markdown: string; stale?: boolean };

/** The forward forecast ledger: the only record made on data nobody had seen when the engine was built. */
export function LiveLedger() {
  const [data, setData] = useState<Ledger | null>(null);
  const [state, setState] = useState<"loading" | "none" | "error" | "ok">("loading");
  const [open, setOpen] = useState(false);

  useEffect(() => {
    fetch(`${API_URL}/api/nifty/ledger`)
      .then(async (r) => {
        if (r.status === 404) return setState("none");
        if (!r.ok) return setState("error");
        setData(await r.json());
        setState("ok");
      })
      .catch(() => setState("error"));
  }, []);

  if (state === "loading" || state === "error") return null;
  const s = data?.summary;
  return (
    <Panel title="Live forecast record" eyebrow="Out of sample, for real">
      {state === "none" || !s ? (
        <p className="text-sm text-muted">
          Starting soon: every weekday evening the engine's forecast for the next session is committed to the{" "}
          <code className="font-mono text-amber">forecast-ledger</code> branch before that session trades, then scored. The backtest below was run on history the engine's authors had
          seen; this record is not.
        </p>
      ) : (
        <>
          <div className="grid grid-cols-1 md:grid-cols-3 gap-x-6">
            <div>
              <Stat label="Forecasts recorded" value={s.entries} />
              <Stat label="Since" value={s.first} />
              <Stat label="Scored / pending" value={`${s.scored} / ${s.pending}`} />
            </div>
            <div>
              <Stat
                label="Direction hit rate"
                value={s.hit_rate == null ? "N/A" : `${prob(s.hit_rate, 1)} (${prob(s.hit_ci95?.[0])}–${prob(s.hit_ci95?.[1])})`}
              />
              <Stat label="Up-day rate (no-skill bar)" value={prob(s.up_rate, 1)} />
            </div>
            <div>
              <Stat label="Brier skill vs climatology" value={s.brier_skill == null ? "N/A" : `${(s.brier_skill * 100).toFixed(1)}%`} />
              <Stat label="90% band coverage" value={prob(s.cov90, 1)} />
            </div>
          </div>
          {s.scored < 250 && (
            <p className="text-xs text-muted mt-3">
              {s.scored} scored sessions: too few to tell skill from luck (about 250 are needed before a hit rate's ±6pp interval means much).
            </p>
          )}
          {s.vs_backtest &&
            Object.entries(s.vs_backtest as Record<string, any>).map(([mode, r]) => (
              <p key={mode} className={`text-sm mt-2 ${r.departs_on?.length ? "text-amber" : "text-muted"}`}>
                <span className="font-mono">Against the backtest ({mode}, {r.n} scored):</span> {r.verdict}.
                {r.sigma_ratio && <> Forecast errors are {r.sigma_ratio.live.toFixed(2)}× the backtest's.</>}
              </p>
            ))}
          {data?.stale && <p className="text-xs text-amber mt-2">Showing the last copy fetched; the ledger could not be reached just now.</p>}
          {data?.report_markdown && (
            <div className="mt-3">
              <button onClick={() => setOpen((o) => !o)} className="font-mono text-xs text-amber hover:underline">
                {open ? "▾ Hide the ledger" : "▸ Show the ledger (LEDGER.md)"}
              </button>
              {open && (
                <div className="mt-3">
                  <Markdown text={data.report_markdown} />
                </div>
              )}
            </div>
          )}
        </>
      )}
    </Panel>
  );
}

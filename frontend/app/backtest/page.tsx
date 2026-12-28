"use client";

import { useEffect, useState } from "react";
import { Panel, Stat } from "../components/Panel";
import { LiveLedger } from "./LiveLedger";
import { Markdown } from "../components/Markdown";
import { fmt, prob } from "../format";
import { OverfittingAudit } from "./OverfittingAudit";

const API_URL = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";

export default function BacktestPage() {
  const [data, setData] = useState<{ summary: any; report_markdown: string } | null>(null);
  const [err, setErr] = useState<string | null>(null);

  useEffect(() => {
    fetch(`${API_URL}/api/nifty/backtest`)
      .then(async (r) => {
        const j = await r.json();
        if (!r.ok) throw new Error(j.detail || `Request failed (${r.status})`);
        setData(j);
      })
      .catch((e) => setErr(e.message || "Could not load the backtest."));
  }, []);

  const res = data?.summary?.results;
  const eod = res?.eod_next_session;
  const pre = res?.pre_open_same_session;
  return (
    <main className="min-h-screen pb-20">
      <div className="max-w-5xl mx-auto px-4 py-6 space-y-4">
        <div>
          <h1 className="font-mono text-sm tracking-widest text-ink uppercase">NIFTY 50 engine — 10-year walk-forward backtest</h1>
          <p className="text-xs text-muted mt-1">
            Every forecast below was made using only data available at the time: models were refitted on a rolling basis and scored on the following sessions. No setting was tuned on
            the test period, but the model design was chosen by people who knew how markets behaved over it; the audit below checks how much that matters.
          </p>
        </div>
        <LiveLedger />
        {err && <div className="bg-bear/10 border border-bear/30 rounded-lg px-4 py-3 text-sm text-bear font-mono">⚠ {err}</div>}
        {res && (
          <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
            <Panel title="End-of-day direction" eyebrow="Next session">
              <Stat label="Hit rate" value={prob(eod?.direction?.hit_rate, 1)} />
              <Stat label="Always-up baseline" value={prob(eod?.direction?.always_up_rate, 1)} />
              <Stat label="AUC" value={fmt(eod?.direction?.auc, 3)} />
              <Stat label="Brier skill" value={`${fmt((eod?.direction?.brier_skill ?? NaN) * 100, 2)}%`} />
            </Panel>
            <Panel title="Pre-open direction" eyebrow="With overnight cues">
              <Stat label="Hit rate" value={prob(pre?.direction?.hit_rate, 1)} tone="bull" />
              <Stat label="AUC" value={fmt(pre?.direction?.auc, 3)} />
              <Stat label="Brier skill" value={`${fmt((pre?.direction?.brier_skill ?? NaN) * 100, 2)}%`} />
              <Stat label="Gap direction" value={prob(res?.gap_model?.direction_hit_rate, 1)} />
              {pre?.conviction?.all?.days ? (
                <>
                  <Stat
                    label={`High-conviction days (P ≥ ${Math.round(pre.conviction.threshold * 100)}% / ≤ ${Math.round((1 - pre.conviction.threshold) * 100)}%)`}
                    value={`${prob(pre.conviction.all.hit_rate, 1)} on ${prob(pre.conviction.all.share_of_days, 0)} of days`}
                    tone="bull"
                  />
                  <Stat label="… 2016–21 / 2021–26" value={`${prob(pre.conviction.dev.hit_rate, 1)} / ${prob(pre.conviction.holdout.hit_rate, 1)}`} />
                  <Stat label="… open → close on those days" value={prob(pre.conviction.all.open_to_close_hit_rate, 1)} tone="bear" />
                  <p className="text-[11px] text-faint mt-2 leading-snug">
                    The high hit rate is mostly the overnight gap, which has already happened at 09:15; from the open the edge is close to a coin flip.
                  </p>
                </>
              ) : null}
            </Panel>
            <Panel title="Range calibration" eyebrow="EOD close bands">
              {["50%", "68%", "80%", "90%"].map((k) => (
                <Stat key={k} label={`${k} band coverage`} value={prob(eod?.distribution?.coverage?.[k]?.actual, 1)} />
              ))}
            </Panel>
          </div>
        )}
        <OverfittingAudit />
        {data?.report_markdown && (
          <Panel title="Full report" eyebrow="BACKTEST_REPORT.md">
            <Markdown text={data.report_markdown} />
          </Panel>
        )}
      </div>
    </main>
  );
}

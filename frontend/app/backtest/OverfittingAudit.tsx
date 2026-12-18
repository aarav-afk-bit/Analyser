"use client";

import { useEffect, useState } from "react";
import { Panel, Stat } from "../components/Panel";
import { Markdown } from "../components/Markdown";
import { fmt, prob } from "../format";

const API_URL = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";

type Audit = { summary: any; report_markdown: string; new_engines?: any; new_engines_markdown?: string };

/** Summary of scripts/overfit_check.py: leakage, placebos, sensitivity, PBO, deflated Sharpe. Hidden when absent. */
export function OverfittingAudit() {
  const [data, setData] = useState<Audit | null>(null);
  const [open, setOpen] = useState(false);
  const [openNew, setOpenNew] = useState(false);

  useEffect(() => {
    fetch(`${API_URL}/api/nifty/overfitting`)
      .then((r) => (r.ok ? r.json() : null))
      .then((j) => j && setData(j))
      .catch(() => undefined);
  }, []);

  if (!data?.summary) return null;
  const s = data.summary;
  const la = s.lookahead ?? {};
  const pl = s.placebo ?? {};
  const nulls = ["null1", "null2", "null3"].map((k) => pl[k]?.pre_auc).filter((v: unknown) => typeof v === "number");
  const share = s.sensitivity?.share_of_configs_beating_default ?? {};
  const pbo = s.pbo ?? {};
  const ds = s.deflated_sharpe ?? {};
  const ne = data.new_engines ?? null;
  const kp = ne?.kospi?.placebo ?? {};
  const cells: any[] = ne?.evt?.cells ?? [];
  const big = cells.filter((c) => c.window >= 750);
  const small = cells.filter((c) => c.window <= 600);
  const smile: any[] = ne?.smile?.table ?? [];
  const ratios = smile
    .filter((r) => r.model === "svi" || r.model === "heston")
    .map((r) => r.cv_t / r.in_t)
    .filter((v) => Number.isFinite(v));
  const wing = (m: string) => smile.filter((r) => r.model === m).map((r) => r.wing_t);

  return (
    <Panel title="Overfitting and leakage audit" eyebrow="Is the backtest real?">
      <div className="grid grid-cols-1 md:grid-cols-3 gap-x-6">
        <div>
          <Stat label="Lookahead test" value={la.passed ? "PASS (bit-identical)" : "FAIL"} tone={la.passed ? "bull" : "bear"} />
          <Stat label="Origins compared" value={fmt(la.origins_compared, 0)} />
          <Stat label="Pre-open AUC, real cues" value={fmt(pl.real?.pre_auc, 3)} tone="bull" />
          <Stat label="… cues shifted a year" value={fmt(pl.shifted?.pre_auc, 3)} />
          <Stat
            label="… null markets"
            value={nulls.length ? `${fmt(Math.min(...nulls), 3)}–${fmt(Math.max(...nulls), 3)}` : "N/A"}
          />
        </div>
        <div>
          <Stat label="Settings beating defaults (EOD AUC)" value={prob(share.eod_auc, 0)} />
          <Stat label="… (pre-open AUC)" value={prob(share.pre_auc, 0)} />
          <Stat label="… (volatility QLIKE)" value={prob(share.qlike, 0)} />
          <Stat label="PBO, pre-open / vol" value={`${fmt(pbo.pre_open_brier?.pbo, 2)} / ${fmt(pbo.volatility_qlike?.pbo, 2)}`} />
        </div>
        <div>
          <Stat label="Directional sim. Sharpe" value={fmt(ds.sharpe_annual, 2)} />
          <Stat label="Expected best from luck" value={fmt(ds.expected_max_sharpe_annual, 2)} />
          <Stat label="Deflated Sharpe probability" value={prob(ds.deflated_sharpe_prob, 0)} tone="bear" />
          <Stat label="Buy-and-hold Sharpe" value={fmt(ds.buy_and_hold_sharpe_annual, 2)} />
        </div>
      </div>
      {ne && (
        <div className="mt-4 border-t border-line pt-3">
          <div className="font-mono text-xs uppercase tracking-wider text-muted mb-1">Newer parts of the engine</div>
          <div className="grid grid-cols-1 md:grid-cols-3 gap-x-6">
            <div>
              <Stat
                label="KOSPI cue vs shuffled copies (z)"
                value={kp.dev ? `${fmt(-kp.dev.z, 1)} dev / ${fmt(-kp.holdout?.z, 1)} holdout` : "N/A"}
                tone={kp.dev && kp.dev.z < -2 ? "bull" : undefined}
              />
              <Stat label="Holdout looks so far" value="15 candidate changes" tone="bear" />
            </div>
            <div>
              <Stat
                label="EVT fits passing, ≥750 errors"
                value={big.length ? `${big.filter((c) => c.passes_all).length} / ${big.length}` : "N/A"}
                tone="bull"
              />
              <Stat
                label="… with ≤600 errors"
                value={small.length ? `${small.filter((c) => c.passes_all).length} / ${small.length}` : "N/A"}
                tone="bear"
              />
            </div>
            <div>
              <Stat
                label="Smile models: held-out ÷ in-sample error"
                value={ratios.length ? `${fmt(Math.min(...ratios), 2)}–${fmt(Math.max(...ratios), 2)}×` : "N/A"}
              />
              <Stat
                label="Wing error, quadratic vs SVI (vol pts)"
                value={smile.length ? `${fmt(Math.max(...wing("quadratic")), 1)} vs ${fmt(Math.max(...wing("svi")), 1)}` : "N/A"}
              />
            </div>
          </div>
          {data.new_engines_markdown && (
            <div className="mt-2">
              <button onClick={() => setOpenNew((o) => !o)} className="font-mono text-xs text-amber hover:underline">
                {openNew ? "▾ Hide the newer checks" : "▸ Show the newer checks (NEW_ENGINES_AUDIT.md)"}
              </button>
              {openNew && (
                <div className="mt-3">
                  <Markdown text={data.new_engines_markdown} />
                </div>
              )}
            </div>
          )}
        </div>
      )}
      {Array.isArray(s.verdict) && (
        <div className="mt-4 text-sm">
          <Markdown text={s.verdict.map((v: string) => `- ${v}`).join("\n")} />
        </div>
      )}
      {data.report_markdown && (
        <div className="mt-3">
          <button
            onClick={() => setOpen((o) => !o)}
            className="font-mono text-xs text-amber hover:underline"
          >
            {open ? "▾ Hide the full audit" : "▸ Show the full audit (OVERFITTING_REPORT.md)"}
          </button>
          {open && (
            <div className="mt-3">
              <Markdown text={data.report_markdown} />
            </div>
          )}
        </div>
      )}
    </Panel>
  );
}

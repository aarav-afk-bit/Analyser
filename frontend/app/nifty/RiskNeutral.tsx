"use client";

import { Area, CartesianGrid, ComposedChart, Legend, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { Panel, Stat } from "../components/Panel";
import { fmt, prob, pts } from "../format";
import type { NiftyData } from "./types";

const AXIS = { fontSize: 10, fill: "#7C8798", fontFamily: "var(--font-mono)" };
const GRID = "#1F2733";
const AMBER = "#F2A93C";
const MARKET = "#8FA3BF";
const MUTED = "#7C8798";

function Tip({ active, payload, label }: any) {
  if (!active || !payload?.length) return null;
  return (
    <div className="bg-panel border border-line rounded px-2 py-1 text-[11px] font-mono">
      <div className="text-faint">≈ {Math.round(label).toLocaleString("en-IN")}</div>
      {payload.map((p: any) => (
        <div key={p.dataKey} style={{ color: p.color }}>
          {p.name}: {Number(p.value).toFixed(2)}%
        </div>
      ))}
    </div>
  );
}

export function RiskNeutralPanel({ d }: { d: NiftyData }) {
  const rn = d.options.risk_neutral;
  if (!rn) return null;
  const lo = rn.curve[0].x;
  const hi = rn.curve[rn.curve.length - 1].x;
  return (
    <Panel title="Market vs engine distribution" eyebrow={`SVI risk-neutral density · expiry ${d.options.expiry}`}>
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
        <div className="lg:col-span-2">
          <div className="h-64" role="img" aria-label="Risk-neutral density implied by the option chain against the engine's simulated expiry distribution">
            <ResponsiveContainer>
              <ComposedChart data={rn.curve} margin={{ top: 20, right: 12, bottom: 0, left: 0 }}>
                <CartesianGrid stroke={GRID} vertical={false} />
                <Legend verticalAlign="top" align="right" height={20} iconType="plainline" wrapperStyle={{ fontSize: 11, color: MUTED, top: -4 }} />
                <XAxis dataKey="x" type="number" domain={[lo, hi]} tick={AXIS} tickFormatter={(v) => Math.round(v).toLocaleString("en-IN")} />
                <YAxis tick={AXIS} width={34} tickFormatter={(v) => `${v.toFixed(1)}%`} />
                <Tooltip content={<Tip />} />
                <ReferenceLine x={d.context.spot} stroke={MUTED} strokeDasharray="4 3" label={{ value: "spot", fill: MUTED, fontSize: 10, position: "top" }} />
                <Area dataKey="rn" name="Market (risk-neutral)" type="monotone" stroke={MARKET} fill={MARKET} fillOpacity={0.15} isAnimationActive={false} />
                <Area dataKey="engine" name="Engine" type="monotone" stroke={AMBER} fill={AMBER} fillOpacity={0.2} isAnimationActive={false} />
              </ComposedChart>
            </ResponsiveContainer>
          </div>
          <div className="overflow-x-auto scrollbar-thin mt-3">
            <table className="w-full text-xs font-mono">
              <thead>
                <tr className="text-faint text-left border-b border-line">
                  <th className="py-1.5 pr-3 font-normal">Quantile</th>
                  {rn.quantiles.map((q) => (
                    <th key={q.q} className="py-1.5 pr-3 font-normal text-right">{Math.round(q.q * 100)}%</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                <tr className="border-b border-line/60">
                  <td className="py-1.5 pr-3 text-muted">Market</td>
                  {rn.quantiles.map((q) => (
                    <td key={q.q} className="py-1.5 pr-3 text-right text-muted">{pts(q.rn)}</td>
                  ))}
                </tr>
                <tr className="border-b border-line/60">
                  <td className="py-1.5 pr-3 text-ink">Engine</td>
                  {rn.quantiles.map((q) => (
                    <td key={q.q} className="py-1.5 pr-3 text-right text-ink">{pts(q.engine)}</td>
                  ))}
                </tr>
              </tbody>
            </table>
          </div>
        </div>
        <div>
          <Stat label="Spread to expiry (ann.) market / engine" value={`${fmt(rn.vol_ann_rn * 100, 1)} / ${fmt(rn.vol_ann_engine * 100, 1)}%`} />
          <Stat label="Log-return skew market / engine" value={`${fmt(rn.skew_rn, 2)} / ${fmt(rn.skew_engine, 2)}`} />
          {rn.tails.map((t) => (
            <Stat
              key={t.move_sd}
              label={`P(below ${pts(t.below)}) market / engine`}
              value={`${prob(t.p_below_rn)} / ${prob(t.p_below_engine)}`}
            />
          ))}
          <Stat label="SVI fit error" value={`${fmt(rn.rmse_vol_pts, 2)} vol pts · ${rn.n_quotes} quotes`} />
          <Stat
            label="Butterfly arbitrage"
            value={rn.butterfly.arbitrage_free ? (rn.repaired ? "none (after repair)" : "none") : "present"}
            tone={rn.butterfly.arbitrage_free ? "default" : "amber"}
          />
        </div>
      </div>
      <p className="text-[11px] text-muted mt-3">{rn.read}</p>
    </Panel>
  );
}

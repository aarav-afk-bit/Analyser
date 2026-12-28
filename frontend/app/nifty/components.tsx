"use client";

import {
  Area,
  CartesianGrid,
  ComposedChart,
  Line,
  Legend,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { Panel, Stat } from "../components/Panel";
import { RangeGauge } from "../components/Gauge";
import { fmt, isNum, prob, pts, rupees } from "../format";
import type { LadderRow, NiftyData, Recommendation, SessionForecast, StrategyRow, TouchRow } from "./types";

const AXIS = { fontSize: 10, fill: "#7C8798", fontFamily: "var(--font-mono)" };
const GRID = "#1F2733";
const BULL = "#3DDC8A";
const BEAR = "#FF6B5D";
const AMBER = "#F2A93C";
const MUTED = "#7C8798";

function Box({ active, payload, label, digits = 0, labelFmt }: any) {
  if (!active || !payload?.length) return null;
  return (
    <div className="bg-panel2 border border-line rounded-md px-3 py-2 text-xs font-mono">
      <div className="text-muted mb-1">{labelFmt ? labelFmt(label) : label}</div>
      {payload.map((p: any) => (
        <div key={p.dataKey + p.name} style={{ color: p.color || p.stroke }}>
          {p.name}: {typeof p.value === "number" ? p.value.toLocaleString("en-IN", { maximumFractionDigits: digits }) : p.value}
        </div>
      ))}
    </div>
  );
}

function callTone(call: string): string {
  if (call.startsWith("Up")) return "text-bull";
  if (call.startsWith("Down")) return "text-bear";
  return "text-amber";
}

/** Horizontal fan: 90 / 80 / 50 % ranges with the median, the reference close and spot marked. */
export function FanBar({ s, refClose, spot, lo, hi }: { s: SessionForecast; refClose: number; spot: number; lo: number; hi: number }) {
  const x = (v: number) => `${Math.max(0, Math.min(100, ((v - lo) / (hi - lo || 1)) * 100))}%`;
  const w = (a: number, b: number) => `${Math.max(0, ((b - a) / (hi - lo || 1)) * 100)}%`;
  return (
    <div className="mt-3" aria-label="Forecast range fan">
      <div className="relative h-7 rounded bg-panel2 border border-line overflow-hidden">
        <div className="absolute inset-y-0 bg-amber/10" style={{ left: x(s.range_90[0]), width: w(s.range_90[0], s.range_90[1]) }} />
        <div className="absolute inset-y-1 bg-amber/20" style={{ left: x(s.range_80[0]), width: w(s.range_80[0], s.range_80[1]) }} />
        <div className="absolute inset-y-2 bg-amber/40 rounded-sm" style={{ left: x(s.range_50[0]), width: w(s.range_50[0], s.range_50[1]) }} />
        <div className="absolute inset-y-0 w-0.5 bg-amber" style={{ left: x(s.median) }} title="Median" />
        <div className="absolute inset-y-0 w-px bg-ink/70 border-dashed" style={{ left: x(refClose) }} title="Reference close" />
        {Math.abs(spot - refClose) > 0.5 && <div className="absolute inset-y-0 w-px bg-bull" style={{ left: x(spot) }} title="Spot" />}
      </div>
      <div className="flex justify-between text-[10px] font-mono text-faint mt-1">
        <span>{pts(s.range_90[0])}</span>
        <span>90% · 80% · 50% bands · median</span>
        <span>{pts(s.range_90[1])}</span>
      </div>
    </div>
  );
}

export function ForecastCard({ s, d, title, lo, hi }: { s: SessionForecast; d: NiftyData; title: string; lo: number; hi: number }) {
  const ctx = d.context;
  const isS2 = s.label === "Session 2";
  const pUp = ctx.mode === "live" && !isS2 ? s.p_up_vs_spot : s.p_up;
  const pLabel = ctx.mode === "live" && !isS2 ? `P(close > spot ${pts(ctx.spot)})` : `P(close > ${pts(ctx.prev_close)})`;
  const change = ((s.median / ctx.prev_close) - 1) * 100;
  return (
    <Panel title={title} eyebrow={s.date}>
      <div className="flex items-end justify-between gap-4">
        <div>
          <div className="text-[10px] font-mono text-faint uppercase tracking-widest">Median close</div>
          <div className="text-3xl font-mono text-amber">{pts(s.median)}</div>
          <div className={`text-xs font-mono ${change >= 0 ? "text-bull" : "text-bear"}`}>
            {change >= 0 ? "+" : ""}
            {change.toFixed(2)}% vs {pts(ctx.prev_close)}
          </div>
        </div>
        <div className="text-right">
          <div className="text-[10px] font-mono text-faint uppercase tracking-widest">{pLabel}</div>
          <div className={`text-2xl font-mono ${pUp >= 0.55 ? "text-bull" : pUp <= 0.45 ? "text-bear" : "text-ink"}`}>{prob(pUp)}</div>
          <div className={`text-xs font-mono ${callTone(isS2 ? s.direction_call_session_only || "" : s.direction_call)}`}>
            {isS2 ? `Session alone: ${s.direction_call_session_only} (${prob(s.p_up_session_only)})` : s.direction_call}
          </div>
        </div>
      </div>
      {!isS2 && s.conviction && (
        <p className={`text-xs mt-2 leading-snug ${s.conviction.high ? "text-amber" : "text-faint"}`}>
          {s.conviction.high && <span className="font-mono uppercase tracking-wider mr-1">High conviction ·</span>}
          {s.conviction.read}
        </p>
      )}
      <FanBar s={s} refClose={ctx.prev_close} spot={ctx.spot} lo={lo} hi={hi} />
      <div className="mt-3">
        <Stat label="50% range" value={`${pts(s.range_50[0])} – ${pts(s.range_50[1])}`} />
        <Stat label="80% range" value={`${pts(s.range_80[0])} – ${pts(s.range_80[1])}`} />
        <Stat label="90% range" value={`${pts(s.range_90[0])} – ${pts(s.range_90[1])}`} />
        <Stat label="Median high / low" value={`${pts(s.high.p50)} / ${pts(s.low.p50)}`} />
        <Stat label="High 80% band" value={`${pts(s.high.p10)} – ${pts(s.high.p90)}`} />
        <Stat label="Low 80% band" value={`${pts(s.low.p10)} – ${pts(s.low.p90)}`} />
        <Stat label="Expected high–low range" value={`${pts(s.expected_range_pts)} pts`} />
      </div>
      <p className="text-[11px] text-faint mt-2 leading-snug">{s.method}</p>
    </Panel>
  );
}

export function DistributionChart({ s1, s2, refClose }: { s1: SessionForecast; s2: SessionForecast; refClose: number }) {
  const a = s1.histogram.map((h) => ({ x: h.x, s1: h.p * 100 }));
  const b = s2.histogram.map((h) => ({ x: h.x, s2: h.p * 100 }));
  const all = [...a, ...b];
  const lo = Math.min(...all.map((r) => r.x));
  const hi = Math.max(...all.map((r) => r.x));
  return (
    <div className="h-64" role="img" aria-label="Simulated closing-price distributions for the next two sessions">
      <ResponsiveContainer>
        <ComposedChart margin={{ top: 20, right: 12, bottom: 0, left: 0 }}>
          <CartesianGrid stroke={GRID} vertical={false} />
          <Legend verticalAlign="top" align="right" height={20} iconType="plainline" wrapperStyle={{ fontSize: 11, color: "#7C8798", top: -4 }} />
          <XAxis dataKey="x" type="number" domain={[lo, hi]} tick={AXIS} tickFormatter={(v) => Math.round(v).toLocaleString("en-IN")} allowDuplicatedCategory={false} />
          <YAxis tick={AXIS} width={34} tickFormatter={(v) => `${v.toFixed(1)}%`} />
          <Tooltip content={<Box digits={2} labelFmt={(v: number) => `≈ ${Math.round(v).toLocaleString("en-IN")}`} />} />
          <ReferenceLine x={refClose} stroke={MUTED} strokeDasharray="4 3" label={{ value: "prev close", fill: MUTED, fontSize: 10, position: "top" }} />
          <Area data={a} dataKey="s1" name={`Session 1 (${s1.date})`} type="monotone" stroke={AMBER} fill={AMBER} fillOpacity={0.25} isAnimationActive={false} />
          <Area data={b} dataKey="s2" name={`Session 2 (${s2.date})`} type="monotone" stroke="#8FA3BF" fill="#8FA3BF" fillOpacity={0.12} isAnimationActive={false} />
        </ComposedChart>
      </ResponsiveContainer>
    </div>
  );
}

function ProbBar({ p, tone }: { p: number | null | undefined; tone: "bull" | "bear" | "amber" }) {
  const v = isNum(p) ? Math.max(0, Math.min(1, p)) : 0;
  const c = tone === "bull" ? "bg-bull/70" : tone === "bear" ? "bg-bear/70" : "bg-amber/70";
  return (
    <div className="flex items-center gap-2 min-w-[110px]">
      <div className="flex-1 h-1.5 bg-panel2 rounded-full overflow-hidden border border-line">
        <div className={`h-full ${c}`} style={{ width: `${v * 100}%` }} />
      </div>
      <span className="w-10 text-right">{prob(p)}</span>
    </div>
  );
}

export function LevelsTable({ rows, spot }: { rows: TouchRow[]; spot: number }) {
  let spotDrawn = false;
  return (
    <div className="overflow-x-auto scrollbar-thin">
      <table className="w-full text-xs font-mono">
        <thead>
          <tr className="text-faint text-left border-b border-line">
            <th className="py-1.5 pr-3 font-normal">Level</th>
            <th className="py-1.5 pr-3 font-normal text-right">Price</th>
            <th className="py-1.5 pr-3 font-normal">P(touch) session 1</th>
            <th className="py-1.5 pr-3 font-normal">P(close beyond)</th>
            <th className="py-1.5 font-normal">P(touch) in 2 sessions</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((r, i) => {
            const marker = !spotDrawn && r.price < spot;
            if (marker) spotDrawn = true;
            return [
              marker ? (
                <tr key={`spot${i}`} className="border-b border-amber/40">
                  <td colSpan={5} className="py-1 text-amber text-[10px] tracking-widest">— SPOT {pts(spot)} —</td>
                </tr>
              ) : null,
              <tr key={i} className="border-b border-line/60">
                <td className={`py-1.5 pr-3 ${r.side === "above" ? "text-bear/90" : "text-bull/90"}`}>{r.level}</td>
                <td className="py-1.5 pr-3 text-right text-ink">{pts(r.price)}</td>
                <td className="py-1.5 pr-3 text-muted"><ProbBar p={r.p_touch} tone="amber" /></td>
                <td className="py-1.5 pr-3 text-muted"><ProbBar p={r.p_close_beyond} tone={r.side === "above" ? "bull" : "bear"} /></td>
                <td className="py-1.5 text-muted"><ProbBar p={r.p_touch_2_sessions} tone="amber" /></td>
              </tr>,
            ];
          })}
        </tbody>
      </table>
    </div>
  );
}

export function PayoffChart({ rec, spot }: { rec: Recommendation; spot: number }) {
  return (
    <div className="h-48" role="img" aria-label={`Payoff of ${rec.name} at expiry and at the next session close`}>
      <ResponsiveContainer>
        <LineChart data={rec.payoff} margin={{ top: 6, right: 10, bottom: 0, left: 0 }}>
          <CartesianGrid stroke={GRID} vertical={false} />
          <XAxis dataKey="spot" type="number" domain={["dataMin", "dataMax"]} tick={AXIS} tickFormatter={(v) => Math.round(v).toLocaleString("en-IN")} />
          <YAxis tick={AXIS} width={44} />
          <Tooltip content={<Box digits={1} labelFmt={(v: number) => `NIFTY ${Math.round(v).toLocaleString("en-IN")}`} />} />
          <ReferenceLine y={0} stroke={MUTED} />
          <ReferenceLine x={spot} stroke={AMBER} strokeDasharray="4 3" />
          <Line dataKey="expiry" name="At expiry (pts/unit)" stroke={BULL} dot={false} strokeWidth={2} isAnimationActive={false} />
          <Line dataKey="next_session" name="At session-1 close" stroke="#8FA3BF" dot={false} strokeDasharray="5 4" isAnimationActive={false} />
        </LineChart>
      </ResponsiveContainer>
    </div>
  );
}

function RecCard({ r, idx, spot, lot }: { r: Recommendation; idx: number; spot: number; lot: number }) {
  const sz = r.sizing;
  return (
    <div className="border border-line rounded-lg p-3 bg-panel2/40">
      <div className="flex items-baseline justify-between gap-2">
        <h3 className="text-sm text-ink font-medium">
          <span className="text-amber font-mono mr-2">#{idx}</span>
          {r.name}
        </h3>
        <span className="text-[10px] font-mono text-faint uppercase">{r.bias} · judged at {r.horizon === "expiry" ? "expiry" : "session-1 close"}</span>
      </div>
      <ul className="mt-2 space-y-0.5">
        {r.legs.map((l, i) => (
          <li key={i} className={`text-xs font-mono ${l.startsWith("BUY") ? "text-bull" : "text-bear"}`}>{l}</li>
        ))}
      </ul>
      <div className="grid grid-cols-2 sm:grid-cols-4 gap-x-4 mt-2">
        <Stat label="EV after costs" value={`${fmt(r.ev_pts, 1)} pts`} tone={r.ev_pts >= 0 ? "bull" : "bear"} />
        <Stat label="P(profit)" value={prob(r.pop)} />
        <Stat label="Max loss" value={`${fmt(r.max_loss_pts, 0)} pts`} tone="bear" />
        <Stat label="Max profit" value={r.max_profit_pts === null ? "unlimited" : `${fmt(r.max_profit_pts, 0)} pts`} />
      </div>
      <div className="text-xs text-muted mt-1 font-mono">
        Edge {fmt(r.edge_pct_of_risk, 1)}% of risk · breakevens {r.breakevens.map((b) => pts(b)).join(", ")} · lot {lot}
      </div>
      <div className={`mt-2 text-xs rounded px-2 py-1.5 ${sz.lots ? "bg-bull/10 text-bull" : "bg-amber/10 text-amber"}`}>
        {sz.lots
          ? `Size: ${sz.lots} lot(s) = ${sz.quantity} units · max loss ${rupees(sz.max_loss_rupees)} (budget ${rupees(sz.risk_budget_rupees)})`
          : sz.note}
      </div>
      <PayoffChart rec={r} spot={spot} />
      <ul className="list-disc pl-5 mt-2 space-y-0.5 text-xs text-muted">
        {r.exit_plan.map((x, i) => <li key={i}>{x}</li>)}
      </ul>
    </div>
  );
}

export function OptionsDesk({ d }: { d: NiftyData }) {
  const o = d.options;
  const a = o.analytics || {};
  return (
    <Panel title="Options desk" eyebrow={`Expiry ${o.expiry}`}>
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
        <div>
          <Stat label="Chain" value={o.chain_is_model ? "MODEL (BS from VIX)" : o.chain_source.toUpperCase()} tone={o.chain_is_model ? "amber" : "default"} />
          <Stat label="Sessions to expiry" value={o.sessions_to_expiry} />
          <Stat label="ATM IV" value={`${fmt(o.atm_iv * 100, 1)}%`} />
          <Stat label="Forecast vol to expiry" value={`${fmt(o.forecast_vol_to_expiry_ann * 100, 1)}%`} />
          <Stat label="Forecast / IV" value={fmt(o.vol_ratio, 2)} tone={o.vol_ratio < 0.9 ? "bear" : o.vol_ratio > 1.1 ? "bull" : "default"} />
          <Stat label="1σ move to expiry" value={`±${pts(o.expected_move_to_expiry_pts)} pts`} />
          {isNum(a.atm_straddle) && <Stat label="ATM straddle" value={`${fmt(a.atm_straddle, 1)} (${pts(a.atm_strike)})`} />}
          {isNum(a.pcr_oi) && <Stat label="PCR (OI)" value={fmt(a.pcr_oi, 2)} />}
          {isNum(a.max_pain) && <Stat label="Max pain" value={pts(a.max_pain)} />}
          {a.pcr_read && <p className="text-[11px] text-muted mt-1">{a.pcr_read}</p>}
          {a.smile && (
            <Stat
              label="Fitted smile (−1σ / ATM / +1σ)"
              value={`${fmt(a.smile.iv_down_1sd * 100, 1)} / ${fmt(a.smile.atm_iv * 100, 1)} / ${fmt(a.smile.iv_up_1sd * 100, 1)}%`}
            />
          )}
          {a.heston && (
            <>
              <Stat
                label="Heston: avg vol to expiry / vol-of-vol / ρ"
                value={`${fmt(a.heston.avg_vol_to_expiry * 100, 1)}% / ${fmt(a.heston.sigma, 2)} / ${fmt(a.heston.rho, 2)}`}
                tone={a.heston.at_bounds?.length ? "amber" : "default"}
              />
              <Stat label="Heston fit error" value={`${fmt(a.heston.rmse_vol_pts, 2)} vol pts`} />
            </>
          )}
          {a.oi_note && <p className="text-[11px] text-faint mt-1">{a.oi_note}</p>}
          <div className="mt-3 text-xs text-ink">
            View: <span className="text-amber">{o.view_direction}</span> · {o.view_volatility}
          </div>
        </div>
        <div className="lg:col-span-2 space-y-3">
          {o.recommendations.length ? (
            o.recommendations.map((r, i) => <RecCard key={r.name} r={r} idx={i + 1} spot={d.context.spot} lot={o.lot_size} />)
          ) : (
            <div className="border border-amber/30 bg-amber/5 rounded-lg p-4">
              <div className="text-amber font-mono text-sm">STAND ASIDE</div>
              <p className="text-xs text-muted mt-1">Nothing clears the edge-after-costs hurdle under the engine&apos;s forecast distribution.</p>
            </div>
          )}
        </div>
      </div>
      {o.notes.length > 0 && (
        <div className="mt-4 space-y-1.5">
          {o.notes.map((n, i) => (
            <p key={i} className="text-[11px] text-muted border-l-2 border-amber/50 pl-2">{n}</p>
          ))}
        </div>
      )}
      <details className="mt-4">
        <summary className="text-xs text-muted cursor-pointer hover:text-ink">All strategies evaluated ({o.ranked.length})</summary>
        <StrategyTable rows={o.ranked} />
      </details>
    </Panel>
  );
}

function StrategyTable({ rows }: { rows: StrategyRow[] }) {
  return (
    <div className="overflow-x-auto scrollbar-thin mt-2">
      <table className="w-full text-xs font-mono">
        <thead>
          <tr className="text-faint text-left border-b border-line">
            {["Strategy", "Bias", "Horizon", "EV (pts)", "P(profit)", "Edge % risk", "CVaR 5%", "Max loss", "Δ/lot", "Θ/lot/day", "Vega/lot"].map((h) => (
              <th key={h} className="py-1.5 pr-3 font-normal whitespace-nowrap">{h}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((r) => (
            <tr key={r.name} className="border-b border-line/60 last:border-b-0">
              <td className="py-1.5 pr-3 text-ink whitespace-nowrap">{r.name}</td>
              <td className="py-1.5 pr-3 text-muted">{r.bias}</td>
              <td className="py-1.5 pr-3 text-muted">{r.horizon}</td>
              <td className={`py-1.5 pr-3 ${r.ev_pts >= 0 ? "text-bull" : "text-bear"}`}>{fmt(r.ev_pts, 1)}</td>
              <td className="py-1.5 pr-3 text-muted">{prob(r.pop)}</td>
              <td className="py-1.5 pr-3 text-muted">{fmt(r.edge_pct_of_risk, 1)}</td>
              <td className="py-1.5 pr-3 text-bear/80">{fmt(r.cvar5_pts, 0)}</td>
              <td className="py-1.5 pr-3 text-muted">{fmt(r.max_loss_pts, 0)}</td>
              <td className="py-1.5 pr-3 text-muted">{fmt(r.greeks_per_lot?.delta, 1)}</td>
              <td className="py-1.5 pr-3 text-muted">{fmt(r.greeks_per_lot?.theta, 0)}</td>
              <td className="py-1.5 text-muted">{fmt(r.greeks_per_lot?.vega, 0)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export function VolDesk({ d }: { d: NiftyData }) {
  const v = d.volatility;
  const term = v.garch.term_structure_ann_pct.map((x, i) => ({ day: i + 1, vol: x }));
  return (
    <Panel title="Volatility desk" eyebrow="GARCH · HAR · VIX">
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
        <div>
          <Stat label="Forecast (next session, ann.)" value={`${fmt(v.forecast_next_session_ann_pct, 1)}%`} tone="amber" />
          <Stat label="Avg absolute move" value={`${pts(v.expected_daily_move_pts)} pts`} />
          <Stat label="India VIX" value={fmt(v.vix.current, 2)} />
          <Stat label="VIX 1-yr percentile" value={isNum(v.vix.percentile) ? `${fmt(v.vix.percentile, 0)}` : "N/A"} />
          <Stat label="Forecast / VIX" value={fmt(v.forecast_vs_vix, 2)} />
          <Stat label="VRP ratio (realised / VIX)" value={fmt(v.vix.vrp_ratio, 2)} />
          {Object.entries(v.components_ann_pct).map(([k, x]) => (
            <Stat key={k} label={k} value={isNum(x) ? `${x.toFixed(1)}%` : "N/A"} />
          ))}
          <Stat label="Blend weights G/H/V" value={["garch", "har", "vix"].map((k) => prob(v.blend_weights[k])).join(" / ")} />
          <Stat label="GARCH persistence / half-life" value={`${fmt(v.garch.persistence, 3)} / ${fmt(v.garch.half_life_days, 1)}d`} />
          <Stat label="Leverage effect γ" value={fmt(v.garch.gamma, 3)} />
          <Stat label="Jumps per year (Merton)" value={fmt(v.jumps.jumps_per_year, 1)} />
          {v.rough && <Stat label="Roughness: Hurst H / vol-of-vol ν" value={`${fmt(v.rough.H, 2)} / ${fmt(v.rough.nu, 2)}`} />}
          {v.realized_garch && (
            <Stat
              label="Realized GARCH: persistence / leverage τ₁"
              value={`${fmt(v.realized_garch.persistence, 3)} / ${fmt(v.realized_garch.tau1, 3)}`}
            />
          )}
          {v.read && <p className="text-[11px] text-muted mt-2">{v.read}.</p>}
          {v.rough && <p className="text-[11px] text-faint mt-1">{v.rough.read}</p>}
          {v.realized_garch && <p className="text-[11px] text-faint mt-1">{v.realized_garch.read}</p>}
        </div>
        <div>
          <div className="text-[10px] font-mono text-faint uppercase tracking-widest mb-2">Volatility cone (realised, annualised)</div>
          <div className="space-y-3">
            {v.cone.map((c) => (
              <div key={c.window}>
                <RangeGauge
                  low={c.min * 100}
                  high={Math.min(c.max, c.p90 * 1.6) * 100}
                  value={c.current * 100}
                  leftLabel={`${c.window}d · min ${(c.min * 100).toFixed(1)}%`}
                  rightLabel={`now ${(c.current * 100).toFixed(1)}% (p${c.percentile.toFixed(0)})`}
                  zoneLow={c.p10 * 100}
                  zoneHigh={c.p90 * 100}
                />
              </div>
            ))}
          </div>
        </div>
        <div>
          <div className="text-[10px] font-mono text-faint uppercase tracking-widest mb-2">GARCH term structure (calibrated)</div>
          <div className="h-48">
            <ResponsiveContainer>
              <LineChart data={term} margin={{ top: 6, right: 8, bottom: 0, left: 0 }}>
                <CartesianGrid stroke={GRID} vertical={false} />
                <XAxis dataKey="day" tick={AXIS} />
                <YAxis tick={AXIS} width={40} tickCount={3} domain={[(lo: number) => Math.floor((isNum(v.vix.current) ? Math.min(lo, v.vix.current) : lo) * 2) / 2, (hi: number) => Math.ceil((isNum(v.vix.current) ? Math.max(hi, v.vix.current) : hi) * 2) / 2]} tickFormatter={(x) => `${x.toFixed(1)}%`} />
                <Tooltip content={<Box digits={1} labelFmt={(x: number) => `Session +${x}`} />} />
                {isNum(v.vix.current) && <ReferenceLine y={v.vix.current} stroke={MUTED} strokeDasharray="4 3" label={{ value: "VIX", fill: MUTED, fontSize: 10 }} />}
                <Line dataKey="vol" name="Ann. vol %" stroke={AMBER} dot={false} isAnimationActive={false} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>
    </Panel>
  );
}

const REGIME_COLORS = ["#3DDC8A", "#F2A93C", "#FF6B5D", "#8FA3BF", "#B48CFF"];

export function Regimes({ d }: { d: NiftyData }) {
  const { hmm, markov } = d.regimes;
  const hist = hmm.history;
  return (
    <Panel title="Regimes" eyebrow="HMM · Markov chain">
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div>
          <div className="text-xs text-ink mb-2">
            Hidden Markov model: <span className="text-amber">{hmm.current_label}</span>
          </div>
          {hmm.labels.map((l, i) => (
            <div key={l} className="flex items-center gap-2 text-xs font-mono mb-1">
              <span className="w-3 h-3 rounded-sm" style={{ background: REGIME_COLORS[i] }} />
              <span className="w-40 text-muted truncate">{l}</span>
              <div className="flex-1 h-1.5 bg-panel2 rounded-full overflow-hidden border border-line">
                <div className="h-full" style={{ width: `${hmm.current_probs[i] * 100}%`, background: REGIME_COLORS[i] }} />
              </div>
              <span className="w-10 text-right text-ink">{prob(hmm.current_probs[i])}</span>
              <span className="w-20 text-right text-faint">{fmt(hmm.vol_annual[i] * 100, 0)}% vol</span>
            </div>
          ))}
          <div className="text-[10px] font-mono text-faint uppercase tracking-widest mt-3 mb-1">Most likely regime, last {hist.length} sessions</div>
          <div className="flex h-4 rounded overflow-hidden border border-line" role="img" aria-label="Regime history">
            {hist.map((h, i) => (
              <div key={i} title={`${h.date}: ${hmm.labels[h.regime]}`} style={{ flex: 1, background: REGIME_COLORS[h.regime] }} />
            ))}
          </div>
          <div className="flex justify-between text-[10px] font-mono text-faint mt-1">
            <span>{hist[0]?.date}</span>
            <span>{hist[hist.length - 1]?.date}</span>
          </div>
        </div>
        <div>
          <div className="text-xs text-ink mb-2">
            Markov chain (5 states of today&apos;s standardised move): today = <span className="text-amber">{markov.current_label}</span>
          </div>
          <div className="overflow-x-auto scrollbar-thin">
            <table className="text-[11px] font-mono w-full">
              <thead>
                <tr className="text-faint">
                  <th className="text-left font-normal pr-2">from \ to</th>
                  {markov.labels.map((l) => <th key={l} className="font-normal px-1">{l}</th>)}
                  <th className="font-normal px-1">P(up next)</th>
                </tr>
              </thead>
              <tbody>
                {markov.transition_matrix.map((row, i) => (
                  <tr key={i} className={i === markov.current_state ? "outline outline-1 outline-amber/60" : ""}>
                    <td className="pr-2 text-muted whitespace-nowrap">{markov.labels[i]}</td>
                    {row.map((p, j) => (
                      <td key={j} className="px-1 py-0.5 text-center text-ink" style={{ background: `rgba(242,169,60,${Math.min(0.6, p * 1.2)})` }}>
                        {(p * 100).toFixed(0)}
                      </td>
                    ))}
                    <td className="px-1 text-center text-muted">{prob(markov.next_p_up_by_state ? markov.next_p_up_by_state[i] : row.reduce((a, p, j) => a + p * markov.state_up_freq[j], 0))}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="text-[11px] text-muted mt-2">
            Next-session P(up) from today&apos;s state {prob(markov.next_p_up)} vs unconditional {prob(markov.unconditional_p_up)}; independence test p = {fmt(markov.p_value, 3)}.
          </p>
        </div>
      </div>
      <p className="text-[11px] text-faint mt-3">{d.regimes.note}</p>
    </Panel>
  );
}

export function ModelTable({ d }: { d: NiftyData }) {
  const m = d.models;
  return (
    <Panel title="Model stack" eyebrow="Weighted by trailing skill">
      <div className="overflow-x-auto scrollbar-thin">
        <table className="w-full text-xs font-mono">
          <thead>
            <tr className="text-faint text-left border-b border-line">
              <th className="py-1.5 pr-3 font-normal">Model</th>
              <th className="py-1.5 pr-3 font-normal text-right">Signal (σ)</th>
              <th className="py-1.5 pr-3 font-normal text-right">Trailing IC</th>
              <th className="py-1.5 font-normal">Weight</th>
            </tr>
          </thead>
          <tbody>
            {m.rows.map((r) => (
              <tr key={r.key} className="border-b border-line/60 last:border-b-0">
                <td className="py-1.5 pr-3 text-ink">{r.model}</td>
                <td className={`py-1.5 pr-3 text-right ${r.view === "up" ? "text-bull" : r.view === "down" ? "text-bear" : "text-muted"}`}>
                  {isNum(r.signal_z) ? `${r.signal_z >= 0 ? "+" : ""}${r.signal_z.toFixed(3)}` : "N/A"}
                </td>
                <td className={`py-1.5 pr-3 text-right ${isNum(r.trailing_ic) && r.trailing_ic > 0 ? "text-bull" : "text-muted"}`}>
                  {isNum(r.trailing_ic) ? r.trailing_ic.toFixed(3) : "—"}
                </td>
                <td className="py-1.5">
                  {isNum(r.weight) ? <ProbBar p={r.weight} tone="amber" /> : <span className="text-faint">pre-open input</span>}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="text-[11px] text-muted mt-2">
        Combined {fmt(m.combined_signal, 3)}σ → calibrated {fmt(m.final_z, 3)}σ (slope {fmt(m.calibration_slope, 2)}). {m.note}
      </p>
    </Panel>
  );
}

export function TrackRecord({ d }: { d: NiftyData }) {
  const t = d.track_record;
  const b = d.backtest;
  return (
    <Panel title="Track record" eyebrow="Out-of-sample only">
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        <div>
          <div className="text-[10px] font-mono text-faint uppercase tracking-widest mb-1">This run (last {t.eod?.n ?? 0} sessions)</div>
          {t.eod && (
            <>
              <Stat label="EOD hit rate (95% CI)" value={`${prob(t.eod.hit_rate, 1)} (${prob(t.eod.hit_ci95[0])}–${prob(t.eod.hit_ci95[1])})`} />
              <Stat label="Always-up baseline" value={prob(t.eod.always_up_rate, 1)} />
              <Stat label="AUC / Brier skill" value={`${fmt(t.eod.auc, 3)} / ${fmt(t.eod.brier_skill * 100, 1)}%`} />
              <Stat label="80% / 90% band coverage" value={`${prob(t.eod.cov80, 1)} / ${prob(t.eod.cov90, 1)}`} />
            </>
          )}
          {t.pre_open && (
            <>
              <Stat label="Pre-open hit rate" value={`${prob(t.pre_open.hit_rate, 1)} (AUC ${fmt(t.pre_open.auc, 3)})`} />
              <Stat label="Pre-open 80% coverage" value={prob(t.pre_open.cov80, 1)} />
            </>
          )}
          {t.recent && (
            <div className="flex gap-1 mt-3" aria-label="Last 10 end-of-day direction calls">
              {t.recent.map((r) => (
                <div key={r.date} title={`${r.date}: P(up) ${prob(r.p_up)}, actual ${r.realized_pct.toFixed(2)}%`} className={`flex-1 h-5 rounded-sm ${r.hit ? "bg-bull/60" : "bg-bear/60"}`} />
              ))}
            </div>
          )}
        </div>
        <div>
          <div className="text-[10px] font-mono text-faint uppercase tracking-widest mb-1">
            10-year walk-forward backtest {b?.period ? `(${b.period.first_forecast_for} → ${b.period.last_forecast_for})` : ""}
          </div>
          {b ? (
            <>
              <Stat label="EOD next-day hit rate" value={`${prob(b.eod_hit_rate, 1)} vs always-up ${prob(b.eod_always_up, 1)}`} />
              <Stat label="EOD AUC" value={fmt(b.eod_auc, 3)} />
              <Stat label="Pre-open hit rate / AUC" value={`${prob(b.pre_open_hit_rate, 1)} / ${fmt(b.pre_open_auc, 3)}`} />
              <Stat label="Gap direction" value={prob(b.gap_direction_hit_rate, 1)} />
              {b.eod_coverage && (
                <Stat label="Range coverage 50/80/90%" value={["50%", "80%", "90%"].map((k) => prob(b.eod_coverage?.[k], 1)).join(" / ")} />
              )}
              <a href="/backtest" className="text-xs text-amber underline mt-2 inline-block">Read the full backtest report →</a>
            </>
          ) : (
            <p className="text-xs text-muted">No backtest summary found on the server.</p>
          )}
        </div>
      </div>
    </Panel>
  );
}

export function NiftyChart({ data }: { data: Record<string, any>[] }) {
  if (!data?.length) return null;
  const step = Math.max(1, Math.floor(data.length / 6));
  const ticks = data.filter((_, i) => i % step === 0).map((r) => r.date);
  return (
    <div className="space-y-3">
      <div className="h-72" role="img" aria-label="NIFTY 50 price with moving averages, Bollinger bands and Supertrend">
        <ResponsiveContainer>
          <ComposedChart data={data} margin={{ top: 6, right: 10, bottom: 0, left: 0 }}>
            <CartesianGrid stroke={GRID} vertical={false} />
            <XAxis dataKey="date" ticks={ticks} tick={AXIS} />
            <YAxis tick={AXIS} width={52} domain={["auto", "auto"]} tickFormatter={(v) => Math.round(v).toLocaleString("en-IN")} />
            <Tooltip content={<Box />} />
            <Area dataKey="BB_upper" name="BB upper" stroke="none" fill="#8FA3BF" fillOpacity={0.06} isAnimationActive={false} />
            <Line dataKey="Close" name="Close" stroke="#E6E9EF" dot={false} strokeWidth={1.5} isAnimationActive={false} />
            <Line dataKey="EMA_20" name="EMA 20" stroke={AMBER} dot={false} strokeWidth={1} isAnimationActive={false} />
            <Line dataKey="EMA_50" name="EMA 50" stroke="#8FA3BF" dot={false} strokeWidth={1} isAnimationActive={false} />
            <Line dataKey="EMA_200" name="EMA 200" stroke="#B48CFF" dot={false} strokeWidth={1} isAnimationActive={false} />
            <Line dataKey="ST_line" name="Supertrend" stroke={BULL} dot={false} strokeDasharray="3 3" strokeWidth={1} isAnimationActive={false} />
            <Line dataKey="BB_lower" name="BB lower" stroke="#4A5566" dot={false} strokeWidth={1} isAnimationActive={false} />
          </ComposedChart>
        </ResponsiveContainer>
      </div>
      <div className="h-24" role="img" aria-label="RSI 14">
        <ResponsiveContainer>
          <LineChart data={data} margin={{ top: 0, right: 10, bottom: 0, left: 0 }}>
            <XAxis dataKey="date" ticks={ticks} tick={AXIS} />
            <YAxis tick={AXIS} width={52} domain={[0, 100]} ticks={[30, 50, 70]} />
            <ReferenceLine y={70} stroke={BEAR} strokeDasharray="3 3" />
            <ReferenceLine y={30} stroke={BULL} strokeDasharray="3 3" />
            <Tooltip content={<Box digits={1} />} />
            <Line dataKey="RSI" name="RSI 14" stroke={AMBER} dot={false} isAnimationActive={false} />
          </LineChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
}

export function StrikeLadder({ d }: { d: NiftyData }) {
  const rows: LadderRow[] = d.options.strike_ladder ?? [];
  if (!rows.length) return null;
  const hasHeston = rows.some((r) => isNum(r.p_above_heston));
  return (
    <Panel title="Strike ladder to expiry" eyebrow={`Engine vs market · expiry ${d.options.expiry}`}>
      <div className="overflow-x-auto scrollbar-thin">
        <table className="w-full text-xs font-mono">
          <thead>
            <tr className="text-faint text-left border-b border-line">
              <th className="py-1.5 pr-3 font-normal text-right">Strike</th>
              <th className="py-1.5 pr-3 font-normal text-right">P(above) engine</th>
              <th className="py-1.5 pr-3 font-normal text-right">P(above) market</th>
              {hasHeston && <th className="py-1.5 pr-3 font-normal text-right">P(above) Heston</th>}
              <th className="py-1.5 pr-3 font-normal text-right">Engine − market</th>
              <th className="py-1.5 pr-3 font-normal text-right">P(touch) engine</th>
              <th className="py-1.5 font-normal text-right">P(touch) market ≈</th>
            </tr>
          </thead>
          <tbody>
            {[...rows].reverse().map((r) => (
              <tr key={r.strike} className="border-b border-line/60">
                <td className={`py-1.5 pr-3 text-right ${r.side === "above" ? "text-bear/90" : "text-bull/90"}`}>{pts(r.strike)}</td>
                <td className="py-1.5 pr-3 text-right text-ink">{prob(r.p_above_engine)}</td>
                <td className="py-1.5 pr-3 text-right text-muted">{prob(r.p_above_market)}</td>
                {hasHeston && <td className="py-1.5 pr-3 text-right text-muted">{prob(r.p_above_heston)}</td>}
                <td className={`py-1.5 pr-3 text-right ${Math.abs(r.edge_pp) < 3 ? "text-faint" : r.edge_pp > 0 ? "text-bull" : "text-bear"}`}>
                  {r.edge_pp > 0 ? "+" : ""}
                  {fmt(r.edge_pp, 1)}pp
                </td>
                <td className="py-1.5 pr-3 text-right text-ink">{prob(r.p_touch_engine)}</td>
                <td className="py-1.5 text-right text-muted">{prob(r.p_touch_market_approx)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="text-[11px] text-muted mt-2">
        Market probabilities are risk-neutral, read from the chain&apos;s prices (−∂C/∂K, skew included)
        {d.options.chain_is_model ? " — here from MODEL prices, not live quotes" : ""}. Engine probabilities come from its
        own simulated paths. Gaps in the wings mostly reflect forecast volatility vs implied volatility, not direction.
        Market touch odds use the 2× reflection approximation.
        {hasHeston ? " The Heston column is the same risk-neutral probability from a stochastic-volatility model fitted to the whole chain; where it differs from the market column, individual quotes are out of line with a smooth arbitrage-free surface." : ""}
      </p>
    </Panel>
  );
}

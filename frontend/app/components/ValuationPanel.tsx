import { Panel, Stat } from "./Panel";
import { RangeGauge, ScoreBar } from "./Gauge";
import { SignalsTable } from "./SignalBadge";
import { fmt, fmtLarge, fracPct, isNum, pct, tone } from "../format";
import type { Quality, Valuation } from "../types";

function verdictTone(verdict: string): string {
  if (verdict.includes("UNDER")) return "text-bull border-bull/30 bg-bull/5";
  if (verdict.includes("OVER")) return "text-bear border-bear/30 bg-bear/5";
  return "text-amber border-amber/30 bg-amber/5";
}

/** Horizontal bar centred on 0 showing a model's upside/downside vs price. */
function UpsideBar({ value }: { value: number }) {
  const clamped = Math.max(-100, Math.min(100, value));
  const width = Math.abs(clamped) / 2;
  return (
    <div className="relative h-1.5 w-24 rounded-full bg-panel2 border border-line overflow-hidden">
      <div className="absolute inset-y-0 left-1/2 w-px bg-faint" />
      <div
        className={`absolute inset-y-0 ${clamped >= 0 ? "bg-bull" : "bg-bear"}`}
        style={clamped >= 0 ? { left: "50%", width: `${width}%` } : { right: "50%", width: `${width}%` }}
      />
    </div>
  );
}

export function ValuationPanel({ v }: { v: Valuation }) {
  const values = v.models.filter((m) => m.in_blend).map((m) => m.value);
  const lo = values.length ? Math.min(...values, v.price ?? Infinity) : null;
  const hi = values.length ? Math.max(...values, v.price ?? -Infinity) : null;
  const a = v.assumptions;
  const sens = v.dcf.sensitivity;

  return (
    <Panel title="Intrinsic Valuation" eyebrow={`${v.models.length} models`} className="lg:col-span-2">
      <div className="grid grid-cols-1 md:grid-cols-3 gap-4 mb-4">
        <div className="text-center">
          <div className="text-[10px] font-mono text-faint uppercase tracking-widest">Blended Fair Value</div>
          <div className="text-3xl font-mono text-amber mt-1">{fmt(v.fair_value)}</div>
          <div className={`text-sm font-mono mt-1 ${tone(v.upside_pct) === "bull" ? "text-bull" : "text-bear"}`}>
            {pct(v.upside_pct, 1)} vs {fmt(v.price)}
          </div>
        </div>
        <div className="flex flex-col justify-center gap-2">
          <div className={`text-center rounded-md border px-3 py-2 font-mono text-sm ${verdictTone(v.verdict)}`}>
            {v.verdict}
          </div>
          <Stat label="Margin of Safety" value={pct(v.margin_of_safety, 1)} tone={tone(v.margin_of_safety)} />
          <Stat label="Fair Value IQR" value={`${fmt(v.fair_value_low)} – ${fmt(v.fair_value_high)}`} />
        </div>
        <div className="flex flex-col justify-center gap-3">
          {isNum(lo) && isNum(hi) && isNum(v.price) && (
            <RangeGauge low={lo} high={hi} value={v.price} leftLabel={`Low ${fmt(lo)}`} rightLabel={`High ${fmt(hi)}`} />
          )}
          {isNum(v.analyst.target_low) && isNum(v.analyst.target_high) && isNum(v.price) && (
            <RangeGauge
              low={Math.min(v.analyst.target_low, v.price)}
              high={Math.max(v.analyst.target_high, v.price)}
              value={v.price}
              leftLabel={`Analyst low ${fmt(v.analyst.target_low)}`}
              rightLabel={`high ${fmt(v.analyst.target_high)}`}
            />
          )}
          <div>
            <div className="text-[10px] font-mono text-faint mb-1">Valuation signal score</div>
            <ScoreBar score={v.score ?? 50} tone={(v.score ?? 50) >= 50 ? "bull" : "bear"} />
          </div>
        </div>
      </div>

      <div className="overflow-x-auto scrollbar-thin">
        <table className="w-full text-xs font-mono">
          <thead>
            <tr className="text-faint text-left border-b border-line">
              <th className="py-1.5 pr-3 font-normal">Method</th>
              <th className="py-1.5 pr-3 font-normal text-right">Fair Value</th>
              <th className="py-1.5 pr-3 font-normal text-right">Upside</th>
              <th className="py-1.5 pr-3 font-normal" />
              <th className="py-1.5 font-normal">Basis</th>
            </tr>
          </thead>
          <tbody>
            {v.models.map((m) => (
              <tr key={m.method} className={`border-b border-line/60 last:border-b-0 ${m.in_blend ? "" : "opacity-50"}`}>
                <td className="py-1.5 pr-3 text-ink whitespace-nowrap">{m.method}</td>
                <td className="py-1.5 pr-3 text-right">{fmt(m.value)}</td>
                <td className={`py-1.5 pr-3 text-right ${m.upside_pct >= 0 ? "text-bull" : "text-bear"}`}>
                  {pct(m.upside_pct, 1)}
                </td>
                <td className="py-1.5 pr-3">
                  <UpsideBar value={m.upside_pct} />
                </td>
                <td className="py-1.5 text-muted">{m.note}</td>
              </tr>
            ))}
            {v.models.length === 0 && (
              <tr>
                <td colSpan={5} className="py-3 text-center text-muted">
                  Not enough fundamental data for intrinsic models.
                </td>
              </tr>
            )}
          </tbody>
        </table>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-2 gap-4 mt-4">
        <div>
          <div className="text-[10px] font-mono text-amber uppercase tracking-widest mb-1">Cost of Capital (CAPM → WACC)</div>
          <Stat label="Risk-free rate" value={fracPct(a.risk_free)} />
          <Stat label="Beta × Equity risk premium" value={`${fmt(a.beta)} × ${fracPct(a.equity_risk_premium, 1)}`} />
          <Stat label="Cost of equity" value={fracPct(a.cost_of_equity)} />
          <Stat label="Cost of debt (pre-tax) / tax" value={`${fracPct(a.cost_of_debt_pre_tax)} / ${fracPct(a.tax_rate, 0)}`} />
          <Stat label="Debt weight" value={fracPct(a.debt_weight, 1)} />
          <Stat label="WACC" value={fracPct(a.wacc)} tone="amber" />
          <Stat label="Growth est. → terminal" value={`${fracPct(a.growth_estimate, 1)} → ${fracPct(a.terminal_growth, 1)}`} />
        </div>
        <div>
          <div className="text-[10px] font-mono text-amber uppercase tracking-widest mb-1">DCF & Reverse DCF</div>
          <Stat label="Normalised FCFF" value={fmtLarge(v.dcf.fcff_base)} />
          <Stat label="Terminal value share of EV" value={isNum(v.dcf.terminal_value_share) ? `${v.dcf.terminal_value_share.toFixed(0)}%` : "N/A"} />
          <Stat
            label="Growth priced in by market"
            value={fracPct(v.dcf.implied_growth, 1)}
            tone={
              isNum(v.dcf.implied_growth) && isNum(a.growth_estimate)
                ? v.dcf.implied_growth > a.growth_estimate ? "bear" : "bull"
                : "default"
            }
          />
          {sens && (
            <table className="w-full text-[11px] font-mono mt-2">
              <thead>
                <tr className="text-faint">
                  <th className="py-1 text-left font-normal">WACC \ g</th>
                  {sens.terminal_growth.map((g) => (
                    <th key={g} className="py-1 text-right font-normal">{g.toFixed(2)}%</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {sens.values.map((row, i) => (
                  <tr key={i} className="border-t border-line/60">
                    <td className="py-1 text-faint">{sens.wacc[i].toFixed(2)}%</td>
                    {row.map((val, j) => (
                      <td
                        key={j}
                        className={`py-1 text-right ${
                          i === 1 && j === 1 ? "text-amber" : isNum(val) && isNum(v.price) && val > v.price ? "text-bull" : "text-bear"
                        }`}
                      >
                        {fmt(val)}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </div>
      </div>

      {v.signals.length > 0 && (
        <div className="mt-4">
          <div className="text-[10px] font-mono text-amber uppercase tracking-widest mb-1">
            Valuation Signals · long-term, excluded from tomorrow&apos;s verdict
          </div>
          <SignalsTable signals={v.signals} />
        </div>
      )}
      {v.is_financial && (
        <p className="text-[11px] text-faint font-mono mt-3">
          Financial-sector stock: DCF, EPV, EV multiples and Altman Z are skipped (not meaningful for banks/insurers).
        </p>
      )}
    </Panel>
  );
}

export function QualityPanel({ q, v }: { q: Quality; v?: Valuation }) {
  const altTone = q.altman_zone === "SAFE" ? "bull" : q.altman_zone === "DISTRESS" ? "bear" : "amber";
  return (
    <Panel title="Quality & Financial Health" eyebrow="Fundamentals">
      <div className="mb-3">
        <div className="text-[10px] font-mono text-faint mb-1">Quality score</div>
        <ScoreBar score={q.quality_score ?? 0} tone={(q.quality_score ?? 0) >= 60 ? "bull" : (q.quality_score ?? 0) >= 40 ? "amber" : "bear"} />
      </div>
      <Stat
        label="Piotroski F-Score"
        value={isNum(q.piotroski_score) ? `${q.piotroski_score}/${q.piotroski_tested}` : "N/A"}
        tone={isNum(q.piotroski_scaled) ? (q.piotroski_scaled >= 7 ? "bull" : q.piotroski_scaled <= 3 ? "bear" : "amber") : "default"}
      />
      <Stat label="Altman Z-Score" value={isNum(q.altman_z) ? `${q.altman_z.toFixed(2)} · ${q.altman_zone}` : "N/A"} tone={isNum(q.altman_z) ? altTone : "default"} />
      <Stat label="ROIC vs WACC" value={isNum(q.roic) ? `${q.roic.toFixed(1)}% (${pct(q.roic_spread, 1)})` : "N/A"} tone={tone(q.roic_spread)} />
      <Stat label="Earnings yield" value={isNum(q.earnings_yield) ? `${q.earnings_yield.toFixed(2)}%` : "N/A"} />
      <Stat label="Yield gap vs 10Y bond" value={pct(q.yield_gap)} tone={tone(q.yield_gap)} />
      <Stat label="FCF yield" value={isNum(q.fcf_yield) ? `${q.fcf_yield.toFixed(2)}%` : "N/A"} />
      <Stat label="Interest coverage" value={isNum(q.interest_coverage) ? `${q.interest_coverage.toFixed(1)}×` : "N/A"} />
      <Stat label="Current / Quick ratio" value={`${fmt(q.current_ratio)} / ${fmt(q.quick_ratio)}`} />
      <Stat label="Gross / Operating margin" value={`${fracPct(q.gross_margin, 1)} / ${fracPct(q.operating_margin, 1)}`} />
      <Stat label="ROE / ROA" value={`${fracPct(q.roe, 1)} / ${fracPct(q.roa, 1)}`} />
      {v && (
        <>
          <Stat label="P/E TTM / Fwd" value={`${fmt(v.multiples.pe_ttm, 1)} / ${fmt(v.multiples.pe_fwd, 1)}`} />
          <Stat label="EV/EBITDA · sector ~" value={`${fmt(v.multiples.ev_ebitda, 1)} · ${fmt(v.multiples.sector_ev_ebitda, 0)}`} />
          <Stat label="P/S · EV/Sales · PEG" value={`${fmt(v.multiples.ps, 1)} · ${fmt(v.multiples.ev_sales, 1)} · ${fmt(v.multiples.peg)}`} />
        </>
      )}
      {q.piotroski_tests.length > 0 && (
        <ul className="mt-3 space-y-1">
          {q.piotroski_tests.map((t) => (
            <li key={t.test} className="flex items-center gap-2 text-[11px] font-mono">
              <span className={t.passed ? "text-bull" : "text-bear"}>{t.passed ? "✓" : "✗"}</span>
              <span className="text-muted">{t.test}</span>
            </li>
          ))}
        </ul>
      )}
    </Panel>
  );
}

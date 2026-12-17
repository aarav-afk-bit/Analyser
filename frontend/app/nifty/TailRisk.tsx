"use client";

import { Panel, Stat } from "../components/Panel";
import { fmt, pts, rupees } from "../format";
import type { NiftyData } from "./types";

export function TailRiskPanel({ d }: { d: NiftyData }) {
  const t = d.volatility.tail_risk;
  if (!t) return null;
  return (
    <Panel title="Tail risk (next session)" eyebrow="Conditional EVT · generalised Pareto tails">
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
        <div className="lg:col-span-2 overflow-x-auto scrollbar-thin">
          <table className="w-full text-xs font-mono">
            <thead>
              <tr className="text-faint text-left border-b border-line">
                <th className="py-1.5 pr-3 font-normal">Odds</th>
                <th className="py-1.5 pr-3 font-normal text-right">Fall ≥ (VaR)</th>
                <th className="py-1.5 pr-3 font-normal text-right">Avg fall beyond (ES)</th>
                <th className="py-1.5 pr-3 font-normal text-right">Normal would say</th>
                <th className="py-1.5 pr-3 font-normal text-right">Rise ≥ (VaR)</th>
                <th className="py-1.5 font-normal text-right">Avg rise beyond (ES)</th>
              </tr>
            </thead>
            <tbody>
              {t.levels.map((l) => (
                <tr key={l.prob} className="border-b border-line/60">
                  <td className="py-1.5 pr-3 text-muted">1 in {Math.round(1 / l.prob)}</td>
                  <td className="py-1.5 pr-3 text-right text-bear">{pts(l.var_down_pts)}</td>
                  <td className="py-1.5 pr-3 text-right text-bear/80">{pts(l.es_down_pts)}</td>
                  <td className="py-1.5 pr-3 text-right text-faint">{pts(l.gauss_var_down_pts)}</td>
                  <td className="py-1.5 pr-3 text-right text-bull">{pts(l.var_up_pts)}</td>
                  <td className="py-1.5 text-right text-bull/80">{pts(l.es_up_pts)}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <p className="text-[11px] text-muted mt-2">{t.read}</p>
        </div>
        <div>
          <Stat label="Lower-tail index ξ" value={`${fmt(t.xi_down, 2)} ± ${fmt(t.xi_down_se, 2)}`} />
          <Stat label="Upper-tail index ξ" value={`${fmt(t.xi_up, 2)} ± ${fmt(t.xi_up_se, 2)}`} />
          <Stat label="1-in-100 ES, one futures lot (down)" value={rupees(t.es_down_rupees_per_futures_lot)} tone="bear" />
          <Stat label="Forecast errors used" value={`${t.n_residuals} of ${t.window}`} />
          <p className="text-[11px] text-faint mt-2">
            Points from the reference close {pts(t.reference_close)}. In the 10-year backtest, Gaussian 1% VaR was
            breached too often; the EVT tail passed the Kupiec and Christoffersen tests in both halves.
          </p>
        </div>
      </div>
    </Panel>
  );
}

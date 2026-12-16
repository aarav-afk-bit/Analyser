import { Panel, Stat } from "./Panel";
import { RangeGauge } from "./Gauge";
import { fmt, isNum, pct, tone } from "../format";
import type { TechnicalsExt } from "../types";

export function ExtendedTechnicalsPanel({ t, close }: { t: TechnicalsExt; close?: number }) {
  const ich = t.ichimoku;
  const cloudPos =
    isNum(close) && isNum(ich.cloud_top) && isNum(ich.cloud_bottom)
      ? close > ich.cloud_top ? "Above cloud" : close < ich.cloud_bottom ? "Below cloud" : "Inside cloud"
      : "N/A";
  const adxState = isNum(t.adx) ? (t.adx >= 25 ? "trending" : t.adx < 20 ? "range-bound" : "developing") : "";
  const volRegime =
    isNum(t.hv_20) && isNum(t.hv_252)
      ? t.hv_20 > t.hv_252 * 1.2 ? "expanding" : t.hv_20 < t.hv_252 * 0.8 ? "contracting" : "normal"
      : "";

  return (
    <Panel title="Extended Technicals" eyebrow="Trend · Momentum · Volatility">
      <Stat
        label="ADX / +DI / −DI"
        value={`${fmt(t.adx, 1)} / ${fmt(t.plus_di, 1)} / ${fmt(t.minus_di, 1)}`}
        tone={isNum(t.plus_di) && isNum(t.minus_di) ? (t.plus_di > t.minus_di ? "bull" : "bear") : "default"}
      />
      <Stat label="Trend state" value={adxState || "N/A"} />
      <Stat label="Ichimoku" value={`${cloudPos} · future ${ich.future_cloud_bullish ? "green" : "red"}`} tone={cloudPos === "Above cloud" ? "bull" : cloudPos === "Below cloud" ? "bear" : "default"} />
      <Stat label="Tenkan / Kijun" value={`${fmt(ich.tenkan)} / ${fmt(ich.kijun)}`} />
      <Stat label="ROC (12)" value={pct(t.roc)} tone={tone(t.roc)} />
      <Stat label="TRIX vs signal" value={`${fmt(t.trix, 3)} / ${fmt(t.trix_signal, 3)}`} tone={isNum(t.trix) && isNum(t.trix_signal) ? (t.trix > t.trix_signal ? "bull" : "bear") : "default"} />
      <Stat label="Chaikin Money Flow" value={fmt(t.cmf, 3)} tone={tone(t.cmf)} />
      <Stat label="VWAP (20d)" value={fmt(t.vwap_20)} tone={isNum(close) && isNum(t.vwap_20) ? (close > t.vwap_20 ? "bull" : "bear") : "default"} />
      <Stat label="Relative volume" value={isNum(t.rvol) ? `${t.rvol.toFixed(2)}×` : "N/A"} />
      <Stat label="ATR (14)" value={isNum(t.atr) ? `${t.atr.toFixed(2)} (${fmt(t.atr_pct)}%)` : "N/A"} />
      <Stat label="Realised vol 20d / 1y" value={isNum(t.hv_20) ? `${fmt(t.hv_20, 1)}% / ${fmt(t.hv_252, 1)}% ${volRegime}` : "N/A"} />
      <Stat label="BB bandwidth (120d pctile)" value={isNum(t.bb_width) ? `${t.bb_width.toFixed(2)}% (${fmt(t.bb_width_rank, 0)})` : "N/A"} />
      <Stat label="Squeeze" value={t.squeeze_on ? "ON — breakout pending" : "off"} tone={t.squeeze_on ? "amber" : "default"} />
      <div className="mt-3 space-y-3">
        {isNum(t.williams_r) && (
          <RangeGauge low={-100} high={0} value={t.williams_r} leftLabel={`Williams %R ${t.williams_r.toFixed(0)}`} rightLabel="OB" zoneLow={-80} zoneHigh={-20} />
        )}
        {isNum(t.stoch_rsi) && (
          <RangeGauge low={0} high={100} value={t.stoch_rsi} leftLabel={`Stoch RSI ${t.stoch_rsi.toFixed(0)}`} rightLabel="OB" zoneLow={20} zoneHigh={80} />
        )}
        {isNum(t.ultimate_osc) && (
          <RangeGauge low={0} high={100} value={t.ultimate_osc} leftLabel={`Ultimate Osc ${t.ultimate_osc.toFixed(0)}`} rightLabel="OB" zoneLow={30} zoneHigh={70} />
        )}
        {isNum(close) && isNum(t.keltner_lower) && isNum(t.keltner_upper) && (
          <RangeGauge low={t.keltner_lower} high={t.keltner_upper} value={close} leftLabel={`Keltner ${fmt(t.keltner_lower)}`} rightLabel={fmt(t.keltner_upper)} />
        )}
      </div>
      <div className="grid grid-cols-5 gap-1 mt-4 text-center font-mono">
        {(["1m", "3m", "6m", "12m", "12_1m"] as const).map((k) => (
          <div key={k} className="bg-panel2 border border-line rounded px-1 py-1.5">
            <div className="text-[9px] text-faint uppercase">{k.replace("_", "-")}</div>
            <div className={`text-xs ${tone(t.returns[k]) === "bull" ? "text-bull" : "text-bear"}`}>{pct(t.returns[k], 1)}</div>
          </div>
        ))}
      </div>
    </Panel>
  );
}

export function LevelsPanel({ t, close }: { t: TechnicalsExt; close?: number }) {
  const p = t.pivots;
  const fib = t.fib_retracement;
  const rows: [string, (number | null)[]][] = [
    ["Classic", [p.classic.r2, p.classic.r1, p.classic.pivot, p.classic.s1, p.classic.s2]],
    ["Fibonacci", [p.fibonacci.r2, p.fibonacci.r1, null, p.fibonacci.s1, p.fibonacci.s2]],
    ["Camarilla", [p.camarilla.r4, p.camarilla.r3, null, p.camarilla.s3, p.camarilla.s4]],
  ];
  return (
    <Panel title="Key Levels" eyebrow="Pivots · Fibonacci · Channels">
      <table className="w-full text-[11px] font-mono">
        <thead>
          <tr className="text-faint">
            <th className="py-1 text-left font-normal">Type</th>
            <th className="py-1 text-right font-normal">R2/R4</th>
            <th className="py-1 text-right font-normal">R1/R3</th>
            <th className="py-1 text-right font-normal">P</th>
            <th className="py-1 text-right font-normal">S1/S3</th>
            <th className="py-1 text-right font-normal">S2/S4</th>
          </tr>
        </thead>
        <tbody>
          {rows.map(([name, vals]) => (
            <tr key={name} className="border-t border-line/60">
              <td className="py-1 text-muted">{name}</td>
              {vals.map((x, i) => (
                <td key={i} className={`py-1 text-right ${i < 2 ? "text-bear" : i > 2 ? "text-bull" : "text-ink"}`}>
                  {x === null ? "—" : fmt(x)}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>

      <div className="mt-4">
        <div className="text-[10px] font-mono text-amber uppercase tracking-widest mb-1">
          Fib retracement · 6M {fib.uptrend ? "up-leg" : "down-leg"}
        </div>
        {fib.levels.map((lvl) => {
          const nearest = fib.nearest && fib.nearest.ratio === lvl.ratio;
          return (
            <div key={lvl.ratio} className={`flex justify-between py-1 border-b border-line/60 last:border-b-0 text-xs font-mono ${nearest ? "text-amber" : "text-muted"}`}>
              <span>{lvl.label}</span>
              <span>
                {fmt(lvl.price)}
                {nearest ? " ◀" : ""}
              </span>
            </div>
          );
        })}
      </div>

      {isNum(close) && isNum(t.donchian_low) && isNum(t.donchian_high) && (
        <div className="mt-4">
          <RangeGauge low={Math.min(t.donchian_low, close)} high={Math.max(t.donchian_high, close)} value={close} leftLabel={`Donchian ${fmt(t.donchian_low)}`} rightLabel={fmt(t.donchian_high)} />
        </div>
      )}
    </Panel>
  );
}

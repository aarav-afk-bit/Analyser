/**
 * RangeGauge — a horizontal position meter, the visual signature of this app.
 * The original Colab script drew these as ASCII bars, e.g.
 *   S2 [────────────────────│] R2   and   [OS]─[──────●──]─[OB]
 * This is that same idea as a real widget: a value's position between two
 * bounds is the information, not decoration.
 */
export function RangeGauge({
  low,
  high,
  value,
  leftLabel,
  rightLabel,
  zoneLow,
  zoneHigh,
}: {
  low: number;
  high: number;
  value: number;
  leftLabel: string;
  rightLabel: string;
  /** optional shaded "danger/extreme" zone, e.g. oversold/overbought thresholds */
  zoneLow?: number;
  zoneHigh?: number;
}) {
  const pct = Math.max(0, Math.min(100, ((value - low) / (high - low || 1)) * 100));
  const zoneLowPct = zoneLow !== undefined ? Math.max(0, Math.min(100, ((zoneLow - low) / (high - low || 1)) * 100)) : null;
  const zoneHighPct = zoneHigh !== undefined ? Math.max(0, Math.min(100, ((zoneHigh - low) / (high - low || 1)) * 100)) : null;

  return (
    <div className="w-full">
      <div className="flex justify-between text-[10px] font-mono text-faint mb-1">
        <span>{leftLabel}</span>
        <span>{rightLabel}</span>
      </div>
      <div className="relative h-2 rounded-full bg-panel2 border border-line overflow-hidden">
        {zoneLowPct !== null && (
          <div
            className="absolute inset-y-0 left-0 bg-bear/15"
            style={{ width: `${zoneLowPct}%` }}
          />
        )}
        {zoneHighPct !== null && (
          <div
            className="absolute inset-y-0 right-0 bg-bear/15"
            style={{ width: `${100 - zoneHighPct}%` }}
          />
        )}
        <div
          className="absolute top-1/2 -translate-y-1/2 -translate-x-1/2 w-2.5 h-2.5 rounded-full bg-amber shadow-[0_0_6px_rgba(242,169,60,0.7)]"
          style={{ left: `${pct}%` }}
        />
      </div>
    </div>
  );
}

/** ScoreBar — a 0-100 filled segment bar for composite scores / confidence. */
export function ScoreBar({ score, tone = "amber" }: { score: number; tone?: "bull" | "bear" | "amber" }) {
  const clamped = Math.max(0, Math.min(100, score));
  const color = tone === "bull" ? "bg-bull" : tone === "bear" ? "bg-bear" : "bg-amber";
  return (
    <div className="flex items-center gap-2">
      <div className="flex-1 h-2 rounded-full bg-panel2 border border-line overflow-hidden">
        <div className={`h-full ${color} transition-all`} style={{ width: `${clamped}%` }} />
      </div>
      <span className="font-mono text-xs text-ink w-10 text-right">{Math.round(clamped)}</span>
    </div>
  );
}

/** SplitBar — buy/sell/neutral tally, segmented proportionally. */
export function SplitBar({ buy, sell, neutral }: { buy: number; sell: number; neutral: number }) {
  const total = Math.max(1, buy + sell + neutral);
  return (
    <div className="w-full">
      <div className="flex h-3 rounded-full overflow-hidden border border-line">
        <div className="bg-bull" style={{ width: `${(buy / total) * 100}%` }} />
        <div className="bg-faint" style={{ width: `${(neutral / total) * 100}%` }} />
        <div className="bg-bear" style={{ width: `${(sell / total) * 100}%` }} />
      </div>
      <div className="flex justify-between mt-1.5 font-mono text-[11px]">
        <span className="text-bull">{buy} BUY</span>
        <span className="text-faint">{neutral} NEUTRAL</span>
        <span className="text-bear">{sell} SELL</span>
      </div>
    </div>
  );
}

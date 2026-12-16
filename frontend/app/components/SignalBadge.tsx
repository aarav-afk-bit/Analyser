import type { SignalRow } from "../types";

const STYLES: Record<SignalRow["signal"], string> = {
  buy: "bg-bull/10 text-bull border-bull/30",
  sell: "bg-bear/10 text-bear border-bear/30",
  neutral: "bg-faint/10 text-muted border-faint/30",
};

const LABELS: Record<SignalRow["signal"], string> = {
  buy: "BUY",
  sell: "SELL",
  neutral: "NEUTRAL",
};

export function SignalBadge({ signal }: { signal: SignalRow["signal"] }) {
  return (
    <span
      className={`inline-block px-2 py-0.5 rounded text-[10px] font-mono tracking-wider border ${STYLES[signal]}`}
    >
      {LABELS[signal]}
    </span>
  );
}

export function SignalsTable({ signals }: { signals: SignalRow[] }) {
  return (
    <div className="overflow-x-auto scrollbar-thin">
      <table className="w-full text-sm">
        <tbody>
          {signals.map((s, i) => (
            <tr key={i} className="border-b border-line/60 last:border-b-0">
              <td className="py-1.5 pr-3 whitespace-nowrap">
                <SignalBadge signal={s.signal} />
              </td>
              <td className="py-1.5 pr-3 whitespace-nowrap text-ink text-xs font-medium">
                {s.indicator}
              </td>
              <td className="py-1.5 text-muted text-xs font-mono">{s.detail}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

/** Signals split into category blocks (Momentum, Trend, Volume …) with a per-block tally. */
export function GroupedSignals({ signals }: { signals: SignalRow[] }) {
  const groups = new Map<string, SignalRow[]>();
  for (const s of signals) {
    const key = s.category || "Other";
    if (!groups.has(key)) groups.set(key, []);
    groups.get(key)!.push(s);
  }
  return (
    <div className="grid grid-cols-1 lg:grid-cols-2 gap-x-6 gap-y-4">
      {Array.from(groups.entries()).map(([cat, rows]) => {
        const buy = rows.filter((r) => r.signal === "buy").length;
        const sell = rows.filter((r) => r.signal === "sell").length;
        return (
          <div key={cat}>
            <div className="flex items-baseline justify-between border-b border-line pb-1 mb-1">
              <span className="font-mono text-[10px] tracking-widest text-amber uppercase">{cat}</span>
              <span className="font-mono text-[10px]">
                <span className="text-bull">{buy}▲</span> <span className="text-bear">{sell}▼</span>{" "}
                <span className="text-faint">{rows.length - buy - sell}●</span>
              </span>
            </div>
            <SignalsTable signals={rows} />
          </div>
        );
      })}
    </div>
  );
}

"use client";

import {
  ResponsiveContainer,
  ComposedChart,
  Line,
  Area,
  Bar,
  Cell,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ReferenceLine,
  Legend,
} from "recharts";
import type { ChartPoint } from "../types";

const AXIS_STYLE = { fontSize: 10, fill: "#7C8798", fontFamily: "var(--font-mono)" };
const GRID_COLOR = "#1F2733";

function TooltipBox({ active, payload, label }: any) {
  if (!active || !payload?.length) return null;
  return (
    <div className="bg-panel2 border border-line rounded-md px-3 py-2 text-xs font-mono">
      <div className="text-muted mb-1">{label}</div>
      {payload.map((p: any) => (
        <div key={p.dataKey} style={{ color: p.color }}>
          {p.name}: {typeof p.value === "number" ? p.value.toFixed(2) : p.value}
        </div>
      ))}
    </div>
  );
}

function tickEvery(data: ChartPoint[]) {
  const step = Math.max(1, Math.floor(data.length / 6));
  return data.filter((_, i) => i % step === 0).map((d) => d.date);
}

export function PriceChart({ data }: { data: ChartPoint[] }) {
  if (!data?.length) {
    return <div className="text-muted text-sm py-8 text-center">No chart data available.</div>;
  }
  const ticks = tickEvery(data);

  return (
    <div className="space-y-4">
      <div>
        <div className="text-[10px] font-mono text-faint uppercase tracking-widest mb-1">
          Price · Bollinger Bands · Moving Averages
        </div>
        <ResponsiveContainer width="100%" height={260}>
          <ComposedChart data={data} margin={{ top: 4, right: 8, left: -20, bottom: 0 }}>
            <CartesianGrid stroke={GRID_COLOR} vertical={false} />
            <XAxis dataKey="date" ticks={ticks} tick={AXIS_STYLE} axisLine={{ stroke: GRID_COLOR }} tickLine={false} />
            <YAxis tick={AXIS_STYLE} axisLine={{ stroke: GRID_COLOR }} tickLine={false} domain={["auto", "auto"]} />
            <Tooltip content={<TooltipBox />} />
            <Area type="monotone" dataKey="BB_upper" stroke="none" fill="#3DDC8A" fillOpacity={0.03} isAnimationActive={false} />
            <Area type="monotone" dataKey="BB_lower" stroke="none" fill="#0A0D12" fillOpacity={1} isAnimationActive={false} />
            <Line type="monotone" dataKey="BB_upper" stroke="#2C3B4E" strokeWidth={1} dot={false} name="BB Upper" isAnimationActive={false} />
            <Line type="monotone" dataKey="BB_lower" stroke="#2C3B4E" strokeWidth={1} dot={false} name="BB Lower" isAnimationActive={false} />
            <Line type="monotone" dataKey="SMA_50" stroke="#F2A93C" strokeWidth={1} dot={false} name="SMA 50" isAnimationActive={false} />
            <Line type="monotone" dataKey="SMA_200" stroke="#FF6B5D" strokeWidth={1} dot={false} name="SMA 200" isAnimationActive={false} />
            <Line type="monotone" dataKey="Close" stroke="#E6E9EF" strokeWidth={1.75} dot={false} name="Close" isAnimationActive={false} />
            <Legend wrapperStyle={{ fontSize: 10, fontFamily: "var(--font-mono)" }} />
          </ComposedChart>
        </ResponsiveContainer>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
        <div>
          <div className="text-[10px] font-mono text-faint uppercase tracking-widest mb-1">RSI (14)</div>
          <ResponsiveContainer width="100%" height={140}>
            <ComposedChart data={data} margin={{ top: 4, right: 8, left: -20, bottom: 0 }}>
              <CartesianGrid stroke={GRID_COLOR} vertical={false} />
              <XAxis dataKey="date" ticks={ticks} tick={AXIS_STYLE} axisLine={{ stroke: GRID_COLOR }} tickLine={false} />
              <YAxis domain={[0, 100]} tick={AXIS_STYLE} axisLine={{ stroke: GRID_COLOR }} tickLine={false} />
              <Tooltip content={<TooltipBox />} />
              <ReferenceLine y={70} stroke="#FF6B5D" strokeDasharray="3 3" strokeWidth={1} />
              <ReferenceLine y={30} stroke="#3DDC8A" strokeDasharray="3 3" strokeWidth={1} />
              <Line type="monotone" dataKey="RSI" stroke="#F2A93C" strokeWidth={1.5} dot={false} isAnimationActive={false} />
            </ComposedChart>
          </ResponsiveContainer>
        </div>

        <div>
          <div className="text-[10px] font-mono text-faint uppercase tracking-widest mb-1">MACD</div>
          <ResponsiveContainer width="100%" height={140}>
            <ComposedChart data={data} margin={{ top: 4, right: 8, left: -20, bottom: 0 }}>
              <CartesianGrid stroke={GRID_COLOR} vertical={false} />
              <XAxis dataKey="date" ticks={ticks} tick={AXIS_STYLE} axisLine={{ stroke: GRID_COLOR }} tickLine={false} />
              <YAxis tick={AXIS_STYLE} axisLine={{ stroke: GRID_COLOR }} tickLine={false} />
              <Tooltip content={<TooltipBox />} />
              <ReferenceLine y={0} stroke={GRID_COLOR} />
              <Bar dataKey="MACD_hist" name="Histogram">
                {data.map((d, i) => (
                  <Cell key={i} fill={(d.MACD_hist ?? 0) >= 0 ? "#3DDC8A" : "#FF6B5D"} />
                ))}
              </Bar>
              <Line type="monotone" dataKey="MACD" stroke="#E6E9EF" strokeWidth={1.25} dot={false} isAnimationActive={false} />
              <Line type="monotone" dataKey="MACD_sig" stroke="#F2A93C" strokeWidth={1.25} dot={false} isAnimationActive={false} />
            </ComposedChart>
          </ResponsiveContainer>
        </div>
      </div>

      <div>
        <div className="text-[10px] font-mono text-faint uppercase tracking-widest mb-1">Volume</div>
        <ResponsiveContainer width="100%" height={90}>
          <ComposedChart data={data} margin={{ top: 4, right: 8, left: -20, bottom: 0 }}>
            <XAxis dataKey="date" ticks={ticks} tick={AXIS_STYLE} axisLine={{ stroke: GRID_COLOR }} tickLine={false} />
            <YAxis tick={AXIS_STYLE} axisLine={{ stroke: GRID_COLOR }} tickLine={false} />
            <Tooltip content={<TooltipBox />} />
            <Bar dataKey="Volume" fill="#2C3B4E" isAnimationActive={false} />
          </ComposedChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
}

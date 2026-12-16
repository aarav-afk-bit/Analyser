export function isNum(v: unknown): v is number {
  return typeof v === "number" && !Number.isNaN(v);
}

export function fmt(v: unknown, digits = 2): string {
  if (v === null || v === undefined) return "N/A";
  if (typeof v === "number") {
    if (Number.isNaN(v)) return "N/A";
    return v.toFixed(digits);
  }
  return String(v);
}

/** Value already in percent units (e.g. 4.2 → "+4.20%"). */
export function pct(v: unknown, digits = 2): string {
  if (!isNum(v)) return "N/A";
  return `${v >= 0 ? "+" : ""}${v.toFixed(digits)}%`;
}

/** Value as a fraction (e.g. 0.042 → "4.20%"). */
export function fracPct(v: unknown, digits = 2): string {
  if (!isNum(v)) return "N/A";
  return `${(v * 100).toFixed(digits)}%`;
}

export function tone(v: unknown): "bull" | "bear" | "default" {
  if (!isNum(v)) return "default";
  return v >= 0 ? "bull" : "bear";
}

export function fmtLarge(v: unknown): string {
  if (!isNum(v)) return "N/A";
  const a = Math.abs(v);
  if (a >= 1e12) return `${(v / 1e12).toFixed(2)}T`;
  if (a >= 1e9) return `${(v / 1e9).toFixed(2)}B`;
  if (a >= 1e6) return `${(v / 1e6).toFixed(2)}M`;
  return v.toFixed(2);
}

/** Index points with thousands separators, e.g. 25931.5 → "25,932". */
export function pts(v: unknown, digits = 0): string {
  if (!isNum(v)) return "N/A";
  return v.toLocaleString("en-IN", { minimumFractionDigits: digits, maximumFractionDigits: digits });
}

/** Probability (fraction) as a percentage that never prints a misleading 0% / 100%. */
export function prob(v: unknown, digits = 0): string {
  if (!isNum(v)) return "N/A";
  if (v < 0.005) return "<1%";
  if (v > 0.995) return ">99%";
  return `${(v * 100).toFixed(digits)}%`;
}

export function rupees(v: unknown): string {
  if (!isNum(v)) return "N/A";
  return `₹${Math.round(v).toLocaleString("en-IN")}`;
}

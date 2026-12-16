export function Panel({
  title,
  eyebrow,
  children,
  className = "",
}: {
  title: string;
  eyebrow?: string;
  children: React.ReactNode;
  className?: string;
}) {
  return (
    <section
      className={`bg-panel border border-line rounded-lg overflow-hidden ${className}`}
    >
      <header className="px-4 py-2.5 border-b border-line flex items-baseline gap-2">
        {eyebrow && (
          <span className="font-mono text-[10px] tracking-widest text-amber uppercase">
            {eyebrow}
          </span>
        )}
        <h2 className="text-sm font-medium text-ink tracking-wide">{title}</h2>
      </header>
      <div className="p-4">{children}</div>
    </section>
  );
}

export function Stat({
  label,
  value,
  tone = "default",
}: {
  label: string;
  value: React.ReactNode;
  tone?: "default" | "bull" | "bear" | "amber";
}) {
  const toneClass =
    tone === "bull" ? "text-bull" : tone === "bear" ? "text-bear" : tone === "amber" ? "text-amber" : "text-ink";
  return (
    <div className="flex items-center justify-between py-1.5 border-b border-line/60 last:border-b-0">
      <span className="text-xs text-muted">{label}</span>
      <span className={`font-mono text-sm ${toneClass}`}>{value}</span>
    </div>
  );
}

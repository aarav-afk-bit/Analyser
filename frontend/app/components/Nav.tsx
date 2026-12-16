"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";

const LINKS = [
  { href: "/", label: "Stock desk" },
  { href: "/nifty", label: "NIFTY 50 desk" },
  { href: "/earnings", label: "Earnings calls" },
  { href: "/management", label: "Management watch" },
  { href: "/backtest", label: "Backtest" },
];

export function Nav() {
  const path = usePathname();
  return (
    <nav className="border-b border-line bg-base/80" aria-label="Main">
      <div className="max-w-6xl mx-auto px-4 flex gap-1 overflow-x-auto scrollbar-thin">
        {LINKS.map((l) => {
          const active = l.href === "/" ? path === "/" : path?.startsWith(l.href);
          return (
            <Link
              key={l.href}
              href={l.href}
              aria-current={active ? "page" : undefined}
              className={`px-3 py-2 text-xs font-mono tracking-wide whitespace-nowrap border-b-2 transition-colors ${
                active ? "border-amber text-ink" : "border-transparent text-muted hover:text-ink"
              }`}
            >
              {l.label}
            </Link>
          );
        })}
      </div>
    </nav>
  );
}

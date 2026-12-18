/**
 * Minimal markdown renderer for the engine's reports (headings, tables, lists,
 * block quotes, bold / italic / code). Kept dependency-free on purpose.
 */
import React from "react";

function inline(text: string, key: string): React.ReactNode[] {
  const out: React.ReactNode[] = [];
  const re = /(\*\*[^*]+\*\*|`[^`]+`|(?<![A-Za-z0-9])_[^_]+_(?![A-Za-z0-9])|\[[^\]]+\]\([^)]+\))/g;
  let last = 0;
  let m: RegExpExecArray | null;
  let i = 0;
  while ((m = re.exec(text))) {
    if (m.index > last) out.push(text.slice(last, m.index));
    const t = m[0];
    const k = `${key}-${i++}`;
    if (t.startsWith("**")) out.push(<strong key={k} className="text-ink font-medium">{t.slice(2, -2)}</strong>);
    else if (t.startsWith("`")) out.push(<code key={k} className="font-mono text-amber text-[0.95em]">{t.slice(1, -1)}</code>);
    else if (t.startsWith("[")) {
      const mm = /\[([^\]]+)\]\(([^)]+)\)/.exec(t)!;
      const href = mm[2].startsWith("http") ? mm[2] : undefined;
      out.push(href ? <a key={k} href={href} target="_blank" rel="noreferrer" className="text-amber underline">{mm[1]}</a> : <span key={k}>{mm[1]}</span>);
    } else out.push(<em key={k} className="text-muted">{t.slice(1, -1)}</em>);
    last = m.index + t.length;
  }
  if (last < text.length) out.push(text.slice(last));
  return out;
}

function cells(row: string): string[] {
  return row.trim().replace(/^\|/, "").replace(/\|$/, "").split("|").map((c) => c.trim());
}

export function Markdown({ text }: { text: string }) {
  const lines = (text || "").split("\n");
  const blocks: React.ReactNode[] = [];
  let i = 0;
  while (i < lines.length) {
    const line = lines[i];
    const k = `b${i}`;
    if (/^\s*$/.test(line)) { i++; continue; }
    const h = /^(#{1,4})\s+(.*)$/.exec(line);
    if (h) {
      const lvl = h[1].length;
      const cls = lvl === 1 ? "text-lg font-medium text-ink mt-2" : lvl === 2 ? "text-sm font-medium text-amber mt-5 uppercase tracking-wider font-mono" : "text-sm font-medium text-ink mt-4";
      blocks.push(<div key={k} role="heading" aria-level={lvl} className={cls}>{inline(h[2], k)}</div>);
      i++; continue;
    }
    if (line.trim().startsWith("|")) {
      const rows: string[] = [];
      while (i < lines.length && lines[i].trim().startsWith("|")) rows.push(lines[i++]);
      const head = cells(rows[0]);
      const body = rows.slice(1).filter((r) => !/^[\s|:-]+$/.test(r));
      blocks.push(
        <div key={k} className="overflow-x-auto scrollbar-thin my-2">
          <table className="w-full text-xs font-mono">
            <thead><tr className="text-faint text-left border-b border-line">{head.map((c, j) => <th key={j} className="py-1.5 pr-3 font-normal">{inline(c, `${k}h${j}`)}</th>)}</tr></thead>
            <tbody>
              {body.map((r, ri) => (
                <tr key={ri} className="border-b border-line/60 last:border-b-0">
                  {cells(r).map((c, j) => <td key={j} className="py-1.5 pr-3 text-muted align-top">{inline(c, `${k}r${ri}c${j}`)}</td>)}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      );
      continue;
    }
    if (/^\s*[-*]\s+/.test(line)) {
      const items: string[] = [];
      while (i < lines.length && /^\s*[-*]\s+/.test(lines[i])) items.push(lines[i++].replace(/^\s*[-*]\s+/, ""));
      blocks.push(<ul key={k} className="list-disc pl-5 space-y-1 text-sm text-muted my-2">{items.map((t, j) => <li key={j}>{inline(t, `${k}l${j}`)}</li>)}</ul>);
      continue;
    }
    if (/^\s*\d+\.\s+/.test(line)) {
      const items: string[] = [];
      while (i < lines.length && /^\s*\d+\.\s+/.test(lines[i])) items.push(lines[i++].replace(/^\s*\d+\.\s+/, ""));
      blocks.push(<ol key={k} className="list-decimal pl-5 space-y-1 text-sm text-muted my-2">{items.map((t, j) => <li key={j}>{inline(t, `${k}o${j}`)}</li>)}</ol>);
      continue;
    }
    if (line.startsWith(">")) {
      const q: string[] = [];
      while (i < lines.length && lines[i].startsWith(">")) q.push(lines[i++].replace(/^>\s?/, ""));
      blocks.push(<blockquote key={k} className="border-l-2 border-amber/60 pl-3 my-2 text-xs text-muted">{inline(q.join(" "), k)}</blockquote>);
      continue;
    }
    if (/^---+$/.test(line.trim())) { blocks.push(<hr key={k} className="border-line my-4" />); i++; continue; }
    const para: string[] = [];
    while (i < lines.length && lines[i].trim() && !/^(#|\||>|\s*[-*]\s|\s*\d+\.\s|---)/.test(lines[i])) para.push(lines[i++]);
    if (!para.length) { para.push(lines[i++]); }
    blocks.push(<p key={k} className="text-sm text-muted my-2 leading-relaxed">{inline(para.join(" "), k)}</p>);
  }
  return <div>{blocks}</div>;
}

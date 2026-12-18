"""
Forward forecast ledger: the engine's forecasts written down before the outcome is known, then scored.

The 10-year backtest and the overfitting audit can only say how the engine *would have* done on history its
authors had seen. A ledger of forecasts committed to git each evening, with git's own timestamps, is a record
nobody can tune after the fact. `record_entry` turns one analysis into a ledger line; `score` attaches the
realised close once that session has traded; `summarise` and `render_markdown` report the running record.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

QKEYS = ("p05", "p16", "p50", "p84", "p95")


def record_entry(data: dict, recorded_at: str, engine_commit: str | None = None) -> dict:
    """One ledger line from run_nifty_analysis(...)["data"]."""
    ctx, s1 = data["context"], data["forecast"]["session1"]
    q = s1.get("quantiles") or {}
    vix = (data.get("volatility") or {}).get("vix") or {}
    return {
        "recorded_at": recorded_at,
        "engine_commit": (engine_commit or "")[:12] or None,
        "mode": ctx["mode"],
        "origin_date": str(ctx["origin_date"]),
        "target_date": str(s1["date"]),
        "reference_close": float(s1["reference_close"]),
        "p_up": float(s1["p_up"]),
        "median": float(s1["median"]),
        "sigma_pct": float(s1["sigma_pct"]),
        "quantiles": {k: float(q[k]) for k in QKEYS if k in q},
        "direction_call": s1.get("direction_call"),
        "vix": vix.get("current"),
        "warnings": len(ctx.get("warnings") or []),
        "source": (data.get("data") or {}).get("source"),
    }


def read_ledger(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(ln) for ln in path.read_text().splitlines() if ln.strip()]


def append_entry(path: Path, entry: dict) -> bool:
    """Append unless the ledger already holds a forecast for the same origin and mode. Returns True if added."""
    have = {(e["origin_date"], e["mode"]) for e in read_ledger(path)}
    if (entry["origin_date"], entry["mode"]) in have:
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(entry, sort_keys=True) + "\n")
    return True


def score(entries: list[dict], closes: pd.Series) -> list[dict]:
    """Attach the realised close of each entry's target session, when the data has it."""
    closes = closes.copy()
    closes.index = pd.to_datetime(closes.index).normalize()
    last = closes.index[-1] if len(closes) else None
    out = []
    for e in entries:
        e = dict(e)
        t = pd.Timestamp(e["target_date"])
        if t in closes.index:
            c = float(closes.loc[t])
            up = c > e["reference_close"]
            q = e.get("quantiles", {})
            e.update(status="scored", actual_close=c, up=bool(up),
                     hit=bool((e["p_up"] > 0.5) == up) if e["p_up"] != 0.5 else None,
                     brier=float((e["p_up"] - float(up)) ** 2),
                     in_90=bool(q["p05"] <= c <= q["p95"]) if "p05" in q and "p95" in q else None,
                     in_68=bool(q["p16"] <= c <= q["p84"]) if "p16" in q and "p84" in q else None,
                     z=float(math.log(c / e["median"]) / (e["sigma_pct"] / 100)) if e["sigma_pct"] > 0 else None)
        elif last is not None and t < last:
            e.update(status="no_bar")                # the session passed but the data has no bar for it
        else:
            e.update(status="pending")
        out.append(e)
    return out


def _wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def summarise(scored: list[dict]) -> dict:
    done = [e for e in scored if e.get("status") == "scored"]
    n = len(done)
    out = {"entries": len(scored), "scored": n, "pending": sum(e.get("status") == "pending" for e in scored),
           "no_bar": sum(e.get("status") == "no_bar" for e in scored),
           "first": scored[0]["origin_date"] if scored else None, "last": scored[-1]["origin_date"] if scored else None}
    if not n:
        return out
    calls = [e for e in done if e.get("hit") is not None]
    k = sum(e["hit"] for e in calls)
    ups = np.array([e["up"] for e in done], dtype=float)
    p = np.array([e["p_up"] for e in done])
    # climatology known before each day: the expanding up-rate of earlier ledger sessions (0.5 to start)
    clim = np.concatenate([[0.5], np.cumsum(ups)[:-1] / np.arange(1, n)]).clip(0.01, 0.99)
    b, bc = float(np.mean((p - ups) ** 2)), float(np.mean((clim - ups) ** 2))
    in90 = [e["in_90"] for e in done if e.get("in_90") is not None]
    in68 = [e["in_68"] for e in done if e.get("in_68") is not None]
    out.update({
        "hit_rate": k / len(calls) if calls else None, "hit_ci95": _wilson(k, len(calls)), "calls": len(calls),
        "up_rate": float(ups.mean()), "brier": b, "brier_climatology": bc,
        "brier_skill": 1 - b / bc if bc > 0 else None,
        "cov90": float(np.mean(in90)) if in90 else None, "cov68": float(np.mean(in68)) if in68 else None,
    })
    return out


def render_markdown(summary: dict, scored: list[dict], recent: int = 20) -> str:
    L = ["# Live forecast ledger", "",
         "Each line of `forecasts.jsonl` is the engine's forecast for the next NIFTY session, committed to this "
         "branch the evening before that session trades. Git's commit times show it was written before the "
         "outcome. This is the only test of the engine on data its authors had not seen.", ""]
    s = summary
    L.append(f"Entries: {s['entries']} ({s['first']} → {s['last']}); scored {s['scored']}, pending {s['pending']}"
             + (f", no data bar {s['no_bar']}" if s.get("no_bar") else "") + ".")
    L.append("")
    if s["scored"]:
        lo, hi = s["hit_ci95"]
        L += ["| measure | value | what no skill looks like |", "|---|---|---|",
              f"| direction hit rate | {s['hit_rate'] * 100:.1f}% (95% CI {lo * 100:.0f}–{hi * 100:.0f}%, "
              f"{s['calls']} calls) | the up-day rate, {s['up_rate'] * 100:.1f}% here |",
              f"| Brier skill vs climatology | {s['brier_skill'] * 100:+.1f}% | 0% or below |",
              f"| 90% band coverage | {s['cov90'] * 100:.1f}% | should be near 90% |",
              f"| 68% band coverage | {s['cov68'] * 100:.1f}% | should be near 68% |", ""]
        if s["scored"] < 250:
            L += [f"With {s['scored']} scored sessions these numbers are mostly noise: a hit rate needs about 250 "
                  "sessions before ±6pp separates skill from luck.", ""]
    L += ["## Most recent", "", "| origin | target | ref close | P(up) | median | 90% band | actual | hit | in 90% |",
          "|---|---|---|---|---|---|---|---|---|"]
    for e in scored[-recent:][::-1]:
        q = e.get("quantiles", {})
        band = f"{q.get('p05', float('nan')):,.0f}–{q.get('p95', float('nan')):,.0f}"
        act = f"{e['actual_close']:,.1f}" if e.get("status") == "scored" else e.get("status", "")
        hit = {True: "✓", False: "✗", None: "–"}[e.get("hit")] if e.get("status") == "scored" else ""
        inb = {True: "✓", False: "✗", None: "–"}[e.get("in_90")] if e.get("status") == "scored" else ""
        L.append(f"| {e['origin_date']} | {e['target_date']} | {e['reference_close']:,.1f} | {e['p_up'] * 100:.0f}% "
                 f"| {e['median']:,.1f} | {band} | {act} | {hit} | {inb} |")
    L += ["", "Not investment advice."]
    return "\n".join(L) + "\n"

"""
Write today's forecast to the live ledger and score earlier entries.

    python -m scripts.record_forecast --ledger-dir ../ledger            # Yahoo data (the scheduled job)
    python -m scripts.record_forecast --ledger-dir /tmp/l --source synthetic

Appends one line to <ledger-dir>/forecasts.jsonl (skipped if that origin date and mode are already there),
scores every entry whose target session now has a close, and rewrites <ledger-dir>/LEDGER.md and
<ledger-dir>/summary.json. Run by .github/workflows/forecast-ledger.yml after each NSE close.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nifty_engine.analyst import run_nifty_analysis  # noqa: E402
from nifty_engine.data import load_market  # noqa: E402
from nifty_engine.ledger import (append_entry, read_ledger, record_entry, render_markdown, score, summarise,
                                 vs_backtest)  # noqa: E402
from nifty_engine.utils import ist_now, to_jsonable  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ledger-dir", type=Path, required=True)
    ap.add_argument("--source", default="yahoo", choices=["yahoo", "synthetic"])
    ap.add_argument("--now", default=None, help="ISO time (IST) to run as; default now")
    ap.add_argument("--score-only", action="store_true", help="do not record a new forecast")
    args = ap.parse_args(argv)

    md = load_market(args.source)
    path = args.ledger_dir / "forecasts.jsonl"
    if not args.score_only:
        now = dt.datetime.fromisoformat(args.now) if args.now else ist_now()
        out = run_nifty_analysis(md=md, now=now)
        if out.get("error"):
            print(f"analysis failed: {out['error']}", file=sys.stderr)
            return 1
        entry = record_entry(out["data"], recorded_at=ist_now().isoformat(timespec="seconds"),
                             engine_commit=os.environ.get("GITHUB_SHA"))
        added = append_entry(path, entry)
        print(("recorded" if added else "already recorded") +
              f": {entry['mode']} forecast from {entry['origin_date']} for {entry['target_date']}, "
              f"P(up) {entry['p_up']:.3f}, median {entry['median']:,.1f}")
    scored = score(read_ledger(path), md.nifty["Close"])
    summ = summarise(scored)
    summ["vs_backtest"] = vs_backtest(scored)
    args.ledger_dir.mkdir(parents=True, exist_ok=True)
    (args.ledger_dir / "LEDGER.md").write_text(render_markdown(summ, scored))
    (args.ledger_dir / "summary.json").write_text(json.dumps(to_jsonable(summ), indent=1))
    print(f"ledger: {summ['entries']} entries, {summ['scored']} scored, {summ['pending']} pending")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

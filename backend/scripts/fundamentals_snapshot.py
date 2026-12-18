"""
Snapshot of company fundamentals for the NIFTY 50 (and any extra tickers), the fallback the stock analyser
uses when Yahoo rate-limits the server (fundamentals_store.py).

    python -m scripts.fundamentals_snapshot --out data/fundamentals_snapshot.json [--extra INFY.NS,...]

Run weekly by .github/workflows/fundamentals-snapshot.yml, which pushes the file to the
`fundamentals-snapshot` branch; the copy in backend/data/ is the last resort bundled with the code.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fundamentals_store import trim, usable  # noqa: E402

CONSTITUENTS = Path(__file__).resolve().parents[1] / "nifty_engine" / "nifty50_constituents.json"


def fetch(symbol: str, session, attempts: int = 3) -> dict | None:
    import yfinance as yf
    for i in range(attempts):
        try:
            t = yf.Ticker(symbol, session=session)
            info = t.info
            if not usable(info):
                raise ValueError("no usable data")
            rec = trim(info)
            if rec.get("sharesOutstanding") is None:
                try:
                    sh = t.fast_info.shares
                    if sh:
                        rec["sharesOutstanding"] = float(sh)
                except Exception:
                    pass
            return rec
        except Exception as e:
            print(f"  {symbol}: {type(e).__name__} {str(e)[:80]} (attempt {i + 1})", flush=True)
            time.sleep(5 * (i + 1))
    return None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--extra", default="", help="comma-separated extra Yahoo symbols")
    ap.add_argument("--pause", type=float, default=1.0)
    args = ap.parse_args(argv)
    try:
        from curl_cffi import requests as curl_requests
        session = curl_requests.Session(impersonate="chrome")
    except Exception:
        session = None
    syms = [c["symbol"] for c in json.loads(CONSTITUENTS.read_text())["constituents"]]
    syms += [s.strip().upper() for s in args.extra.split(",") if s.strip()]
    old = {}
    if args.out.exists():
        try:
            old = json.loads(args.out.read_text()).get("tickers", {})
        except ValueError:
            old = {}
    out, kept = {}, []
    for s in dict.fromkeys(syms):
        rec = fetch(s, session)
        if rec is None and s in old:              # keep last week's figures rather than lose the ticker
            rec = old[s]
            kept.append(s)
        if rec is not None:
            out[s] = rec
        time.sleep(args.pause)
    snap = {"as_of": dt.date.today().isoformat(), "source": "Yahoo Finance via yfinance",
            "kept_from_previous": kept, "tickers": out}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(snap, indent=0, sort_keys=True, ensure_ascii=False))
    print(f"{len(out)} of {len(dict.fromkeys(syms))} tickers ({len(kept)} kept from the previous snapshot) → {args.out}")
    return 0 if len(out) >= 0.8 * len(dict.fromkeys(syms)) else 1


if __name__ == "__main__":
    raise SystemExit(main())

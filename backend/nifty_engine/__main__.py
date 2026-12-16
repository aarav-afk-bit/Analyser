"""Command line: python -m nifty_engine [options]

Examples
    python -m nifty_engine                       # live Yahoo data, automatic mode
    python -m nifty_engine --source synthetic    # offline demo
    python -m nifty_engine --capital 1500000 --risk-pct 1 --chain-csv option-chain.csv
    python -m nifty_engine --json out.json       # also save the full JSON payload
"""

import argparse
import json
import sys
from pathlib import Path

from .analyst import run_nifty_analysis


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m nifty_engine", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", default="yahoo", choices=["yahoo", "synthetic"])
    ap.add_argument("--mode", choices=["eod", "pre_open", "live"], default=None,
                    help="Force a mode (default: chosen from the IST clock)")
    ap.add_argument("--spot", type=float, help="Current NIFTY price (live mode)")
    ap.add_argument("--capital", type=float)
    ap.add_argument("--risk-pct", type=float, help="Max loss per trade, %% of capital")
    ap.add_argument("--max-lots", type=int)
    ap.add_argument("--chain-csv", type=Path, help="NSE option-chain CSV download")
    ap.add_argument("--fetch-chain", action="store_true", help="Try the live NSE option chain (best effort)")
    ap.add_argument("--pe", type=float)
    ap.add_argument("--pb", type=float)
    ap.add_argument("--dy", type=float, help="Index dividend yield, %%")
    ap.add_argument("--gsec", type=float, help="10-year G-sec yield, %%")
    ap.add_argument("--constituents", action="store_true", help="Scan constituent fundamentals (slow)")
    ap.add_argument("--paths", type=int, help="Monte Carlo paths (default 20000)")
    ap.add_argument("--json", type=Path, help="Write the full JSON payload here")
    a = ap.parse_args(argv)

    out = run_nifty_analysis(
        a.source, mode=a.mode, spot=a.spot, capital=a.capital, risk_pct=a.risk_pct, max_lots=a.max_lots,
        option_chain_csv=a.chain_csv.read_text() if a.chain_csv else None, fetch_chain=a.fetch_chain,
        pe=a.pe, pb=a.pb, dy=a.dy, gsec=a.gsec, include_constituents=a.constituents, mc_paths=a.paths,
        progress=lambda i, n: print(f"  walk-forward {i}/{n}", file=sys.stderr))
    if out["error"]:
        print("ERROR:", out["error"], file=sys.stderr)
        return 1
    print(out["report_text"])
    if a.json:
        a.json.write_text(json.dumps(out["data"], indent=1))
        print(f"\nJSON written to {a.json}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

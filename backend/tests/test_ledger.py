"""Forward forecast ledger: record, de-duplicate, score, summarise."""
import json

import numpy as np
import pandas as pd

from nifty_engine.ledger import append_entry, read_ledger, record_entry, render_markdown, score, summarise


def _data(origin, target, ref=25_000.0, p_up=0.55, sigma=0.8):
    q = {k: ref * (1 + z * sigma / 100) for k, z in
         (("p05", -1.645), ("p10", -1.28), ("p16", -1.0), ("p25", -0.67), ("p50", 0.0), ("p75", 0.67),
          ("p84", 1.0), ("p90", 1.28), ("p95", 1.645))}
    return {"context": {"mode": "eod", "origin_date": origin, "warnings": ["x"]},
            "forecast": {"session1": {"date": target, "reference_close": ref, "p_up": p_up, "median": ref,
                                      "sigma_pct": sigma, "quantiles": q, "direction_call": "No edge"}},
            "volatility": {"vix": {"current": 13.2}}, "data": {"source": "yahoo"}}


def test_record_and_dedupe(tmp_path):
    p = tmp_path / "forecasts.jsonl"
    e = record_entry(_data("2026-12-16", "2026-12-17"), "2026-12-16T17:17:00+05:30", "abcdef1234567890")
    assert e["engine_commit"] == "abcdef123456" and e["quantiles"]["p95"] > e["quantiles"]["p05"]
    assert append_entry(p, e) is True
    assert append_entry(p, e) is False                      # same origin and mode: not written twice
    assert len(read_ledger(p)) == 1 and json.loads(p.read_text())["target_date"] == "2026-12-17"


def test_score_and_summary():
    entries = [record_entry(_data(f"2026-12-{d:02d}", f"2026-12-{d + 1:02d}", p_up=pu), "t")
               for d, pu in ((7, 0.6), (8, 0.4), (9, 0.6), (10, 0.5), (16, 0.6))]
    closes = pd.Series([25_100.0, 24_900.0, 24_000.0, 25_050.0],
                       index=pd.to_datetime(["2026-12-08", "2026-12-09", "2026-12-10", "2026-12-11"]))
    closes.loc[pd.Timestamp("2026-12-16")] = 25_000.0
    sc = score(entries, closes)
    assert [e["status"] for e in sc] == ["scored", "scored", "scored", "scored", "pending"]
    assert sc[0]["hit"] is True and sc[1]["hit"] is True and sc[2]["hit"] is False
    assert sc[3]["hit"] is None                              # a 50/50 forecast makes no call
    assert sc[2]["in_90"] is False and sc[0]["in_90"] is True
    s = summarise(sc)
    assert s["scored"] == 4 and s["pending"] == 1 and s["calls"] == 3
    assert abs(s["hit_rate"] - 2 / 3) < 1e-9 and 0 <= s["cov90"] <= 1
    md = render_markdown(s, sc)
    assert "Live forecast ledger" in md and "mostly noise" in md and "2026-12-16" in md


def test_missing_bar_is_not_pending_forever():
    e = [record_entry(_data("2026-12-14", "2026-12-15"), "t")]
    closes = pd.Series([25_000.0, 25_100.0], index=pd.to_datetime(["2026-12-14", "2026-12-16"]))
    assert score(e, closes)[0]["status"] == "no_bar"


def test_empty_ledger():
    s = summarise([])
    assert s["entries"] == 0 and s["scored"] == 0
    assert "Live forecast ledger" in render_markdown(s, [])


def test_script_end_to_end_on_synthetic(tmp_path):
    from scripts.record_forecast import main
    assert main(["--ledger-dir", str(tmp_path), "--source", "synthetic"]) == 0
    assert main(["--ledger-dir", str(tmp_path), "--source", "synthetic"]) == 0      # idempotent
    rows = read_ledger(tmp_path / "forecasts.jsonl")
    assert len(rows) == 1 and 0 < rows[0]["p_up"] < 1
    assert (tmp_path / "LEDGER.md").exists() and json.loads((tmp_path / "summary.json").read_text())["entries"] == 1


# ── live record vs the backtest ─────────────────────────────────────────────

import json as _json
from pathlib import Path as _Path

import numpy as _np

from nifty_engine.ledger import BACKTEST_REFERENCE, MIN_SESSIONS, vs_backtest


def _fake(n, hit_p, in90_p, z_scale, seed=0, mode="eod"):
    rng = _np.random.default_rng(seed)
    return [{"status": "scored", "mode": mode, "hit": bool(rng.random() < hit_p), "in_90": bool(rng.random() < in90_p),
             "in_68": bool(rng.random() < 0.669), "z": float(rng.normal() * z_scale)} for _ in range(n)]


def test_reference_matches_the_audit_summary():
    d = _json.loads((_Path(__file__).resolve().parents[2] / "backtest/overfitting/overfitting_summary.json").read_text())
    m, R = d["default_metrics"], BACKTEST_REFERENCE
    assert abs(R["eod"]["hit"] - m["eod_hit"]) < 0.002 and abs(R["pre_open"]["hit"] - m["pre_hit"]) < 0.002
    assert abs(R["eod"]["cov90"] - m["cov90"]) < 0.002 and abs(R["eod"]["cov68"] - m["cov68"]) < 0.002


def test_too_few_sessions_says_nothing():
    r = vs_backtest(_fake(MIN_SESSIONS - 1, 0.54, 0.9, 1.0))["eod"]
    assert "too few" in r["verdict"] and "hit" not in r


def test_a_record_like_the_backtest_is_consistent():
    r = vs_backtest(_fake(400, 0.536, 0.897, 1.014, seed=3))["eod"]
    assert r["departs_on"] == [] and r["verdict"].startswith("consistent")


def test_overconfident_bands_are_flagged():
    r = vs_backtest(_fake(400, 0.536, 0.75, 1.6, seed=4))["eod"]
    assert "cov90" in r["departs_on"] and "sigma_ratio" in r["departs_on"]

"""Earnings-call analyser and Management Watch scoring."""
import datetime as dt
from copy import deepcopy
from pathlib import Path

import pytest

from nifty_engine.earnings_call import (_numbers, analyze_transcript, compare_calls, parse_transcript,
                                        tone_counts)
from nifty_engine.management import grade, score_company, score_credibility, score_governance, template, watchlist

SAMPLE = (Path(__file__).parent / "fixtures" / "sample_call.txt").read_text()


# ── Earnings calls ──────────────────────────────────────────────────────────

def test_negation_flips_positive_words():
    plain = tone_counts("Demand was strong and margins improved.")
    negated = tone_counts("Demand was not strong and margins have not improved.")
    assert plain["positive"] >= 2 and plain["negative"] == 0
    assert negated["positive"] == 0 and negated["negative"] >= 2


def test_numbers_and_ranges():
    nums = _numbers("Guidance raised to 13-15% from 11 to 13 per cent; revenue Rs 2,450 crore, up 120 bps in FY27.")
    texts = [n["text"] for n in nums]
    assert "13-15%" in texts and any(t.startswith("11 to 13") for t in texts)
    rng = next(n for n in nums if n["text"] == "13-15%")
    assert (rng["low"], rng["high"], rng["value"]) == (13, 15, 14)
    assert any(n["unit"] == "cr" and n["value"] == 2450 for n in nums)
    assert any(n["unit"] == "bps" and n["value"] == 120 for n in nums)
    assert not any(n["value"] == 27 for n in nums)            # "FY27" is a label, not a number


def test_parse_transcript_finds_speakers_and_qa():
    p = parse_transcript(SAMPLE)
    names = {t["speaker"] for t in p["turns"]}
    assert {"Arjun Mehta", "Priya Nair", "Rahul Shah", "Sneha Iyer"} <= names
    assert p["qa_start_turn"] is not None
    kinds = {sp["name"]: sp for sp in p["speakers"].values()}
    assert kinds["Sneha Iyer"]["kind"] == "analyst" and kinds["Sneha Iyer"]["firm"] == "Beta Capital"
    assert kinds["Rahul Shah"]["firm"] == "Alpha Securities"
    assert kinds["Priya Nair"]["kind"] == "management"


def test_sample_call_analysis():
    a = analyze_transcript(SAMPLE, company="Example Industries", period="Q2 FY27")
    assert "error" not in a
    assert 0 <= a["confidence"]["score"] <= 100
    assert a["confidence"]["score"] < 45                   # both answers deflect and red flags are present
    assert any(g["stance"] == "raised" for g in a["guidance"])
    flags = {f["flag"] for f in a["red_flags"]}
    assert any("Auditor" in f for f in flags)
    assert a["qa"]["deflection_rate"] == pytest.approx(1.0)
    rev = [k for k in a["kpis"] if k["kpi"] == "Revenue"]
    assert any(k.get("low") == 13 and k.get("high") == 15 for k in rev)
    for p in a["qa"]["most_evasive"]:
        assert len(p["answer_excerpt"]) <= 301


def test_rejects_too_short_text():
    assert "error" in analyze_transcript("Thank you.")


def test_compare_calls_reports_direction_of_change():
    better = SAMPLE.replace("we are not in a position to comment further as it is sub judice",
                            "the matter was resolved in our favour last week")
    cmp = compare_calls(analyze_transcript(better), analyze_transcript(SAMPLE))
    assert cmp["confidence_change"] > 0


# ── Management Watch ────────────────────────────────────────────────────────

ASOF = dt.date(2026, 12, 16)


def test_grade_bands():
    assert [grade(x) for x in (85, 70, 55, 40, 10)] == ["A", "B", "C", "D", "E"]
    assert grade(None) == "n/a"


def test_credibility_only_penalises_misses_outside_the_range():
    inside = score_credibility([{"period": "FY26", "metric": "Revenue growth %", "guided_low": 10,
                                 "guided_high": 12, "actual": 10.1}])
    miss = score_credibility([{"period": "FY26", "metric": "Revenue growth %", "guided_low": 10,
                               "guided_high": 12, "actual": 7.0}])
    assert inside["score"] > miss["score"]
    assert inside["rows"][0]["outcome"] == "met" and miss["rows"][0]["outcome"] == "missed"


def test_governance_events_decay():
    fresh = score_governance([{"date": "2026-10-01", "type": "sebi_order"}], ASOF)
    old = score_governance([{"date": "2018-10-01", "type": "sebi_order"}], ASOF)
    assert fresh["score"] < old["score"] < 85
    assert fresh["alerts"] and not old["alerts"]


def test_template_scores_and_high_severity_event_caps_grade():
    t = template()
    base = score_company(t, ASOF)
    assert base["is_template"] and base["grade"] in "ABC"
    assert 0.99 <= base["coverage"] <= 1.0
    bad = deepcopy(t)
    bad["events"].append({"date": "2026-12-01", "type": "fraud_allegation", "detail": "test"})
    capped = score_company(bad, ASOF)
    assert capped["composite"] <= 49
    assert capped["alerts"][0]["severity"] == "high"


def test_watchlist_sorts_records():
    t = template()
    weak = deepcopy(t)
    weak["company"] = "Weak Co (template)"
    weak["events"].append({"date": "2026-11-01", "type": "auditor_resignation"})
    wl = watchlist([t, weak], ASOF)
    rows = wl["rows"]
    assert [r["company"] for r in rows] == [t["company"], "Weak Co (template)"]
    assert rows[0]["composite"] > rows[1]["composite"]

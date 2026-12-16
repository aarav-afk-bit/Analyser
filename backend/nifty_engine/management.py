"""Management Watch — scoring the people who run a company.

The analyst question is "can I trust what this management says and does with my money?". It is answered
from five kinds of evidence, each scored 0–100 and combined into a grade:

1. Credibility   — guidance given vs. what was delivered (hit rate, bias toward over-promising).
2. Alignment     — promoter holding level and trend, pledged shares, insider buying vs. selling.
3. Governance    — dated events (auditor resignation, KMP exits, SEBI orders, related-party deals …),
                   weighted by severity and decayed with age.
4. Capital allocation — ROCE vs. cost of capital, cash conversion, leverage, dilution, related-party share.
5. Communication — earnings-call confidence trend and evasiveness (from `earnings_call.py` or entered).

Inputs are a JSON record per company (see `template()`); the engine never invents data about real
companies. Weights are judgement-based and shown with every score so they can be audited or changed.
"""
from __future__ import annotations

import datetime as dt
import math
from copy import deepcopy

WEIGHTS = {"credibility": 0.25, "alignment": 0.20, "governance": 0.25, "capital_allocation": 0.20,
           "communication": 0.10}

# Severity in "points off a 100 governance score" when the event is fresh; decays with a 2-year half-life.
EVENT_SEVERITY = {
    "auditor_resignation": 35, "qualified_opinion": 30, "fraud_allegation": 40, "sebi_order": 25,
    "default": 40, "rating_downgrade": 15, "cfo_exit": 15, "ceo_change": 8, "kmp_exit": 8,
    "independent_director_exit": 12, "related_party": 12, "tax_demand": 6, "pledge_increase": 15,
    "equity_dilution": 6, "large_acquisition": 5, "restatement": 30, "whistleblower": 20,
    "promoter_sale": 8, "delayed_results": 15,
    # constructive events add points back
    "rating_upgrade": -6, "buyback": -5, "promoter_buy": -6, "dividend_increase": -3, "pledge_release": -8,
}
EVENT_LABELS = {
    "auditor_resignation": "Auditor resignation", "qualified_opinion": "Qualified audit opinion",
    "fraud_allegation": "Fraud allegation", "sebi_order": "SEBI / regulatory order", "default": "Debt default",
    "rating_downgrade": "Credit rating downgrade", "cfo_exit": "CFO exit", "ceo_change": "CEO / MD change",
    "kmp_exit": "Key managerial person exit", "independent_director_exit": "Independent director resignation",
    "related_party": "Material related-party transaction", "tax_demand": "Tax demand / dispute",
    "pledge_increase": "Promoter pledge increased", "equity_dilution": "Equity dilution",
    "large_acquisition": "Large acquisition", "restatement": "Restatement of accounts",
    "whistleblower": "Whistle-blower complaint", "promoter_sale": "Promoter stake sale",
    "delayed_results": "Delayed results filing", "rating_upgrade": "Credit rating upgrade", "buyback": "Buyback",
    "promoter_buy": "Promoter buying", "dividend_increase": "Dividend increase", "pledge_release": "Pledge released",
}
HALF_LIFE_YEARS = 2.0


def template() -> dict:
    """A filled-in example for a fictional company — every number below is illustrative."""
    return {
        "company": "Example Industries Ltd (template)",
        "ticker": "EXAMPLE.NS",
        "is_template": True,
        "notes": "Fictional company. Replace every field with data from annual reports, exchange filings "
                 "(shareholding pattern, SAST/insider disclosures) and earnings-call transcripts.",
        "guidance_history": [
            {"period": "FY23", "metric": "Revenue growth %", "guided_low": 12, "guided_high": 14, "actual": 13.1},
            {"period": "FY24", "metric": "Revenue growth %", "guided_low": 12, "guided_high": 15, "actual": 10.2},
            {"period": "FY25", "metric": "Revenue growth %", "guided_low": 10, "guided_high": 12, "actual": 11.6},
            {"period": "FY25", "metric": "EBITDA margin %", "guided_low": 18, "guided_high": 19, "actual": 17.4},
            {"period": "FY26", "metric": "Revenue growth %", "guided_low": 11, "guided_high": 13, "actual": 12.8},
            {"period": "FY26", "metric": "EBITDA margin %", "guided_low": 18, "guided_high": 19, "actual": 18.3},
            {"period": "FY26", "metric": "Net debt (₹ cr)", "guided_low": 0, "guided_high": 500, "actual": 420,
             "lower_is_better": True},
        ],
        "shareholding": [
            {"quarter": "Dec-25", "promoter_pct": 56.2, "pledged_pct_of_promoter": 0.0, "fii_pct": 18.1, "dii_pct": 14.0},
            {"quarter": "Mar-26", "promoter_pct": 56.2, "pledged_pct_of_promoter": 0.0, "fii_pct": 18.6, "dii_pct": 14.2},
            {"quarter": "Jun-26", "promoter_pct": 55.9, "pledged_pct_of_promoter": 2.5, "fii_pct": 18.9, "dii_pct": 14.5},
            {"quarter": "Sep-26", "promoter_pct": 55.9, "pledged_pct_of_promoter": 2.5, "fii_pct": 19.4, "dii_pct": 14.6},
        ],
        "insider_trades": [
            {"date": "2026-03-12", "person": "Promoter group entity", "role": "Promoter", "type": "sell", "value_cr": 45},
            {"date": "2026-08-20", "person": "Whole-time director", "role": "Director", "type": "buy", "value_cr": 3},
        ],
        "events": [
            {"date": "2025-07-15", "type": "kmp_exit", "detail": "Head of strategy resigned"},
            {"date": "2026-02-01", "type": "rating_upgrade", "detail": "Long-term rating upgraded one notch"},
            {"date": "2026-06-30", "type": "pledge_increase", "detail": "Promoter entity pledged 2.5% of its holding"},
            {"date": "2026-11-05", "type": "tax_demand", "detail": "Legacy indirect-tax demand under appeal"},
        ],
        "capital_allocation": {
            "roce_pct": [15.8, 16.9, 17.5, 18.2], "wacc_pct": 11.5,
            "cfo_to_ebitda_pct": [78, 84, 71, 88], "net_debt_to_ebitda": 0.4,
            "dividend_payout_pct": 28, "equity_dilution_pct_3y": 0.0,
            "related_party_tx_pct_revenue": 2.1, "acquisitions_3y_cr": 350,
        },
        "remuneration": {"md_pay_growth_pct_3y": 38, "pat_growth_pct_3y": 52},
        "call_tone_history": [
            {"quarter": "Q3 FY26", "confidence": 58, "evasiveness": 0.18},
            {"quarter": "Q4 FY26", "confidence": 61, "evasiveness": 0.15},
            {"quarter": "Q1 FY27", "confidence": 55, "evasiveness": 0.22},
            {"quarter": "Q2 FY27", "confidence": 52, "evasiveness": 0.30},
        ],
    }


def _clip(x: float, lo: float = 0.0, hi: float = 100.0) -> float:
    return max(lo, min(hi, x))


def _num(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def _date(s) -> dt.date | None:
    try:
        return dt.date.fromisoformat(str(s)[:10])
    except (TypeError, ValueError):
        return None


# ── Pillars ─────────────────────────────────────────────────────────────────

def score_credibility(rows: list[dict]) -> dict:
    graded = []
    for r in rows or []:
        lo, hi, act = _num(r.get("guided_low")), _num(r.get("guided_high")), _num(r.get("actual"))
        if act is None or (lo is None and hi is None):
            continue
        lo = hi if lo is None else lo
        hi = lo if hi is None else hi
        lo, hi = min(lo, hi), max(lo, hi)
        lower_better = bool(r.get("lower_is_better"))
        mid = (lo + hi) / 2
        scale = max(abs(mid), (hi - lo), 1.0)
        # distance outside the guided range, as a fraction of the guided level (0 inside the range)
        miss = (act - hi) if act > hi else (act - lo) if act < lo else 0.0
        surprise = miss / scale * (-1 if lower_better else 1)  # >0 = delivered better than promised
        outcome = "met" if miss == 0 else "beat" if surprise > 0 else "missed"
        graded.append({**r, "outcome": outcome, "surprise": surprise})
    if not graded:
        return {"score": None, "rows": [], "note": "No guidance history entered."}
    n = len(graded)
    hit = sum(g["outcome"] in ("met", "beat") for g in graded) / n
    bias = sum(g["surprise"] for g in graded) / n
    recent = graded[-3:]
    recent_hit = sum(g["outcome"] in ("met", "beat") for g in recent) / len(recent)
    score = _clip(25 + 55 * hit + 60 * max(min(bias, 0.25), -0.5) + 10 * (recent_hit - hit) + 10)
    style = ("conservative (tends to under-promise)" if bias > 0.02 else
             "prone to over-promising" if bias < -0.02 else "accurate")
    return {"score": score, "hit_rate": hit, "avg_surprise": bias, "recent_hit_rate": recent_hit,
            "style": style, "rows": graded,
            "note": f"{sum(g['outcome'] != 'missed' for g in graded)} of {n} guided items met or beaten; "
                    f"management guidance looks {style}."}


def score_alignment(shareholding: list[dict], trades: list[dict], asof: dt.date) -> dict:
    alerts = []
    sh = [s for s in (shareholding or []) if _num(s.get("promoter_pct")) is not None]
    score = 60.0
    out = {}
    if sh:
        last, first = sh[-1], sh[0]
        p = _num(last["promoter_pct"])
        pledge = _num(last.get("pledged_pct_of_promoter")) or 0.0
        chg = p - _num(first["promoter_pct"])
        out.update(promoter_pct=p, promoter_change_pp=chg, pledged_pct_of_promoter=pledge)
        # skin in the game: rises to ~50% holding then flat
        score = 35 + 0.6 * min(p, 50) + 6 * max(min(chg, 2), -5)
        if pledge > 0:
            score -= min(35, 1.2 * pledge + 5)
            prev_pledge = _num(sh[-2].get("pledged_pct_of_promoter")) if len(sh) > 1 else None
            alerts.append({"severity": "high" if pledge > 20 else "medium",
                           "text": f"{pledge:.1f}% of promoter shares pledged"
                                   + (f" (up from {prev_pledge:.1f}%)" if prev_pledge is not None and pledge > prev_pledge else "")})
        if chg < -2:
            alerts.append({"severity": "medium", "text": f"Promoter holding down {abs(chg):.1f} pp over the period entered"})
    else:
        out["note"] = "No shareholding pattern entered."
    buys = sells = 0.0
    for t in trades or []:
        d = _date(t.get("date"))
        v = _num(t.get("value_cr")) or 0.0
        if d is None or (asof - d).days > 365:
            continue
        if str(t.get("type", "")).lower().startswith("b"):
            buys += v
        else:
            sells += v
    if buys or sells:
        net = (buys - sells) / (buys + sells)
        score += 10 * net
        out.update(insider_buys_cr_12m=buys, insider_sells_cr_12m=sells, insider_net=net)
        if net < -0.5 and sells > 10:
            alerts.append({"severity": "medium", "text": f"Net insider selling of ₹{sells - buys:,.0f} cr in 12 months"})
    out.update(score=_clip(score), alerts=alerts)
    return out


def score_governance(events: list[dict], asof: dt.date) -> dict:
    score, rows, alerts = 85.0, [], []
    for e in events or []:
        kind = str(e.get("type", "")).strip().lower()
        sev = EVENT_SEVERITY.get(kind)
        d = _date(e.get("date"))
        if sev is None or d is None:
            rows.append({**e, "impact": 0.0, "note": "unrecognised type or date — not scored"})
            continue
        age = max((asof - d).days, 0) / 365.25
        impact = sev * 0.5 ** (age / HALF_LIFE_YEARS)
        score -= impact
        rows.append({**e, "label": EVENT_LABELS.get(kind, kind), "age_years": age, "impact": -impact})
        if sev >= 15 and age < 2:
            alerts.append({"severity": "high" if sev >= 25 else "medium",
                           "text": f"{EVENT_LABELS.get(kind, kind)} on {d.isoformat()}: {e.get('detail', '')}".strip(": ")})
    rows.sort(key=lambda r: str(r.get("date", "")), reverse=True)
    return {"score": _clip(score), "events": rows, "alerts": alerts,
            "note": f"Event impacts decay with a {HALF_LIFE_YEARS:.0f}-year half-life; base score 85 with no events."}


def score_capital_allocation(ca: dict, rem: dict | None = None) -> dict:
    if not ca:
        return {"score": None, "note": "No capital-allocation data entered.", "alerts": []}
    parts, alerts = {}, []
    roce = [v for v in (_num(x) for x in (ca.get("roce_pct") or [])) if v is not None]
    wacc = _num(ca.get("wacc_pct")) or 12.0
    if roce:
        spread = sum(roce[-3:]) / len(roce[-3:]) - wacc
        trend = roce[-1] - roce[0]
        parts["roce_spread"] = _clip(50 + 6 * spread + 3 * max(min(trend, 3), -3))
        if spread < 0:
            alerts.append({"severity": "medium", "text": f"ROCE below cost of capital by {abs(spread):.1f} pp"})
    conv = [v for v in (_num(x) for x in (ca.get("cfo_to_ebitda_pct") or [])) if v is not None]
    if conv:
        avg = sum(conv) / len(conv)
        parts["cash_conversion"] = _clip(30 + 0.8 * (avg - 40))
        if avg < 60:
            alerts.append({"severity": "medium", "text": f"Weak cash conversion: CFO/EBITDA averages {avg:.0f}%"})
    nd = _num(ca.get("net_debt_to_ebitda"))
    if nd is not None:
        parts["leverage"] = _clip(90 - 18 * max(nd, 0))
        if nd > 3:
            alerts.append({"severity": "high", "text": f"Net debt / EBITDA {nd:.1f}x"})
    dil = _num(ca.get("equity_dilution_pct_3y"))
    if dil is not None:
        parts["dilution"] = _clip(90 - 4 * max(dil, 0))
    rpt = _num(ca.get("related_party_tx_pct_revenue"))
    if rpt is not None:
        parts["related_party"] = _clip(95 - 5 * max(rpt, 0))
        if rpt > 10:
            alerts.append({"severity": "high", "text": f"Related-party transactions at {rpt:.0f}% of revenue"})
    if rem:
        pay, pat = _num(rem.get("md_pay_growth_pct_3y")), _num(rem.get("pat_growth_pct_3y"))
        if pay is not None and pat is not None:
            parts["pay_vs_performance"] = _clip(70 - 0.8 * max(pay - pat, 0) + 0.2 * max(pat - pay, 0))
            if pay - pat > 30:
                alerts.append({"severity": "medium",
                               "text": f"Top pay grew {pay:.0f}% vs PAT {pat:.0f}% over three years"})
    score = sum(parts.values()) / len(parts) if parts else None
    return {"score": score, "components": parts, "alerts": alerts}


def score_communication(history: list[dict]) -> dict:
    h = [x for x in (history or []) if _num(x.get("confidence")) is not None]
    if not h:
        return {"score": None, "alerts": [], "note": "No earnings-call history (use the earnings-call analyser)."}
    conf = [_num(x["confidence"]) for x in h]
    ev = [_num(x.get("evasiveness")) for x in h if _num(x.get("evasiveness")) is not None]
    last = conf[-1]
    trend = conf[-1] - conf[max(0, len(conf) - 3)] if len(conf) > 1 else 0.0
    score = 0.7 * last + 0.3 * 50 + 0.5 * max(min(trend, 15), -15)
    alerts = []
    if ev:
        score -= 30 * max(ev[-1] - 0.2, 0)
        if len(ev) > 1 and ev[-1] - ev[0] > 0.1:
            alerts.append({"severity": "medium", "text": f"Q&A evasiveness rising ({ev[0]:.2f} → {ev[-1]:.2f})"})
    if trend < -8:
        alerts.append({"severity": "medium", "text": f"Call confidence falling ({trend:+.0f} points over recent calls)"})
    return {"score": _clip(score), "latest_confidence": last, "trend": trend,
            "latest_evasiveness": ev[-1] if ev else None, "alerts": alerts}


# ── Composite ───────────────────────────────────────────────────────────────

def grade(score: float | None) -> str:
    if score is None:
        return "n/a"
    return "A" if score >= 80 else "B" if score >= 65 else "C" if score >= 50 else "D" if score >= 35 else "E"


def score_company(rec: dict, asof: dt.date | None = None, transcripts: list[dict] | None = None) -> dict:
    """Score one company record. `transcripts` (optional): [{"quarter", "text"}] analysed on the fly and
    appended to the call-tone history."""
    asof = asof or dt.date.today()
    rec = deepcopy(rec)
    if transcripts:
        from .earnings_call import analyze_transcript
        hist = rec.setdefault("call_tone_history", [])
        for t in transcripts:
            a = analyze_transcript(t.get("text", ""))
            if "error" not in a:
                hist.append({"quarter": t.get("quarter", "?"), "confidence": a["confidence"]["score"],
                             "evasiveness": a["qa"].get("evasiveness")})
    pillars = {
        "credibility": score_credibility(rec.get("guidance_history")),
        "alignment": score_alignment(rec.get("shareholding"), rec.get("insider_trades"), asof),
        "governance": score_governance(rec.get("events"), asof),
        "capital_allocation": score_capital_allocation(rec.get("capital_allocation"), rec.get("remuneration")),
        "communication": score_communication(rec.get("call_tone_history")),
    }
    avail = {k: v["score"] for k, v in pillars.items() if v.get("score") is not None}
    wsum = sum(WEIGHTS[k] for k in avail)
    composite = sum(WEIGHTS[k] * v for k, v in avail.items()) / wsum if wsum else None
    alerts = []
    for k, v in pillars.items():
        for a in v.get("alerts", []):
            alerts.append({**a, "pillar": k})
    order = {"high": 0, "medium": 1, "low": 2}
    alerts.sort(key=lambda a: order.get(a["severity"], 3))
    # a single severe governance event caps the grade, whatever the averages say
    cap_note = None
    if any(a["severity"] == "high" and a["pillar"] == "governance" for a in alerts) and composite is not None:
        if composite > 49:
            composite, cap_note = 49.0, "Grade capped at C/D because of a recent high-severity governance event."
    coverage = len(avail) / len(WEIGHTS)
    return {
        "company": rec.get("company"), "ticker": rec.get("ticker"), "is_template": bool(rec.get("is_template")),
        "asof": asof.isoformat(), "composite": composite, "grade": grade(composite), "cap_note": cap_note,
        "coverage": coverage, "weights": WEIGHTS,
        "pillars": pillars, "alerts": alerts,
        "verdict": _verdict(composite, coverage, alerts),
    }


def _verdict(score, coverage, alerts) -> str:
    if score is None:
        return "Not enough data entered to score management."
    hi = sum(a["severity"] == "high" for a in alerts)
    base = ("High-quality, credible management" if score >= 80 else "Generally trustworthy management"
            if score >= 65 else "Mixed record — verify claims independently" if score >= 50
            else "Weak record — discount guidance heavily" if score >= 35 else "Serious governance concerns")
    extra = f"; {hi} high-severity alert(s)" if hi else ""
    thin = " (scored on partial data)" if coverage < 0.8 else ""
    return base + extra + thin + "."


def watchlist(records: list[dict], asof: dt.date | None = None) -> dict:
    rows = []
    for rec in records or []:
        s = score_company(rec, asof)
        rows.append({"company": s["company"], "ticker": s["ticker"], "grade": s["grade"], "composite": s["composite"],
                     **{k: v.get("score") for k, v in s["pillars"].items()},
                     "alerts": len(s["alerts"]), "top_alert": s["alerts"][0]["text"] if s["alerts"] else "",
                     "is_template": s["is_template"]})
    rows.sort(key=lambda r: (r["composite"] is None, -(r["composite"] or 0)))
    return {"rows": rows, "weights": WEIGHTS}

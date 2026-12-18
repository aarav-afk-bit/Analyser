"""Full analyst run on synthetic data, and the HTTP API. Synthetic data only: no network."""
import datetime as dt
import json
from pathlib import Path

import numpy as np
import pytest

from nifty_engine.analyst import run_nifty_analysis, session_context
from nifty_engine.data import synthetic_market
from nifty_engine.utils import IST, TradingCalendar

SAMPLE = (Path(__file__).parent / "fixtures" / "sample_call.txt").read_text()


@pytest.fixture(scope="module")
def report():
    out = run_nifty_analysis("synthetic", history=500, refit_every=60, mc_paths=4000, capital=5_000_000)
    assert out.get("error") is None, out.get("trace")
    return out


def test_report_structure(report):
    d = report["data"]
    for key in ("context", "forecast", "levels", "options", "volatility", "regimes", "models", "technical",
                "track_record"):
        assert key in d, key
    json.dumps(d)                                    # fully JSON-serialisable
    assert "not investment advice" in report["report_text"].lower()


def test_forecast_bands_are_ordered_and_probabilities_valid(report):
    for s in (report["data"]["forecast"]["session1"], report["data"]["forecast"]["session2"]):
        q = s["quantiles"]
        vals = [q[k] for k in ("p05", "p10", "p25", "p50", "p75", "p90", "p95")]
        assert vals == sorted(vals)
        assert 0.0 <= s["p_up"] <= 1.0
        assert s["sigma_pct"] > 0
    s1, s2 = report["data"]["forecast"]["session1"], report["data"]["forecast"]["session2"]
    # two sessions ahead must be at least as uncertain as one
    assert (s2["quantiles"]["p95"] - s2["quantiles"]["p05"]) >= 0.95 * (s1["quantiles"]["p95"] - s1["quantiles"]["p05"])


def test_markov_table_rows_are_probabilities(report):
    mk = report["data"]["regimes"]["markov"]
    P = np.array(mk["transition_matrix"])
    assert np.allclose(P.sum(axis=1), 1.0)
    nxt = np.array(mk["next_p_up_by_state"])
    assert np.all((nxt > 0.2) & (nxt < 0.8))        # not the within-state up share (which is ~0 or ~1)


def test_options_recommendations_have_sizing(report):
    o = report["data"]["options"]
    assert o["chain_is_model"]
    assert o["lot_size"] == 65 and o["ranked"]
    for r in o["recommendations"]:
        assert r["sizing"]["max_loss_rupees"] <= 5_000_000 * 0.01 + 1e-6
        assert r["max_loss_pts"] > 0 and 0 <= r["pop"] <= 1


def test_live_context_drops_partial_bar_and_warns_on_gap():
    md = synthetic_market(n_days=900, seed=3, end=dt.date(2026, 12, 16))
    md.is_synthetic = False                          # pretend it came from a live provider
    cal = TradingCalendar()
    ctx = session_context(md, dt.datetime(2026, 12, 16, 12, 0, tzinfo=IST), cal)
    assert ctx["mode"] == "live" and ctx["partial"] is not None
    assert ctx["md_fit"].nifty.index[-1].date() == dt.date(2026, 12, 15)
    # remove an interior bar: the context should flag the hole
    md2 = synthetic_market(n_days=900, seed=3, end=dt.date(2026, 12, 16))
    md2.is_synthetic = False
    md2.nifty = md2.nifty.drop(md2.nifty.index[-2])
    ctx2 = session_context(md2, dt.datetime(2026, 12, 16, 17, 0, tzinfo=IST), cal)
    assert any("no bar for 2026-12-15" in w for w in ctx2["warnings"])


# ── HTTP API ────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient
    from main import app
    return TestClient(app)


def test_health(client):
    h = client.get("/api/health").json()
    assert h["status"] == "healthy" and h["uptime_seconds"] >= 0
    assert set(h["caches"]) == {"analyze", "nifty"} and h["caches"]["nifty"]["max_entries"] > 0


def test_nifty_endpoint_validates_input(client):
    assert client.post("/api/nifty", json={"source": "bogus"}).status_code == 422
    assert client.post("/api/nifty", json={"source": "synthetic", "risk_pct": 50}).status_code == 422


def test_nifty_endpoint_synthetic(client):
    r = client.post("/api/nifty", json={"source": "synthetic"})
    assert r.status_code == 200
    body = r.json()
    assert body["error"] is None and body["data"]["forecast"]["session1"]["median"] > 0
    again = client.post("/api/nifty", json={"source": "synthetic"}).json()
    assert again["cached"] is True
    h = client.get("/api/health").json()
    assert h["nifty_last_run"]["ok"] is True and h["caches"]["nifty"]["hits"] >= 1


def test_earnings_endpoint(client):
    r = client.post("/api/earnings-call", json={"text": SAMPLE, "company": "Example", "period": "Q2"})
    assert r.status_code == 200
    assert 0 <= r.json()["analysis"]["confidence"]["score"] <= 100
    assert client.post("/api/earnings-call", json={"text": "too short"}).status_code == 422


def test_management_endpoints(client):
    t = client.get("/api/management/template").json()
    r = client.post("/api/management/score", json={"record": t, "asof": "2026-12-16"})
    assert r.status_code == 200 and r.json()["grade"] in "ABCDE"
    w = client.post("/api/management/watchlist", json={"records": [t, t]})
    assert w.status_code == 200 and len(w.json()["rows"]) == 2


def test_constituents_endpoint(client):
    c = client.get("/api/nifty/constituents").json()
    assert len(c["constituents"]) == 50

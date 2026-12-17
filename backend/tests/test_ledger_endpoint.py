"""GET /api/nifty/ledger: serves the ledger, caches it, survives network trouble, 404s before the first run."""
import json

import pytest
from fastapi.testclient import TestClient

import main


@pytest.fixture()
def client(monkeypatch):
    main._LEDGER_CACHE.clear()
    yield TestClient(main.app)
    main._LEDGER_CACHE.clear()


def test_serves_and_caches(client, monkeypatch):
    calls = []

    def fake(url, timeout=8.0):
        calls.append(url)
        return json.dumps({"entries": 3, "scored": 2}) if url.endswith("summary.json") else "# Live forecast ledger\n"

    monkeypatch.setattr(main, "_fetch_text", fake)
    r = client.get("/api/nifty/ledger")
    assert r.status_code == 200 and r.json()["summary"]["scored"] == 2 and r.json()["stale"] is False
    client.get("/api/nifty/ledger")
    assert len(calls) == 2                      # second request served from the cache


def test_before_first_run_is_404(client, monkeypatch):
    monkeypatch.setattr(main, "_fetch_text", lambda url, timeout=8.0: None)
    assert client.get("/api/nifty/ledger").status_code == 404


def test_network_failure_serves_last_good_copy(client, monkeypatch):
    monkeypatch.setattr(main, "_fetch_text", lambda url, timeout=8.0: json.dumps({"entries": 1}) if "summary" in url else "")
    assert client.get("/api/nifty/ledger").status_code == 200
    main._LEDGER_CACHE["at"] -= 10 * main._LEDGER_TTL

    def boom(url, timeout=8.0):
        raise OSError("network down")

    monkeypatch.setattr(main, "_fetch_text", boom)
    r = client.get("/api/nifty/ledger")
    assert r.status_code == 200 and r.json()["stale"] is True
    main._LEDGER_CACHE.clear()
    assert client.get("/api/nifty/ledger").status_code == 503

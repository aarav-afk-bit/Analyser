"""GET /api/nifty/overfitting serves the audit when it exists and 404s cleanly when it does not."""
import json

import pytest
from fastapi.testclient import TestClient

import main


@pytest.fixture()
def client():
    return TestClient(main.app)


def test_serves_the_audit(client, tmp_path, monkeypatch):
    d = tmp_path / "overfitting"
    d.mkdir()
    (d / "overfitting_summary.json").write_text(json.dumps({"verdict": ["**No lookahead**"],
                                                             "lookahead": {"passed": True}}))
    (d / "OVERFITTING_REPORT.md").write_text("# Overfitting and leakage audit\n")
    monkeypatch.setattr(main, "BACKTEST_DIR", tmp_path)
    r = client.get("/api/nifty/overfitting")
    assert r.status_code == 200
    body = r.json()
    assert body["summary"]["lookahead"]["passed"] is True and body["report_markdown"].startswith("# Overfitting")


def test_missing_audit_is_a_404(client, tmp_path, monkeypatch):
    monkeypatch.setattr(main, "BACKTEST_DIR", tmp_path)
    r = client.get("/api/nifty/overfitting")
    assert r.status_code == 404 and "overfit_check" in r.json()["detail"]

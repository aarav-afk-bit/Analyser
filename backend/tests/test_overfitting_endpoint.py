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


def test_serves_the_new_engine_checks_when_present(client, tmp_path, monkeypatch):
    d = tmp_path / "overfitting"
    d.mkdir()
    (d / "overfitting_summary.json").write_text(json.dumps({"lookahead": {"passed": True}}))
    (d / "new_engines_summary.json").write_text(json.dumps({"evt": {"n_pass": 15}, "smile": {"rows": [1, 2], "table": []}}))
    (d / "NEW_ENGINES_AUDIT.md").write_text("# Overfitting checks for the newer parts\n")
    monkeypatch.setattr(main, "BACKTEST_DIR", tmp_path)
    body = client.get("/api/nifty/overfitting").json()
    assert body["new_engines"]["evt"]["n_pass"] == 15 and "rows" not in body["new_engines"]["smile"]
    assert body["new_engines_markdown"].startswith("# Overfitting checks")


def test_new_engine_checks_are_optional(client, tmp_path, monkeypatch):
    d = tmp_path / "overfitting"
    d.mkdir()
    (d / "overfitting_summary.json").write_text(json.dumps({"lookahead": {"passed": True}}))
    monkeypatch.setattr(main, "BACKTEST_DIR", tmp_path)
    body = client.get("/api/nifty/overfitting").json()
    assert body["new_engines"] is None and body["new_engines_markdown"] == ""

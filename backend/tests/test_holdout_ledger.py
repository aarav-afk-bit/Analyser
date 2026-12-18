import numpy as np

from scripts.holdout_ledger import LEDGER, REPORT, bh, holm, load, render


def test_holm_and_bh_known_values():
    p = [0.01, 0.04, 0.03, 0.005]
    assert np.allclose(holm(p), [0.03, 0.06, 0.06, 0.02])
    assert np.allclose(bh(p), [0.02, 0.04, 0.04, 0.02])


def test_every_experiment_writeup_is_in_the_ledger():
    d = load()
    listed = {c["writeup"] for c in d["candidates"] if c.get("writeup")}
    on_disk = {p.name for p in LEDGER.parent.glob("*.md")} - {"LEDGER.md"}
    assert on_disk <= listed, f"write-ups missing from ledger.json: {sorted(on_disk - listed)}"
    for c in d["candidates"]:
        assert c["protocol"] in ("dev/holdout", "whole window")
        assert c["dev_p"] is None or 0 <= c["dev_p"] <= 1


def test_ledger_report_is_current():
    assert REPORT.read_text() == render(load()), "run: python -m scripts.holdout_ledger"

"""The live analysis must see at least as much history as the backtest validated its windows on."""

from nifty_engine.forecaster import LIVE_HISTORY, MetaConfig


def test_live_history_fills_the_conformal_pool():
    cfg = MetaConfig()
    # the residual pool needs pool_window scored sessions after the meta layer's own warm-up
    assert LIVE_HISTORY >= cfg.pool_window + cfg.min_history


def test_live_history_gives_evt_enough_errors():
    # backtest/overfitting/NEW_ENGINES_AUDIT.md: every EVT fit on ≥750 errors passed, ≤600 over-breached
    assert LIVE_HISTORY >= 750

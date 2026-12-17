"""
Engine configuration.

Every market convention that changes over time (lot size, expiry weekday,
rates, holidays) lives here and can be overridden with environment variables,
so the engine never silently relies on a stale constant.

Environment overrides
---------------------
NIFTY_LOT_SIZE          contract lot size (default 65)
NIFTY_STRIKE_STEP       strike interval in points (default 50)
NIFTY_EXPIRY_WEEKDAY    weekly expiry weekday, Monday=0 … Friday=4 (default 1 = Tuesday)
NIFTY_RISK_FREE         annual risk-free rate as a decimal (default 0.055)
NIFTY_DIV_YIELD         index dividend yield as a decimal (default 0.012)
NIFTY_HOLIDAYS          comma-separated extra NSE holidays, YYYY-MM-DD
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field, replace


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


def _env_holidays() -> tuple[str, ...]:
    raw = os.environ.get("NIFTY_HOLIDAYS", "")
    return tuple(d.strip() for d in raw.split(",") if d.strip())


# NSE holidays that fall on the same calendar date every year. Festival holidays (Holi, Diwali, Eid …)
# come from NSE's published lists via the `holidays` package (see utils.TradingCalendar); add any that are
# missing for a not-yet-published year through NIFTY_HOLIDAYS or the `extra_holidays` field.
FIXED_DATE_HOLIDAYS = ("01-26", "05-01", "08-15", "10-02", "12-25")


@dataclass
class MarketConventions:
    lot_size: int = field(default_factory=lambda: _env_int("NIFTY_LOT_SIZE", 65))
    strike_step: int = field(default_factory=lambda: _env_int("NIFTY_STRIKE_STEP", 50))
    weekly_expiry_weekday: int = field(default_factory=lambda: _env_int("NIFTY_EXPIRY_WEEKDAY", 1))
    trading_days_per_year: int = 252
    session_open: str = "09:15"
    session_close: str = "15:30"
    session_minutes: int = 375
    risk_free_rate: float = field(default_factory=lambda: _env_float("NIFTY_RISK_FREE", 0.055))
    dividend_yield: float = field(default_factory=lambda: _env_float("NIFTY_DIV_YIELD", 0.012))
    extra_holidays: tuple[str, ...] = field(default_factory=_env_holidays)


@dataclass
class CostModel:
    """Approximate Indian F&O option charges per leg (verify with your broker)."""

    brokerage_per_order: float = 20.0
    stt_sell_pct: float = 0.001          # STT on sell-side option premium
    exchange_txn_pct: float = 0.0003503  # NSE transaction charge on premium
    sebi_per_crore: float = 10.0
    stamp_buy_pct: float = 0.00003       # stamp duty on buy-side premium
    gst_pct: float = 0.18                # on brokerage + exchange + SEBI fees
    slippage_pts: float = 0.5            # per unit, each side

    def leg_round_trip(self, premium: float, qty: int) -> float:
        """Rupee cost to open and close one leg of `qty` units at roughly `premium`."""
        turnover = max(premium, 0.0) * qty
        brokerage = 2 * self.brokerage_per_order
        exch = 2 * turnover * self.exchange_txn_pct
        sebi = 2 * turnover * self.sebi_per_crore / 1e7
        stt = turnover * self.stt_sell_pct
        stamp = turnover * self.stamp_buy_pct
        gst = (brokerage + exch + sebi) * self.gst_pct
        slippage = 2 * self.slippage_pts * qty
        return float(brokerage + exch + sebi + stt + stamp + gst + slippage)


@dataclass
class RiskConfig:
    capital: float = 500_000.0
    risk_per_trade_pct: float = 1.0      # max loss per trade as % of capital
    max_lots: int = 10
    kelly_cap: float = 0.25              # use at most quarter-Kelly
    min_edge_pct_of_risk: float = 2.0    # EV after costs must beat this % of max loss


@dataclass
class ModelConfig:
    history_years: int = 8
    mc_paths: int = 20_000
    intraday_steps: int = 75             # 5-minute bars in a 375-minute session
    markov_states: int = 5
    hmm_states: int = 3
    seed: int = 7
    backtest_days: int = 120
    refit_every: int = 20
    drift_shrink: float = 0.5            # shrink the combined directional signal toward zero
    max_abs_z: float = 0.35              # cap |expected return| at 0.35σ (P(up) within ~36–64%)


@dataclass
class EngineConfig:
    market: MarketConventions = field(default_factory=MarketConventions)
    costs: CostModel = field(default_factory=CostModel)
    risk: RiskConfig = field(default_factory=RiskConfig)
    model: ModelConfig = field(default_factory=ModelConfig)

    def with_risk(self, **kw) -> "EngineConfig":
        kw = {k: v for k, v in kw.items() if v is not None}
        return replace(self, risk=replace(self.risk, **kw))

    def with_model(self, **kw) -> "EngineConfig":
        kw = {k: v for k, v in kw.items() if v is not None}
        return replace(self, model=replace(self.model, **kw))

    def to_dict(self) -> dict:
        return asdict(self)


# Reference valuation bands for the NIFTY 50 used by the fundamental module.
# These are approximate long-run figures, not live data — edit them as your
# own reference changes. NSE moved index P/E to consolidated earnings in 2021,
# which lowered the reported P/E versus older standalone figures.
VALUATION_REFERENCE = {
    "pe_mean": 21.0,
    "pe_sd": 3.5,
    "pb_mean": 3.4,
    "pb_sd": 0.5,
    "dy_mean": 1.3,
    "dy_sd": 0.25,
    "note": "Approximate long-run reference bands; edit nifty_engine/config.py to change.",
}

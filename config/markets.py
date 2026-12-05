"""Exact, immutable market definitions for the 1-minute intraday engine."""
from __future__ import annotations

from dataclasses import dataclass
from zoneinfo import ZoneInfo


def hhmm_to_minutes(value: str) -> int:
    """Convert an ``HH:MM`` wall-clock string into minutes after local midnight."""
    parts = value.split(":")
    if len(parts) != 2 or not all(p.isdigit() and len(p) == 2 for p in parts):
        raise ValueError(f"Time must be formatted as HH:MM, got {value!r}")
    hours, minutes = int(parts[0]), int(parts[1])
    if not (0 <= hours <= 23 and 0 <= minutes <= 59):
        raise ValueError(f"Time out of range: {value!r}")
    return hours * 60 + minutes


@dataclass(frozen=True)
class MarketConfig:
    name: str
    tz: str
    session_start: str
    session_end: str
    trade_start: str
    trade_end: str
    vwap_reset: str
    round_trip_cost: float
    atr_sl_mult: float
    atr_tp_mult: float
    force_eod_close: bool
    periods_per_year: int
    eod_buffer_minutes: int = 10
    breakeven_trigger_atr: float = 1.5
    htf_rule: str = "15min"
    # Mean-reversion entries only in the direction of the higher-timeframe trend.
    mr_trend_filter: bool = False
    # Skip signals whose signal-bar range (high - low) exceeds this many ATRs (0 = off).
    max_signal_range_atr: float = 0.0
    # Enter with a one-bar limit order this many ATRs better than the signal close
    # (0 = market order at the next bar open).
    entry_pullback_atr: float = 0.0

    def __post_init__(self) -> None:
        ZoneInfo(self.tz)
        for field_name in ("session_start", "session_end", "trade_start", "trade_end", "vwap_reset"):
            hhmm_to_minutes(getattr(self, field_name))
        if self.session_start_min >= self.session_end_min:
            raise ValueError(f"{self.name}: session_start must precede session_end")
        if not (self.session_start_min <= self.trade_start_min <= self.trade_end_min <= self.session_end_min):
            raise ValueError(f"{self.name}: trade window must lie inside the session")
        if self.round_trip_cost < 0:
            raise ValueError(f"{self.name}: round_trip_cost must be >= 0")
        if self.atr_sl_mult <= 0 or self.atr_tp_mult <= 0 or self.breakeven_trigger_atr <= 0:
            raise ValueError(f"{self.name}: ATR multipliers must be > 0")
        if self.periods_per_year <= 0 or self.eod_buffer_minutes < 0:
            raise ValueError(f"{self.name}: periods_per_year must be > 0 and eod_buffer_minutes >= 0")
        if self.max_signal_range_atr < 0 or self.entry_pullback_atr < 0:
            raise ValueError(f"{self.name}: max_signal_range_atr and entry_pullback_atr must be >= 0")

    @property
    def session_start_min(self) -> int:
        return hhmm_to_minutes(self.session_start)

    @property
    def session_end_min(self) -> int:
        return hhmm_to_minutes(self.session_end)

    @property
    def trade_start_min(self) -> int:
        return hhmm_to_minutes(self.trade_start)

    @property
    def trade_end_min(self) -> int:
        return hhmm_to_minutes(self.trade_end)

    @property
    def vwap_reset_min(self) -> int:
        return hhmm_to_minutes(self.vwap_reset)

    @property
    def squareoff_min(self) -> int:
        """Minute-of-day at which open positions are force-closed (session_end - buffer)."""
        return self.session_end_min - self.eod_buffer_minutes

    @property
    def is_24_7(self) -> bool:
        return self.session_start == "00:00" and self.session_end == "23:59"


COINDCX = MarketConfig(
    name="COINDCX",
    tz="UTC",
    session_start="00:00",
    session_end="23:59",
    trade_start="00:00",
    trade_end="23:59",
    vwap_reset="00:00",
    # CoinDCX futures taker 0.05% x 2 + 18% GST on fees = 0.118%, plus ~0.03% slippage.
    round_trip_cost=0.0015,
    atr_sl_mult=2.0,
    atr_tp_mult=4.0,
    force_eod_close=False,
    periods_per_year=365,
    mr_trend_filter=True,
    max_signal_range_atr=2.0,
)

NSE = MarketConfig(
    name="NSE",
    tz="Asia/Kolkata",
    session_start="09:15",
    session_end="15:30",
    trade_start="09:30",
    trade_end="15:10",
    vwap_reset="09:15",
    round_trip_cost=0.0004,
    atr_sl_mult=1.5,
    atr_tp_mult=3.0,
    force_eod_close=True,
    periods_per_year=252,
)

US = MarketConfig(
    name="US",
    tz="America/New_York",
    session_start="09:30",
    session_end="16:00",
    trade_start="09:45",
    trade_end="15:45",
    vwap_reset="09:30",
    round_trip_cost=0.0002,
    atr_sl_mult=1.5,
    atr_tp_mult=3.0,
    force_eod_close=True,
    periods_per_year=252,
)

MARKETS: dict[str, MarketConfig] = {"COINDCX": COINDCX, "NSE": NSE, "US": US}


def get_market_config(name: str) -> MarketConfig:
    key = name.strip().upper()
    if key not in MARKETS:
        raise KeyError(f"Unknown market {name!r}; expected one of {sorted(MARKETS)}")
    return MARKETS[key]

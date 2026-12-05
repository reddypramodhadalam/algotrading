"""Supported strategy bar intervals and the matching higher-timeframe (HTF) filter.

All intervals are built from closed CoinDCX 1-minute candles, so backtests and live
trading aggregate identically. The HTF trend filter is always a whole multiple of the
base interval and is shifted by one completed HTF bar before forward-filling.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import pandas as pd

from config.markets import MarketConfig


@dataclass(frozen=True)
class Timeframe:
    name: str
    minutes: int
    htf_rule: str
    warmup_days: float

    def __post_init__(self) -> None:
        if self.minutes < 1:
            raise ValueError("minutes must be >= 1")
        htf_minutes = pd.Timedelta(self.htf_rule) / pd.Timedelta(minutes=1)
        if htf_minutes <= self.minutes or htf_minutes % self.minutes:
            raise ValueError(f"HTF {self.htf_rule} must be a larger whole multiple of {self.minutes}min")
        if self.warmup_days <= 0:
            raise ValueError("warmup_days must be > 0")

    @property
    def rule(self) -> str:
        return f"{self.minutes}min"

    @property
    def delta(self) -> pd.Timedelta:
        return pd.Timedelta(minutes=self.minutes)

    @property
    def bars_per_day(self) -> int:
        return 1440 // self.minutes

    @property
    def htf_label(self) -> str:
        minutes = int(pd.Timedelta(self.htf_rule) / pd.Timedelta(minutes=1))
        return f"{minutes // 60}h" if minutes % 60 == 0 else f"{minutes}m"


TIMEFRAMES: dict[str, Timeframe] = {
    "1m": Timeframe("1m", 1, "15min", 3.0),
    "5m": Timeframe("5m", 5, "1h", 8.0),
    "15m": Timeframe("15m", 15, "1h", 20.0),
    "1h": Timeframe("1h", 60, "4h", 30.0),
}


def get_timeframe(name: str) -> Timeframe:
    key = name.strip().lower()
    if key not in TIMEFRAMES:
        raise KeyError(f"Unknown timeframe {name!r}; expected one of {sorted(TIMEFRAMES)}")
    return TIMEFRAMES[key]


def apply_timeframe(config: MarketConfig, timeframe: Timeframe) -> MarketConfig:
    """Market config whose HTF filter matches ``timeframe``."""
    return replace(config, htf_rule=timeframe.htf_rule)

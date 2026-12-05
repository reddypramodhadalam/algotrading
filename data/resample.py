"""Causal aggregation of closed 1-minute candles into closed N-minute bars.

A bucket ``[T, T + N min)`` is emitted only once the 1-minute candle opening at
``T + N - 1 min`` (or any later candle) has closed, so a bar is never built from a
partially elapsed interval. The same function feeds the backtester and the live trader.
"""
from __future__ import annotations

from typing import Any

import pandas as pd

OHLCV_COLUMNS = ["open", "high", "low", "close", "volume"]
_AGG = {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}


def aggregate_closed_bars(df_1m: pd.DataFrame, minutes: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split closed 1m candles into ``(complete N-minute bars, leftover 1m candles)``.

    ``df_1m`` must be sorted, de-duplicated and contain only closed candles. Leftover rows
    are the candles of the final, still-incomplete bucket (empty when ``minutes == 1``).
    """
    if minutes < 1:
        raise ValueError("minutes must be >= 1")
    frame = df_1m[OHLCV_COLUMNS]
    if frame.empty or minutes == 1:
        return frame.copy(), frame.iloc[0:0].copy()
    keys = frame.index.floor(f"{minutes}min")
    complete = keys + pd.Timedelta(minutes=minutes - 1) <= frame.index[-1]
    done = frame[complete]
    bars = done.groupby(keys[complete]).agg(_AGG)
    bars.index = pd.DatetimeIndex(bars.index, name="timestamp")
    return bars[OHLCV_COLUMNS], frame[~complete].copy()


def resample_closed(df_1m: pd.DataFrame, minutes: int) -> pd.DataFrame:
    """Complete N-minute bars only (the trailing partial bucket is dropped)."""
    return aggregate_closed_bars(df_1m, minutes)[0]


def forming_bar(leftover_1m: pd.DataFrame, forming_1m: dict[str, Any] | None, minutes: int) -> dict[str, Any] | None:
    """Still-forming N-minute bar from the leftover closed candles plus the forming 1m candle."""
    rows: list[dict[str, Any]] = []
    if forming_1m is not None:
        bucket = forming_1m["time"].floor(f"{minutes}min")
    elif not leftover_1m.empty:
        bucket = leftover_1m.index[-1].floor(f"{minutes}min")
    else:
        return None
    part = leftover_1m[leftover_1m.index >= bucket]
    for ts, row in part.iterrows():
        rows.append({"time": ts, **{k: float(row[k]) for k in OHLCV_COLUMNS}})
    if forming_1m is not None:
        rows.append(forming_1m)
    if not rows:
        return None
    return {
        "time": bucket,
        "open": rows[0]["open"],
        "high": max(r["high"] for r in rows),
        "low": min(r["low"] for r in rows),
        "close": rows[-1]["close"],
        "volume": sum(r["volume"] for r in rows),
    }

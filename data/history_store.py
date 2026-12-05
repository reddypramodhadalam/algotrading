"""Local monthly cache of closed CoinDCX candles.

Layout: ``data/history/<PAIR>/<interval>/YYYY-MM.csv.gz`` (UTC timestamps). A month whose
last candle has closed is downloaded once and reused; the current month is always
re-downloaded so the cache never serves a partial month as complete.
"""
from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from data.coindcx_loader import (
    INTERVAL_MS,
    OHLCV_COLUMNS,
    fetch_coindcx_history,
    last_closed_candle_end_ms,
    epoch_ms_to_ts,
    validate_ohlcv,
)

logger = logging.getLogger(__name__)

DEFAULT_ROOT = Path(__file__).resolve().parent / "history"


def _month_path(root: Path, pair: str, interval: str, month: pd.Period) -> Path:
    return root / pair / interval / f"{month.strftime('%Y-%m')}.csv.gz"


def _read_month(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, index_col="timestamp")
    frame.index = pd.DatetimeIndex(pd.to_datetime(frame.index, utc=True), name="timestamp")
    if frame.empty:
        return frame[OHLCV_COLUMNS].astype("float64")
    return validate_ohlcv(frame, f"cache {path.name}")


def load_history(
    pair: str,
    start: pd.Timestamp | str,
    end: pd.Timestamp | str | None = None,
    interval: str = "15m",
    root: Path | str = DEFAULT_ROOT,
) -> pd.DataFrame:
    """Closed candles for ``[start, end]`` (UTC), served from / written to the monthly cache."""
    if interval not in INTERVAL_MS:
        raise ValueError(f"Unsupported interval {interval!r}; supported: {sorted(INTERVAL_MS)}")
    root_path = Path(root)
    start_ts = pd.Timestamp(start)
    start_ts = start_ts.tz_localize("UTC") if start_ts.tzinfo is None else start_ts.tz_convert("UTC")
    last_closed = epoch_ms_to_ts(last_closed_candle_end_ms(interval))
    end_ts = last_closed if end is None else pd.Timestamp(end)
    end_ts = end_ts.tz_localize("UTC") if end_ts.tzinfo is None else end_ts.tz_convert("UTC")
    end_ts = min(end_ts, last_closed)
    if start_ts > end_ts:
        raise ValueError("Requested history range is empty")

    frames: list[pd.DataFrame] = []
    for month in pd.period_range(start_ts.tz_localize(None), end_ts.tz_localize(None), freq="M"):
        path = _month_path(root_path, pair, interval, month)
        month_start = month.start_time.tz_localize("UTC")
        month_end = month.end_time.tz_localize("UTC")
        complete = month_end <= last_closed
        if complete and path.exists():
            frames.append(_read_month(path))
            continue
        try:
            part = fetch_coindcx_history(pair, start=month_start, end=min(month_end, last_closed), interval=interval)
        except ValueError as exc:
            logger.warning("%s %s %s: %s", pair, interval, month, exc)
            part = pd.DataFrame(columns=OHLCV_COLUMNS, dtype="float64",
                                index=pd.DatetimeIndex([], tz="UTC", name="timestamp"))
        path.parent.mkdir(parents=True, exist_ok=True)
        part.to_csv(path, compression="gzip")
        frames.append(part)

    non_empty = [f for f in frames if not f.empty]
    if not non_empty:
        raise ValueError(f"No cached or downloadable candles for {pair} {interval} in range")
    out = validate_ohlcv(pd.concat(non_empty), f"history {pair}")
    return out[(out.index >= start_ts) & (out.index <= end_ts)]

"""CoinDCX public 1-minute candle fetcher (paginated) and CSV OHLCV loader.

CoinDCX endpoint: ``GET https://public.coindcx.com/market_data/candles``
params ``pair``, ``interval``, ``limit`` (max 1000), optional ``startTime`` / ``endTime``
(epoch milliseconds, both inclusive). The response is a JSON list of objects with
``time`` (candle open, epoch ms), ``open``, ``high``, ``low``, ``close``, ``volume``,
ordered newest first. No API key is required.
"""
from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

from config.markets import MarketConfig

logger = logging.getLogger(__name__)

COINDCX_CANDLES_URL = "https://public.coindcx.com/market_data/candles"
INTERVAL_MS: dict[str, int] = {"1m": 60_000, "15m": 900_000, "1h": 3_600_000}
MAX_LIMIT = 1000
OHLCV_COLUMNS = ["open", "high", "low", "close", "volume"]
_RETRYABLE_STATUS = {429, 500, 502, 503, 504}
_EPOCH = pd.Timestamp("1970-01-01", tz="UTC")
_ONE_MS = pd.Timedelta(milliseconds=1)


def _empty_ohlcv(tz: str = "UTC") -> pd.DataFrame:
    return pd.DataFrame(
        {c: pd.Series(dtype="float64") for c in OHLCV_COLUMNS},
        index=pd.DatetimeIndex([], tz=tz, name="timestamp"),
    )


def ts_to_epoch_ms(ts: pd.Timestamp) -> int:
    if ts.tzinfo is None:
        raise ValueError(f"Timestamp {ts} must be timezone-aware")
    return int((ts.tz_convert("UTC") - _EPOCH) // _ONE_MS)


def epoch_ms_to_ts(ms: int) -> pd.Timestamp:
    return _EPOCH + pd.Timedelta(milliseconds=int(ms))


def last_closed_candle_end_ms(interval: str = "1m", now: pd.Timestamp | None = None) -> int:
    """Epoch-ms upper bound that excludes the still-forming candle."""
    step = INTERVAL_MS[interval]
    now_ts = pd.Timestamp.now(tz="UTC") if now is None else now
    now_ms = ts_to_epoch_ms(now_ts)
    current_open = (now_ms // step) * step
    return current_open - 1


def validate_ohlcv(df: pd.DataFrame, source: str) -> pd.DataFrame:
    """Coerce, sort, de-duplicate and integrity-check an OHLCV frame.

    Rows are dropped when any value is non-finite, any price is <= 0, volume < 0,
    ``high < max(open, close)``, ``low > min(open, close)``, ``high < low`` or the
    timestamp is not aligned to a whole minute. Raises ``ValueError`` if nothing survives.
    """
    missing = [c for c in OHLCV_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{source}: missing OHLCV columns {missing}")
    if not isinstance(df.index, pd.DatetimeIndex) or df.index.tz is None:
        raise ValueError(f"{source}: index must be a timezone-aware DatetimeIndex")

    out = df[OHLCV_COLUMNS].apply(pd.to_numeric, errors="coerce").astype("float64")
    n_in = len(out)
    out = out[~out.index.isna()]
    out = out.sort_index(kind="mergesort")
    n_dupes = int(out.index.duplicated(keep="last").sum())
    out = out[~out.index.duplicated(keep="last")]

    finite = pd.Series(np.isfinite(out.to_numpy()).all(axis=1), index=out.index)
    body_hi = out[["open", "close"]].max(axis=1)
    body_lo = out[["open", "close"]].min(axis=1)
    valid = (
        finite
        & (out[["open", "high", "low", "close"]] > 0).all(axis=1)
        & (out["volume"] >= 0)
        & (out["high"] >= body_hi)
        & (out["low"] <= body_lo)
        & (out["high"] >= out["low"])
    )
    aligned = pd.Series(out.index == out.index.floor("min"), index=out.index)
    keep = valid & aligned
    n_bad = int((~keep).sum())
    out = out[keep]
    if n_dupes or n_bad:
        logger.warning(
            "%s: dropped %d duplicate and %d invalid/misaligned rows (of %d)", source, n_dupes, n_bad, n_in
        )
    if out.empty:
        raise ValueError(f"{source}: no valid OHLCV rows after integrity validation")
    out.index.name = "timestamp"
    return out


def parse_coindcx_candles(payload: Any) -> pd.DataFrame:
    """Parse a CoinDCX candles JSON payload into a validated UTC-indexed OHLCV frame."""
    if not isinstance(payload, list):
        raise ValueError(f"Unexpected CoinDCX response (expected list): {str(payload)[:300]}")
    if not payload:
        return _empty_ohlcv("UTC")
    frame = pd.DataFrame(payload)
    missing = [c for c in ["time", *OHLCV_COLUMNS] if c not in frame.columns]
    if missing:
        raise ValueError(f"CoinDCX candles missing fields {missing}")
    times = pd.to_datetime(pd.to_numeric(frame["time"], errors="coerce"), unit="ms", utc=True)
    frame.index = pd.DatetimeIndex(times, name="timestamp")
    return validate_ohlcv(frame[OHLCV_COLUMNS], "CoinDCX")


def _get_json(
    session: requests.Session, params: dict[str, Any], timeout: float, max_retries: int
) -> Any:
    last_error: Exception | None = None
    for attempt in range(max_retries + 1):
        wait_seconds = float(2**attempt)
        try:
            resp = session.get(COINDCX_CANDLES_URL, params=params, timeout=timeout)
        except (requests.ConnectionError, requests.Timeout) as exc:
            last_error = exc
        else:
            if resp.status_code == 200:
                return resp.json()
            if resp.status_code not in _RETRYABLE_STATUS:
                raise RuntimeError(f"CoinDCX HTTP {resp.status_code}: {resp.text[:300]}")
            last_error = RuntimeError(f"CoinDCX HTTP {resp.status_code}: {resp.text[:300]}")
            retry_after = resp.headers.get("Retry-After", "")
            if retry_after.replace(".", "", 1).isdigit():
                wait_seconds = max(wait_seconds, float(retry_after))
        if attempt < max_retries:
            logger.warning("CoinDCX request failed (%s); retrying in %.1fs", last_error, wait_seconds)
            time.sleep(wait_seconds)
    raise RuntimeError(f"CoinDCX request failed after {max_retries + 1} attempts") from last_error


def fetch_coindcx_candles(
    pair: str = "B-BTC_USDT",
    interval: str = "1m",
    limit: int = 1000,
    start_time_ms: int | None = None,
    end_time_ms: int | None = None,
    session: requests.Session | None = None,
    timeout: float = 15.0,
    max_retries: int = 5,
) -> pd.DataFrame:
    """Single request to the CoinDCX candles endpoint."""
    if interval not in INTERVAL_MS:
        raise ValueError(f"Unsupported interval {interval!r}; supported: {sorted(INTERVAL_MS)}")
    if not 1 <= limit <= MAX_LIMIT:
        raise ValueError(f"limit must be in [1, {MAX_LIMIT}], got {limit}")
    params: dict[str, Any] = {"pair": pair, "interval": interval, "limit": limit}
    if start_time_ms is not None:
        params["startTime"] = int(start_time_ms)
    if end_time_ms is not None:
        params["endTime"] = int(end_time_ms)
    own_session = session is None
    sess = requests.Session() if session is None else session
    try:
        payload = _get_json(sess, params, timeout, max_retries)
    finally:
        if own_session:
            sess.close()
    return parse_coindcx_candles(payload)


def fetch_coindcx_history(
    pair: str = "B-BTC_USDT",
    days: float | None = 7.0,
    start: pd.Timestamp | str | None = None,
    end: pd.Timestamp | str | None = None,
    interval: str = "1m",
    limit: int = 1000,
    pause_seconds: float = 0.25,
    session: requests.Session | None = None,
    timeout: float = 15.0,
    max_retries: int = 5,
) -> pd.DataFrame:
    """Paginated multi-day fetch of completed CoinDCX candles.

    The range ``[start, end]`` is split into windows of exactly ``limit`` candles, so every
    window is fully returned by one request regardless of the API's internal ordering.
    ``start``/``end`` must be timezone-aware when given; otherwise the range is the last
    ``days`` days ending at the most recent fully closed candle.
    """
    if interval not in INTERVAL_MS:
        raise ValueError(f"Unsupported interval {interval!r}; supported: {sorted(INTERVAL_MS)}")
    if not 1 <= limit <= MAX_LIMIT:
        raise ValueError(f"limit must be in [1, {MAX_LIMIT}], got {limit}")
    step = INTERVAL_MS[interval]

    end_ms = last_closed_candle_end_ms(interval)
    if end is not None:
        end_ms = min(end_ms, ts_to_epoch_ms(pd.Timestamp(end)))
    if start is not None:
        start_ms = ts_to_epoch_ms(pd.Timestamp(start))
    elif days is not None:
        if days <= 0:
            raise ValueError("days must be > 0")
        start_ms = end_ms + 1 - int(round(days * 86_400_000))
    else:
        raise ValueError("Provide either `days` or `start`")
    start_ms = -(-start_ms // step) * step
    if start_ms > end_ms:
        raise ValueError("Requested CoinDCX range is empty")

    chunk_ms = limit * step
    n_requests = -(-(end_ms - start_ms + 1) // chunk_ms)
    logger.info(
        "Fetching %s %s candles %s -> %s in %d request(s)",
        pair, interval, epoch_ms_to_ts(start_ms), epoch_ms_to_ts(end_ms), n_requests,
    )

    own_session = session is None
    sess = requests.Session() if session is None else session
    sess.headers.update({"Accept": "application/json"})
    frames: list[pd.DataFrame] = []
    cursor = start_ms
    request_no = 0
    try:
        while cursor <= end_ms:
            chunk_end = min(cursor + chunk_ms - 1, end_ms)
            part = fetch_coindcx_candles(
                pair, interval, limit, cursor, chunk_end, sess, timeout, max_retries
            )
            request_no += 1
            if not part.empty:
                in_range = (part.index >= epoch_ms_to_ts(cursor)) & (part.index <= epoch_ms_to_ts(chunk_end))
                part = part[in_range]
            if not part.empty:
                frames.append(part)
            logger.info("CoinDCX request %d/%d: %d candles", request_no, n_requests, len(part))
            cursor = chunk_end + 1
            if cursor <= end_ms and pause_seconds > 0:
                time.sleep(pause_seconds)
    finally:
        if own_session:
            sess.close()

    if not frames:
        raise ValueError(f"CoinDCX returned no candles for {pair} in the requested range")
    out = validate_ohlcv(pd.concat(frames), f"CoinDCX {pair}")
    expected = (end_ms - start_ms) // step + 1
    if len(out) < expected:
        logger.warning("CoinDCX %s: %d of %d expected candles present (gaps in history)", pair, len(out), expected)
    return out


_TIMESTAMP_CANDIDATES = ("timestamp", "datetime", "date_time")


def _parse_timestamps(values: pd.Series, tz: str) -> pd.DatetimeIndex:
    if pd.api.types.is_numeric_dtype(values):
        nums = pd.to_numeric(values, errors="coerce")
        magnitude = float(nums.abs().median())
        if magnitude >= 1e17:
            unit = "ns"
        elif magnitude >= 1e14:
            unit = "us"
        elif magnitude >= 1e11:
            unit = "ms"
        else:
            unit = "s"
        return pd.DatetimeIndex(pd.to_datetime(nums, unit=unit, utc=True)).tz_convert(tz)

    text = values.astype(str).str.strip()
    try:
        parsed = pd.DatetimeIndex(pd.to_datetime(text))
    except (ValueError, TypeError):
        parsed = pd.DatetimeIndex(pd.to_datetime(text, utc=True))
    if parsed.tz is None:
        return parsed.tz_localize(tz, ambiguous="raise", nonexistent="raise")
    return parsed.tz_convert(tz)


def load_csv_ohlcv(filepath: str, config: MarketConfig, timestamp_col: str | None = None) -> pd.DataFrame:
    """Load a 1-minute OHLCV CSV into a validated frame indexed in ``config.tz``.

    Columns are matched case-insensitively. The timestamp is taken from ``timestamp_col``
    when given, otherwise from the first of ``timestamp``/``datetime``/``date_time``, then
    ``date`` + ``time`` combined, then ``time`` or ``date``. Epoch numbers (s/ms/us/ns) are
    treated as UTC; timezone-naive strings are exchange-local wall-clock time (``config.tz``);
    offset-aware strings are converted to ``config.tz``.
    """
    path = Path(filepath)
    if not path.is_file():
        raise FileNotFoundError(f"CSV not found: {path}")
    raw = pd.read_csv(path)
    raw.columns = [str(c).strip().lower() for c in raw.columns]

    if timestamp_col is not None:
        key = timestamp_col.strip().lower()
        if key not in raw.columns:
            raise ValueError(f"{path.name}: timestamp column {timestamp_col!r} not found")
        stamps = raw[key]
    else:
        found = next((c for c in _TIMESTAMP_CANDIDATES if c in raw.columns), None)
        if found is not None:
            stamps = raw[found]
        elif "date" in raw.columns and "time" in raw.columns:
            stamps = raw["date"].astype(str).str.strip() + " " + raw["time"].astype(str).str.strip()
        elif "time" in raw.columns:
            stamps = raw["time"]
        elif "date" in raw.columns:
            stamps = raw["date"]
        else:
            raise ValueError(f"{path.name}: no timestamp column found in {list(raw.columns)}")

    missing = [c for c in OHLCV_COLUMNS if c not in raw.columns]
    if missing:
        raise ValueError(f"{path.name}: missing OHLCV columns {missing}")

    frame = raw[OHLCV_COLUMNS].copy()
    frame.index = _parse_timestamps(stamps, config.tz)
    frame.index.name = "timestamp"
    return validate_ohlcv(frame, path.name)

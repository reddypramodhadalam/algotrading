"""Causal 1-minute and 15-minute technical indicators.

Every computation uses only the current and past bars: no negative shifts, no centered
windows. Higher-timeframe (15m) features are shifted by one *completed* 15m bar before
being forward-filled onto the 1-minute index.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from config.markets import MarketConfig

OHLCV_COLUMNS = ["open", "high", "low", "close", "volume"]


def to_market_time(df: pd.DataFrame, config: MarketConfig) -> pd.DataFrame:
    """Return a copy indexed in ``config.tz`` after strict index checks."""
    if not isinstance(df.index, pd.DatetimeIndex) or df.index.tz is None:
        raise ValueError("OHLCV index must be a timezone-aware DatetimeIndex")
    out = df.copy()
    out.index = out.index.tz_convert(config.tz)
    if not out.index.is_monotonic_increasing:
        raise ValueError("OHLCV index must be sorted ascending")
    if out.index.has_duplicates:
        raise ValueError("OHLCV index contains duplicate timestamps")
    return out


def minute_of_day(index: pd.DatetimeIndex) -> np.ndarray:
    return (index.hour * 60 + index.minute).to_numpy(dtype=np.int64)


def filter_session(df: pd.DataFrame, config: MarketConfig) -> pd.DataFrame:
    """Keep bars whose open time lies in ``[session_start, session_end)`` (24/7 keeps all)."""
    if config.is_24_7:
        return df
    mod = minute_of_day(df.index)
    mask = (mod >= config.session_start_min) & (mod < config.session_end_min)
    return df.loc[mask]


def wilder_smooth(values: pd.Series, period: int) -> pd.Series:
    """Wilder's smoothing (RMA): SMA seed over the first ``period`` valid values, then
    ``prev + (x - prev) / period``. NaNs after the seed carry the previous value."""
    if period < 1:
        raise ValueError("period must be >= 1")
    x = values.to_numpy(dtype="float64")
    n = x.size
    out = np.full(n, np.nan)
    if n < period:
        return pd.Series(out, index=values.index)
    valid = (~np.isnan(x)).astype(np.int64)
    run = np.convolve(valid, np.ones(period, dtype=np.int64), mode="valid")
    starts = np.flatnonzero(run == period)
    if starts.size == 0:
        return pd.Series(out, index=values.index)
    seed_idx = int(starts[0]) + period - 1
    prev = float(x[int(starts[0]) : seed_idx + 1].mean())
    out[seed_idx] = prev
    xs = x.tolist()
    for j in range(seed_idx + 1, n):
        v = xs[j]
        if v == v:
            prev = prev + (v - prev) / period
        out[j] = prev
    return pd.Series(out, index=values.index)


def ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False, min_periods=span).mean()


def rsi_wilder(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = wilder_smooth(gain, period).to_numpy()
    avg_loss = wilder_smooth(loss, period).to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        raw = 100.0 - 100.0 / (1.0 + avg_gain / avg_loss)
    rsi = np.where(avg_loss == 0.0, np.where(avg_gain == 0.0, 50.0, 100.0), raw)
    rsi = np.where(np.isnan(avg_gain) | np.isnan(avg_loss), np.nan, rsi)
    return pd.Series(rsi, index=close.index)


def true_range(high: pd.Series, low: pd.Series, close: pd.Series) -> pd.Series:
    prev_close = close.shift(1)
    ranges = pd.concat([high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1)
    return ranges.max(axis=1, skipna=False)


def adx_wilder(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.DataFrame:
    """Wilder's +DI, -DI, ADX and ATR."""
    up = high.diff()
    down = -low.diff()
    plus_dm = pd.Series(np.where((up > down) & (up > 0), up, 0.0), index=high.index).where(up.notna())
    minus_dm = pd.Series(np.where((down > up) & (down > 0), down, 0.0), index=high.index).where(down.notna())
    atr = wilder_smooth(true_range(high, low, close), period)
    sm_plus = wilder_smooth(plus_dm, period)
    sm_minus = wilder_smooth(minus_dm, period)
    atr_ok = atr > 0
    plus_di = (100.0 * sm_plus / atr.where(atr_ok)).where(atr_ok, 0.0).where(atr.notna())
    minus_di = (100.0 * sm_minus / atr.where(atr_ok)).where(atr_ok, 0.0).where(atr.notna())
    di_sum = plus_di + minus_di
    dx = (100.0 * (plus_di - minus_di).abs() / di_sum.where(di_sum > 0)).where(di_sum > 0, 0.0)
    dx = dx.where(di_sum.notna())
    adx = wilder_smooth(dx, period)
    return pd.DataFrame({"plus_di": plus_di, "minus_di": minus_di, "adx": adx, "atr": atr}, index=high.index)


def vwap_session_key(index: pd.DatetimeIndex, config: MarketConfig) -> pd.DatetimeIndex:
    """Session date for each bar, anchored at ``config.vwap_reset`` in exchange wall-clock time.

    A bar belongs to session D when its local wall-clock time is in
    ``[D + vwap_reset, D + 1 day + vwap_reset)``; DST-safe because it works on wall-clock time.
    """
    local_wall = index.tz_convert(config.tz).tz_localize(None)
    offset = pd.Timedelta(minutes=config.vwap_reset_min)
    return (local_wall - offset).normalize()


def session_vwap(df: pd.DataFrame, config: MarketConfig) -> pd.DataFrame:
    """Session-anchored volume-weighted average price and 1-sigma volume-weighted bands."""
    key = np.asarray(vwap_session_key(df.index, config))
    tp = (df["high"] + df["low"] + df["close"]) / 3.0
    vol = df["volume"]
    ref = tp.groupby(key).transform("first")
    dev = tp - ref
    cum_v = vol.groupby(key).cumsum()
    cum_pv = (dev * vol).groupby(key).cumsum()
    cum_pv2 = (dev * dev * vol).groupby(key).cumsum()
    has_vol = cum_v > 0
    mean_dev = (cum_pv / cum_v.where(has_vol)).where(has_vol)
    var = (cum_pv2 / cum_v.where(has_vol) - mean_dev * mean_dev).clip(lower=0.0)
    std = np.sqrt(var)
    vwap = ref + mean_dev
    return pd.DataFrame(
        {
            "vwap": vwap,
            "vwap_std": std,
            "vwap_std1_upper": vwap + std,
            "vwap_std1_lower": vwap - std,
        },
        index=df.index,
    )


def higher_timeframe_features(df: pd.DataFrame, config: MarketConfig) -> pd.DataFrame:
    """15m EMA50/ADX14 computed on completed 15m bars, shifted 1 bar, forward-filled to 1m."""
    htf = (
        df[OHLCV_COLUMNS]
        .resample(config.htf_rule, label="left", closed="left")
        .agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"})
        .dropna(subset=["close"])
    )
    htf_adx = adx_wilder(htf["high"], htf["low"], htf["close"], 14)
    feats = pd.DataFrame(
        {
            "htf_close": htf["close"],
            "htf_ema50": ema(htf["close"], 50),
            "htf_adx14": htf_adx["adx"],
        },
        index=htf.index,
    )
    shifted = feats.shift(1)
    return shifted.reindex(df.index, method="ffill")


def compute_all_indicators(df_1m: pd.DataFrame, config: MarketConfig) -> pd.DataFrame:
    """Compute every 1m/15m indicator used by the pattern and strategy layers.

    Input bars are converted to ``config.tz`` and restricted to the active session
    (all bars for 24/7 markets) before any indicator is computed.
    """
    missing = [c for c in OHLCV_COLUMNS if c not in df_1m.columns]
    if missing:
        raise ValueError(f"Missing OHLCV columns {missing}")
    out = filter_session(to_market_time(df_1m[OHLCV_COLUMNS].astype("float64"), config), config)
    if out.empty:
        raise ValueError(f"No bars inside the {config.name} session {config.session_start}-{config.session_end}")

    close, high, low, volume = out["close"], out["high"], out["low"], out["volume"]

    htf = higher_timeframe_features(out, config)
    vwap = session_vwap(out, config)
    adx = adx_wilder(high, low, close, 14)

    bb_mid = close.rolling(20, min_periods=20).mean()
    bb_std = close.rolling(20, min_periods=20).std(ddof=0)
    bb_upper = bb_mid + 2.0 * bb_std
    bb_lower = bb_mid - 2.0 * bb_std
    bb_width = (bb_upper - bb_lower) / bb_mid
    band = bb_upper - bb_lower
    bb_pct_b = ((close - bb_lower) / band.where(band > 0)).where(~(band == 0), 0.5)
    bb_width_q15 = bb_width.rolling(50, min_periods=50).quantile(0.15, interpolation="linear")
    bb_squeeze = (bb_width < bb_width_q15).astype(bool)

    features = pd.DataFrame(
        {
            "htf_close": htf["htf_close"],
            "htf_ema50": htf["htf_ema50"],
            "htf_adx14": htf["htf_adx14"],
            "vwap": vwap["vwap"],
            "vwap_std": vwap["vwap_std"],
            "vwap_std1_upper": vwap["vwap_std1_upper"],
            "vwap_std1_lower": vwap["vwap_std1_lower"],
            "ema20": ema(close, 20),
            "ema50": ema(close, 50),
            "vol_ma20": volume.rolling(20, min_periods=20).mean(),
            "rsi14": rsi_wilder(close, 14),
            "plus_di": adx["plus_di"],
            "minus_di": adx["minus_di"],
            "adx14": adx["adx"],
            "atr14": adx["atr"],
            "bb_mid": bb_mid,
            "bb_upper": bb_upper,
            "bb_lower": bb_lower,
            "bb_width": bb_width,
            "bb_pct_b": bb_pct_b,
            "bb_width_q15": bb_width_q15,
            "bb_squeeze": bb_squeeze,
        },
        index=out.index,
    )
    return pd.concat([out, features], axis=1)

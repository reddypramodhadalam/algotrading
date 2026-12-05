"""Two-regime (trend breakout / range mean-reversion) 1-minute signal engine."""
from __future__ import annotations

import numpy as np
import pandas as pd

from config.markets import MarketConfig
from indicators.technical import compute_all_indicators, minute_of_day
from patterns.chart_analyzer import detect_chart_patterns

TREND_ADX = 25.0
RANGE_ADX = 20.0
VOLUME_SURGE_MULT = 1.5
SQUEEZE_LOOKBACK = 3
TREND_RSI_LONG = 60.0
TREND_RSI_SHORT = 40.0
MR_RSI_LONG = 30.0
MR_RSI_SHORT = 70.0

REGIME_NONE = 0
REGIME_TREND = 1
REGIME_MEAN_REVERSION = 2

REQUIRED_COLUMNS = [
    "open", "high", "low", "close", "volume",
    "htf_close", "htf_ema50", "vwap", "vwap_std1_upper", "vwap_std1_lower",
    "ema20", "ema50", "vol_ma20", "rsi14", "adx14", "atr14",
    "bb_upper", "bb_lower", "bb_squeeze",
    "ascending_triangle", "asc_tri_resistance", "descending_triangle", "desc_tri_support",
    "double_bottom", "dbl_bottom_neckline", "double_top", "dbl_top_neckline",
    "bull_flag", "bear_flag", "flag_breakout_level",
    "bullish_engulfing", "bearish_engulfing", "hammer", "shooting_star",
]


def trade_window_mask(index: pd.DatetimeIndex, config: MarketConfig) -> np.ndarray:
    """True for bars whose local open time is inside ``[trade_start, trade_end]``."""
    mod = minute_of_day(index.tz_convert(config.tz))
    return (mod >= config.trade_start_min) & (mod <= config.trade_end_min)


def _crossed_above(close: pd.Series, level: pd.Series) -> pd.Series:
    return (close > level) & (close.shift(1) <= level)


def _crossed_below(close: pd.Series, level: pd.Series) -> pd.Series:
    return (close < level) & (close.shift(1) >= level)


def generate_signals(df: pd.DataFrame, config: MarketConfig) -> pd.DataFrame:
    """Append ``regime``, ``signal`` (1 long / -1 short / 0 flat), ATR distances and
    indicative ``stop_loss`` / ``take_profit`` levels (relative to the signal bar close).

    Signals are evaluated on the close of bar ``i``; the backtester fills them at the open
    of bar ``i + 1`` and re-anchors the same ATR distances to that fill price.
    """
    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"generate_signals requires columns {missing}")

    out = df.copy()
    o, c = out["open"], out["close"]
    adx = out["adx14"]
    in_window = pd.Series(trade_window_mask(out.index, config), index=out.index)

    trending = adx > TREND_ADX
    ranging = adx < RANGE_ADX
    volume_surge = out["volume"] > VOLUME_SURGE_MULT * out["vol_ma20"]
    squeeze_recent = (
        out["bb_squeeze"].astype("float64").shift(1).rolling(SQUEEZE_LOOKBACK, min_periods=SQUEEZE_LOOKBACK).max()
        == 1.0
    )

    breakout_up = (
        (squeeze_recent & (c > out["bb_upper"]))
        | (out["ascending_triangle"] & _crossed_above(c, out["asc_tri_resistance"]))
        | (out["double_bottom"] & _crossed_above(c, out["dbl_bottom_neckline"]))
        | (out["bull_flag"] & _crossed_above(c, out["flag_breakout_level"]))
    )
    breakout_down = (
        (squeeze_recent & (c < out["bb_lower"]))
        | (out["descending_triangle"] & _crossed_below(c, out["desc_tri_support"]))
        | (out["double_top"] & _crossed_below(c, out["dbl_top_neckline"]))
        | (out["bear_flag"] & _crossed_below(c, out["flag_breakout_level"]))
    )

    trend_long = (
        trending
        & (out["htf_close"] > out["htf_ema50"])
        & (c > out["vwap"])
        & (out["ema20"] > out["ema50"])
        & (out["rsi14"] > TREND_RSI_LONG)
        & volume_surge
        & breakout_up
    )
    trend_short = (
        trending
        & (out["htf_close"] < out["htf_ema50"])
        & (c < out["vwap"])
        & (out["ema20"] < out["ema50"])
        & (out["rsi14"] < TREND_RSI_SHORT)
        & volume_surge
        & breakout_down
    )

    mr_long = (
        ranging
        & (c < out["bb_lower"])
        & (out["rsi14"] < MR_RSI_LONG)
        & (c > out["vwap_std1_lower"])
        & (out["bullish_engulfing"] | out["hammer"] | (c > o))
    )
    mr_short = (
        ranging
        & (c > out["bb_upper"])
        & (out["rsi14"] > MR_RSI_SHORT)
        & (c < out["vwap_std1_upper"])
        & (out["bearish_engulfing"] | out["shooting_star"] | (c < o))
    )

    if config.mr_trend_filter:
        mr_long = mr_long & (out["htf_close"] > out["htf_ema50"])
        mr_short = mr_short & (out["htf_close"] < out["htf_ema50"])

    atr_ok = out["atr14"] > 0
    if config.max_signal_range_atr > 0:
        atr_ok = atr_ok & ((out["high"] - out["low"]) <= config.max_signal_range_atr * out["atr14"])
    long_ok = (trend_long | mr_long) & in_window & atr_ok
    short_ok = (trend_short | mr_short) & in_window & atr_ok
    conflict = long_ok & short_ok
    signal = np.where(long_ok & ~conflict, 1, np.where(short_ok & ~conflict, -1, 0)).astype(np.int8)

    regime = np.where(trending, REGIME_TREND, np.where(ranging, REGIME_MEAN_REVERSION, REGIME_NONE)).astype(np.int8)
    sl_distance = config.atr_sl_mult * out["atr14"]
    tp_distance = config.atr_tp_mult * out["atr14"]

    out["in_trade_window"] = in_window.astype(bool)
    out["regime"] = regime
    out["signal"] = signal
    out["sl_distance"] = sl_distance
    out["tp_distance"] = tp_distance
    out["stop_loss"] = np.where(signal == 1, c - sl_distance, np.where(signal == -1, c + sl_distance, np.nan))
    out["take_profit"] = np.where(signal == 1, c + tp_distance, np.where(signal == -1, c - tp_distance, np.nan))
    return out


def build_signal_frame(df_1m: pd.DataFrame, config: MarketConfig, pattern_window: int = 35) -> pd.DataFrame:
    """Full causal pipeline: indicators -> chart/candlestick patterns -> regime signals."""
    indicators = compute_all_indicators(df_1m, config)
    patterns = detect_chart_patterns(indicators, window=pattern_window)
    return generate_signals(patterns, config)

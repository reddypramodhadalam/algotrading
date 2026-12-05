"""Causal structural chart patterns and vectorized candlestick patterns.

Structural patterns at bar ``i`` are detected only from the closed slice
``[i - window, i)`` (bar ``i`` excluded), so every emitted level is known before bar ``i``
trades; the strategy then tests whether bar ``i`` closes beyond that level.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.signal import find_peaks

PEAK_DISTANCE = 4
TRIANGLE_TOLERANCE = 0.0015
DOUBLE_TOLERANCE = 0.0020
FLAG_IMPULSE_BARS = 10
FLAG_CONSOLIDATION_BARS = 5
FLAG_IMPULSE_ATR = 2.5
FLAG_MAX_RETRACE = 0.5

REQUIRED_COLUMNS = ["open", "high", "low", "close", "atr14", "bb_width"]


def _structural_patterns(high: np.ndarray, low: np.ndarray, window: int) -> dict[str, np.ndarray]:
    n = high.size
    asc = np.zeros(n, dtype=bool)
    desc = np.zeros(n, dtype=bool)
    dbl_bot = np.zeros(n, dtype=bool)
    dbl_top = np.zeros(n, dtype=bool)
    asc_level = np.full(n, np.nan)
    desc_level = np.full(n, np.nan)
    dbl_bot_level = np.full(n, np.nan)
    dbl_top_level = np.full(n, np.nan)

    for i in range(window, n):
        h = high[i - window : i]
        lo = low[i - window : i]
        peaks = find_peaks(h, distance=PEAK_DISTANCE)[0]
        troughs = find_peaks(-lo, distance=PEAK_DISTANCE)[0]
        two_peaks = peaks.size >= 2
        two_troughs = troughs.size >= 2
        h1 = h2 = l1 = l2 = np.nan
        highs_gap = lows_gap = np.inf

        if two_peaks:
            h1, h2 = h[peaks[-2]], h[peaks[-1]]
            highs_gap = abs(h2 - h1) / h1
        if two_troughs:
            l1, l2 = lo[troughs[-2]], lo[troughs[-1]]
            lows_gap = abs(l2 - l1) / l1

        if two_peaks and two_troughs:
            if highs_gap <= TRIANGLE_TOLERANCE and l2 > l1:
                asc[i] = True
                asc_level[i] = max(h1, h2)
            if lows_gap <= TRIANGLE_TOLERANCE and h2 < h1:
                desc[i] = True
                desc_level[i] = min(l1, l2)

        if two_troughs and lows_gap <= DOUBLE_TOLERANCE:
            between = peaks[(peaks > troughs[-2]) & (peaks < troughs[-1])]
            if between.size > 0:
                dbl_bot[i] = True
                dbl_bot_level[i] = float(h[between].max())

        if two_peaks and highs_gap <= DOUBLE_TOLERANCE:
            between = troughs[(troughs > peaks[-2]) & (troughs < peaks[-1])]
            if between.size > 0:
                dbl_top[i] = True
                dbl_top_level[i] = float(lo[between].min())

    return {
        "ascending_triangle": asc,
        "asc_tri_resistance": asc_level,
        "descending_triangle": desc,
        "desc_tri_support": desc_level,
        "double_bottom": dbl_bot,
        "dbl_bottom_neckline": dbl_bot_level,
        "double_top": dbl_top,
        "dbl_top_neckline": dbl_top_level,
    }


def _flag_patterns(df: pd.DataFrame) -> pd.DataFrame:
    """Pole = 10 bars ``[i-15, i-6]``; flag = 5 bars ``[i-5, i-1]``; all via positive shifts.

    Bull flag: pole gain > 2.5 x ATR(at pole end), BB width at flag end below BB width at
    pole end (contraction), flag low retraces <= 50 % of the pole. Bear flag mirrors it.
    Breakout level = flag high (bull) / flag low (bear).
    """
    c = FLAG_CONSOLIDATION_BARS
    m = FLAG_IMPULSE_BARS
    pole_start = df["open"].shift(c + m)
    pole_end = df["close"].shift(c + 1)
    atr_ref = df["atr14"].shift(c + 1)
    move = pole_end - pole_start
    flag_high = df["high"].shift(1).rolling(c, min_periods=c).max()
    flag_low = df["low"].shift(1).rolling(c, min_periods=c).min()
    contracting = df["bb_width"].shift(1) < df["bb_width"].shift(c + 1)
    retrace_limit = pole_end - FLAG_MAX_RETRACE * move

    bull = (move > FLAG_IMPULSE_ATR * atr_ref) & contracting & (flag_low > retrace_limit)
    bear = (move < -FLAG_IMPULSE_ATR * atr_ref) & contracting & (flag_high < retrace_limit)
    level = pd.Series(np.where(bull, flag_high, np.where(bear, flag_low, np.nan)), index=df.index)
    return pd.DataFrame(
        {"bull_flag": bull.astype(bool), "bear_flag": bear.astype(bool), "flag_breakout_level": level},
        index=df.index,
    )


def _candlestick_patterns(df: pd.DataFrame) -> pd.DataFrame:
    o, h, lo, c = df["open"], df["high"], df["low"], df["close"]
    o1, c1 = o.shift(1), c.shift(1)
    body = (c - o).abs()
    rng = h - lo
    upper_wick = h - np.maximum(o, c)
    lower_wick = np.minimum(o, c) - lo

    bullish_engulfing = (c1 < o1) & (c > o) & (o <= c1) & (c >= o1) & ((c - o) > (o1 - c1))
    bearish_engulfing = (c1 > o1) & (c < o) & (o >= c1) & (c <= o1) & ((o - c) > (c1 - o1))
    hammer = (rng > 0) & (lower_wick >= 2.0 * body) & (upper_wick <= 0.3 * body) & (c >= lo + 2.0 * rng / 3.0)
    shooting_star = (rng > 0) & (upper_wick >= 2.0 * body) & (lower_wick <= 0.3 * body) & (c <= lo + rng / 3.0)
    return pd.DataFrame(
        {
            "bullish_engulfing": bullish_engulfing.astype(bool),
            "bearish_engulfing": bearish_engulfing.astype(bool),
            "hammer": hammer.astype(bool),
            "shooting_star": shooting_star.astype(bool),
        },
        index=df.index,
    )


def detect_chart_patterns(df: pd.DataFrame, window: int = 35) -> pd.DataFrame:
    """Append structural, flag and candlestick pattern columns to an indicator frame."""
    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"detect_chart_patterns requires columns {missing}; run compute_all_indicators first")
    if window < 2 * PEAK_DISTANCE + 3:
        raise ValueError(f"window must be >= {2 * PEAK_DISTANCE + 3} to hold two swings")

    structural = pd.DataFrame(
        _structural_patterns(
            df["high"].to_numpy(dtype="float64"), df["low"].to_numpy(dtype="float64"), window
        ),
        index=df.index,
    )
    return pd.concat([df, structural, _flag_patterns(df), _candlestick_patterns(df)], axis=1)

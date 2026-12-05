"""Lookahead-bias and VWAP-anchoring tests for the full causal pipeline."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config.markets import COINDCX, NSE, US, MarketConfig  # noqa: E402
from indicators.technical import compute_all_indicators, vwap_session_key  # noqa: E402
from strategies.regime_engine import build_signal_frame  # noqa: E402

NUMERIC_CORE = [
    "htf_close", "htf_ema50", "htf_adx14", "vwap", "vwap_std1_upper", "vwap_std1_lower",
    "ema20", "ema50", "vol_ma20", "rsi14", "plus_di", "minus_di", "adx14", "atr14",
    "bb_mid", "bb_upper", "bb_lower", "bb_width", "bb_pct_b",
]


def _session_index(dates: list[str], start: str, end: str, tz: str) -> pd.DatetimeIndex:
    parts = [pd.date_range(f"{d} {start}", f"{d} {end}", freq="1min", tz=tz) for d in dates]
    return parts[0].append(parts[1:])


def _synthetic_ohlcv(index: pd.DatetimeIndex, seed: int, start_price: float) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = len(index)
    block = 90
    drift = np.repeat(rng.choice([-1.0, 0.0, 1.0], size=n // block + 1) * 0.0005, block)[:n]
    rets = drift + rng.normal(0.0, 0.0012, n)
    close = start_price * np.exp(np.cumsum(rets))
    prev_close = np.concatenate([[start_price], close[:-1]])
    open_ = prev_close * (1.0 + rng.normal(0.0, 0.0002, n))
    high = np.maximum(open_, close) * (1.0 + np.abs(rng.normal(0.0, 0.0006, n)))
    low = np.minimum(open_, close) * (1.0 - np.abs(rng.normal(0.0, 0.0006, n)))
    volume = rng.lognormal(3.0, 0.6, n) * np.where(rng.random(n) < 0.05, 4.0, 1.0)
    return pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": volume}, index=index
    )


def _market_data(config: MarketConfig) -> pd.DataFrame:
    if config.name == "COINDCX":
        idx = pd.date_range("2026-03-01 00:00", periods=4 * 1440, freq="1min", tz="UTC")
        return _synthetic_ohlcv(idx, seed=11, start_price=65_000.0)
    if config.name == "NSE":
        idx = _session_index(
            ["2026-03-02", "2026-03-03", "2026-03-04", "2026-03-05"], "09:15", "15:29", "Asia/Kolkata"
        )
        return _synthetic_ohlcv(idx, seed=22, start_price=2_450.0)
    # US sessions straddle the 2026-03-08 DST change.
    idx = _session_index(
        ["2026-03-05", "2026-03-06", "2026-03-09", "2026-03-10"], "09:30", "15:59", "America/New_York"
    )
    return _synthetic_ohlcv(idx, seed=33, start_price=480.0)


def _cut_points(df: pd.DataFrame) -> list[int]:
    """Prefix lengths N chosen to land mid-15m-bin, on a session's first bar and near the end."""
    n = len(df)
    day = df.index.tz_localize(None).normalize()
    day_starts = np.flatnonzero(np.r_[True, day[1:] != day[:-1]])
    third_session = int(day_starts[2])
    return sorted({third_session + 1, third_session + 8, third_session + 157, n - 211, n - 4})


@pytest.fixture(scope="module", params=[COINDCX, NSE, US], ids=lambda c: c.name)
def market_case(request: pytest.FixtureRequest) -> tuple[MarketConfig, pd.DataFrame, pd.DataFrame]:
    config: MarketConfig = request.param
    raw = _market_data(config)
    full = build_signal_frame(raw, config)
    return config, raw, full


def test_pipeline_has_no_lookahead(market_case: tuple[MarketConfig, pd.DataFrame, pd.DataFrame]) -> None:
    config, raw, full = market_case
    assert len(full) == len(raw)
    for n in _cut_points(raw):
        prefix = build_signal_frame(raw.iloc[:n], config)
        assert len(prefix) == n
        assert list(prefix.columns) == list(full.columns)

        last_prefix = prefix.iloc[n - 1]
        last_full = full.iloc[n - 1]
        assert prefix.index[n - 1] == full.index[n - 1]
        for col in full.columns:
            a, b = last_prefix[col], last_full[col]
            if isinstance(a, float) and np.isnan(a):
                assert isinstance(b, float) and np.isnan(b), f"{config.name} N={n} {col}: NaN vs {b}"
            else:
                assert a == b, f"{config.name} N={n} column {col!r}: prefix={a!r} full={b!r}"

        pd.testing.assert_frame_equal(prefix, full.iloc[:n], check_exact=True)


def test_core_indicators_populated(market_case: tuple[MarketConfig, pd.DataFrame, pd.DataFrame]) -> None:
    config, raw, full = market_case
    row = full.iloc[len(raw) - 5]
    missing = [col for col in NUMERIC_CORE if not np.isfinite(row[col])]
    assert not missing, f"{config.name}: NaN indicators at tested bar: {missing}"


def test_htf_uses_previous_completed_15m_bar() -> None:
    raw = _market_data(COINDCX)
    ind = compute_all_indicators(raw, COINDCX)
    bin_start = ind.index.floor("15min")
    prev_bin_last_bar = bin_start - pd.Timedelta(minutes=1)
    valid = prev_bin_last_bar >= ind.index[0]
    expected = ind["close"].reindex(prev_bin_last_bar[valid]).to_numpy()
    actual = ind.loc[valid, "htf_close"].to_numpy()
    np.testing.assert_array_equal(actual, expected)
    assert ind["htf_close"].iloc[:15].isna().all()


def _independent_vwap(df: pd.DataFrame, session_dates: np.ndarray) -> np.ndarray:
    tp = ((df["high"] + df["low"] + df["close"]) / 3.0).to_numpy()
    vol = df["volume"].to_numpy()
    out = np.empty(len(df))
    for d in np.unique(session_dates):
        m = session_dates == d
        out[m] = np.cumsum(tp[m] * vol[m]) / np.cumsum(vol[m])
    return out


@pytest.mark.parametrize(
    ("config", "before", "after", "before_session", "after_session"),
    [
        (COINDCX, "2026-03-01 23:59", "2026-03-02 00:00", "2026-03-01", "2026-03-02"),
        (NSE, "2026-03-02 09:14", "2026-03-02 09:15", "2026-03-01", "2026-03-02"),
        (US, "2026-03-09 09:29", "2026-03-09 09:30", "2026-03-08", "2026-03-09"),
    ],
    ids=["COINDCX", "NSE", "US"],
)
def test_vwap_session_key_boundary(
    config: MarketConfig, before: str, after: str, before_session: str, after_session: str
) -> None:
    stamps = pd.DatetimeIndex([pd.Timestamp(before, tz=config.tz), pd.Timestamp(after, tz=config.tz)])
    keys = vwap_session_key(stamps.tz_convert("UTC"), config)
    assert keys[0] == pd.Timestamp(before_session)
    assert keys[1] == pd.Timestamp(after_session)


def test_coindcx_vwap_resets_at_midnight_utc() -> None:
    raw = _market_data(COINDCX)
    ind = compute_all_indicators(raw, COINDCX)
    assert str(ind.index.tz) == "UTC"
    tp = (ind["high"] + ind["low"] + ind["close"]) / 3.0

    midnight = ind.index[(ind.index.hour == 0) & (ind.index.minute == 0)]
    assert len(midnight) == 4
    for ts in midnight:
        assert ind.at[ts, "vwap"] == tp.at[ts]
        assert ind.at[ts, "vwap_std"] == 0.0
        assert ind.at[ts, "vwap_std1_upper"] == ind.at[ts, "vwap_std1_lower"] == ind.at[ts, "vwap"]
    one_minute_before = midnight[1:] - pd.Timedelta(minutes=1)
    assert not np.allclose(ind.loc[one_minute_before, "vwap"], tp.loc[one_minute_before])

    utc_dates = ind.index.tz_localize(None).normalize().to_numpy()
    np.testing.assert_allclose(ind["vwap"].to_numpy(), _independent_vwap(ind, utc_dates), rtol=1e-10)

    perturbed = raw.copy()
    day1 = perturbed.index < pd.Timestamp("2026-03-02 00:00", tz="UTC")
    perturbed.loc[day1, ["open", "high", "low", "close"]] *= 1.37
    perturbed.loc[day1, "volume"] *= 9.0
    ind_p = compute_all_indicators(perturbed, COINDCX)
    later = ~day1
    np.testing.assert_array_equal(ind_p.loc[later, "vwap"].to_numpy(), ind.loc[later, "vwap"].to_numpy())


def test_nse_vwap_resets_at_0915_ist_from_utc_input() -> None:
    raw_ist = _market_data(NSE)
    raw_utc = raw_ist.tz_convert("UTC")
    ind = compute_all_indicators(raw_utc, NSE)
    assert str(ind.index.tz) == "Asia/Kolkata"
    tp = (ind["high"] + ind["low"] + ind["close"]) / 3.0

    opens = ind.index[(ind.index.hour == 9) & (ind.index.minute == 15)]
    assert len(opens) == 4
    for ts in opens:
        assert ts.tz_convert("UTC").strftime("%H:%M") == "03:45"
        assert ind.at[ts, "vwap"] == tp.at[ts]
        assert ind.at[ts, "vwap_std"] == 0.0

    ist_dates = ind.index.tz_localize(None).normalize().to_numpy()
    np.testing.assert_allclose(ind["vwap"].to_numpy(), _independent_vwap(ind, ist_dates), rtol=1e-10)

    perturbed = raw_utc.copy()
    day1 = perturbed.index < pd.Timestamp("2026-03-03 09:15", tz="Asia/Kolkata")
    perturbed.loc[day1, ["open", "high", "low", "close"]] *= 0.61
    perturbed.loc[day1, "volume"] *= 7.0
    ind_p = compute_all_indicators(perturbed, NSE)
    later = ind.index >= pd.Timestamp("2026-03-03 09:15", tz="Asia/Kolkata")
    np.testing.assert_array_equal(ind_p.loc[later, "vwap"].to_numpy(), ind.loc[later, "vwap"].to_numpy())

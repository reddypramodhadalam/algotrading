"""Live paper trader parity with the backtester, snapshot safety and dashboard routing."""
from __future__ import annotations

import json
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backtest.engine import run_backtest  # noqa: E402
from config.markets import COINDCX  # noqa: E402
from dashboard.server import create_server  # noqa: E402
from live.paper_trader import PaperTrader  # noqa: E402
from strategies.regime_engine import build_signal_frame  # noqa: E402

TOTAL_BARS = 4_000
WARMUP_BARS = 1_500
CHUNK_SIZES = [1, 7, 30, 90, 3, 45, 120, 2]


def _synthetic_crypto(n: int, seed: int = 11) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    index = pd.date_range("2026-03-01 00:00", periods=n, freq="1min", tz="UTC")
    block = 90
    drift = np.repeat(rng.choice([-1.0, 0.0, 1.0], size=n // block + 1) * 0.0005, block)[:n]
    close = 65_000.0 * np.exp(np.cumsum(drift + rng.normal(0.0, 0.0012, n)))
    prev_close = np.concatenate([[65_000.0], close[:-1]])
    open_ = prev_close * (1.0 + rng.normal(0.0, 0.0002, n))
    high = np.maximum(open_, close) * (1.0 + np.abs(rng.normal(0.0, 0.0006, n)))
    low = np.minimum(open_, close) * (1.0 - np.abs(rng.normal(0.0, 0.0006, n)))
    volume = rng.lognormal(3.0, 0.6, n) * np.where(rng.random(n) < 0.05, 4.0, 1.0)
    return pd.DataFrame({"open": open_, "high": high, "low": low, "close": close, "volume": volume}, index=index)


class _ReplayFeed:
    """Serves warm-up history, then closed bars in uneven chunks with a forming candle."""

    def __init__(self, data: pd.DataFrame, warmup: int):
        self.data = data
        self.cursor = warmup
        self.calls = 0

    def history(self, pair: str, days: float) -> pd.DataFrame:
        return self.data.iloc[: self.cursor]

    def recent(self, pair: str, since: pd.Timestamp) -> tuple[pd.DataFrame, dict | None]:
        size = CHUNK_SIZES[self.calls % len(CHUNK_SIZES)]
        self.calls += 1
        end = min(self.cursor + size, len(self.data))
        # Re-send one already processed bar to prove de-duplication.
        start = max(self.cursor - 1, 0)
        closed = self.data.iloc[start:end]
        self.cursor = end
        forming = None
        if end < len(self.data):
            row = self.data.iloc[end]
            forming = {"time": self.data.index[end], **{k: float(row[k]) for k in ("open", "high", "low", "close", "volume")}}
        return closed, forming

    @property
    def done(self) -> bool:
        return self.cursor >= len(self.data)


@pytest.fixture(scope="module")
def replay_run(tmp_path_factory: pytest.TempPathFactory) -> tuple[PaperTrader, pd.DataFrame]:
    data = _synthetic_crypto(TOTAL_BARS)
    feed = _ReplayFeed(data, WARMUP_BARS)
    trades_csv = tmp_path_factory.mktemp("paper") / "paper_trades.csv"
    trader = PaperTrader(
        pair="TEST", config=COINDCX, initial_capital=100_000.0, max_buffer_bars=TOTAL_BARS + 10,
        trades_path=trades_csv, fetch_history=feed.history, fetch_recent=feed.recent,
    )
    trader.bootstrap()
    while not feed.done:
        trader.poll_once()
    return trader, data


def test_paper_trades_match_backtest(replay_run: tuple[PaperTrader, pd.DataFrame]) -> None:
    trader, data = replay_run
    frame = build_signal_frame(data, COINDCX)
    expected = run_backtest(frame.iloc[WARMUP_BARS - 1 :], COINDCX, results_path=None).trades
    expected = expected[expected["exit_reason"] != "end_of_data"].reset_index(drop=True)
    actual = trader.engine.trades_frame()

    assert len(expected) >= 2, "synthetic data should produce trades for a meaningful parity check"
    assert trader.bars_processed == TOTAL_BARS - WARMUP_BARS
    pd.testing.assert_frame_equal(actual, expected, check_exact=True)

    saved = pd.read_csv(trader.trades_path)
    assert len(saved) == len(actual)


def test_snapshot_is_strict_json(replay_run: tuple[PaperTrader, pd.DataFrame]) -> None:
    trader, data = replay_run
    snap = trader.snapshot()
    text = json.dumps(snap, allow_nan=False)
    assert json.loads(text)["status"] == "live"
    chart = snap["chart"]
    times = [c["time"] for c in chart["candles"]]
    assert times == sorted(times) and len(times) == trader.chart_bars
    assert times[-1] == int(data.index[-1].timestamp())
    assert chart["forming"] is None
    assert snap["metrics"]["total_trades"] == len(trader.engine.records)
    marker_times = [m["time"] for m in chart["trade_markers"]]
    assert marker_times == sorted(marker_times)


def test_dashboard_routes_and_traversal(replay_run: tuple[PaperTrader, pd.DataFrame]) -> None:
    trader, _ = replay_run
    server = create_server({"TEST": trader}, "127.0.0.1", 0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        for path in ("/api/state", "/api/state?pair=TEST"):
            with urllib.request.urlopen(base + path, timeout=5) as resp:
                assert resp.headers["Cache-Control"] == "no-store"
                assert resp.headers["X-Content-Type-Options"] == "nosniff"
                payload = json.loads(resp.read())
            assert payload["pair"] == "TEST"
            portfolio = payload["overview"]["portfolio"]
            assert [row["pair"] for row in payload["overview"]["pairs"]] == ["TEST"]
            assert portfolio["trades"] == len(trader.engine.records)
            assert portfolio["equity_mtm"] == pytest.approx(payload["metrics"]["equity_mtm"])
        with urllib.request.urlopen(base + "/", timeout=5) as resp:
            assert b"Regime Engine" in resp.read()
        with urllib.request.urlopen(base + "/static/app.js", timeout=5) as resp:
            assert resp.headers["Content-Type"].startswith("application/javascript")
        for bad in (
            "/static/../server.py", "/static/%2e%2e/server.py", "/static/..%5cserver.py", "/nope",
            "/api/state?pair=B-DOGE_USDT", "/api/state?pair=..%2F..%2Fetc",
        ):
            with pytest.raises(urllib.error.HTTPError) as err:
                urllib.request.urlopen(base + bad, timeout=5)
            assert err.value.code == 404
    finally:
        server.shutdown()
        server.server_close()

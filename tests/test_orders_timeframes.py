"""Timeframe aggregation, N-minute paper/backtest parity, and order execution safety."""
from __future__ import annotations

import csv
import hashlib
import hmac
import json
import math
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import requests

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backtest.engine import ExecutionEngine, entry_limit_price, run_backtest  # noqa: E402
from config.markets import COINDCX  # noqa: E402
from config.timeframes import TIMEFRAMES, apply_timeframe  # noqa: E402
from data.resample import aggregate_closed_bars, forming_bar, resample_closed  # noqa: E402
from execution.coindcx_client import CoinDCXAPIError, CoinDCXClient, Credentials, MarketRules  # noqa: E402
from execution.order_manager import DryRunBroker, FuturesLiveBroker, LiveBroker, OrderManager, RiskGuard  # noqa: E402
from live.paper_trader import PaperTrader  # noqa: E402
from strategies.regime_engine import build_signal_frame  # noqa: E402

RULES = MarketRules.from_payload({
    "pair": "B-BTC_USDT", "symbol": "BTCUSDT", "target_currency_short_name": "BTC",
    "base_currency_short_name": "USDT", "step": 1e-05, "target_currency_precision": 5,
    "base_currency_precision": 2, "min_quantity": 1e-05, "max_quantity_market": 100.0,
    "min_notional": 5, "status": "active", "order_types": ["market_order", "limit_order"],
})
# Shape of GET /exchange/v1/derivatives/futures/data/instrument (B-BTC_USDT, values as published).
FUT_RULES = MarketRules.from_futures_instrument({
    "pair": "B-BTC_USDT", "underlying_currency_short_name": "BTC", "margin_currency_short_name": "USDT",
    "quantity_increment": 0.001, "price_increment": 0.1, "min_quantity": 0.001, "min_trade_size": 0.001,
    "max_quantity": 1000.0, "max_market_order_quantity": 120.0, "min_notional": 60.0, "taker_fee": 0.059,
    "maker_fee": 0.0236, "status": "active", "exit_only": False, "order_types": ["market_order", "limit_order"],
})
TS = pd.Timestamp("2026-03-01 00:00", tz="UTC")


def _synthetic_1m(n: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    index = pd.date_range("2026-03-01 00:00", periods=n, freq="1min", tz="UTC")
    block = 240
    drift = np.repeat(rng.choice([-1.0, 0.0, 1.0], size=n // block + 1) * 0.0004, block)[:n]
    close = 65_000.0 * np.exp(np.cumsum(drift + rng.normal(0.0, 0.0012, n)))
    prev_close = np.concatenate([[65_000.0], close[:-1]])
    open_ = prev_close * (1.0 + rng.normal(0.0, 0.0002, n))
    high = np.maximum(open_, close) * (1.0 + np.abs(rng.normal(0.0, 0.0006, n)))
    low = np.minimum(open_, close) * (1.0 - np.abs(rng.normal(0.0, 0.0006, n)))
    volume = rng.lognormal(3.0, 0.6, n) * np.where(rng.random(n) < 0.05, 4.0, 1.0)
    return pd.DataFrame({"open": open_, "high": high, "low": low, "close": close, "volume": volume}, index=index)


class _Feed:
    """Replays 1m candles in fixed chunk sizes, re-sending one old candle each time."""

    def __init__(self, data: pd.DataFrame, warmup: int, chunks: list[int]):
        self.data, self.cursor, self.chunks, self.calls = data, warmup, chunks, 0

    def history(self, pair: str, days: float) -> pd.DataFrame:
        return self.data.iloc[: self.cursor]

    def recent(self, pair: str, since: pd.Timestamp) -> tuple[pd.DataFrame, dict | None]:
        end = min(self.cursor + self.chunks[self.calls % len(self.chunks)], len(self.data))
        self.calls += 1
        closed = self.data.iloc[max(self.cursor - 1, 0) : end]
        self.cursor = end
        forming = None
        if end < len(self.data):
            row = self.data.iloc[end]
            forming = {"time": self.data.index[end], **{k: float(row[k]) for k in ("open", "high", "low", "close", "volume")}}
        return closed, forming

    @property
    def done(self) -> bool:
        return self.cursor >= len(self.data)


# ---------------------------------------------------------------------- resampling
def test_aggregate_closed_bars_and_forming() -> None:
    data = _synthetic_1m(12, seed=1)
    bars, leftover = aggregate_closed_bars(data, 5)
    assert list(bars.index) == [TS, TS + pd.Timedelta(minutes=5)]
    first = data.iloc[:5]
    assert bars.iloc[0].tolist() == pytest.approx([
        first["open"].iloc[0], first["high"].max(), first["low"].min(), first["close"].iloc[-1], first["volume"].sum()
    ], rel=1e-12)
    assert list(leftover.index) == list(data.index[10:])

    forming_1m = {"time": TS + pd.Timedelta(minutes=12), "open": 1.0, "high": 1e9, "low": 0.5, "close": 2.0, "volume": 3.0}
    bar = forming_bar(leftover, forming_1m, 5)
    assert bar["time"] == TS + pd.Timedelta(minutes=10)
    assert bar["open"] == leftover["open"].iloc[0] and bar["close"] == 2.0 and bar["high"] == 1e9
    assert bar["volume"] == pytest.approx(leftover["volume"].sum() + 3.0)


def test_resample_is_causal() -> None:
    data = _synthetic_1m(200, seed=2)
    full = resample_closed(data, 15)
    for k in range(1, len(data) + 1):
        part = resample_closed(data.iloc[:k], 15)
        pd.testing.assert_frame_equal(part, full.iloc[: len(part)])
        assert part.empty or part.index[-1] + pd.Timedelta(minutes=14) <= data.index[k - 1]


# ---------------------------------------------------------------------- 5m parity
def test_5m_paper_trades_match_backtest() -> None:
    tf = TIMEFRAMES["5m"]
    cfg = apply_timeframe(COINDCX, tf)
    data = _synthetic_1m(15_000, seed=5)
    warm_1m = 6_000
    feed = _Feed(data, warm_1m, [13, 1, 60, 7, 200, 3, 97])
    trader = PaperTrader(
        pair="TEST", config=COINDCX, max_buffer_bars=3_100, trades_path=None,
        fetch_history=feed.history, fetch_recent=feed.recent, timeframe=tf,
    )
    trader.bootstrap()
    while not feed.done:
        trader.poll_once()

    bars = resample_closed(data, 5)
    frame = build_signal_frame(bars, cfg)
    n_warm = warm_1m // 5
    expected = run_backtest(frame.iloc[n_warm - 1 :], cfg, results_path=None).trades
    expected = expected[expected["exit_reason"] != "end_of_data"].reset_index(drop=True)
    assert trader.bars_processed == len(bars) - n_warm
    assert len(expected) >= 2, "synthetic data should produce trades for a meaningful parity check"
    pd.testing.assert_frame_equal(trader.engine.trades_frame(), expected, check_exact=True)
    snap = trader.snapshot()
    assert snap["timeframe"] == "5m" and snap["bar_seconds"] == 300 and snap["htf_label"] == "1h"
    json.dumps(snap, allow_nan=False)


def test_dry_run_orders_mirror_paper_longs(tmp_path: Path) -> None:
    tf = TIMEFRAMES["5m"]
    data = _synthetic_1m(7_000, seed=6)
    feed = _Feed(data, 5_000, [5])
    om = OrderManager(
        "TEST", DryRunBroker(0.0005), RULES, COINDCX, 10.0, RiskGuard(1_000.0),
        orders_path=tmp_path / "orders.csv",
    )
    holder: dict[str, PaperTrader] = {}
    trader = PaperTrader(
        pair="TEST", config=COINDCX, max_buffer_bars=1_000, trades_path=None,
        fetch_history=feed.history, fetch_recent=feed.recent, timeframe=tf, order_manager=om,
        clock=lambda: holder["t"]._prev["ts"] + tf.delta + pd.Timedelta(seconds=2),
    )
    holder["t"] = trader
    trader.bootstrap()
    while not feed.done:
        trader.poll_once()

    longs = sum(1 for t in trader.engine.records if t["direction"] == "LONG")
    pos = trader.engine.position
    longs += 1 if pos is not None and pos.direction == 1 else 0
    entries = [r for r in om.log if r["action"] == "ENTRY"]
    exits = [r for r in om.log if r["action"] == "EXIT"]
    assert longs >= 1
    assert len(entries) == longs
    assert len(exits) == om.closed_trades == len(entries) - (1 if om.position else 0)
    assert all(r["side"] == "BUY" for r in entries) and all(r["side"] == "SELL" for r in exits)
    assert om.realized_pnl == pytest.approx(sum(r["pnl"] for r in exits))
    with (tmp_path / "orders.csv").open(newline="", encoding="utf-8") as fh:
        assert len(list(csv.DictReader(fh))) == len(om.log)
    assert trader.snapshot()["orders"]["mode"] == "dry_run"


# ---------------------------------------------------------------------- market rules
def test_market_rules_quantity_and_limits() -> None:
    assert RULES.floor_qty(0.000199999) == pytest.approx(0.00019)
    assert RULES.floor_qty(3.0000000000000004e-05) == pytest.approx(0.00003)
    assert RULES.floor_qty(-1.0) == 0.0
    assert RULES.check_order(0.0002, 50_000.0) is None
    assert "below minimum" in RULES.check_order(0.000001, 50_000.0)
    assert "notional" in RULES.check_order(0.00001, 50_000.0)


# ---------------------------------------------------------------------- order manager
def _manager(tmp_path: Path, broker: Any, guard: RiskGuard | None = None, **kw: Any) -> OrderManager:
    return OrderManager("B-BTC_USDT", broker, RULES, COINDCX, 10.0, guard or RiskGuard(100.0),
                        orders_path=tmp_path / "orders.csv", **kw)


def test_order_manager_long_only_sizing_and_stop(tmp_path: Path) -> None:
    om = _manager(tmp_path, DryRunBroker(0.0005))
    om.open(-1, TS, 50_000.0, 100.0)
    assert om.position is None and not om.log

    om.open(1, TS, 50_000.0, 100.0)
    pos = om.position
    assert pos is not None and pos.qty == pytest.approx(0.0002)
    assert pos.stop == pytest.approx(50_000.0 - COINDCX.atr_sl_mult * 100.0)
    assert pos.take_profit == pytest.approx(50_000.0 + COINDCX.atr_tp_mult * 100.0)

    om.check_levels(50_100.0, pos.stop + 1.0, 50_050.0)
    assert om.position is not None
    om.check_levels(50_000.0, pos.stop - 1.0, 49_790.0)
    assert om.position is None and om.closed_trades == 1 and om.wins == 0
    expected = (49_790.0 - 50_000.0) * 0.0002 - 0.0002 * 50_000.0 * 0.0005 - 0.0002 * 49_790.0 * 0.0005
    assert om.realized_pnl == pytest.approx(expected)
    assert om.log[-1]["reason"] == "stop_loss" and om.log[-1]["pnl"] == pytest.approx(expected)


def test_loss_limit_blocks_new_entries(tmp_path: Path) -> None:
    guard = RiskGuard(0.03)
    om = _manager(tmp_path, DryRunBroker(0.0005), guard)
    om.open(1, TS, 50_000.0, 100.0)
    om.close("stop_loss", 49_800.0)
    assert guard.entry_block() is not None
    om.open(1, TS, 50_000.0, 100.0)
    assert om.position is None and sum(r["action"] == "ENTRY" for r in om.log) == 1


class _FailBroker:
    mode = "live"

    def market_order(self, *args: Any) -> Any:
        raise CoinDCXAPIError("boom")

    def closable_qty(self, rules: MarketRules, direction: int) -> float | None:
        return None


def test_consecutive_errors_halt_entries(tmp_path: Path) -> None:
    om = _manager(tmp_path, _FailBroker())
    for _ in range(3):
        om.open(1, TS, 50_000.0, 100.0)
    assert om.position is None and om.halted_reason and "consecutive" in om.halted_reason
    assert [r["status"] for r in om.log] == ["error"] * 3


def test_stale_live_state_blocks_entries(tmp_path: Path) -> None:
    state = tmp_path / "live_state.json"
    state.write_text(json.dumps({"position": {"qty": 0.001}}), encoding="utf-8")
    om = _manager(tmp_path, _FailBroker(), state_path=state)
    assert om.entry_block() and "previous session" in om.entry_block()


class _FakeClient:
    def __init__(self, timeout_on_create: bool = False, btc_free: float = 1.0):
        self.timeout_on_create = timeout_on_create
        self.btc_free = btc_free
        self.calls: list[tuple] = []
        self.qty = 0.0

    def create_market_order(self, symbol: str, side: str, qty: float, cid: str) -> dict:
        self.calls.append(("create", side, qty))
        self.qty = qty
        if self.timeout_on_create:
            raise requests.Timeout("slow")
        return {"id": "o1", "status": "open", "total_quantity": qty, "remaining_quantity": qty}

    def order_status(self, order_id: str | None = None, client_order_id: str | None = None) -> dict:
        self.calls.append(("status", order_id, client_order_id))
        return {"id": "o1", "status": "filled", "total_quantity": self.qty, "remaining_quantity": 0.0,
                "avg_price": 50_010.0, "fee_amount": 0.005}

    def cancel_order(self, order_id: str) -> None:
        self.calls.append(("cancel", order_id))

    def balances(self) -> dict[str, float]:
        return {"BTC": self.btc_free, "USDT": 100.0}


def test_live_broker_waits_for_fill_and_never_resends() -> None:
    client = _FakeClient(timeout_on_create=True)
    broker = LiveBroker(client, sleep=lambda s: None)  # type: ignore[arg-type]
    fill = broker.market_order(RULES, "buy", 0.0002, 50_000.0, "cid-1")
    assert fill.qty == pytest.approx(0.0002) and fill.avg_price == 50_010.0 and fill.fee == 0.005
    assert [c[0] for c in client.calls].count("create") == 1
    assert ("status", None, "cid-1") in client.calls


def test_live_close_is_capped_by_free_balance(tmp_path: Path) -> None:
    client = _FakeClient(btc_free=0.00015)
    state = tmp_path / "live_state.json"
    om = _manager(tmp_path, LiveBroker(client, sleep=lambda s: None), state_path=state)  # type: ignore[arg-type]
    om.open(1, TS, 50_000.0, 100.0)
    assert om.position is not None and json.loads(state.read_text())["position"]["qty"] == pytest.approx(0.0002)
    om.close("take_profit", 50_000.0, 50_400.0)
    sell = [c for c in client.calls if c[0] == "create" and c[1] == "sell"]
    assert sell and sell[0][2] == pytest.approx(0.00015)
    assert om.position is None and json.loads(state.read_text())["position"] is None
    assert om.log[-1]["slippage_bps"] == pytest.approx((50_400.0 - 50_010.0) / 50_400.0 * 1e4)


def test_signature_and_secret_masking() -> None:
    creds = Credentials(api_key="key-123", api_secret="s3cr3t-value")
    assert "s3cr3t" not in repr(creds) and "key-123" not in repr(creds)
    client = CoinDCXClient(creds)
    try:
        text, signature = client._sign({"market": "BTCUSDT"})
    finally:
        client.close()
    body = json.loads(text)
    assert body["market"] == "BTCUSDT" and isinstance(body["timestamp"], int) and " " not in text
    assert signature == hmac.new(b"s3cr3t-value", text.encode(), hashlib.sha256).hexdigest()


# ---------------------------------------------------------------------- futures + shorts
def test_futures_rules_and_min_size_bump(tmp_path: Path) -> None:
    r = FUT_RULES
    assert r.venue == "futures" and r.can_short and not RULES.can_short
    assert (r.base_asset, r.quote_asset, r.qty_precision, r.price_precision) == ("BTC", "USDT", 3, 1)
    assert r.fee_rate == pytest.approx(0.00059) and r.min_notional == 60.0 and r.max_qty_market == 120.0
    assert r.min_order_qty(43_000.0) == pytest.approx(0.002)  # 0.001 BTC = 43 USDT < 60 minimum

    om = OrderManager("B-BTC_USDT", DryRunBroker(0.0005), r, COINDCX, 10.0, RiskGuard(100.0), max_order_quote=150.0)
    qty, problem = om.entry_qty(43_000.0)
    assert problem is None and qty == pytest.approx(0.002)
    capped = OrderManager("B-BTC_USDT", DryRunBroker(0.0005), r, COINDCX, 10.0, RiskGuard(100.0), max_order_quote=70.0)
    capped.open(-1, TS, 43_000.0, 100.0)
    assert capped.position is None and not capped.log
    with pytest.raises(ValueError):
        OrderManager("B-BTC_USDT", DryRunBroker(0.0005), r, COINDCX, 10.0, RiskGuard(100.0), max_order_quote=50.0)


def test_dry_run_futures_short_levels_and_pnl(tmp_path: Path) -> None:
    om = OrderManager("B-BTC_USDT", DryRunBroker(0.0005), FUT_RULES, COINDCX, 10.0, RiskGuard(100.0),
                      orders_path=tmp_path / "orders.csv", max_order_quote=150.0)
    om.open(-1, TS, 43_000.0, 100.0)
    pos = om.position
    assert pos is not None and pos.direction == -1 and pos.qty == pytest.approx(0.002)
    assert om.log[-1]["side"] == "SELL" and om.log[-1]["fee"] == pytest.approx(0.002 * 43_000.0 * 0.00059)
    assert pos.stop == pytest.approx(43_000.0 + COINDCX.atr_sl_mult * 100.0)
    assert pos.take_profit == pytest.approx(43_000.0 - COINDCX.atr_tp_mult * 100.0)

    om.check_levels(pos.stop - 1.0, pos.take_profit + 1.0, 42_900.0)
    assert om.position is not None
    snap = om.snapshot(42_900.0)
    assert snap["position"]["direction"] == "SHORT" and snap["position"]["unrealized_pnl"] == pytest.approx(0.2)
    assert snap["venue"] == "futures" and snap["leverage"] == 1 and snap["can_short"]

    exit_price = pos.take_profit - 5.0
    om.check_levels(42_700.0, pos.take_profit - 10.0, exit_price)
    assert om.position is None and om.closed_trades == 1 and om.wins == 1
    fees = 0.002 * 43_000.0 * 0.00059 + 0.002 * exit_price * 0.00059
    assert om.log[-1]["side"] == "BUY" and om.log[-1]["reason"] == "take_profit"
    assert om.realized_pnl == pytest.approx((43_000.0 - exit_price) * 0.002 - fees)


class _FakeFuturesClient:
    def __init__(self, timeout_on_create: bool = False, fills: bool = True, trades: bool = True):
        self.timeout_on_create, self.fills, self.trades = timeout_on_create, fills, trades
        self.active = 0.0
        self.calls: list[tuple] = []

    def futures_position(self, pair: str) -> dict:
        return {"pair": pair, "active_pos": self.active, "avg_price": 43_020.0}

    def futures_update_leverage(self, pair: str, leverage: int) -> None:
        self.calls.append(("leverage", pair, leverage))

    def futures_create_market_order(self, pair: str, side: str, qty: float, leverage: int) -> dict:
        self.calls.append(("create", side, qty, leverage))
        if self.fills:
            self.active = round(self.active + (qty if side == "buy" else -qty), 9)
        if self.timeout_on_create:
            raise requests.Timeout("slow")
        return {"id": "f1", "status": "initial"}

    def futures_cancel_order(self, order_id: str) -> None:
        self.calls.append(("cancel", order_id))

    def futures_trades(self, pair: str, order_id: str, from_date: str, to_date: str) -> list[dict]:
        self.calls.append(("trades", order_id))
        if not self.trades:
            return []
        return [{"order_id": order_id, "price": 43_000.0, "quantity": 0.001, "fee_amount": 0.02},
                {"order_id": order_id, "price": 43_010.0, "quantity": 0.001, "fee_amount": 0.03}]


def test_futures_broker_fill_from_trades_and_closable_qty() -> None:
    client = _FakeFuturesClient()
    broker = FuturesLiveBroker(client, fill_wait_seconds=0.0, sleep=lambda s: None)  # type: ignore[arg-type]
    assert broker.prepare(FUT_RULES) == 0.0 and ("leverage", "B-BTC_USDT", 1) in client.calls
    fill = broker.market_order(FUT_RULES, "sell", 0.002, 43_000.0, "cid")
    assert fill.order_id == "f1" and fill.status == "filled" and fill.qty == pytest.approx(0.002)
    assert fill.avg_price == pytest.approx(43_005.0) and fill.fee == pytest.approx(0.05)
    assert ("create", "sell", 0.002, 1) in client.calls
    assert broker.closable_qty(FUT_RULES, -1) == pytest.approx(0.002) and broker.closable_qty(FUT_RULES, 1) == 0.0


def test_futures_broker_timeout_never_resends() -> None:
    client = _FakeFuturesClient(timeout_on_create=True)
    broker = FuturesLiveBroker(client, fill_wait_seconds=0.0, sleep=lambda s: None)  # type: ignore[arg-type]
    fill = broker.market_order(FUT_RULES, "buy", 0.002, 43_000.0, "cid")
    assert [c[0] for c in client.calls].count("create") == 1
    assert fill.qty == pytest.approx(0.002) and fill.avg_price == 43_020.0  # position average price fallback
    assert fill.fee == pytest.approx(0.002 * 43_020.0 * 0.00059)

    nothing = _FakeFuturesClient(fills=False)
    broker = FuturesLiveBroker(nothing, fill_wait_seconds=0.0, sleep=lambda s: None)  # type: ignore[arg-type]
    with pytest.raises(CoinDCXAPIError):
        broker.market_order(FUT_RULES, "buy", 0.002, 43_000.0, "cid")
    assert ("cancel", "f1") in nothing.calls and [c[0] for c in nothing.calls].count("create") == 1


# ---------------------------------------------------------------------- entry filters
def test_pullback_limit_entry_semantics() -> None:
    cfg = replace(COINDCX, entry_pullback_atr=0.5)
    t0, t1 = TS, TS + pd.Timedelta(minutes=15)
    assert entry_limit_price(1, 100.0, 1.0, 0.5) == 99.5 and entry_limit_price(-1, 100.0, 1.0, 0.5) == 100.5
    assert math.isnan(entry_limit_price(1, 100.0, math.nan, 0.5))
    signal = {"prev_ts": t0, "prev_signal": 1, "prev_atr": 1.0, "prev_regime": 1, "prev_close": 100.0}

    eng = ExecutionEngine(cfg)
    eng.on_bar(t1, 100.0, 101.0, 99.6, 100.5, **signal)  # limit 99.5 never reached
    assert eng.position is None and eng.missed_entries == 1

    eng = ExecutionEngine(cfg)
    eng.on_bar(t1, 100.0, 104.0, 99.4, 103.0, **signal)  # filled at the limit, target not taken on the fill bar
    assert eng.position is not None and eng.position.entry_price == 99.5 and not eng.records
    assert not eng.position.breakeven

    eng = ExecutionEngine(cfg)
    eng.on_bar(t1, 99.0, 99.8, 98.9, 99.2, **signal)  # gapped through the limit: fill at the open
    assert eng.position is not None and eng.position.entry_price == 99.0

    eng = ExecutionEngine(cfg)
    eng.on_bar(t1, 101.0, 101.2, 100.6, 101.0, **{**signal, "prev_signal": -1})
    assert eng.position is not None and eng.position.direction == -1 and eng.position.entry_price == 101.0


def test_chase_filter_only_removes_wide_signal_bars() -> None:
    tf = TIMEFRAMES["15m"]
    bars = resample_closed(_synthetic_1m(40_000, seed=11), 15)
    loose = build_signal_frame(bars, apply_timeframe(replace(COINDCX, max_signal_range_atr=0.0), tf))
    tight = build_signal_frame(bars, apply_timeframe(replace(COINDCX, max_signal_range_atr=1.0), tf))
    kept = tight["signal"] != 0
    assert (loose["signal"] != 0).sum() > kept.sum()
    assert (tight.loc[kept, "signal"] == loose.loc[kept, "signal"]).all()
    assert ((tight["high"] - tight["low"])[kept] <= 1.0 * tight["atr14"][kept] + 1e-9).all()

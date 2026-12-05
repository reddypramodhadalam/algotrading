"""Live paper trading on CoinDCX candles at a configurable bar interval (1m / 5m / 15m).

Every poll fetches newly *closed* 1-minute candles (plus the forming candle), aggregates
them into closed strategy bars exactly like the backtester, recomputes the causal signal
pipeline on a bounded rolling buffer, and feeds each new closed bar to the same
:class:`backtest.engine.ExecutionEngine` used by the backtester, so fills, stops, targets,
breakeven trail and costs are identical to the backtest. An optional
:class:`execution.order_manager.OrderManager` mirrors the paper trades with dry-run or
real CoinDCX spot orders.
"""
from __future__ import annotations

import logging
import math
import threading
from collections import deque
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

from backtest.engine import REGIME_NAMES, ExecutionEngine, compute_metrics, entry_limit_price
from config.markets import COINDCX, MarketConfig
from config.timeframes import TIMEFRAMES, Timeframe, apply_timeframe
from data.coindcx_loader import (
    epoch_ms_to_ts,
    fetch_coindcx_candles,
    fetch_coindcx_history,
    last_closed_candle_end_ms,
    ts_to_epoch_ms,
)
from data.resample import aggregate_closed_bars, forming_bar
from execution.order_manager import OrderManager
from strategies.regime_engine import build_signal_frame

logger = logging.getLogger(__name__)

ONE_MINUTE = pd.Timedelta(minutes=1)
OVERLAY_COLUMNS = ["vwap", "vwap_std1_upper", "vwap_std1_lower", "ema20", "ema50", "bb_upper", "bb_lower"]
PATTERN_FLAGS = [
    "ascending_triangle", "descending_triangle", "double_bottom", "double_top",
    "bull_flag", "bear_flag", "bullish_engulfing", "bearish_engulfing", "hammer", "shooting_star",
]
MAX_EQUITY_POINTS = 20_000
MAX_CHART_EQUITY_POINTS = 3_000

HistoryFetcher = Callable[[str, float], pd.DataFrame]
RecentFetcher = Callable[[str, pd.Timestamp], "tuple[pd.DataFrame, dict[str, Any] | None]"]


def coindcx_recent(
    pair: str,
    since: pd.Timestamp,
    settle_seconds: float = 3.0,
    session: requests.Session | None = None,
) -> tuple[pd.DataFrame, dict[str, Any] | None]:
    """Closed candles with open time >= ``since`` plus the newest still-forming candle.

    A candle counts as closed only once ``settle_seconds`` have passed after its close,
    giving the exchange time to finalise it.
    """
    now = pd.Timestamp.now(tz="UTC") - pd.Timedelta(seconds=settle_seconds)
    end_ms = last_closed_candle_end_ms("1m", now=now)
    end_ts = epoch_ms_to_ts(end_ms)
    missing = (end_ms - ts_to_epoch_ms(since)) // 60_000 + 1
    if missing > 998:
        return fetch_coindcx_history(pair, start=since, end=end_ts, session=session), None

    latest = fetch_coindcx_candles(pair, limit=int(max(missing, 0) + 2), session=session)
    closed = latest[(latest.index >= since) & (latest.index <= end_ts)]
    forming_rows = latest[latest.index > end_ts]
    forming: dict[str, Any] | None = None
    if not forming_rows.empty:
        row = forming_rows.iloc[-1]
        forming = {
            "time": forming_rows.index[-1],
            "open": float(row["open"]),
            "high": float(row["high"]),
            "low": float(row["low"]),
            "close": float(row["close"]),
            "volume": float(row["volume"]),
        }
    return closed, forming


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, deque)):
        return [_json_safe(v) for v in value]
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        f = float(value)
        return f if math.isfinite(f) else None
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if value is None or isinstance(value, str):
        return value
    return str(value)


def _epoch_s(ts: pd.Timestamp) -> int:
    return int(ts.timestamp())


def _finite(value: Any) -> float | None:
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


class PaperTrader:
    """Background live paper trader with a thread-safe JSON snapshot for the dashboard."""

    def __init__(
        self,
        pair: str = "B-BTC_USDT",
        config: MarketConfig = COINDCX,
        initial_capital: float = 100_000.0,
        use_trailing_stop: bool = True,
        warmup_days: float | None = None,
        max_buffer_bars: int = 4_320,
        poll_seconds: float = 5.0,
        pattern_window: int = 35,
        chart_bars: int = 480,
        trades_path: str | Path | None = "results/paper_trades.csv",
        fetch_history: HistoryFetcher | None = None,
        fetch_recent: RecentFetcher | None = None,
        timeframe: Timeframe | None = None,
        order_manager: OrderManager | None = None,
        clock: Callable[[], pd.Timestamp] | None = None,
    ):
        if not config.is_24_7 or config.force_eod_close:
            raise ValueError("PaperTrader supports 24/7 markets (COINDCX) only")
        self.timeframe = timeframe or TIMEFRAMES["1m"]
        warmup_days = self.timeframe.warmup_days if warmup_days is None else warmup_days
        if warmup_days <= 0:
            raise ValueError("warmup_days must be > 0")
        if max_buffer_bars < 1_000:
            raise ValueError("max_buffer_bars must be >= 1000 for indicator warm-up")
        if poll_seconds <= 0:
            raise ValueError("poll_seconds must be > 0")

        self.pair = pair
        self.config = apply_timeframe(config, self.timeframe)
        self.orders = order_manager
        self._clock: Callable[[], pd.Timestamp] = clock or (lambda: pd.Timestamp.now(tz="UTC"))
        self.warmup_days = warmup_days
        self.max_buffer_bars = max_buffer_bars
        self.poll_seconds = poll_seconds
        self.pattern_window = pattern_window
        self.chart_bars = chart_bars
        self.trades_path = Path(trades_path) if trades_path is not None else None

        self._http = requests.Session()
        self._fetch_history: HistoryFetcher = fetch_history or (
            lambda p, days: fetch_coindcx_history(p, days=days, session=self._http)
        )
        self._fetch_recent: RecentFetcher = fetch_recent or (
            lambda p, since: coindcx_recent(p, since, session=self._http)
        )

        self.engine = ExecutionEngine(self.config, initial_capital, use_trailing_stop)
        self.bars: pd.DataFrame | None = None
        self.frame: pd.DataFrame | None = None
        self.forming: dict[str, Any] | None = None
        self._pending_1m: pd.DataFrame | None = None
        self._last_1m: pd.Timestamp | None = None
        self.status = "starting"
        self.last_error: str | None = None
        self.events: deque[dict[str, Any]] = deque(maxlen=300)
        self.equity_times: list[pd.Timestamp] = []
        self.equity_values: list[float] = []
        self.bars_processed = 0
        self.signals_seen = 0
        self.started_at = pd.Timestamp.now(tz="UTC")
        self.last_poll_at: pd.Timestamp | None = None
        self._prev: dict[str, Any] | None = None
        self._pending_entry: dict[str, Any] | None = None
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._snapshot: dict[str, Any] = {}
        self._rebuild_snapshot()

    # ------------------------------------------------------------------ lifecycle
    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run, name="paper-trader", daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 10.0) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout)
        self._http.close()

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return self._snapshot

    def _run(self) -> None:
        while not self._stop_event.is_set():
            try:
                self.bootstrap()
                break
            except Exception as exc:  # network/data failure: keep retrying, surface in UI
                self._fail("error", f"Warm-up failed: {exc}")
                self._stop_event.wait(15.0)
        while not self._stop_event.is_set():
            try:
                self.poll_once()
            except Exception as exc:  # transient API failure: keep the session alive
                self._fail("degraded", f"Poll failed: {exc}")
            self._stop_event.wait(self.poll_seconds)

    def _fail(self, status: str, message: str) -> None:
        logger.exception(message)
        self.status = status
        self.last_error = message
        self._event("error", message)
        self._rebuild_snapshot()

    def _event(self, level: str, message: str, ts: pd.Timestamp | None = None) -> None:
        stamp = ts if ts is not None else pd.Timestamp.now(tz="UTC")
        self.events.append({"time": stamp.isoformat(), "level": level, "message": message})
        logger.info("[%s] %s", level, message)

    # ------------------------------------------------------------------ trading
    def bootstrap(self) -> None:
        tf = self.timeframe
        self.status = "warming_up"
        self._event("info", f"Fetching {self.warmup_days:g} day(s) of {self.pair} 1m history to build {tf.name} bars")
        self._rebuild_snapshot()
        history = self._fetch_history(self.pair, self.warmup_days)
        if history.empty:
            raise ValueError("Warm-up history is empty")
        bars, pending = aggregate_closed_bars(history, tf.minutes)
        if bars.empty:
            raise ValueError(f"Warm-up history has no complete {tf.name} bar")
        bars = bars.iloc[-self.max_buffer_bars :]
        frame = build_signal_frame(bars, self.config, pattern_window=self.pattern_window)
        last = frame.iloc[-1]
        self.bars = bars
        self.frame = frame
        self._pending_1m = pending
        self._last_1m = history.index[-1]
        self._prev = {
            "ts": frame.index[-1],
            "signal": int(last["signal"]),
            "atr": float(last["atr14"]),
            "regime": int(last["regime"]),
            "close": float(last["close"]),
        }
        self.equity_times.append(frame.index[-1])
        self.equity_values.append(self.engine.equity)
        self.status = "live"
        self.last_error = None
        self._event(
            "info",
            f"Warm-up complete: {len(bars):,} {tf.name} bars (HTF {tf.htf_label}) up to "
            f"{frame.index[-1]:%Y-%m-%d %H:%M} UTC. Paper trading is live.",
        )
        self._rebuild_snapshot()

    def process_new_bars(self, closed: pd.DataFrame) -> int:
        """Feed newly closed strategy bars (strictly after the last processed bar) to the engine."""
        if self._prev is None or self.bars is None:
            raise RuntimeError("bootstrap() must run before processing bars")
        closed = closed[closed.index > self._prev["ts"]]
        if closed.empty:
            return 0

        buffer = pd.concat([self.bars, closed])
        buffer = buffer[~buffer.index.duplicated(keep="last")].sort_index().iloc[-self.max_buffer_bars :]
        frame = build_signal_frame(buffer, self.config, pattern_window=self.pattern_window)

        for ts in closed.index:
            row = frame.loc[ts]
            prev = self._prev
            if ts - prev["ts"] > self.timeframe.delta:
                self._event("warn", f"Data gap: {prev['ts']:%H:%M} -> {ts:%H:%M} UTC", ts)
            closed_trades = self.engine.on_bar(
                ts, float(row["open"]), float(row["high"]), float(row["low"]), float(row["close"]),
                prev_ts=prev["ts"], prev_signal=prev["signal"], prev_atr=prev["atr"], prev_regime=prev["regime"],
                prev_close=prev["close"],
            )
            pos = self.engine.position
            entered_now = [t for t in closed_trades if t["entry_time"] == ts]
            if pos is not None and pos.entry_time == ts:
                side = "LONG" if pos.direction == 1 else "SHORT"
                self._event(
                    "trade",
                    f"ENTER {side} @ {pos.entry_price:,.2f}  SL {pos.stop:,.2f}  TP {pos.take_profit:,.2f}",
                    ts,
                )
            for trade in entered_now:
                self._event("trade", f"ENTER {trade['direction']} @ {trade['entry_price']:,.2f}", ts)
            for trade in closed_trades:
                self._event(
                    "trade",
                    f"EXIT {trade['direction']} @ {trade['exit_price']:,.2f} ({trade['exit_reason']})  "
                    f"net {trade['net_return_pct']:+.3f}%  PnL {trade['pnl']:+,.2f}",
                    ts,
                )
            if closed_trades:
                self._persist_trades()

            signal = int(row["signal"])
            if signal != 0:
                self.signals_seen += 1
                side = "LONG" if signal == 1 else "SHORT"
                regime = REGIME_NAMES.get(int(row["regime"]), "NONE")
                if self.engine.position is not None:
                    note = "ignored: position open"
                elif self.config.entry_pullback_atr > 0:
                    limit = entry_limit_price(signal, float(row["close"]), float(row["atr14"]), self.config.entry_pullback_atr)
                    note = f"limit entry at {limit:,.2f} during the next bar (skipped if not reached)"
                else:
                    note = "entry at next bar open"
                self._event("signal", f"{side} signal ({regime}) at close {float(row['close']):,.2f} - {note}", ts)

            self._prev = {
                "ts": ts,
                "signal": signal,
                "atr": float(row["atr14"]),
                "regime": int(row["regime"]),
                "close": float(row["close"]),
            }
            self.equity_times.append(ts)
            self.equity_values.append(self.engine.mark_to_market(float(row["close"])))
            self.bars_processed += 1

        if len(self.equity_times) > MAX_EQUITY_POINTS:
            self.equity_times = self.equity_times[-MAX_EQUITY_POINTS:]
            self.equity_values = self.equity_values[-MAX_EQUITY_POINTS:]
        self.bars = buffer
        self.frame = frame
        return len(closed)

    def poll_once(self) -> int:
        if self._prev is None or self._last_1m is None or self._pending_1m is None:
            raise RuntimeError("bootstrap() must run before polling")
        closed_1m, forming_1m = self._fetch_recent(self.pair, self._last_1m + ONE_MINUTE)
        fresh_1m = closed_1m[closed_1m.index > self._last_1m]
        if not fresh_1m.empty:
            self._pending_1m = fresh_1m if self._pending_1m.empty else pd.concat([self._pending_1m, fresh_1m])
            self._last_1m = fresh_1m.index[-1]
        new_bars, self._pending_1m = aggregate_closed_bars(self._pending_1m, self.timeframe.minutes)
        processed = self.process_new_bars(new_bars) if not new_bars.empty else 0
        if forming_1m is not None and forming_1m["time"] <= self._last_1m:
            forming_1m = None
        self.forming = forming_bar(self._pending_1m, forming_1m, self.timeframe.minutes)
        self.last_poll_at = pd.Timestamp.now(tz="UTC")
        if self.status != "live":
            self._event("info", "Connection restored; paper trading is live")
        self.status = "live"
        self.last_error = None
        self._sync_orders(processed)
        self._rebuild_snapshot()
        return processed

    def _live_price(self) -> float | None:
        if self.frame is None or self.frame.empty:
            return None
        forming = self.forming
        if forming and forming["time"] > self.frame.index[-1]:
            return float(forming["close"])
        return float(self.frame["close"].iloc[-1])

    def _sync_orders(self, processed: int) -> None:
        """Mirror the paper engine with exchange orders (see execution.order_manager)."""
        om = self.orders
        price = self._live_price()
        if om is None or price is None or self._prev is None:
            return
        eng = self.engine.position
        real = om.position
        if real is not None:
            if eng is not None and eng.signal_time == real.signal_ts:
                om.sync_levels(eng.stop, eng.take_profit)
            elif real.signal_ts != self._prev["ts"]:  # paper is flat (or in another trade)
                trade = next((t for t in reversed(self.engine.records) if t["signal_time"] == real.signal_ts), None)
                om.close(trade["exit_reason"] if trade else "paper_flat", price, trade["exit_price"] if trade else None)

        signal = int(self._prev["signal"])
        bar_close = self._prev["ts"] + self.timeframe.delta
        max_age = pd.Timedelta(seconds=min(self.timeframe.minutes * 30, 90))
        fresh = self._clock() - bar_close <= max_age
        pullback = self.config.entry_pullback_atr
        if processed:
            self._pending_entry = None  # a limit entry only lives for the bar after its signal
        if processed and signal != 0 and eng is None and om.position is None:
            if not fresh:
                self._event("warn", "Signal not mirrored: bar processed too late after its close (data delay)")
            elif pullback > 0:
                limit = entry_limit_price(signal, float(self._prev["close"]), float(self._prev["atr"]), pullback)
                if math.isfinite(limit):
                    self._pending_entry = {"direction": signal, "limit": limit, "signal_ts": self._prev["ts"]}
            else:
                om.open(signal, self._prev["ts"], price, float(self._prev["atr"]))

        forming = self.forming
        pending = self._pending_entry
        if pending is not None and om.position is None and forming is not None and forming["time"] > pending["signal_ts"]:
            d, limit = int(pending["direction"]), float(pending["limit"])
            touched = float(forming["low"]) <= limit if d > 0 else float(forming["high"]) >= limit
            if touched:
                self._pending_entry = None
                om.open(d, pending["signal_ts"], price, float(self._prev["atr"]))

        if om.position is not None and forming is not None and forming["time"] > self._prev["ts"]:
            om.check_levels(float(forming["high"]), float(forming["low"]), price)

    def flatten_orders(self, reason: str = "shutdown") -> None:
        """Close any open exchange position at market (used on shutdown)."""
        price = self._live_price()
        if self.orders is not None and self.orders.position is not None and price is not None:
            self.orders.close(reason, price)
            self._rebuild_snapshot()

    def _persist_trades(self) -> None:
        if self.trades_path is None:
            return
        self.trades_path.parent.mkdir(parents=True, exist_ok=True)
        self.engine.trades_frame().to_csv(self.trades_path, index=False)

    # ------------------------------------------------------------------ snapshot
    def _rebuild_snapshot(self) -> None:
        now = pd.Timestamp.now(tz="UTC")
        cfg = self.config
        tf = self.timeframe
        snap: dict[str, Any] = {
            "status": self.status,
            "last_error": self.last_error,
            "market": cfg.name,
            "pair": self.pair,
            "timeframe": tf.name,
            "htf_label": tf.htf_label,
            "bar_seconds": tf.minutes * 60,
            "server_time": now.isoformat(),
            "server_epoch": now.timestamp(),
            "next_bar_close_epoch": _epoch_s(now.floor(tf.rule) + tf.delta),
            "started_at": self.started_at.isoformat(),
            "last_poll_at": self.last_poll_at.isoformat() if self.last_poll_at is not None else None,
            "poll_seconds": self.poll_seconds,
            "params": {
                "initial_capital": self.engine.initial_capital,
                "atr_sl_mult": cfg.atr_sl_mult,
                "atr_tp_mult": cfg.atr_tp_mult,
                "breakeven_trigger_atr": cfg.breakeven_trigger_atr,
                "trailing_stop": self.engine.use_trailing_stop,
                "round_trip_cost_pct": cfg.round_trip_cost * 100.0,
                "warmup_days": self.warmup_days,
                "mr_trend_filter": cfg.mr_trend_filter,
                "max_signal_range_atr": cfg.max_signal_range_atr,
                "entry_pullback_atr": cfg.entry_pullback_atr,
            },
            "stats": {
                "bars_processed": self.bars_processed,
                "signals_seen": self.signals_seen,
                "buffer_bars": 0 if self.bars is None else len(self.bars),
            },
            "events": list(reversed(self.events))[:120],
            "orders": None,
        }

        frame = self.frame
        if frame is not None and not frame.empty:
            last = frame.iloc[-1]
            last_close = float(last["close"])
            forming = self.forming if self.forming and self.forming["time"] > frame.index[-1] else None
            live_price = forming["close"] if forming else last_close
            snap["price"] = self._price_block(frame, live_price, last_close)
            snap["last_closed_time"] = _epoch_s(frame.index[-1])
            snap["chart"] = self._chart_block(frame, forming)
            snap["market_state"] = self._market_state(last)
            snap["position"] = self._position_block(live_price)
            snap.update(self._performance_block(live_price))
            if self.orders is not None:
                snap["orders"] = self.orders.snapshot(live_price)
        elif self.orders is not None:
            snap["orders"] = self.orders.snapshot(None)

        safe = _json_safe(snap)
        with self._lock:
            self._snapshot = safe

    def _price_block(self, frame: pd.DataFrame, live_price: float, last_close: float) -> dict[str, Any]:
        closes = frame["close"]
        n = self.timeframe.bars_per_day
        ref_24h = float(closes.iloc[-n - 1]) if len(closes) > n else float(closes.iloc[0])
        window = frame.iloc[-n:]
        return {
            "live": live_price,
            "last_close": last_close,
            "change_24h_pct": (live_price / ref_24h - 1.0) * 100.0,
            "high_24h": float(window["high"].max()),
            "low_24h": float(window["low"].min()),
            "volume_24h": float(window["volume"].sum()),
        }

    def _chart_block(self, frame: pd.DataFrame, forming: dict[str, Any] | None) -> dict[str, Any]:
        tail = frame.iloc[-self.chart_bars :]
        times = [_epoch_s(t) for t in tail.index]
        o, h, lo, c, v = (tail[k].to_numpy(dtype="float64") for k in ("open", "high", "low", "close", "volume"))
        candles = [
            {"time": t, "open": o[i], "high": h[i], "low": lo[i], "close": c[i]} for i, t in enumerate(times)
        ]
        volume = [{"time": t, "value": v[i], "up": bool(c[i] >= o[i])} for i, t in enumerate(times)]
        overlays: dict[str, list[dict[str, Any]]] = {}
        for col in OVERLAY_COLUMNS:
            vals = tail[col].to_numpy(dtype="float64")
            overlays[col] = [{"time": t, "value": vals[i]} for i, t in enumerate(times) if np.isfinite(vals[i])]

        sig = tail["signal"].to_numpy()
        reg = tail["regime"].to_numpy()
        signals = [
            {"time": times[i], "dir": int(sig[i]), "regime": REGIME_NAMES.get(int(reg[i]), "NONE")}
            for i in np.flatnonzero(sig != 0)
        ]

        start = tail.index[0]
        markers: list[dict[str, Any]] = []
        for trade in self.engine.records:
            d = 1 if trade["direction"] == "LONG" else -1
            if trade["entry_time"] >= start:
                markers.append({"time": _epoch_s(trade["entry_time"]), "kind": "entry", "dir": d,
                                "price": trade["entry_price"]})
            if trade["exit_time"] >= start:
                markers.append({"time": _epoch_s(trade["exit_time"]), "kind": "exit", "dir": d,
                                "reason": trade["exit_reason"], "pnl": trade["pnl"], "price": trade["exit_price"]})
        pos = self.engine.position
        if pos is not None and pos.entry_time >= start:
            markers.append({"time": _epoch_s(pos.entry_time), "kind": "entry", "dir": pos.direction,
                            "price": pos.entry_price})
        markers.sort(key=lambda m: m["time"])

        forming_block = None
        if forming is not None:
            forming_block = {
                "time": _epoch_s(forming["time"]),
                "open": forming["open"], "high": forming["high"], "low": forming["low"],
                "close": forming["close"], "volume": forming["volume"],
            }
        return {
            "candles": candles, "volume": volume, "overlays": overlays,
            "signals": signals, "trade_markers": markers, "forming": forming_block,
        }

    def _market_state(self, last: pd.Series) -> dict[str, Any]:
        htf_close, htf_ema = _finite(last["htf_close"]), _finite(last["htf_ema50"])
        htf_trend = None if htf_close is None or htf_ema is None else ("UP" if htf_close > htf_ema else "DOWN")
        vol_ma = _finite(last["vol_ma20"])
        return {
            "time": last.name.isoformat(),
            "regime": REGIME_NAMES.get(int(last["regime"]), "NEUTRAL"),
            "signal": int(last["signal"]),
            "close": _finite(last["close"]),
            "adx": _finite(last["adx14"]),
            "plus_di": _finite(last["plus_di"]),
            "minus_di": _finite(last["minus_di"]),
            "rsi": _finite(last["rsi14"]),
            "atr": _finite(last["atr14"]),
            "vwap": _finite(last["vwap"]),
            "above_vwap": bool(last["close"] > last["vwap"]),
            "ema_trend": "UP" if last["ema20"] > last["ema50"] else "DOWN",
            "htf_trend": htf_trend,
            "htf_adx": _finite(last["htf_adx14"]),
            "bb_squeeze": bool(last["bb_squeeze"]),
            "bb_pct_b": _finite(last["bb_pct_b"]),
            "bb_width": _finite(last["bb_width"]),
            "volume_ratio": (float(last["volume"]) / vol_ma) if vol_ma else None,
            "patterns": [name for name in PATTERN_FLAGS if bool(last[name])],
        }

    def _position_block(self, live_price: float) -> dict[str, Any] | None:
        pos = self.engine.position
        if pos is None:
            return None
        ret = pos.unrealized_return(live_price)
        span = pos.take_profit - pos.stop
        progress = (live_price - pos.stop) / span if span != 0 else 0.5
        return {
            "direction": "LONG" if pos.direction == 1 else "SHORT",
            "regime": REGIME_NAMES.get(pos.regime, "NONE"),
            "entry_time": pos.entry_time.isoformat(),
            "entry_price": pos.entry_price,
            "stop": pos.stop,
            "initial_stop": pos.initial_stop,
            "take_profit": pos.take_profit,
            "atr": pos.atr,
            "breakeven": pos.breakeven,
            "notional": pos.notional,
            "live_price": live_price,
            "unrealized_pct": ret * 100.0,
            "unrealized_pnl": pos.notional * ret,
            "progress": min(max(progress, 0.0), 1.0),
            "bars_held": self.engine.bar_count - pos.entry_bar_no,
        }

    def _performance_block(self, live_price: float) -> dict[str, Any]:
        trades = self.engine.trades_frame()
        curve = pd.Series(self.equity_values, index=pd.DatetimeIndex(self.equity_times), name="equity")
        metrics = compute_metrics(trades, curve, self.engine.initial_capital, self.config)
        equity_mtm = self.engine.mark_to_market(live_price)
        metrics["equity_mtm"] = equity_mtm
        metrics["return_mtm_pct"] = (equity_mtm / self.engine.initial_capital - 1.0) * 100.0

        step = max(1, math.ceil(len(curve) / MAX_CHART_EQUITY_POINTS))
        sampled = curve.iloc[::step]
        if sampled.index[-1] != curve.index[-1]:
            sampled = pd.concat([sampled, curve.iloc[-1:]])
        equity = [{"time": _epoch_s(t), "value": float(v)} for t, v in sampled.items()]

        recent = trades.iloc[::-1].head(100)
        return {
            "metrics": metrics,
            "equity": equity,
            "trades": recent.to_dict(orient="records"),
        }

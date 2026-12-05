"""Mirror the paper engine's trades with exchange orders (dry-run, live spot or live futures).

How it follows the strategy
---------------------------
* ENTRY: when a fresh signal fires on a closed bar and the paper engine is flat, a market
  order for a fixed quote amount (e.g. 10 USDT, raised to the exchange minimum when that
  is larger) is sent immediately, i.e. at the start of the bar the paper engine enters on.
  LONG = buy, SHORT = sell. Stop / target are anchored to the real fill price with the
  same ATR multiples, then re-synced to the paper position once it opens (including the
  breakeven move).
* EXIT: on every poll the forming bar's high/low is checked against those levels and an
  opposite market order is sent as soon as one is touched. Any time the paper engine is
  flat while a real position is still open (engine exit, missed level), it is closed too.
* Venues: spot cannot be shorted, so on spot SHORT signals stay paper-only. USDT-margined
  perpetual futures (1x isolated leverage) trade both directions.

Safety: fixed small order size with a hard cap, a shared session loss limit, a circuit
breaker after repeated API errors, never closing more than is actually held, no automatic
order re-submission after an ambiguous network error, and a persisted live state so a
crashed session is flagged instead of silently doubled.
"""
from __future__ import annotations

import csv
import json
import logging
import threading
import time
import uuid
from collections import deque
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Protocol

import pandas as pd
import requests

from config.markets import MarketConfig
from execution.coindcx_client import CoinDCXAPIError, CoinDCXClient, MarketRules

logger = logging.getLogger(__name__)

HARD_MAX_ORDER_QUOTE = 1_000.0
MAX_CONSECUTIVE_ERRORS = 3
FUTURES_LEVERAGE = 1
TERMINAL_STATUSES = {"filled", "cancelled", "rejected", "partially_cancelled"}
ORDER_LOG_COLUMNS = [
    "time", "pair", "mode", "action", "side", "qty", "paper_price", "fill_price", "slippage_bps",
    "fee", "pnl", "status", "reason", "order_id", "client_order_id", "error",
]

EventSink = Callable[[str, str], None]


@dataclass(frozen=True)
class Fill:
    order_id: str
    client_order_id: str
    status: str
    qty: float
    avg_price: float
    fee: float


class Broker(Protocol):
    mode: str

    def market_order(self, rules: MarketRules, side: str, qty: float, market_price: float, client_order_id: str) -> Fill: ...

    def closable_qty(self, rules: MarketRules, direction: int) -> float | None:
        """Quantity actually held in ``direction`` on the exchange (``None`` = unknown)."""
        ...


class DryRunBroker:
    """Simulated instant fills at the current market price with a per-side fee.

    Uses the market's published taker fee when known (futures), else ``fee_rate``.
    """

    mode = "dry_run"

    def __init__(self, fee_rate: float):
        if fee_rate < 0:
            raise ValueError("fee_rate must be >= 0")
        self.fee_rate = fee_rate

    def market_order(self, rules: MarketRules, side: str, qty: float, market_price: float, client_order_id: str) -> Fill:
        rate = rules.fee_rate if rules.fee_rate is not None else self.fee_rate
        return Fill(f"dry-{client_order_id}", client_order_id, "filled", qty, market_price, qty * market_price * rate)

    def closable_qty(self, rules: MarketRules, direction: int) -> float | None:
        return None


class LiveBroker:
    """Real CoinDCX market orders; waits for the fill and reports the exchange's numbers."""

    mode = "live"

    def __init__(
        self,
        client: CoinDCXClient,
        fill_wait_seconds: float = 15.0,
        poll_interval: float = 0.5,
        sleep: Callable[[float], None] = time.sleep,
    ):
        self.client = client
        self.fill_wait_seconds = fill_wait_seconds
        self.poll_interval = poll_interval
        self._sleep = sleep

    def market_order(self, rules: MarketRules, side: str, qty: float, market_price: float, client_order_id: str) -> Fill:
        try:
            order = self.client.create_market_order(rules.symbol, side, qty, client_order_id)
        except (requests.Timeout, requests.ConnectionError):
            # Outcome unknown: never re-send, look the order up by our own id instead.
            self._sleep(1.0)
            order = self.client.order_status(client_order_id=client_order_id)
        order_id = str(order.get("id", ""))
        deadline = time.monotonic() + self.fill_wait_seconds
        while str(order.get("status")) not in TERMINAL_STATUSES and time.monotonic() < deadline:
            self._sleep(self.poll_interval)
            order = self.client.order_status(order_id=order_id) if order_id else self.client.order_status(client_order_id=client_order_id)
        if str(order.get("status")) not in TERMINAL_STATUSES and order_id:
            try:
                self.client.cancel_order(order_id)
            except CoinDCXAPIError as exc:
                logger.warning("cancel of unfilled order %s failed: %s", order_id, exc)
            order = self.client.order_status(order_id=order_id)
        total = float(order.get("total_quantity") or 0.0)
        remaining = float(order.get("remaining_quantity") or 0.0)
        filled = max(total - remaining, 0.0)
        avg = float(order.get("avg_price") or 0.0)
        status = str(order.get("status"))
        if filled <= 0 or avg <= 0:
            raise CoinDCXAPIError(f"order {order_id or client_order_id} {status}: nothing filled", payload=order)
        return Fill(order_id, client_order_id, status, filled, avg, float(order.get("fee_amount") or 0.0))

    def closable_qty(self, rules: MarketRules, direction: int) -> float | None:
        if direction < 0:
            return 0.0  # spot cannot hold a short
        return self.client.balances().get(rules.base_asset, 0.0)


class FuturesLiveBroker:
    """Real CoinDCX USDT-margined perpetual futures market orders at fixed 1x isolated leverage.

    Futures orders have no client order id, so the fill is confirmed from the change in the
    exchange position size and priced from the order's trades (falling back to the position
    average price for entries or the market price for exits when the trade list is empty).
    """

    mode = "live"

    def __init__(
        self,
        client: CoinDCXClient,
        leverage: int = FUTURES_LEVERAGE,
        fill_wait_seconds: float = 15.0,
        poll_interval: float = 0.5,
        sleep: Callable[[float], None] = time.sleep,
    ):
        self.client = client
        self.leverage = int(leverage)
        self.fill_wait_seconds = fill_wait_seconds
        self.poll_interval = poll_interval
        self._sleep = sleep

    def _position(self, pair: str) -> tuple[float, float]:
        pos = self.client.futures_position(pair)
        if not pos:
            return 0.0, 0.0
        return float(pos.get("active_pos") or 0.0), float(pos.get("avg_price") or 0.0)

    def prepare(self, rules: MarketRules) -> float:
        """Set 1x leverage for the pair and return any position already open on the exchange."""
        active, _ = self._position(rules.pair)
        if active == 0.0:
            self.client.futures_update_leverage(rules.pair, self.leverage)
        return active

    def market_order(self, rules: MarketRules, side: str, qty: float, market_price: float, client_order_id: str) -> Fill:
        sign = 1.0 if side == "buy" else -1.0
        before, _ = self._position(rules.pair)
        started = pd.Timestamp.now(tz="UTC")
        order_id = ""
        try:
            order = self.client.futures_create_market_order(rules.pair, side, qty, self.leverage)
            order_id = str(order.get("id") or "")
        except (requests.Timeout, requests.ConnectionError):
            pass  # outcome unknown: never re-send, confirm from the position below
        tolerance = rules.qty_step / 2.0
        deadline = time.monotonic() + self.fill_wait_seconds
        while True:
            after, avg_pos = self._position(rules.pair)
            filled = sign * (after - before)
            if filled >= qty - tolerance or time.monotonic() >= deadline:
                break
            self._sleep(self.poll_interval)
        if filled < qty - tolerance and order_id:
            try:
                self.client.futures_cancel_order(order_id)
            except CoinDCXAPIError as exc:
                logger.warning("cancel of unfilled futures order %s failed: %s", order_id, exc)
            after, avg_pos = self._position(rules.pair)
            filled = sign * (after - before)
        if filled < tolerance:
            raise CoinDCXAPIError(f"futures {side} {qty:g} {rules.pair}: nothing filled (order {order_id or 'unknown'})")
        filled = min(filled, qty)

        price, fee = 0.0, None
        if order_id:
            try:
                days = (started - pd.Timedelta(days=1)).strftime("%Y-%m-%d"), (started + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
                trades = self.client.futures_trades(rules.pair, order_id, *days)
                traded = sum(float(t.get("quantity") or 0.0) for t in trades)
                if traded > 0:
                    price = sum(float(t["price"]) * float(t["quantity"]) for t in trades) / traded
                    fee = sum(float(t.get("fee_amount") or 0.0) for t in trades)
            except (CoinDCXAPIError, requests.RequestException, KeyError, ValueError) as exc:
                logger.warning("futures trade lookup for %s failed: %s", order_id, exc)
        if price <= 0:
            price = avg_pos if before == 0.0 and avg_pos > 0 else market_price
        if fee is None:
            fee = filled * price * (rules.fee_rate or 0.0)
        status = "filled" if filled >= qty - tolerance else "partially_filled"
        return Fill(order_id or f"unknown-{client_order_id}", client_order_id, status, filled, price, fee)

    def closable_qty(self, rules: MarketRules, direction: int) -> float | None:
        active, _ = self._position(rules.pair)
        return abs(active) if active * direction > 0 else 0.0


class RiskGuard:
    """Session-wide realized-loss limit shared by every pair's order manager."""

    def __init__(self, max_loss_quote: float):
        if max_loss_quote <= 0:
            raise ValueError("max_loss_quote must be > 0")
        self.max_loss_quote = max_loss_quote
        self.realized = 0.0
        self.halted_reason: str | None = None
        self._lock = threading.Lock()

    def record(self, pnl: float) -> None:
        with self._lock:
            self.realized += pnl
            if self.realized <= -self.max_loss_quote and self.halted_reason is None:
                self.halted_reason = f"session loss limit hit ({self.realized:.2f} <= -{self.max_loss_quote:.2f})"

    def entry_block(self) -> str | None:
        with self._lock:
            return self.halted_reason

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {"realized": self.realized, "max_loss": self.max_loss_quote, "halted": self.halted_reason}


@dataclass
class RealPosition:
    direction: int
    qty: float
    entry_price: float
    entry_time: pd.Timestamp
    signal_ts: pd.Timestamp
    atr: float
    stop: float
    take_profit: float
    entry_fee: float
    order_id: str
    linked: bool = False


class OrderManager:
    """Per-pair order state machine. Must only be driven from the owning trader thread."""

    def __init__(
        self,
        pair: str,
        broker: Broker,
        rules: MarketRules,
        config: MarketConfig,
        order_quote: float,
        guard: RiskGuard,
        orders_path: str | Path | None = None,
        state_path: str | Path | None = None,
        on_event: EventSink | None = None,
        max_order_quote: float | None = None,
        leverage: int = FUTURES_LEVERAGE,
    ):
        cap = float(order_quote if max_order_quote is None else max_order_quote)
        if not 0 < order_quote <= cap <= HARD_MAX_ORDER_QUOTE:
            raise ValueError(f"need 0 < order size <= max order size <= {HARD_MAX_ORDER_QUOTE:g} {rules.quote_asset}")
        if rules.min_notional > cap:
            raise ValueError(
                f"{rules.symbol} minimum order is {rules.min_notional:g} {rules.quote_asset}, above the "
                f"{cap:g} {rules.quote_asset} max order size"
            )
        self.pair = pair
        self.broker = broker
        self.mode = broker.mode
        self.rules = rules
        self.config = config
        self.order_quote = float(order_quote)
        self.max_order_quote = cap
        self.leverage = int(leverage) if rules.venue == "futures" else 1
        self.guard = guard
        self.orders_path = Path(orders_path) if orders_path is not None else None
        self.state_path = Path(state_path) if state_path is not None else None
        self._on_event = on_event
        self.position: RealPosition | None = None
        self.log: deque[dict[str, Any]] = deque(maxlen=200)
        self.realized_pnl = 0.0
        self.fees = 0.0
        self.closed_trades = 0
        self.wins = 0
        self.slippage_bps: list[float] = []
        self.consecutive_errors = 0
        self.halted_reason: str | None = None
        self.last_error: str | None = None
        self._check_stale_state()

    # ------------------------------------------------------------------ helpers
    def set_event_sink(self, sink: EventSink | None) -> None:
        self._on_event = sink

    def _event(self, level: str, message: str) -> None:
        text = f"[{self.mode.upper().replace('_', '-')}] {message}"
        if self._on_event is not None:
            self._on_event(level, text)
        else:
            logger.info("%s %s", self.pair, text)

    def _check_stale_state(self) -> None:
        if self.mode != "live" or self.state_path is None or not self.state_path.is_file():
            return
        try:
            state = json.loads(self.state_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            state = {"position": "unreadable"}
        if state.get("position"):
            self.halted_reason = (
                f"previous session left an open {self.rules.base_asset} position (see {self.state_path.name}); "
                "close it on CoinDCX, then delete that file"
            )
            self._event("error", f"New entries blocked: {self.halted_reason}")

    def _save_state(self) -> None:
        if self.mode != "live" or self.state_path is None:
            return
        pos = self.position
        data: dict[str, Any] = {"pair": self.pair, "updated": pd.Timestamp.now(tz="UTC").isoformat(), "position": None}
        if pos is not None:
            raw = asdict(pos)
            raw["entry_time"] = pos.entry_time.isoformat()
            raw["signal_ts"] = pos.signal_ts.isoformat()
            data["position"] = raw
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
        tmp.replace(self.state_path)

    def _append_log(self, record: dict[str, Any]) -> None:
        self.log.append(record)
        if self.orders_path is None:
            return
        self.orders_path.parent.mkdir(parents=True, exist_ok=True)
        new_file = not self.orders_path.is_file()
        with self.orders_path.open("a", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=ORDER_LOG_COLUMNS)
            if new_file:
                writer.writeheader()
            writer.writerow({k: record.get(k) for k in ORDER_LOG_COLUMNS})

    def entry_block(self) -> str | None:
        return self.halted_reason or self.guard.entry_block()

    def block_entries(self, reason: str) -> None:
        """Stop opening new positions on this pair (existing exits still run)."""
        if self.halted_reason is None:
            self.halted_reason = reason
            self._event("error", f"New entries blocked: {reason}")

    def entry_qty(self, market_price: float) -> tuple[float, str | None]:
        """Order quantity for ``order_quote``, raised to the exchange minimum when needed."""
        qty = self.rules.floor_qty(self.order_quote / market_price)
        if self.rules.check_order(qty, market_price) is None:
            return qty, None
        bumped = self.rules.min_order_qty(market_price * 0.99)  # 1% buffer against price drift
        notional = bumped * market_price
        if notional > self.max_order_quote:
            return 0.0, (
                f"exchange minimum is {bumped:g} {self.rules.base_asset} (~{notional:,.2f} {self.rules.quote_asset}), "
                f"above the {self.max_order_quote:g} {self.rules.quote_asset} max order size"
            )
        return bumped, self.rules.check_order(bumped, market_price)

    def _side(self, direction: int, closing: bool = False) -> str:
        return "buy" if (direction > 0) != closing else "sell"

    def _submit(self, action: str, side: str, qty: float, market_price: float, paper_price: float, reason: str) -> Fill | None:
        client_id = f"re{uuid.uuid4().hex[:22]}"
        record: dict[str, Any] = {
            "time": pd.Timestamp.now(tz="UTC").isoformat(), "pair": self.pair, "mode": self.mode,
            "action": action, "side": side.upper(), "qty": qty, "paper_price": paper_price,
            "fill_price": None, "slippage_bps": None, "fee": None, "pnl": None, "status": "error",
            "reason": reason, "order_id": None, "client_order_id": client_id, "error": None,
        }
        try:
            fill = self.broker.market_order(self.rules, side, qty, market_price, client_id)
        except Exception as exc:  # API/network failure: surface it, never retry blindly
            self.consecutive_errors += 1
            self.last_error = f"{action} {side} failed: {exc}"
            record["error"] = str(exc)[:300]
            self._append_log(record)
            self._event("error", self.last_error)
            if self.consecutive_errors >= MAX_CONSECUTIVE_ERRORS and self.halted_reason is None:
                self.halted_reason = f"{self.consecutive_errors} consecutive order errors"
                self._event("error", f"New entries blocked: {self.halted_reason}")
            return None
        self.consecutive_errors = 0
        sign = 1.0 if side == "buy" else -1.0
        slip = sign * (fill.avg_price - paper_price) / paper_price * 1e4 if paper_price > 0 else None
        if slip is not None:
            self.slippage_bps.append(slip)
        self.fees += fill.fee
        record.update({
            "qty": fill.qty, "fill_price": fill.avg_price, "slippage_bps": slip, "fee": fill.fee,
            "status": fill.status, "order_id": fill.order_id,
        })
        self._append_log(record)
        return fill

    # ------------------------------------------------------------------ strategy hooks
    def open(self, direction: int, signal_ts: pd.Timestamp, market_price: float, atr: float) -> None:
        """Enter on a fresh paper signal (shorts only where the venue allows them)."""
        if self.position is not None or direction == 0:
            return
        label = "LONG" if direction > 0 else "SHORT"
        if direction < 0 and not self.rules.can_short:
            self._event("order", "SHORT signal not mirrored: CoinDCX spot cannot sell short (use --venue futures)")
            return
        if self.rules.exit_only:
            self._event("warn", f"{label} signal not mirrored: {self.rules.symbol} is exit-only on the exchange")
            return
        block = self.entry_block()
        if block:
            self._event("warn", f"{label} signal not mirrored: {block}")
            return
        if not (market_price > 0 and atr > 0):
            return
        qty, problem = self.entry_qty(market_price)
        if problem:
            self._event("warn", f"{label} signal not mirrored: {problem}")
            return
        side = self._side(direction)
        fill = self._submit("ENTRY", side, qty, market_price, market_price, "signal")
        if fill is None:
            return
        cfg = self.config
        d = 1 if direction > 0 else -1
        self.position = RealPosition(
            direction=d, qty=fill.qty, entry_price=fill.avg_price, entry_time=pd.Timestamp.now(tz="UTC"),
            signal_ts=signal_ts, atr=atr, stop=fill.avg_price - d * cfg.atr_sl_mult * atr,
            take_profit=fill.avg_price + d * cfg.atr_tp_mult * atr, entry_fee=fill.fee, order_id=fill.order_id,
        )
        self._save_state()
        self._event(
            "order",
            f"{side.upper()} {fill.qty:g} {self.rules.base_asset} ({label}) @ "
            f"{fill.avg_price:,.{self.rules.price_precision}f} ({fill.status}) "
            f"SL {self.position.stop:,.{self.rules.price_precision}f} "
            f"TP {self.position.take_profit:,.{self.rules.price_precision}f}",
        )

    def sync_levels(self, stop: float, take_profit: float) -> None:
        """Adopt the paper position's stop/target (incl. breakeven moves)."""
        pos = self.position
        if pos is None:
            return
        if not pos.linked or pos.stop != stop or pos.take_profit != take_profit:
            pos.stop, pos.take_profit, pos.linked = stop, take_profit, True
            self._save_state()

    def check_levels(self, high: float, low: float, market_price: float) -> None:
        """Exit as soon as the forming bar touches the stop (checked first) or target."""
        pos = self.position
        if pos is None:
            return
        d = pos.direction
        if (d > 0 and low <= pos.stop) or (d < 0 and high >= pos.stop):
            self.close("breakeven_stop" if d * (pos.stop - pos.entry_price) >= 0 else "stop_loss", market_price, pos.stop)
        elif (d > 0 and high >= pos.take_profit) or (d < 0 and low <= pos.take_profit):
            self.close("take_profit", market_price, pos.take_profit)

    def close(self, reason: str, market_price: float, paper_price: float | None = None) -> None:
        pos = self.position
        if pos is None:
            return
        qty = pos.qty
        try:
            held = self.broker.closable_qty(self.rules, pos.direction)
        except Exception as exc:  # position lookup failed: still try to close what we opened
            self._event("warn", f"position check failed ({exc}); closing recorded quantity")
            held = None
        if held is not None:
            qty = min(qty, held)
        qty = self.rules.floor_qty(qty)
        problem = self.rules.check_order(qty, market_price)
        if problem:
            self.halted_reason = f"cannot close {pos.qty:g} {self.rules.base_asset}: {problem}; close it manually"
            self._event("error", self.halted_reason)
            self.position = None
            self._save_state()
            return
        ref = paper_price if paper_price is not None and paper_price > 0 else market_price
        side = self._side(pos.direction, closing=True)
        fill = self._submit("EXIT", side, qty, market_price, ref, reason)
        if fill is None:
            return  # position kept; the next poll retries the exit
        share = min(fill.qty / pos.qty, 1.0)
        pnl = pos.direction * (fill.avg_price - pos.entry_price) * fill.qty - pos.entry_fee * share - fill.fee
        self.log[-1]["pnl"] = pnl
        self.realized_pnl += pnl
        self.guard.record(pnl)
        remaining = self.rules.floor_qty(pos.qty - fill.qty)
        if remaining >= self.rules.min_qty and remaining * market_price >= self.rules.min_notional:
            pos.qty = remaining
            pos.entry_fee *= 1.0 - share
            self._event("warn", f"partial exit: {remaining:g} {self.rules.base_asset} still open, retrying")
        else:
            self.position = None
            self.closed_trades += 1
            self.wins += 1 if pnl > 0 else 0
        self._save_state()
        self._event(
            "order",
            f"{side.upper()} {fill.qty:g} {self.rules.base_asset} (close {'LONG' if pos.direction > 0 else 'SHORT'}) @ "
            f"{fill.avg_price:,.{self.rules.price_precision}f} ({reason}) P&L {pnl:+,.4f} {self.rules.quote_asset}",
        )
        block = self.guard.entry_block()
        if block:
            self._event("error", f"New entries blocked: {block}")

    # ------------------------------------------------------------------ snapshot
    def snapshot(self, market_price: float | None) -> dict[str, Any]:
        pos = self.position
        position = None
        if pos is not None:
            unreal = pos.direction * (market_price - pos.entry_price) * pos.qty if market_price else None
            position = {
                "direction": "LONG" if pos.direction > 0 else "SHORT", "qty": pos.qty, "entry_price": pos.entry_price,
                "entry_time": pos.entry_time.isoformat(), "stop": pos.stop, "take_profit": pos.take_profit,
                "notional": pos.qty * pos.entry_price, "unrealized_pnl": unreal, "linked": pos.linked,
            }
        avg_slip = sum(self.slippage_bps) / len(self.slippage_bps) if self.slippage_bps else None
        return {
            "mode": self.mode,
            "venue": self.rules.venue,
            "leverage": self.leverage,
            "can_short": self.rules.can_short,
            "symbol": self.rules.symbol,
            "base_asset": self.rules.base_asset,
            "quote_asset": self.rules.quote_asset,
            "order_quote": self.order_quote,
            "max_order_quote": self.max_order_quote,
            "min_notional": self.rules.min_notional,
            "status": "halted" if self.entry_block() else "active",
            "halted_reason": self.entry_block(),
            "last_error": self.last_error,
            "position": position,
            "realized_pnl": self.realized_pnl,
            "fees": self.fees,
            "closed_trades": self.closed_trades,
            "wins": self.wins,
            "avg_slippage_bps": avg_slip,
            "guard": self.guard.snapshot(),
            "log": list(reversed(self.log))[:40],
        }

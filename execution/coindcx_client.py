"""Minimal authenticated CoinDCX REST client: spot and USDT-margined futures market orders.

Authentication (CoinDCX API v1): the JSON body, which must include a millisecond
``timestamp``, is serialised compactly and signed with HMAC-SHA256 using the API secret.
Headers: ``X-AUTH-APIKEY`` (key) and ``X-AUTH-SIGNATURE`` (hex digest). The secret is
never logged, printed or sent anywhere except as that signature.

Futures endpoints (``/exchange/v1/derivatives/futures/...``: instrument, orders/create,
orders/cancel, positions, positions/update_leverage, trades, wallets) follow the official
docs at https://docs.coindcx.com. Futures orders carry no client order id, so fills are
reconciled from the position size and the trade list instead.

Order creation is deliberately NOT retried automatically: a timed-out request may still
have been accepted, so callers must look the order (or position) up instead of
re-sending it (which could double the position).
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import threading
import time
from dataclasses import dataclass, field
from decimal import ROUND_DOWN, ROUND_UP, Decimal
from pathlib import Path
from typing import Any

import requests

API_BASE = "https://api.coindcx.com"
MARKETS_DETAILS_URL = f"{API_BASE}/exchange/v1/markets_details"
FUTURES_INSTRUMENT_URL = f"{API_BASE}/exchange/v1/derivatives/futures/data/instrument"
FUTURES_MARGIN = "USDT"
ENV_KEY = "COINDCX_API_KEY"
ENV_SECRET = "COINDCX_API_SECRET"


class CoinDCXAPIError(RuntimeError):
    def __init__(self, message: str, status: int | None = None, payload: Any = None):
        super().__init__(message)
        self.status = status
        self.payload = payload


def _read_env_file(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if not path.is_file():
        return values
    for line in path.read_text(encoding="utf-8").splitlines():
        text = line.strip()
        if not text or text.startswith("#") or "=" not in text:
            continue
        key, value = text.split("=", 1)
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
            value = value[1:-1]
        values[key.strip()] = value
    return values


@dataclass(frozen=True)
class Credentials:
    api_key: str = field(repr=False)
    api_secret: str = field(repr=False)

    def __repr__(self) -> str:
        return f"Credentials(api_key='{self.api_key[:4]}...')"

    @classmethod
    def from_env(cls, env_file: str | Path | None = ".env") -> Credentials | None:
        """Read ``COINDCX_API_KEY`` / ``COINDCX_API_SECRET`` from the environment, falling
        back to a local ``.env`` file. Returns ``None`` when either is missing."""
        file_values = _read_env_file(Path(env_file)) if env_file is not None else {}
        key = os.environ.get(ENV_KEY) or file_values.get(ENV_KEY, "")
        secret = os.environ.get(ENV_SECRET) or file_values.get(ENV_SECRET, "")
        if not key or not secret:
            return None
        return cls(key.strip(), secret.strip())


def _decimal(value: Any) -> Decimal:
    return Decimal(str(value))


def _decimals(increment: Any) -> int:
    """Number of decimal places of an increment such as ``0.001`` (-> 3)."""
    exponent = _decimal(increment).normalize().as_tuple().exponent
    return max(0, -int(exponent))


@dataclass(frozen=True)
class MarketRules:
    """Exchange limits for one market: spot (``markets_details``) or futures (``instrument``)."""

    pair: str
    symbol: str
    base_asset: str
    quote_asset: str
    qty_step: float
    qty_precision: int
    price_precision: int
    min_qty: float
    max_qty_market: float
    min_notional: float
    status: str
    order_types: tuple[str, ...]
    venue: str = "spot"
    exit_only: bool = False
    fee_rate: float | None = None  # taker fee per side as a fraction, when the exchange publishes it

    @property
    def can_short(self) -> bool:
        return self.venue == "futures"

    @classmethod
    def from_futures_instrument(cls, item: dict[str, Any]) -> MarketRules:
        """Rules from ``/derivatives/futures/data/instrument`` (``instrument`` object)."""
        taker = item.get("taker_fee")
        return cls(
            pair=str(item["pair"]),
            symbol=str(item["pair"]),
            base_asset=str(item.get("underlying_currency_short_name") or item["position_currency_short_name"]),
            quote_asset=str(item.get("margin_currency_short_name") or item["settle_currency_short_name"]),
            qty_step=float(item["quantity_increment"]),
            qty_precision=_decimals(item["quantity_increment"]),
            price_precision=_decimals(item["price_increment"]),
            min_qty=max(float(item["min_quantity"]), float(item.get("min_trade_size") or 0.0)),
            max_qty_market=float(item.get("max_market_order_quantity") or item["max_quantity"]),
            min_notional=float(item.get("min_notional") or 0.0),
            status=str(item.get("status", "")),
            order_types=tuple(item.get("order_types") or ()),
            venue="futures",
            exit_only=bool(item.get("exit_only", False)),
            fee_rate=float(taker) / 100.0 if taker is not None else None,
        )

    @classmethod
    def from_payload(cls, item: dict[str, Any]) -> MarketRules:
        return cls(
            pair=str(item["pair"]),
            symbol=str(item.get("symbol") or item["coindcx_name"]),
            base_asset=str(item["target_currency_short_name"]),
            quote_asset=str(item["base_currency_short_name"]),
            qty_step=float(item["step"]),
            qty_precision=int(item["target_currency_precision"]),
            price_precision=int(item["base_currency_precision"]),
            min_qty=float(item["min_quantity"]),
            max_qty_market=float(item.get("max_quantity_market") or item["max_quantity"]),
            min_notional=float(item.get("min_notional") or 0.0),
            status=str(item.get("status", "")),
            order_types=tuple(item.get("order_types") or ()),
        )

    def floor_qty(self, qty: float) -> float:
        """Round ``qty`` down to the market step and precision (never up)."""
        if qty <= 0:
            return 0.0
        step = _decimal(self.qty_step)
        steps = (_decimal(qty) / step).to_integral_value(rounding=ROUND_DOWN)
        exact = (steps * step).quantize(Decimal(1).scaleb(-self.qty_precision), rounding=ROUND_DOWN)
        return float(exact)

    def min_order_qty(self, price: float) -> float:
        """Smallest step-aligned quantity meeting both the minimum quantity and minimum notional."""
        if price <= 0:
            return 0.0
        step = _decimal(self.qty_step)
        target = max(_decimal(self.min_qty), _decimal(self.min_notional) / _decimal(price))
        steps = (target / step).to_integral_value(rounding=ROUND_UP)
        exact = (steps * step).quantize(Decimal(1).scaleb(-self.qty_precision), rounding=ROUND_UP)
        return float(exact)

    def check_order(self, qty: float, price: float) -> str | None:
        """Reason the order would be rejected, or ``None`` when it is within limits."""
        if self.status != "active":
            return f"market {self.symbol} is {self.status or 'not active'}"
        if "market_order" not in self.order_types:
            return f"market orders are not supported on {self.symbol}"
        if qty < self.min_qty:
            return f"quantity {qty} below minimum {self.min_qty}"
        if qty > self.max_qty_market:
            return f"quantity {qty} above market-order maximum {self.max_qty_market}"
        if qty * price < self.min_notional:
            return f"notional {qty * price:.2f} below minimum {self.min_notional}"
        return None


def fetch_market_rules(pairs: list[str], session: requests.Session | None = None, timeout: float = 15.0) -> dict[str, MarketRules]:
    """Public market limits for the requested candle pairs (e.g. ``B-BTC_USDT``)."""
    sess = session or requests.Session()
    try:
        resp = sess.get(MARKETS_DETAILS_URL, timeout=timeout)
        if resp.status_code != 200:
            raise CoinDCXAPIError(f"markets_details HTTP {resp.status_code}: {resp.text[:200]}", resp.status_code)
        payload = resp.json()
    finally:
        if session is None:
            sess.close()
    if not isinstance(payload, list):
        raise CoinDCXAPIError("markets_details returned an unexpected payload")
    found = {str(item.get("pair")): MarketRules.from_payload(item) for item in payload if item.get("pair") in pairs}
    missing = [p for p in pairs if p not in found]
    if missing:
        raise CoinDCXAPIError(f"No CoinDCX spot market found for {missing}")
    return found


def fetch_futures_rules(pairs: list[str], session: requests.Session | None = None, timeout: float = 15.0) -> dict[str, MarketRules]:
    """Public USDT-margined perpetual futures limits for the requested pairs (e.g. ``B-BTC_USDT``)."""
    sess = session or requests.Session()
    found: dict[str, MarketRules] = {}
    try:
        for pair in pairs:
            resp = sess.get(FUTURES_INSTRUMENT_URL, params={"pair": pair, "margin_currency_short_name": FUTURES_MARGIN}, timeout=timeout)
            if resp.status_code != 200:
                raise CoinDCXAPIError(f"futures instrument {pair} HTTP {resp.status_code}: {resp.text[:200]}", resp.status_code)
            item = (resp.json() or {}).get("instrument")
            if not isinstance(item, dict) or item.get("pair") != pair:
                raise CoinDCXAPIError(f"No CoinDCX USDT futures instrument found for {pair}")
            found[pair] = MarketRules.from_futures_instrument(item)
    finally:
        if session is None:
            sess.close()
    return found


class CoinDCXClient:
    """Signed private endpoints. One instance may be shared by several threads."""

    def __init__(self, credentials: Credentials, timeout: float = 10.0, base_url: str = API_BASE):
        self._creds = credentials
        self._timeout = timeout
        self._base = base_url.rstrip("/")
        self._http = requests.Session()
        self._http.headers.update({"Content-Type": "application/json", "Accept": "application/json"})
        self._lock = threading.Lock()

    def close(self) -> None:
        self._http.close()

    def _sign(self, body: dict[str, Any]) -> tuple[str, str]:
        payload = dict(body, timestamp=int(time.time() * 1000))
        text = json.dumps(payload, separators=(",", ":"))
        signature = hmac.new(self._creds.api_secret.encode("utf-8"), text.encode("utf-8"), hashlib.sha256).hexdigest()
        return text, signature

    def _post(self, path: str, body: dict[str, Any]) -> Any:
        return self._request("POST", path, body)

    def _request(self, method: str, path: str, body: dict[str, Any]) -> Any:
        with self._lock:
            text, signature = self._sign(body)
            headers = {"X-AUTH-APIKEY": self._creds.api_key, "X-AUTH-SIGNATURE": signature}
            resp = self._http.request(method, self._base + path, data=text, headers=headers, timeout=self._timeout)
        try:
            payload = resp.json()
        except ValueError:
            payload = None
        if resp.status_code != 200:
            message = payload.get("message") if isinstance(payload, dict) else resp.text[:200]
            raise CoinDCXAPIError(f"CoinDCX {path} HTTP {resp.status_code}: {message}", resp.status_code, payload)
        return payload

    def balances(self) -> dict[str, float]:
        """Free (unlocked) balance per currency."""
        payload = self._post("/exchange/v1/users/balances", {})
        if not isinstance(payload, list):
            raise CoinDCXAPIError("balances returned an unexpected payload", payload=payload)
        return {str(b["currency"]): float(b.get("balance") or 0.0) for b in payload}

    def create_market_order(self, symbol: str, side: str, quantity: float, client_order_id: str) -> dict[str, Any]:
        if side not in ("buy", "sell"):
            raise ValueError("side must be 'buy' or 'sell'")
        if quantity <= 0:
            raise ValueError("quantity must be > 0")
        body = {
            "side": side,
            "order_type": "market_order",
            "market": symbol,
            "total_quantity": quantity,
            "client_order_id": client_order_id,
        }
        payload = self._post("/exchange/v1/orders/create", body)
        orders = payload.get("orders") if isinstance(payload, dict) else None
        if not orders:
            raise CoinDCXAPIError("create order returned no order", payload=payload)
        return dict(orders[0])

    def order_status(self, order_id: str | None = None, client_order_id: str | None = None) -> dict[str, Any]:
        if not order_id and not client_order_id:
            raise ValueError("order_id or client_order_id is required")
        body = {"id": order_id} if order_id else {"client_order_id": client_order_id}
        payload = self._post("/exchange/v1/orders/status", body)
        if not isinstance(payload, dict):
            raise CoinDCXAPIError("order status returned an unexpected payload", payload=payload)
        return payload

    def cancel_order(self, order_id: str) -> Any:
        return self._post("/exchange/v1/orders/cancel", {"id": order_id})

    # ------------------------------------------------------------------ USDT-margined futures
    def futures_wallet(self) -> dict[str, Any] | None:
        """The USDT futures wallet entry (``balance``, ``locked_balance``, cross margins)."""
        payload = self._request("GET", "/exchange/v1/derivatives/futures/wallets", {})
        if not isinstance(payload, list):
            raise CoinDCXAPIError("futures wallets returned an unexpected payload", payload=payload)
        return next((dict(w) for w in payload if w.get("currency_short_name") == FUTURES_MARGIN), None)

    def futures_positions(self) -> list[dict[str, Any]]:
        body = {"page": "1", "size": "100", "margin_currency_short_name": [FUTURES_MARGIN]}
        payload = self._post("/exchange/v1/derivatives/futures/positions", body)
        if not isinstance(payload, list):
            raise CoinDCXAPIError("futures positions returned an unexpected payload", payload=payload)
        return [dict(p) for p in payload]

    def futures_position(self, pair: str) -> dict[str, Any] | None:
        return next((p for p in self.futures_positions() if p.get("pair") == pair), None)

    def futures_update_leverage(self, pair: str, leverage: int) -> Any:
        body = {"leverage": str(int(leverage)), "pair": pair, "margin_currency_short_name": FUTURES_MARGIN}
        return self._post("/exchange/v1/derivatives/futures/positions/update_leverage", body)

    def futures_create_market_order(self, pair: str, side: str, quantity: float, leverage: int) -> dict[str, Any]:
        if side not in ("buy", "sell"):
            raise ValueError("side must be 'buy' or 'sell'")
        if quantity <= 0:
            raise ValueError("quantity must be > 0")
        order = {
            "side": side,
            "pair": pair,
            "order_type": "market_order",
            "total_quantity": quantity,
            "leverage": int(leverage),
            "notification": "no_notification",
            "margin_currency_short_name": FUTURES_MARGIN,
            "position_margin_type": "isolated",
        }
        payload = self._post("/exchange/v1/derivatives/futures/orders/create", {"order": order})
        orders = payload if isinstance(payload, list) else (payload.get("orders") if isinstance(payload, dict) else None)
        if not orders:
            raise CoinDCXAPIError("futures create order returned no order", payload=payload)
        return dict(orders[0])

    def futures_cancel_order(self, order_id: str) -> Any:
        return self._post("/exchange/v1/derivatives/futures/orders/cancel", {"id": order_id})

    def futures_trades(self, pair: str, order_id: str, from_date: str, to_date: str) -> list[dict[str, Any]]:
        body = {
            "pair": pair, "order_id": order_id, "from_date": from_date, "to_date": to_date,
            "page": "1", "size": "50", "margin_currency_short_name": [FUTURES_MARGIN],
        }
        payload = self._post("/exchange/v1/derivatives/futures/trades", body)
        if not isinstance(payload, list):
            raise CoinDCXAPIError("futures trades returned an unexpected payload", payload=payload)
        return [dict(t) for t in payload if str(t.get("order_id")) == order_id]

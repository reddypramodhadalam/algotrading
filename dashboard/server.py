"""Read-only local HTTP dashboard for the live paper trader (Python stdlib only)."""
from __future__ import annotations

import json
import logging
from collections.abc import Mapping
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Protocol
from urllib.parse import parse_qs, unquote, urlsplit

logger = logging.getLogger(__name__)

STATIC_DIR = (Path(__file__).resolve().parent / "static").resolve()
CONTENT_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".ico": "image/x-icon",
}
SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
    "Content-Security-Policy": (
        "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
        "img-src 'self' data:; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'"
    ),
}


class SnapshotSource(Protocol):
    def snapshot(self) -> dict[str, Any]: ...


def _resolve_static(url_path: str) -> Path | None:
    """Map ``/static/<file>`` to a file inside STATIC_DIR, refusing traversal and unknown types."""
    relative = unquote(url_path[len("/static/") :])
    candidate = (STATIC_DIR / relative).resolve()
    if not candidate.is_relative_to(STATIC_DIR) or not candidate.is_file():
        return None
    if candidate.suffix.lower() not in CONTENT_TYPES:
        return None
    return candidate


def _num(value: Any, default: float = 0.0) -> float:
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else default


def build_overview(traders: Mapping[str, SnapshotSource]) -> dict[str, Any]:
    """Per-pair summary rows plus portfolio totals, built from each trader's cached snapshot."""
    rows: list[dict[str, Any]] = []
    total_capital = total_equity = total_realized = 0.0
    total_trades = open_positions = live_count = 0
    order_mode: str | None = None
    order_venue: str | None = None
    order_leverage: int | None = None
    orders_pnl = orders_unrealized = 0.0
    orders_open = orders_trades = 0
    orders_halted: str | None = None
    for pair, trader in traders.items():
        snap = trader.snapshot()
        orders = snap.get("orders") or None
        if orders:
            order_mode = orders.get("mode")
            order_venue = orders.get("venue")
            order_leverage = orders.get("leverage")
            orders_pnl += _num(orders.get("realized_pnl"))
            orders_trades += int(_num(orders.get("closed_trades")))
            real_pos = orders.get("position")
            if real_pos:
                orders_open += 1
                orders_unrealized += _num(real_pos.get("unrealized_pnl"))
            orders_halted = orders_halted or orders.get("halted_reason")
        capital = _num((snap.get("params") or {}).get("initial_capital"))
        metrics = snap.get("metrics") or {}
        price = snap.get("price") or {}
        position = snap.get("position")
        state = snap.get("market_state") or {}
        equity = _num(metrics.get("equity_mtm"), capital)
        realized = _num(metrics.get("final_equity"), capital)
        trades = int(_num(metrics.get("total_trades")))
        rows.append({
            "pair": pair,
            "status": snap.get("status"),
            "price": price.get("live"),
            "change_24h_pct": price.get("change_24h_pct"),
            "regime": state.get("regime"),
            "capital": capital,
            "equity_mtm": equity,
            "return_mtm_pct": (equity / capital - 1.0) * 100.0 if capital else None,
            "trades": trades,
            "win_rate_pct": metrics.get("win_rate_pct"),
            "position": position.get("direction") if position else None,
            "unrealized_pct": position.get("unrealized_pct") if position else None,
            "timeframe": snap.get("timeframe"),
            "order_position": orders["position"]["direction"] if orders and orders.get("position") else None,
            "order_pnl": orders.get("realized_pnl") if orders else None,
        })
        total_capital += capital
        total_equity += equity
        total_realized += realized - capital
        total_trades += trades
        open_positions += 1 if position else 0
        live_count += 1 if snap.get("status") == "live" else 0
    return {
        "pairs": rows,
        "portfolio": {
            "capital": total_capital,
            "equity_mtm": total_equity,
            "return_mtm_pct": (total_equity / total_capital - 1.0) * 100.0 if total_capital else None,
            "realized_pnl": total_realized,
            "trades": total_trades,
            "open_positions": open_positions,
            "live": live_count,
            "count": len(rows),
        },
        "orders": None if order_mode is None else {
            "mode": order_mode,
            "venue": order_venue,
            "leverage": order_leverage,
            "realized_pnl": orders_pnl,
            "unrealized_pnl": orders_unrealized,
            "open_positions": orders_open,
            "closed_trades": orders_trades,
            "halted_reason": orders_halted,
        },
    }


def make_handler(traders: Mapping[str, SnapshotSource]) -> type[BaseHTTPRequestHandler]:
    if not traders:
        raise ValueError("At least one trader is required")
    default_pair = next(iter(traders))
    class DashboardHandler(BaseHTTPRequestHandler):
        server_version = "RegimeDashboard"
        sys_version = ""

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002 - stdlib signature
            logger.debug("%s - %s", self.address_string(), format % args)

        def _send(self, status: HTTPStatus, body: bytes, content_type: str, cache: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", cache)
            for key, value in SECURITY_HEADERS.items():
                self.send_header(key, value)
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)

        def _send_file(self, path: Path) -> None:
            cache = "public, max-age=86400" if "vendor" in path.parts else "no-cache"
            self._send(HTTPStatus.OK, path.read_bytes(), CONTENT_TYPES[path.suffix.lower()], cache)

        def do_GET(self) -> None:  # noqa: N802 - stdlib naming
            parts = urlsplit(self.path)
            path = parts.path
            if path in ("/", "/index.html"):
                self._send_file(STATIC_DIR / "index.html")
            elif path == "/api/state":
                pair = parse_qs(parts.query).get("pair", [default_pair])[0]
                trader = traders.get(pair)  # whitelist: only configured pairs are served
                if trader is None:
                    self._send(HTTPStatus.NOT_FOUND, b'{"error":"unknown pair"}', "application/json; charset=utf-8", "no-store")
                    return
                payload = dict(trader.snapshot(), overview=build_overview(traders))
                body = json.dumps(payload, allow_nan=False, separators=(",", ":")).encode("utf-8")
                self._send(HTTPStatus.OK, body, "application/json; charset=utf-8", "no-store")
            elif path == "/api/health":
                self._send(HTTPStatus.OK, b'{"ok":true}', "application/json; charset=utf-8", "no-store")
            elif path.startswith("/static/") and (target := _resolve_static(path)) is not None:
                self._send_file(target)
            else:
                self._send(HTTPStatus.NOT_FOUND, b"Not found", "text/plain; charset=utf-8", "no-store")

        def do_HEAD(self) -> None:  # noqa: N802 - stdlib naming
            self.do_GET()

    return DashboardHandler


def create_server(
    traders: Mapping[str, SnapshotSource], host: str = "127.0.0.1", port: int = 8765
) -> ThreadingHTTPServer:
    server = ThreadingHTTPServer((host, port), make_handler(traders))
    server.daemon_threads = True
    return server

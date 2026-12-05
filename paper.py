"""Live CoinDCX paper trading with a local web dashboard and optional order mirroring.

Usage:
    python paper.py                                   # BTC ETH SOL BNB XRP DOGE AVAX, 15m bars, dry-run FUTURES orders
    python paper.py --venue spot                      # mirror on spot instead (long only)
    python paper.py --timeframe 5m --orders off       # paper only, 5-minute bars
    python paper.py --orders live --order-usdt 10 --max-loss-usdt 10
Then open http://127.0.0.1:8765 (opened automatically unless --no-browser).

Order modes (mirroring the paper engine's trades):
    off      paper trading only
    dry-run  simulated market orders at the live price, logged to results/orders_<PAIR>.csv
    live     REAL CoinDCX market orders. Needs COINDCX_API_KEY / COINDCX_API_SECRET in the
             environment or .env, and a typed confirmation at startup.

Venues:
    futures  USDT-margined perpetuals, 1x isolated leverage, LONG and SHORT (default). Each
             order is --order-usdt, raised to the exchange minimum when that is larger
             (BTC needs 0.002 BTC because of its 60 USDT minimum) but never above
             --max-order-usdt. Funding payments (every 8h) are not tracked in the P&L.
    spot     long only; SHORT signals stay paper-only.

Entry filters: --chase-atr skips signals whose bar range exceeds k x ATR (default 2.0, 0 = off);
--pullback-atr enters with a limit k x ATR better than the signal close instead of at the
next open (default 0 = off).
"""
from __future__ import annotations

import argparse
import ipaddress
import logging
import re
import sys
import threading
import webbrowser
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config.markets import COINDCX, MarketConfig  # noqa: E402
from config.timeframes import TIMEFRAMES, get_timeframe  # noqa: E402
from dashboard.server import create_server  # noqa: E402
from execution.coindcx_client import (  # noqa: E402
    ENV_KEY,
    ENV_SECRET,
    CoinDCXClient,
    Credentials,
    MarketRules,
    fetch_futures_rules,
    fetch_market_rules,
)
from execution.order_manager import (  # noqa: E402
    FUTURES_LEVERAGE,
    HARD_MAX_ORDER_QUOTE,
    Broker,
    DryRunBroker,
    FuturesLiveBroker,
    LiveBroker,
    OrderManager,
    RiskGuard,
)
from live.paper_trader import PaperTrader  # noqa: E402

logger = logging.getLogger("paper")

DEFAULT_PAIRS = [
    "B-BTC_USDT", "B-ETH_USDT", "B-SOL_USDT", "B-BNB_USDT", "B-XRP_USDT", "B-DOGE_USDT", "B-AVAX_USDT",
]
PAIR_PATTERN = re.compile(r"^[A-Z]-[A-Z0-9]{2,15}_[A-Z0-9]{2,10}$")
FUTURES_ROUND_TRIP_COST = 0.0012  # 2 x 0.059% CoinDCX futures taker fee, rounded up


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="CoinDCX live paper trading + dashboard")
    p.add_argument("--pairs", nargs="+", default=DEFAULT_PAIRS, help="CoinDCX candle pairs, e.g. B-BTC_USDT B-ETH_USDT")
    p.add_argument("--capital", type=float, default=100_000.0, help="Total paper capital, split equally across pairs")
    p.add_argument("--host", default="127.0.0.1", help="Dashboard bind address (default: loopback only)")
    p.add_argument("--port", type=int, default=8765, help="Dashboard port")
    p.add_argument("--timeframe", default="15m", choices=sorted(TIMEFRAMES), help="Strategy bar interval (default 15m)")
    p.add_argument("--warmup-days", type=float, default=None, help="History used to warm up indicators (default per timeframe)")
    p.add_argument("--poll", type=float, default=5.0, help="Seconds between CoinDCX polls (per pair)")
    p.add_argument("--no-trailing", action="store_true", help="Disable the breakeven stop trail")
    p.add_argument("--trades-dir", default="results", help="Folder for per-pair paper trade and order CSV files")
    p.add_argument("--orders", default="dry-run", choices=["off", "dry-run", "live"], help="Order mirroring mode")
    p.add_argument("--venue", default="futures", choices=["futures", "spot"], help="futures = long+short at 1x (default); spot = long only")
    p.add_argument("--order-usdt", type=float, default=10.0, help="Target quote amount per order (per entry, per pair)")
    p.add_argument("--max-order-usdt", type=float, default=150.0, help="Ceiling when an exchange minimum forces a larger order")
    p.add_argument("--max-loss-usdt", type=float, default=10.0, help="Stop opening orders after this realized loss (all pairs)")
    p.add_argument("--chase-atr", type=float, default=COINDCX.max_signal_range_atr, help="Skip signals whose bar range exceeds k x ATR (0 = off)")
    p.add_argument("--pullback-atr", type=float, default=COINDCX.entry_pullback_atr, help="Limit entry k x ATR better than the signal close (0 = next open)")
    p.add_argument("--no-mr-trend-filter", action="store_true", help="Allow mean-reversion entries against the HTF trend")
    p.add_argument("--keep-positions-on-exit", action="store_true", help="Do not market-sell open order positions on shutdown")
    p.add_argument("--no-browser", action="store_true", help="Do not open the dashboard automatically")
    p.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    args = p.parse_args(argv)
    args.pairs = list(dict.fromkeys(pair.strip().upper() for pair in args.pairs))
    bad = [pair for pair in args.pairs if not PAIR_PATTERN.match(pair)]
    if bad:
        p.error(f"invalid pair(s) {bad}; expected CoinDCX candle pairs like B-BTC_USDT")
    if args.capital <= 0:
        p.error("--capital must be > 0")
    if not 1 <= args.port <= 65535:
        p.error("--port must be in 1..65535")
    if args.poll < 2:
        p.error("--poll must be >= 2 seconds (be polite to the public API)")
    if args.warmup_days is not None and args.warmup_days <= 0:
        p.error("--warmup-days must be > 0")
    if not 0 < args.order_usdt <= HARD_MAX_ORDER_QUOTE:
        p.error(f"--order-usdt must be in (0, {HARD_MAX_ORDER_QUOTE:g}]")
    if not args.order_usdt <= args.max_order_usdt <= HARD_MAX_ORDER_QUOTE:
        p.error(f"--max-order-usdt must be in [--order-usdt, {HARD_MAX_ORDER_QUOTE:g}]")
    if args.max_loss_usdt <= 0:
        p.error("--max-loss-usdt must be > 0")
    if args.chase_atr < 0 or args.pullback_atr < 0:
        p.error("--chase-atr and --pullback-atr must be >= 0")
    return args


def strategy_config(args: argparse.Namespace) -> MarketConfig:
    """COINDCX config with the CLI entry filters (and futures fees when trading futures)."""
    cost = FUTURES_ROUND_TRIP_COST if args.venue == "futures" else COINDCX.round_trip_cost
    return replace(
        COINDCX,
        round_trip_cost=cost,
        mr_trend_filter=not args.no_mr_trend_filter,
        max_signal_range_atr=args.chase_atr,
        entry_pullback_atr=args.pullback_atr,
    )


def _is_loopback(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _confirm_live(summary: str, client: CoinDCXClient) -> None:
    print(summary, flush=True)
    if not sys.stdin.isatty() or input("Type LIVE to continue: ").strip() != "LIVE":
        client.close()
        raise SystemExit("Live trading not confirmed; exiting.")


def _size_note(args: argparse.Namespace, rules: dict[str, MarketRules]) -> str:
    lines = []
    for pair, r in rules.items():
        lines.append(
            f"  {pair}: target {args.order_usdt:.2f} {r.quote_asset}; exchange minimum {r.min_notional:g} {r.quote_asset}, "
            f"qty step {r.qty_step:g} {r.base_asset} (raised to the minimum, max {args.max_order_usdt:.2f})"
        )
    return "\n".join(lines)


def _build_broker(args: argparse.Namespace, rules: dict[str, MarketRules]) -> tuple[Broker, CoinDCXClient | None]:
    """Dry-run broker, or a live broker after credential, balance and typed confirmation checks."""
    if args.orders == "dry-run":
        fee = FUTURES_ROUND_TRIP_COST / 2.0 if args.venue == "futures" else COINDCX.round_trip_cost / 2.0
        return DryRunBroker(fee_rate=fee), None
    creds = Credentials.from_env(ROOT / ".env")
    if creds is None:
        raise SystemExit(f"--orders live needs {ENV_KEY} and {ENV_SECRET} in the environment or .env")
    client = CoinDCXClient(creds)
    warning = "Backtests of this strategy are short and regime-specific; no edge is proven. Only risk money you can lose."
    if args.venue == "futures":
        try:
            wallet = client.futures_wallet()
        except Exception:
            client.close()
            raise
        if wallet is None:
            logger.warning("No USDT futures wallet found; transfer USDT to the CoinDCX futures wallet first")
        else:
            logger.info(
                "USDT futures wallet: balance %s, locked %s", wallet.get("balance"), wallet.get("locked_balance")
            )
        _confirm_live(
            "\n*** LIVE FUTURES TRADING ***\n"
            f"Real CoinDCX USDT-perpetual MARKET orders, {FUTURES_LEVERAGE}x isolated margin, LONG and SHORT,\n"
            f"on {', '.join(args.pairs)} ({args.timeframe} bars). Order sizes:\n{_size_note(args, rules)}\n"
            f"New entries stop after a {args.max_loss_usdt:.2f} realized loss. Funding fees are not tracked.\n"
            f"{warning}\n",
            client,
        )
        return FuturesLiveBroker(client), client
    try:
        balances = client.balances()
    except Exception:
        client.close()
        raise
    needed = args.order_usdt * len(args.pairs)
    for asset in sorted({r.quote_asset for r in rules.values()}):
        free = balances.get(asset, 0.0)
        logger.info("Free %s balance: %.4f (up to %.2f needed with every pair in a trade)", asset, free, needed)
        if free < args.order_usdt:
            client.close()
            raise SystemExit(f"Free {asset} balance {free:.4f} is below one order ({args.order_usdt:.2f})")
    _confirm_live(
        "\n*** LIVE SPOT TRADING ***\n"
        f"Real CoinDCX spot MARKET orders on {', '.join(args.pairs)} ({args.timeframe} bars, long only). Order sizes:\n"
        f"{_size_note(args, rules)}\nNew entries stop after a {args.max_loss_usdt:.2f} realized loss.\n{warning}\n",
        client,
    )
    return LiveBroker(client), client


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(level=args.log_level, format="%(asctime)s %(levelname)-7s %(name)s: %(message)s")
    if not _is_loopback(args.host):
        logger.warning("Dashboard bound to %s is reachable from other machines and has no authentication.", args.host)

    trades_dir = Path(args.trades_dir)
    if not trades_dir.is_absolute():
        trades_dir = ROOT / trades_dir
    timeframe = get_timeframe(args.timeframe)
    config = strategy_config(args)

    managers: dict[str, OrderManager] = {}
    client: CoinDCXClient | None = None
    if args.orders != "off":
        rules = fetch_futures_rules(args.pairs) if args.venue == "futures" else fetch_market_rules(args.pairs)
        broker, client = _build_broker(args, rules)
        guard = RiskGuard(args.max_loss_usdt)
        prefix = "futures_" if args.venue == "futures" else ""
        for pair in args.pairs:
            managers[pair] = OrderManager(
                pair=pair, broker=broker, rules=rules[pair], config=config, order_quote=args.order_usdt,
                guard=guard, orders_path=trades_dir / f"{prefix}orders_{pair}.csv",
                state_path=trades_dir / f"{prefix}live_state_{pair}.json",
                max_order_quote=args.max_order_usdt,
            )
        if isinstance(broker, FuturesLiveBroker):
            for pair, om in managers.items():
                existing = broker.prepare(om.rules)
                if existing:
                    om.block_entries(f"{pair} already has an open futures position ({existing:g}); close it on CoinDCX first")
                    logger.warning("%s has an existing futures position %g; new entries blocked", pair, existing)
                else:
                    logger.info("%s futures leverage set to %dx", pair, FUTURES_LEVERAGE)

    per_pair_capital = args.capital / len(args.pairs)
    traders: dict[str, PaperTrader] = {}
    for pair in args.pairs:
        trader = PaperTrader(
            pair=pair,
            config=config,
            initial_capital=per_pair_capital,
            use_trailing_stop=not args.no_trailing,
            warmup_days=args.warmup_days,
            poll_seconds=args.poll,
            trades_path=trades_dir / f"paper_trades_{pair}.csv",
            timeframe=timeframe,
            order_manager=managers.get(pair),
        )
        if pair in managers:
            managers[pair].set_event_sink(trader._event)
        traders[pair] = trader
    server = create_server(traders, args.host, args.port)
    url = f"http://{'127.0.0.1' if args.host in ('0.0.0.0', '::') else args.host}:{args.port}/"

    logger.info(
        "Paper trading %s on %s bars with %s each (total %s); orders: %s on %s; chase filter %s ATR; pullback %s ATR",
        ", ".join(args.pairs), timeframe.name, f"{per_pair_capital:,.2f}", f"{args.capital:,.2f}", args.orders,
        args.venue, f"{args.chase_atr:g}", f"{args.pullback_atr:g}",
    )
    for trader in traders.values():
        trader.start()
    server_thread = threading.Thread(target=server.serve_forever, name="dashboard", daemon=True)
    server_thread.start()
    logger.info("Dashboard: %s  (Ctrl+C to stop)", url)
    if not args.no_browser:
        webbrowser.open(url)

    try:
        while server_thread.is_alive():
            server_thread.join(0.5)  # short timeout keeps Ctrl+C responsive on Windows
    except KeyboardInterrupt:
        logger.info("Stopping...")
    finally:
        server.shutdown()
        server.server_close()
        for trader in traders.values():
            trader.stop(timeout=30.0)  # let an in-flight order finish before flattening
        if managers and not args.keep_positions_on_exit:
            for trader in traders.values():
                try:
                    trader.flatten_orders("shutdown")
                except Exception:
                    logger.exception("Failed to flatten %s; check it on CoinDCX", trader.pair)
        for pair, om in managers.items():
            if om.position is not None:
                logger.warning("%s order position still open: %g %s", pair, om.position.qty, om.rules.base_asset)
        if client is not None:
            client.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

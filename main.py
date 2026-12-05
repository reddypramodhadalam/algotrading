"""CLI runner for the 1-minute intraday regime engine.

Examples
--------
python main.py --market COINDCX --pair B-BTC_USDT --days 7
python main.py --market COINDCX --pair B-ETH_USDT --days 60 --timeframe 15m
python main.py --market NSE --csv path/to/nse_1m.csv
python main.py --market US --csv path/to/us_1m.csv
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from backtest.engine import format_report, run_backtest
from config.markets import MARKETS, get_market_config
from config.timeframes import TIMEFRAMES, apply_timeframe, get_timeframe
from data.coindcx_loader import fetch_coindcx_history, load_csv_ohlcv
from data.resample import resample_closed
from strategies.regime_engine import build_signal_frame

ROOT = Path(__file__).resolve().parent


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Intraday regime engine backtester")
    parser.add_argument("--market", required=True, type=str.upper, choices=sorted(MARKETS))
    parser.add_argument("--timeframe", default="1m", type=str.lower, choices=list(TIMEFRAMES),
                        help="Strategy bar interval built from 1m candles (HTF filter follows automatically)")
    parser.add_argument("--pair", default="B-BTC_USDT", help="CoinDCX pair (COINDCX only)")
    parser.add_argument("--days", type=float, default=7.0, help="Days of CoinDCX history to fetch")
    parser.add_argument("--csv", default=None, help="1-minute OHLCV CSV (required for NSE/US)")
    parser.add_argument("--capital", type=float, default=100_000.0, help="Initial capital")
    parser.add_argument("--no-trailing", action="store_true", help="Disable breakeven trailing stop")
    parser.add_argument("--pattern-window", type=int, default=35, help="Chart-pattern lookback bars")
    parser.add_argument("--output", default="results/trades.csv", help="Trade log path")
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(level=args.log_level, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    timeframe = get_timeframe(args.timeframe)
    config = apply_timeframe(get_market_config(args.market), timeframe)

    if args.csv:
        raw = load_csv_ohlcv(args.csv, config)
        source = args.csv
    elif config.name == "COINDCX":
        if args.days <= 0:
            parser.error("--days must be > 0")
        raw = fetch_coindcx_history(pair=args.pair, days=args.days)
        source = f"CoinDCX {args.pair} ({args.days:g} days)"
    else:
        parser.error(f"--csv is required for market {config.name}")

    print(f"Loaded {len(raw):,} 1m bars from {source}: {raw.index[0]} -> {raw.index[-1]}")
    bars = resample_closed(raw, timeframe.minutes)
    print(f"Strategy timeframe {timeframe.name} (HTF {timeframe.htf_label}): {len(bars):,} bars")
    frame = build_signal_frame(bars, config, pattern_window=args.pattern_window)
    n_long = int((frame["signal"] == 1).sum())
    n_short = int((frame["signal"] == -1).sum())
    print(f"Session bars: {len(frame):,} | signals: {n_long} long, {n_short} short")

    output = Path(args.output)
    if not output.is_absolute():
        output = ROOT / output
    result = run_backtest(
        frame,
        config,
        initial_capital=args.capital,
        use_trailing_stop=not args.no_trailing,
        results_path=output,
    )
    print(format_report(result.metrics))
    return 0


if __name__ == "__main__":
    sys.exit(main())

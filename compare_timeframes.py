"""Compare strategy timeframes (1m / 5m / 15m) on the same CoinDCX history.

Usage:
    python compare_timeframes.py --days 60
    python compare_timeframes.py --pairs B-BTC_USDT --days 90 --costs 0.10 0.20

Each pair's 1m history is downloaded once, aggregated into every timeframe and backtested
at every round-trip cost. The first/second-half columns show whether a result is stable
or driven by one lucky stretch. A summary CSV is written to results/.
"""
from __future__ import annotations

import argparse
import logging
import sys
from dataclasses import replace
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backtest.engine import run_backtest  # noqa: E402
from config.markets import COINDCX  # noqa: E402
from config.timeframes import TIMEFRAMES, apply_timeframe  # noqa: E402
from data.coindcx_loader import fetch_coindcx_history  # noqa: E402
from data.resample import resample_closed  # noqa: E402
from strategies.regime_engine import build_signal_frame  # noqa: E402

DEFAULT_PAIRS = ["B-BTC_USDT", "B-ETH_USDT", "B-SOL_USDT"]


def _half_returns(trades: pd.DataFrame, split: pd.Timestamp) -> tuple[float, float]:
    """Compounded net return (%) of trades entered before / from ``split``."""
    if trades.empty:
        return 0.0, 0.0
    entry = pd.to_datetime(trades["entry_time"], utc=True)
    growth = 1.0 + trades["net_return_pct"] / 100.0
    first = (growth[entry < split].prod() - 1.0) * 100.0
    second = (growth[entry >= split].prod() - 1.0) * 100.0
    return float(first), float(second)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Backtest the regime engine on several timeframes")
    p.add_argument("--pairs", nargs="+", default=DEFAULT_PAIRS)
    p.add_argument("--days", type=float, default=60.0)
    p.add_argument("--timeframes", nargs="+", default=list(TIMEFRAMES), choices=list(TIMEFRAMES))
    p.add_argument("--costs", nargs="+", type=float, default=[0.10, 0.20], help="Round-trip cost in percent")
    p.add_argument("--output", default="results/timeframe_comparison.csv")
    args = p.parse_args(argv)
    if args.days <= 0:
        p.error("--days must be > 0")
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")

    rows: list[dict[str, object]] = []
    for pair in args.pairs:
        print(f"Downloading {args.days:g} days of {pair} 1m candles...", flush=True)
        raw = fetch_coindcx_history(pair, days=args.days)
        split = raw.index[0] + (raw.index[-1] - raw.index[0]) / 2
        for tf_name in args.timeframes:
            tf = TIMEFRAMES[tf_name]
            bars = resample_closed(raw, tf.minutes)
            base_cfg = apply_timeframe(COINDCX, tf)
            frame = build_signal_frame(bars, base_cfg)
            for cost_pct in args.costs:
                cfg = replace(base_cfg, round_trip_cost=cost_pct / 100.0)
                m = run_backtest(frame, cfg, results_path=None)
                h1, h2 = _half_returns(m.trades, split)
                met = m.metrics
                rows.append({
                    "pair": pair, "timeframe": tf_name, "cost_pct": cost_pct,
                    "trades": met["total_trades"], "win_rate_pct": met["win_rate_pct"],
                    "profit_factor": met["profit_factor"], "avg_trade_pct": met["avg_trade_net_pct"],
                    "net_return_pct": met["net_return_pct"], "max_dd_pct": met["max_drawdown_pct"],
                    "sharpe": met["sharpe_ratio"], "first_half_pct": h1, "second_half_pct": h2,
                })
            print(f"  {pair} {tf_name}: {len(bars):,} bars done", flush=True)

    table = pd.DataFrame(rows)
    out = Path(args.output)
    if not out.is_absolute():
        out = ROOT / out
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False)

    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 20)
    print()
    print(table.to_string(index=False, float_format=lambda v: f"{v:,.2f}"))
    print()
    totals = (
        table.groupby(["timeframe", "cost_pct"], sort=False)
        .agg(trades=("trades", "sum"), avg_net_return_pct=("net_return_pct", "mean"),
             avg_profit_factor=("profit_factor", "mean"), worst_dd_pct=("max_dd_pct", "min"))
        .reset_index()
    )
    print("Average across pairs:")
    print(totals.to_string(index=False, float_format=lambda v: f"{v:,.2f}"))
    print(f"\nSaved {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

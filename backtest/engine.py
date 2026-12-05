"""Event-accurate bar-by-bar backtester for 1-minute signal frames.

Execution model
---------------
* A signal on bar ``i`` (evaluated at its close) is filled at the OPEN of bar ``i + 1``.
  With ``config.entry_pullback_atr = k > 0`` it is instead a limit order valid for bar
  ``i + 1`` only, at ``close_i - direction * k * ATR_i``: filled at the open if the bar
  opens through the limit, at the limit if the bar trades through it, otherwise the
  signal expires unfilled. On an intra-bar limit fill the order of the bar's high/low is
  unknown, so only the stop is checked on that bar (no target, no breakeven move).
* Stop-loss / take-profit distances are ``atr_sl_mult`` / ``atr_tp_mult`` x ATR14 of the
  signal bar, anchored to the actual fill price.
* Each bar's ``high``/``low`` is checked against the live stop and target, including the
  entry bar. If both are touched in the same bar the stop-loss is assumed to fill first.
  Gaps through a level fill at the bar open (worse for stops, better for limit targets).
* Optional breakeven trail: once price trades ``breakeven_trigger_atr`` x ATR in profit,
  the stop moves to the entry price, effective from the next bar.
* ``config.round_trip_cost`` is deducted from every completed trade's return.
* If ``config.force_eod_close`` is True, positions are squared off at the open of the first
  bar at or after ``session_end - eod_buffer_minutes`` (or at the close of the session's
  last available bar), and no entry is taken at/after that time or across sessions.
* One position at a time; signals while in a position are ignored. Position notional is
  100 % of realized equity at entry (1x, compounding).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from config.markets import MarketConfig

TRADE_COLUMNS = [
    "trade_id", "direction", "regime", "signal_time", "entry_time", "entry_price",
    "exit_time", "exit_price", "exit_reason", "atr_at_signal", "initial_stop_loss",
    "final_stop_loss", "take_profit", "breakeven_activated", "bars_held", "notional",
    "gross_return_pct", "cost_pct", "net_return_pct", "pnl", "equity_after",
]
REQUIRED_COLUMNS = ["open", "high", "low", "close", "signal", "atr14", "regime"]


REGIME_NAMES = {1: "TREND", 2: "MEAN_REVERSION"}


def entry_limit_price(direction: int, signal_close: float, atr: float, pullback_atr: float) -> float:
    """Pullback limit price for a signal: ``pullback_atr`` ATRs better than the signal close."""
    if not (math.isfinite(signal_close) and math.isfinite(atr) and atr > 0):
        return math.nan
    return signal_close - direction * pullback_atr * atr


@dataclass
class OpenPosition:
    direction: int
    regime: int
    signal_time: pd.Timestamp
    entry_time: pd.Timestamp
    entry_bar_no: int
    entry_price: float
    atr: float
    stop: float
    initial_stop: float
    take_profit: float
    notional: float
    breakeven: bool = False

    def unrealized_return(self, price: float) -> float:
        return self.direction * (price - self.entry_price) / self.entry_price


@dataclass
class BacktestResult:
    trades: pd.DataFrame
    equity_curve: pd.Series
    metrics: dict[str, object] = field(default_factory=dict)


class ExecutionEngine:
    """Incremental execution model shared by the backtester and the live paper trader.

    Call :meth:`on_bar` once per completed bar, in chronological order, passing the
    previous bar's signal/ATR/regime. All fills follow the rules in the module docstring.
    """

    def __init__(self, config: MarketConfig, initial_capital: float = 100_000.0, use_trailing_stop: bool = True):
        if initial_capital <= 0:
            raise ValueError("initial_capital must be > 0")
        self.config = config
        self.initial_capital = float(initial_capital)
        self.use_trailing_stop = use_trailing_stop
        self.equity = float(initial_capital)
        self.position: OpenPosition | None = None
        self.records: list[dict[str, object]] = []
        self.missed_entries = 0
        self._bar_no = -1

    def _close(self, ts: pd.Timestamp, price: float, reason: str) -> dict[str, object]:
        pos = self.position
        assert pos is not None
        cost = self.config.round_trip_cost
        gross = pos.unrealized_return(price)
        net = gross - cost
        pnl = pos.notional * net
        self.equity += pnl
        record: dict[str, object] = {
            "trade_id": len(self.records) + 1,
            "direction": "LONG" if pos.direction == 1 else "SHORT",
            "regime": REGIME_NAMES.get(pos.regime, "NONE"),
            "signal_time": pos.signal_time,
            "entry_time": pos.entry_time,
            "entry_price": pos.entry_price,
            "exit_time": ts,
            "exit_price": price,
            "exit_reason": reason,
            "atr_at_signal": pos.atr,
            "initial_stop_loss": pos.initial_stop,
            "final_stop_loss": pos.stop,
            "take_profit": pos.take_profit,
            "breakeven_activated": pos.breakeven,
            "bars_held": self._bar_no - pos.entry_bar_no + 1,
            "notional": pos.notional,
            "gross_return_pct": gross * 100.0,
            "cost_pct": cost * 100.0,
            "net_return_pct": net * 100.0,
            "pnl": pnl,
            "equity_after": self.equity,
        }
        self.records.append(record)
        self.position = None
        return record

    def on_bar(
        self,
        ts: pd.Timestamp,
        o: float,
        h: float,
        lo: float,
        c: float,
        prev_ts: pd.Timestamp | None = None,
        prev_signal: int = 0,
        prev_atr: float = math.nan,
        prev_regime: int = 0,
        session_last: bool = False,
        data_end: bool = False,
        prev_close: float = math.nan,
    ) -> list[dict[str, object]]:
        """Process one completed bar; returns the trades closed on it."""
        cfg = self.config
        self._bar_no += 1
        local = ts.tz_convert(cfg.tz)
        mod = local.hour * 60 + local.minute
        eod = cfg.force_eod_close
        closed: list[dict[str, object]] = []

        # (a) Forced square-off at the open of the square-off bar.
        if self.position is not None and eod and mod >= cfg.squareoff_min:
            closed.append(self._close(ts, o, "eod_squareoff"))

        # (b) Entry from the previous bar's signal: market at this bar's open, or a
        #     one-bar pullback limit order.
        intrabar_fill = False
        if self.position is None and prev_ts is not None and prev_signal != 0:
            allowed = bool(np.isfinite(prev_atr) and prev_atr > 0)
            if eod:
                same_day = prev_ts.tz_convert(cfg.tz).date() == local.date()
                allowed = allowed and same_day and mod < cfg.squareoff_min
            d = 1 if prev_signal > 0 else -1
            fill: float | None = o if allowed else None
            if allowed and cfg.entry_pullback_atr > 0:
                limit = entry_limit_price(d, prev_close, prev_atr, cfg.entry_pullback_atr)
                fill = None
                if math.isfinite(limit):
                    if d * (o - limit) <= 0:
                        fill = o
                    elif (d == 1 and lo <= limit) or (d == -1 and h >= limit):
                        fill, intrabar_fill = limit, True
                if fill is None:
                    self.missed_entries += 1
            if fill is not None:
                stop = fill - d * cfg.atr_sl_mult * prev_atr
                self.position = OpenPosition(
                    direction=d, regime=int(prev_regime), signal_time=prev_ts, entry_time=ts,
                    entry_bar_no=self._bar_no, entry_price=fill, atr=float(prev_atr), stop=stop,
                    initial_stop=stop, take_profit=fill + d * cfg.atr_tp_mult * prev_atr, notional=self.equity,
                )

        # (c) Intra-bar stop / target (stop first when both are touched).
        pos = self.position
        if pos is not None:
            stop_reason = "breakeven_stop" if pos.breakeven else "stop_loss"
            if pos.direction == 1:
                if lo <= pos.stop:
                    closed.append(self._close(ts, min(o, pos.stop), stop_reason))
                elif h >= pos.take_profit and not intrabar_fill:
                    closed.append(self._close(ts, max(o, pos.take_profit), "take_profit"))
            else:
                if h >= pos.stop:
                    closed.append(self._close(ts, max(o, pos.stop), stop_reason))
                elif lo <= pos.take_profit and not intrabar_fill:
                    closed.append(self._close(ts, min(o, pos.take_profit), "take_profit"))

        # (d) Breakeven trail, effective from the next bar.
        pos = self.position
        if pos is not None and self.use_trailing_stop and not pos.breakeven and not intrabar_fill:
            trigger = pos.entry_price + pos.direction * cfg.breakeven_trigger_atr * pos.atr
            if pos.direction == 1 and h >= trigger:
                pos.stop = max(pos.stop, pos.entry_price)
                pos.breakeven = True
            elif pos.direction == -1 and lo <= trigger:
                pos.stop = min(pos.stop, pos.entry_price)
                pos.breakeven = True

        # (e) Session end / end of data.
        if self.position is not None:
            if data_end:
                closed.append(self._close(ts, c, "end_of_data"))
            elif eod and session_last:
                closed.append(self._close(ts, c, "session_end"))
        return closed

    @property
    def bar_count(self) -> int:
        """Number of bars processed so far."""
        return self._bar_no + 1

    def mark_to_market(self, price: float) -> float:
        if self.position is None:
            return self.equity
        return self.equity * (1.0 + self.position.unrealized_return(price))

    def trades_frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.records, columns=TRADE_COLUMNS)


def run_backtest(
    df: pd.DataFrame,
    config: MarketConfig,
    initial_capital: float = 100_000.0,
    use_trailing_stop: bool = True,
    results_path: str | Path | None = "results/trades.csv",
) -> BacktestResult:
    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"run_backtest requires columns {missing}; run build_signal_frame first")
    if df.empty:
        raise ValueError("Cannot backtest an empty frame")

    engine = ExecutionEngine(config, initial_capital, use_trailing_stop)
    idx = pd.DatetimeIndex(df.index).tz_convert(config.tz)
    o = df["open"].to_numpy(dtype="float64")
    h = df["high"].to_numpy(dtype="float64")
    lo = df["low"].to_numpy(dtype="float64")
    c = df["close"].to_numpy(dtype="float64")
    sig = df["signal"].to_numpy(dtype=np.int64)
    atr = df["atr14"].to_numpy(dtype="float64")
    regime = df["regime"].to_numpy(dtype=np.int64)
    day = idx.tz_localize(None).normalize().to_numpy()
    n = len(df)

    last_of_session = np.zeros(n, dtype=bool)
    last_of_session[-1] = True
    last_of_session[:-1] = day[1:] != day[:-1]

    equity_curve = np.empty(n)
    for i in range(n):
        has_prev = i > 0
        engine.on_bar(
            idx[i], o[i], h[i], lo[i], c[i],
            prev_ts=idx[i - 1] if has_prev else None,
            prev_signal=int(sig[i - 1]) if has_prev else 0,
            prev_atr=float(atr[i - 1]) if has_prev else math.nan,
            prev_regime=int(regime[i - 1]) if has_prev else 0,
            session_last=bool(last_of_session[i]),
            data_end=i == n - 1,
            prev_close=float(c[i - 1]) if has_prev else math.nan,
        )
        equity_curve[i] = engine.mark_to_market(c[i])

    trades = engine.trades_frame()
    curve = pd.Series(equity_curve, index=idx, name="equity")
    metrics = compute_metrics(trades, curve, initial_capital, config)
    metrics["missed_entries"] = engine.missed_entries

    if results_path is not None:
        out_path = Path(results_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        trades.to_csv(out_path, index=False)
        metrics["trades_csv"] = str(out_path)
    return BacktestResult(trades=trades, equity_curve=curve, metrics=metrics)


def _profit_factor(pnl: pd.Series) -> float:
    gross_profit = float(pnl[pnl > 0].sum())
    gross_loss = float(-pnl[pnl < 0].sum())
    if gross_loss > 0:
        return gross_profit / gross_loss
    return math.inf if gross_profit > 0 else math.nan


def _side_stats(trades: pd.DataFrame) -> dict[str, float]:
    count = len(trades)
    if count == 0:
        return {"trades": 0, "win_rate_pct": math.nan, "net_pnl": 0.0, "avg_net_return_pct": math.nan}
    return {
        "trades": count,
        "win_rate_pct": float((trades["pnl"] > 0).mean() * 100.0),
        "net_pnl": float(trades["pnl"].sum()),
        "avg_net_return_pct": float(trades["net_return_pct"].mean()),
    }


def compute_metrics(
    trades: pd.DataFrame, equity_curve: pd.Series, initial_capital: float, config: MarketConfig
) -> dict[str, object]:
    total = len(trades)
    final_equity = float(trades["equity_after"].iloc[-1]) if total else float(initial_capital)

    curve = equity_curve.to_numpy(dtype="float64")
    with_start = np.concatenate([[initial_capital], curve])
    running_peak = np.maximum.accumulate(with_start)
    max_dd_pct = float(((with_start / running_peak) - 1.0).min() * 100.0)

    local_day = equity_curve.index.tz_convert(config.tz).tz_localize(None).normalize()
    daily_close = equity_curve.groupby(local_day).last()
    daily_series = pd.concat([pd.Series([initial_capital]), pd.Series(daily_close.to_numpy())], ignore_index=True)
    daily_returns = daily_series.pct_change().dropna()
    std = float(daily_returns.std(ddof=1)) if len(daily_returns) >= 2 else math.nan
    sharpe = (
        float(daily_returns.mean() / std * math.sqrt(config.periods_per_year))
        if np.isfinite(std) and std > 0
        else math.nan
    )

    longs = trades[trades["direction"] == "LONG"] if total else trades
    shorts = trades[trades["direction"] == "SHORT"] if total else trades
    return {
        "market": config.name,
        "bars": int(len(equity_curve)),
        "start": str(equity_curve.index[0]),
        "end": str(equity_curve.index[-1]),
        "trading_days": int(len(daily_close)),
        "initial_capital": float(initial_capital),
        "final_equity": final_equity,
        "total_trades": total,
        "long": _side_stats(longs),
        "short": _side_stats(shorts),
        "win_rate_pct": float((trades["pnl"] > 0).mean() * 100.0) if total else math.nan,
        "profit_factor": _profit_factor(trades["pnl"]) if total else math.nan,
        "avg_trade_net_pct": float(trades["net_return_pct"].mean()) if total else math.nan,
        "net_return_pct": (final_equity / initial_capital - 1.0) * 100.0,
        "max_drawdown_pct": max_dd_pct,
        "sharpe_ratio": sharpe,
        "periods_per_year": config.periods_per_year,
        "round_trip_cost_pct": config.round_trip_cost * 100.0,
        "exit_reasons": trades["exit_reason"].value_counts().to_dict() if total else {},
    }


def _fmt(value: object, suffix: str = "", digits: int = 2) -> str:
    if isinstance(value, (int, np.integer)):
        return f"{value}{suffix}"
    if isinstance(value, (float, np.floating)):
        if math.isnan(value):
            return "n/a"
        if math.isinf(value):
            return "inf"
        return f"{value:,.{digits}f}{suffix}"
    return str(value)


def format_report(metrics: dict[str, object]) -> str:
    long_s = metrics["long"]
    short_s = metrics["short"]
    assert isinstance(long_s, dict) and isinstance(short_s, dict)
    lines = [
        "=" * 64,
        f" BACKTEST REPORT  |  {metrics['market']}",
        "=" * 64,
        f" Period            : {metrics['start']}  ->  {metrics['end']}",
        f" Bars / Days       : {metrics['bars']} / {metrics['trading_days']}",
        f" Initial -> Final  : {_fmt(metrics['initial_capital'])} -> {_fmt(metrics['final_equity'])}",
        f" Round-trip cost   : {_fmt(metrics['round_trip_cost_pct'], '%', 3)}",
        "-" * 64,
        f" Total Trades      : {metrics['total_trades']}",
        f"   Long            : {long_s['trades']}  (win {_fmt(long_s['win_rate_pct'], '%')}, "
        f"PnL {_fmt(long_s['net_pnl'])}, avg {_fmt(long_s['avg_net_return_pct'], '%', 3)})",
        f"   Short           : {short_s['trades']}  (win {_fmt(short_s['win_rate_pct'], '%')}, "
        f"PnL {_fmt(short_s['net_pnl'])}, avg {_fmt(short_s['avg_net_return_pct'], '%', 3)})",
        f" Win Rate          : {_fmt(metrics['win_rate_pct'], '%')}",
        f" Profit Factor     : {_fmt(metrics['profit_factor'])}",
        f" Avg Trade (net)   : {_fmt(metrics['avg_trade_net_pct'], '%', 3)}",
        f" Net Return        : {_fmt(metrics['net_return_pct'], '%')}",
        f" Max Drawdown      : {_fmt(metrics['max_drawdown_pct'], '%')}",
        f" Sharpe Ratio      : {_fmt(metrics['sharpe_ratio'])}  (daily returns, x sqrt({metrics['periods_per_year']}))",
        f" Exit Reasons      : {metrics['exit_reasons']}",
    ]
    if "trades_csv" in metrics:
        lines.append(f" Trade log         : {metrics['trades_csv']}")
    lines.append("=" * 64)
    return "\n".join(lines)

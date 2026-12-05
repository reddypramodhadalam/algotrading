"""Strategy audit on cached CoinDCX 15m history (research only; never places orders).

Usage:
    python strategy_audit.py --days 730 --sims 40

Sections
--------
1. Baseline backtests per coin at the configured and a realistic futures cost, split
   into first/second half of the period.
2. Condition funnel: how many bars pass each entry condition and which one is binding.
3. Signal event study: forward returns (in ATR and %) after de-clustered signals versus
   the unconditional drift, by side and breakout trigger, plus "drop-one-filter" variants.
4. Lateness: pre-signal run-up vs forward return.
5. Trade exits: MFE/MAE, breakeven on/off and a stop/target grid.
6. Random-entry baseline using the same exits.
7. Pre-registered alternative entries, judged on the second half (out-of-sample).

Forward returns below are OUTCOME LABELS computed after the fact for evaluation; no
signal uses them. Results are written to results/audit/.
"""
from __future__ import annotations

import argparse
import logging
import math
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backtest.engine import run_backtest  # noqa: E402
from config.markets import COINDCX, MarketConfig  # noqa: E402
from config.timeframes import TIMEFRAMES, apply_timeframe  # noqa: E402
from data.history_store import load_history  # noqa: E402
from data.resample import resample_closed  # noqa: E402
from strategies.regime_engine import (  # noqa: E402
    MR_RSI_LONG,
    MR_RSI_SHORT,
    RANGE_ADX,
    SQUEEZE_LOOKBACK,
    TREND_ADX,
    TREND_RSI_LONG,
    TREND_RSI_SHORT,
    VOLUME_SURGE_MULT,
    build_signal_frame,
)

PAIRS = ["B-BTC_USDT", "B-ETH_USDT", "B-SOL_USDT", "B-BNB_USDT", "B-XRP_USDT", "B-DOGE_USDT", "B-AVAX_USDT"]
HORIZONS = (1, 4, 16, 32, 64)
MFE_BARS = 32
GAP = pd.Timedelta(hours=1)
MIN_SEGMENT_DAYS = 20
WARMUP_BARS = 7 * 96
CLUSTER_BARS = 4
REALISTIC_COST = 0.0015
OUT_DIR = ROOT / "results" / "audit"


# --------------------------------------------------------------------------- data
def contiguous_segments(bars: pd.DataFrame) -> list[pd.DataFrame]:
    seg_id = (bars.index.to_series().diff() > GAP).cumsum().to_numpy()
    out = []
    for _, seg in bars.groupby(seg_id):
        if seg.index[-1] - seg.index[0] >= pd.Timedelta(days=MIN_SEGMENT_DAYS):
            out.append(seg)
    return out


def build_frames(
    pairs: list[str], days: float, cfg: MarketConfig, minutes: int = 15, warmup: int = WARMUP_BARS, verbose: bool = True,
) -> dict[str, list[pd.DataFrame]]:
    start = pd.Timestamp.now(tz="UTC").floor("D") - pd.Timedelta(days=days)
    frames: dict[str, list[pd.DataFrame]] = {}
    for pair in pairs:
        bars = load_history(pair, start, interval="15m")
        segs = []
        for seg in contiguous_segments(bars):
            if minutes != 15:
                seg = resample_closed(seg, minutes)
            if len(seg) <= warmup + 50:
                continue
            f = build_signal_frame(seg, cfg)
            f["signal"] = f["signal"].to_numpy().copy()
            f.iloc[:warmup, f.columns.get_loc("signal")] = 0
            f["pair"] = pair
            f["valid"] = np.arange(len(f)) >= warmup
            segs.append(f)
        frames[pair] = segs
        if verbose:
            print(f"  {pair}: {sum(len(s) for s in segs):,} bars in {len(segs)} segment(s)", flush=True)
    return frames


# --------------------------------------------------------------------------- conditions
def crossed_above(close: pd.Series, level: pd.Series) -> pd.Series:
    return (close > level) & (close.shift(1) <= level)


def crossed_below(close: pd.Series, level: pd.Series) -> pd.Series:
    return (close < level) & (close.shift(1) >= level)


def entry_conditions(f: pd.DataFrame, cfg: MarketConfig) -> dict[str, dict[str, pd.Series]]:
    """Every condition of the live engine, kept separate so each can be inspected."""
    c, o = f["close"], f["open"]
    squeeze_recent = (
        f["bb_squeeze"].astype("float64").shift(1).rolling(SQUEEZE_LOOKBACK, min_periods=SQUEEZE_LOOKBACK).max() == 1.0
    )
    range_ok = (f["atr14"] > 0) & ((f["high"] - f["low"]) <= cfg.max_signal_range_atr * f["atr14"])
    vol = f["volume"] > VOLUME_SURGE_MULT * f["vol_ma20"]
    up_trig = {
        "squeeze": squeeze_recent & (c > f["bb_upper"]),
        "triangle": f["ascending_triangle"] & crossed_above(c, f["asc_tri_resistance"]),
        "double": f["double_bottom"] & crossed_above(c, f["dbl_bottom_neckline"]),
        "flag": f["bull_flag"] & crossed_above(c, f["flag_breakout_level"]),
    }
    dn_trig = {
        "squeeze": squeeze_recent & (c < f["bb_lower"]),
        "triangle": f["descending_triangle"] & crossed_below(c, f["desc_tri_support"]),
        "double": f["double_top"] & crossed_below(c, f["dbl_top_neckline"]),
        "flag": f["bear_flag"] & crossed_below(c, f["flag_breakout_level"]),
    }
    any_up = up_trig["squeeze"] | up_trig["triangle"] | up_trig["double"] | up_trig["flag"]
    any_dn = dn_trig["squeeze"] | dn_trig["triangle"] | dn_trig["double"] | dn_trig["flag"]
    trend_long = {
        "ADX>25": f["adx14"] > TREND_ADX,
        "1h trend up": f["htf_close"] > f["htf_ema50"],
        "close>VWAP": c > f["vwap"],
        "EMA20>EMA50": f["ema20"] > f["ema50"],
        "RSI>60": f["rsi14"] > TREND_RSI_LONG,
        "volume>1.5x": vol,
        "breakout trigger": any_up,
        "bar range<=2ATR": range_ok,
    }
    trend_short = {
        "ADX>25": f["adx14"] > TREND_ADX,
        "1h trend down": f["htf_close"] < f["htf_ema50"],
        "close<VWAP": c < f["vwap"],
        "EMA20<EMA50": f["ema20"] < f["ema50"],
        "RSI<40": f["rsi14"] < TREND_RSI_SHORT,
        "volume>1.5x": vol,
        "breakout trigger": any_dn,
        "bar range<=2ATR": range_ok,
    }
    mr_long = {
        "ADX<20": f["adx14"] < RANGE_ADX,
        "close<BB lower": c < f["bb_lower"],
        "RSI<30": f["rsi14"] < MR_RSI_LONG,
        "close>VWAP-1sd": c > f["vwap_std1_lower"],
        "bullish candle": f["bullish_engulfing"] | f["hammer"] | (c > o),
        "1h trend up": f["htf_close"] > f["htf_ema50"],
        "bar range<=2ATR": range_ok,
    }
    mr_short = {
        "ADX<20": f["adx14"] < RANGE_ADX,
        "close>BB upper": c > f["bb_upper"],
        "RSI>70": f["rsi14"] > MR_RSI_SHORT,
        "close<VWAP+1sd": c < f["vwap_std1_upper"],
        "bearish candle": f["bearish_engulfing"] | f["shooting_star"] | (c < o),
        "1h trend down": f["htf_close"] < f["htf_ema50"],
        "bar range<=2ATR": range_ok,
    }
    return {
        "trend_long": trend_long, "trend_short": trend_short, "mr_long": mr_long, "mr_short": mr_short,
        "up_trig": up_trig, "dn_trig": dn_trig,
    }


def all_of(conds: dict[str, pd.Series], skip: str | None = None) -> pd.Series:
    out = None
    for name, s in conds.items():
        if name == skip:
            continue
        out = s.fillna(False) if out is None else out & s.fillna(False)
    assert out is not None
    return out


# --------------------------------------------------------------------------- event study
def declustered(mask: np.ndarray) -> np.ndarray:
    """Positions where ``mask`` is True and was False for the previous CLUSTER_BARS bars."""
    pos = np.flatnonzero(mask)
    if len(pos) == 0:
        return pos
    keep = np.ones(len(pos), dtype=bool)
    keep[1:] = np.diff(pos) > CLUSTER_BARS
    return pos[keep]


def event_rows(f: pd.DataFrame, positions: np.ndarray, direction: int | np.ndarray, label: str) -> pd.DataFrame:
    o = f["open"].to_numpy()
    c = f["close"].to_numpy()
    h = f["high"].to_numpy()
    lo = f["low"].to_numpy()
    atr = f["atr14"].to_numpy()
    ema20 = f["ema20"].to_numpy()
    n = len(f)
    dirs = np.broadcast_to(np.asarray(direction), positions.shape) if np.ndim(direction) == 0 else np.asarray(direction)
    valid = (positions + 1 < n) & (positions >= 8) & np.isfinite(atr[positions]) & (atr[positions] > 0)
    positions, dirs = positions[valid], dirs[valid]
    if len(positions) == 0:
        return pd.DataFrame()
    entry = o[positions + 1]
    a = atr[positions]
    rows = {
        "pair": f["pair"].iloc[0],
        "label": label,
        "time": f.index[positions],
        "dir": dirs,
        "atr_pct": a / entry * 100.0,
        "runup8_atr": dirs * (c[positions] - c[positions - 8]) / a,
        "ext_ema20_atr": dirs * (c[positions] - ema20[positions]) / a,
        "gap_atr": dirs * (entry - c[positions]) / a,
    }
    for hzn in HORIZONS:
        j = positions + hzn
        ok = j < n
        r = np.full(len(positions), np.nan)
        r[ok] = dirs[ok] * (c[j[ok]] - entry[ok]) / a[ok]
        rows[f"r{hzn}_atr"] = r
    mfe = np.full(len(positions), np.nan)
    mae = np.full(len(positions), np.nan)
    for k, (p, d) in enumerate(zip(positions, dirs)):
        end = p + 1 + MFE_BARS
        if end > n:
            continue
        hh, ll = h[p + 1:end].max(), lo[p + 1:end].min()
        mfe[k] = (hh - entry[k]) / a[k] if d == 1 else (entry[k] - ll) / a[k]
        mae[k] = (entry[k] - ll) / a[k] if d == 1 else (hh - entry[k]) / a[k]
    rows["mfe32_atr"] = mfe
    rows["mae32_atr"] = mae
    return pd.DataFrame(rows)


def baseline_drift(frames: dict[str, list[pd.DataFrame]], hzn: int = 16) -> dict[int, float]:
    """Unconditional mean forward return (ATR units) of a long and a short on every bar."""
    vals = []
    for segs in frames.values():
        for f in segs:
            o, c, a = f["open"].to_numpy(), f["close"].to_numpy(), f["atr14"].to_numpy()
            n = len(f)
            i = np.arange(WARMUP_BARS, n - hzn)
            ok = np.isfinite(a[i]) & (a[i] > 0)
            vals.append((c[i + hzn][ok] - o[i + 1][ok]) / a[i][ok])
    m = float(np.concatenate(vals).mean())
    return {1: m, -1: -m}


def summarize_events(ev: pd.DataFrame, cost: float, by: list[str]) -> pd.DataFrame:
    def agg(g: pd.DataFrame) -> pd.Series:
        r16 = g["r16_atr"].dropna()
        pct16 = (g["r16_atr"] * g["atr_pct"]).dropna()
        return pd.Series({
            "events": len(g),
            "r4_atr": g["r4_atr"].mean(),
            "r16_atr": r16.mean(),
            "t_r16": r16.mean() / (r16.std(ddof=1) / math.sqrt(len(r16))) if len(r16) > 2 and r16.std() > 0 else np.nan,
            "r64_atr": g["r64_atr"].mean(),
            "hit16_pct": (r16 > 0).mean() * 100.0,
            "r16_net_pct": pct16.mean() - cost * 100.0,
            "mfe32_atr": g["mfe32_atr"].mean(),
            "mae32_atr": g["mae32_atr"].mean(),
            "runup8_atr": g["runup8_atr"].mean(),
            "ext_ema20_atr": g["ext_ema20_atr"].mean(),
        })
    return ev.groupby(by, sort=False).apply(agg, include_groups=False).reset_index()


# --------------------------------------------------------------------------- backtests
def trades_for(
    frames: dict[str, list[pd.DataFrame]], cfg: MarketConfig, signals: dict[str, list[np.ndarray]] | None = None,
    trailing: bool = True,
) -> pd.DataFrame:
    out = []
    for pair, segs in frames.items():
        for k, f in enumerate(segs):
            frame = f
            if signals is not None:
                frame = f[["open", "high", "low", "close", "atr14", "regime"]].copy()
                frame["signal"] = signals[pair][k]
            t = run_backtest(frame, cfg, use_trailing_stop=trailing, results_path=None).trades
            if not t.empty:
                t = t.assign(pair=pair)
                out.append(t)
    if not out:
        return pd.DataFrame()
    return pd.concat(out, ignore_index=True)


def trade_stats(t: pd.DataFrame) -> pd.Series:
    if t.empty:
        return pd.Series({"trades": 0, "win_pct": np.nan, "avg_net_pct": np.nan, "sum_net_pct": 0.0,
                          "pf": np.nan, "compounded_pct": 0.0})
    r = t["net_return_pct"]
    gp, gl = r[r > 0].sum(), -r[r < 0].sum()
    return pd.Series({
        "trades": len(t),
        "win_pct": (r > 0).mean() * 100.0,
        "avg_net_pct": r.mean(),
        "sum_net_pct": r.sum(),
        "pf": gp / gl if gl > 0 else np.inf,
        "compounded_pct": ((1 + r / 100.0).prod() - 1) * 100.0,
    })


def split_time(frames: dict[str, list[pd.DataFrame]]) -> pd.Timestamp:
    first = min(segs[0].index[0] for segs in frames.values() if segs)
    last = max(segs[-1].index[-1] for segs in frames.values() if segs)
    return first + (last - first) / 2


def halves(t: pd.DataFrame, split: pd.Timestamp) -> pd.DataFrame:
    if t.empty:
        return pd.DataFrame()
    t = t.assign(half=np.where(pd.to_datetime(t["entry_time"], utc=True) < split, "H1", "H2"))
    return t.groupby("half").apply(trade_stats, include_groups=False)


# --------------------------------------------------------------------------- alternatives
def alternative_signals(f: pd.DataFrame, cfg: MarketConfig) -> dict[str, np.ndarray]:
    """Pre-registered candidate entries (fixed rules, not tuned on this data)."""
    c, o, h, lo = f["close"], f["open"], f["high"], f["low"]
    up = f["htf_close"] > f["htf_ema50"]
    dn = f["htf_close"] < f["htf_ema50"]
    ok = (f["atr14"] > 0) & ((h - lo) <= cfg.max_signal_range_atr * f["atr14"]) & f["valid"]
    vol12 = f["volume"] > 1.2 * f["vol_ma20"]

    hi20 = h.rolling(20, min_periods=20).max().shift(1)
    lo20 = lo.rolling(20, min_periods=20).min().shift(1)
    don_l = up & (c > hi20) & (c.shift(1) <= hi20.shift(1))
    don_s = dn & (c < lo20) & (c.shift(1) >= lo20.shift(1))

    pb_l = up & (f["ema20"] > f["ema50"]) & (lo <= f["ema20"]) & (c > f["ema20"]) & (c > o) & f["rsi14"].between(40, 65)
    pb_s = dn & (f["ema20"] < f["ema50"]) & (h >= f["ema20"]) & (c < f["ema20"]) & (c < o) & f["rsi14"].between(35, 60)

    higher_low = lo.rolling(5, min_periods=5).min() > lo.shift(5).rolling(5, min_periods=5).min()
    lower_high = h.rolling(5, min_periods=5).max() < h.shift(5).rolling(5, min_periods=5).max()
    vr_l = crossed_above(c, f["vwap"]) & (c > f["ema50"]) & (f["rsi14"] > 55) & vol12 & higher_low
    vr_s = crossed_below(c, f["vwap"]) & (c < f["ema50"]) & (f["rsi14"] < 45) & vol12 & lower_high

    def sig(lng: pd.Series, sht: pd.Series) -> np.ndarray:
        lng = (lng.fillna(False) & ok).to_numpy()
        sht = (sht.fillna(False) & ok).to_numpy()
        return np.where(lng & ~sht, 1, np.where(sht & ~lng, -1, 0)).astype(np.int8)

    return {
        "donchian20_htf": sig(don_l, don_s),
        "ema20_pullback_htf": sig(pb_l, pb_s),
        "vwap_reclaim": sig(vr_l, vr_s),
        "fade_current": (-f["signal"].to_numpy()).astype(np.int8),
    }


# --------------------------------------------------------------------------- main
def fmt(df: pd.DataFrame) -> str:
    return df.to_string(index=False, float_format=lambda v: f"{v:,.3f}")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Audit the regime strategy on cached CoinDCX 15m history")
    p.add_argument("--pairs", nargs="+", default=PAIRS)
    p.add_argument("--days", type=float, default=730.0)
    p.add_argument("--sims", type=int, default=40, help="Random-entry simulations per coin")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--skip-grid", action="store_true")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.ERROR)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    cfg = apply_timeframe(COINDCX, TIMEFRAMES["15m"])
    real = replace(cfg, round_trip_cost=REALISTIC_COST)
    print("Building signal frames...", flush=True)
    frames = build_frames(args.pairs, args.days, cfg)
    split = split_time(frames)
    print(f"Split (H1 = in-sample / H2 = out-of-sample): {split}")

    # Buy-and-hold context.
    bh = []
    for pair, segs in frames.items():
        for f in segs:
            v = f[f["valid"]]
            mid = v[v.index < split]
            late = v[v.index >= split]
            bh.append({
                "pair": pair, "segment_start": v.index[0].date(),
                "H1_bh_pct": (mid["close"].iloc[-1] / mid["close"].iloc[0] - 1) * 100 if len(mid) > 1 else np.nan,
                "H2_bh_pct": (late["close"].iloc[-1] / late["close"].iloc[0] - 1) * 100 if len(late) > 1 else np.nan,
                "median_atr_pct": float((v["atr14"] / v["close"]).median() * 100),
                "cost_in_atr": REALISTIC_COST * 100 / float((v["atr14"] / v["close"]).median() * 100),
            })
    print("\n=== Market context (buy & hold, median 15m ATR %) ===")
    print(fmt(pd.DataFrame(bh)))

    # 1. Baseline backtests.
    print("\n=== 1. Current strategy backtests ===")
    rows = []
    t_cfg = trades_for(frames, cfg)
    t_real = trades_for(frames, real)
    t_real.to_csv(OUT_DIR / "current_trades_realcost.csv", index=False)
    for pair in args.pairs:
        for name, t in [("cost0.10", t_cfg), ("cost0.15", t_real)]:
            sub = t[t["pair"] == pair] if not t.empty else t
            s = trade_stats(sub)
            rows.append({"pair": pair, "cost": name, **s.to_dict()})
    print(fmt(pd.DataFrame(rows)))
    print("\nPooled at realistic cost, by side / half / exit reason:")
    print(t_real.groupby("direction").apply(trade_stats, include_groups=False).to_string(float_format=lambda v: f"{v:,.3f}"))
    print(halves(t_real, split).to_string(float_format=lambda v: f"{v:,.3f}"))
    print(t_real.groupby("exit_reason").apply(trade_stats, include_groups=False).to_string(float_format=lambda v: f"{v:,.3f}"))

    # 2. Condition funnel.
    print("\n=== 2. Condition funnel (pooled valid bars) ===")
    funnel_rows = []
    total_bars = 0
    cond_cache: list[tuple[pd.DataFrame, dict[str, dict[str, pd.Series]]]] = []
    for segs in frames.values():
        for f in segs:
            conds = entry_conditions(f, cfg)
            cond_cache.append((f, conds))
            total_bars += int(f["valid"].sum())
    for side in ["trend_long", "trend_short", "mr_long", "mr_short"]:
        names = list(cond_cache[0][1][side].keys())
        cum = {n: 0 for n in names}
        alone = {n: 0 for n in names}
        drop = {n: 0 for n in names}
        full = 0
        for f, conds in cond_cache:
            v = f["valid"].to_numpy()
            running = pd.Series(True, index=f.index)
            for n in names:
                s = conds[side][n].fillna(False)
                alone[n] += int((s.to_numpy() & v).sum())
                running = running & s
                cum[n] += int((running.to_numpy() & v).sum())
                drop[n] += int((all_of(conds[side], skip=n).to_numpy() & v).sum())
            full += int((all_of(conds[side]).to_numpy() & v).sum())
        for n in names:
            funnel_rows.append({"side": side, "condition": n, "pass_alone_pct": alone[n] / total_bars * 100,
                                "cumulative_bars": cum[n], "signals_if_dropped": drop[n], "signals_all": full})
    funnel = pd.DataFrame(funnel_rows)
    funnel.to_csv(OUT_DIR / "funnel.csv", index=False)
    print(f"valid bars: {total_bars:,}")
    print(fmt(funnel))

    # Sanity: reconstructed conditions == engine signals.
    mism = 0
    for f, conds in cond_cache:
        lng = all_of(conds["trend_long"]) | all_of(conds["mr_long"])
        sht = all_of(conds["trend_short"]) | all_of(conds["mr_short"])
        rebuilt = np.where(lng & ~sht, 1, np.where(sht & ~lng, -1, 0))
        mism += int((rebuilt[f["valid"].to_numpy()] != f["signal"].to_numpy()[f["valid"].to_numpy()]).sum())
    print(f"Reconstruction mismatches vs engine signals: {mism}")

    trig_rows = []
    for key in ["up_trig", "dn_trig"]:
        for n in ["squeeze", "triangle", "double", "flag"]:
            cnt = sum(int((conds[key][n].fillna(False).to_numpy() & f["valid"].to_numpy()).sum()) for f, conds in cond_cache)
            trig_rows.append({"side": key, "trigger": n, "bars": cnt, "pct_of_bars": cnt / total_bars * 100})
    print("\nBreakout triggers firing (before other filters):")
    print(fmt(pd.DataFrame(trig_rows)))

    # 3. Event study.
    print("\n=== 3. Event study (de-clustered signals; r = forward move in ATR from next open) ===")
    drift = baseline_drift(frames)
    print(f"Unconditional 16-bar drift: long {drift[1]:+.3f} ATR, short {drift[-1]:+.3f} ATR")
    events = []
    variants = []
    for f, conds in cond_cache:
        sig = f["signal"].to_numpy()
        v = f["valid"].to_numpy()
        for d, side in [(1, "long"), (-1, "short")]:
            pos = declustered((sig == d) & v)
            ev = event_rows(f, pos, d, "current")
            if not ev.empty:
                trig = conds["up_trig" if d == 1 else "dn_trig"]
                labels = []
                for t_ in ev["time"]:
                    fired = [n for n in ["squeeze", "triangle", "double", "flag"] if bool(trig[n].get(t_, False))]
                    labels.append("+".join(fired) if fired else "mean_reversion")
                ev["trigger"] = labels
                ev["half"] = np.where(ev["time"] < split, "H1", "H2")
                events.append(ev)
            tkey = "trend_long" if d == 1 else "trend_short"
            for n in conds[tkey]:
                m = all_of(conds[tkey], skip=n).to_numpy() & v
                evv = event_rows(f, declustered(m), d, f"drop:{n}")
                if not evv.empty:
                    variants.append(evv)
            evv = event_rows(f, declustered(all_of(conds[tkey]).to_numpy() & v), d, "drop:none")
            if not evv.empty:
                variants.append(evv)
    ev_all = pd.concat(events, ignore_index=True)
    ev_all.to_csv(OUT_DIR / "events_current.csv", index=False)
    ev_all["side"] = np.where(ev_all["dir"] == 1, "long", "short")
    print(fmt(summarize_events(ev_all, REALISTIC_COST, ["side"])))
    print(fmt(summarize_events(ev_all, REALISTIC_COST, ["side", "half"])))
    print(fmt(summarize_events(ev_all, REALISTIC_COST, ["side", "trigger"])))
    print(fmt(summarize_events(ev_all, REALISTIC_COST, ["pair"])))

    print("\nDrop-one-filter variants (trend entries only, pooled long+short):")
    var_all = pd.concat(variants, ignore_index=True)
    var_all["side"] = np.where(var_all["dir"] == 1, "long", "short")
    print(fmt(summarize_events(var_all, REALISTIC_COST, ["side", "label"])))

    # 4. Lateness.
    print("\n=== 4. Lateness: forward return by pre-signal 8-bar run-up (ATR) ===")
    ev_all["runup_bucket"] = pd.cut(ev_all["runup8_atr"], [-np.inf, 1, 2, 3, np.inf], labels=["<1", "1-2", "2-3", ">3"])
    print(fmt(summarize_events(ev_all, REALISTIC_COST, ["runup_bucket"])))

    # 5. Exits.
    print("\n=== 5. Exits ===")
    t_nobe = trades_for(frames, real, trailing=False)
    print("Breakeven ON :", trade_stats(t_real).round(3).to_dict())
    print("Breakeven OFF:", trade_stats(t_nobe).round(3).to_dict())
    if not args.skip_grid:
        grid = []
        for sl in [1.0, 1.5, 2.0, 3.0]:
            for tp in [1.0, 2.0, 3.0, 4.0, 6.0]:
                for be in [True, False]:
                    g_cfg = replace(real, atr_sl_mult=sl, atr_tp_mult=tp)
                    tt = trades_for(frames, g_cfg, trailing=be)
                    s = trade_stats(tt)
                    hh = halves(tt, split)
                    grid.append({"sl_atr": sl, "tp_atr": tp, "breakeven": be, **s.to_dict(),
                                 "H1_avg": hh.loc["H1", "avg_net_pct"] if "H1" in hh.index else np.nan,
                                 "H2_avg": hh.loc["H2", "avg_net_pct"] if "H2" in hh.index else np.nan})
            print(f"  grid sl={sl} done", flush=True)
        grid_df = pd.DataFrame(grid)
        grid_df.to_csv(OUT_DIR / "exit_grid.csv", index=False)
        print(fmt(grid_df.sort_values("avg_net_pct", ascending=False)))

    # 6. Random-entry baseline.
    print(f"\n=== 6. Random entries with the same exits ({args.sims} sims) ===")
    rng = np.random.default_rng(args.seed)
    sim_avgs = []
    for s_no in range(args.sims):
        sigs: dict[str, list[np.ndarray]] = {}
        for pair, segs in frames.items():
            sigs[pair] = []
            for f in segs:
                sig = f["signal"].to_numpy()
                n_sig = int((sig != 0).sum())
                rnd = np.zeros(len(f), dtype=np.int8)
                cand = np.flatnonzero(f["valid"].to_numpy() & (f["atr14"].to_numpy() > 0))
                if n_sig and len(cand):
                    pos = rng.choice(cand, size=min(n_sig, len(cand)), replace=False)
                    rnd[pos] = rng.permutation(sig[sig != 0])[: len(pos)]
                sigs[pair].append(rnd)
        st = trade_stats(trades_for(frames, real, sigs))
        sim_avgs.append(st["avg_net_pct"])
    sim_avgs_arr = np.array(sim_avgs)
    cur_avg = trade_stats(t_real)["avg_net_pct"]
    pct_rank = float((sim_avgs_arr < cur_avg).mean() * 100)
    print(f"Strategy avg net/trade {cur_avg:+.3f}% | random mean {sim_avgs_arr.mean():+.3f}% "
          f"(5-95%: {np.percentile(sim_avgs_arr, 5):+.3f} .. {np.percentile(sim_avgs_arr, 95):+.3f}) | "
          f"strategy beats {pct_rank:.0f}% of random runs")

    # 7. Alternatives.
    print("\n=== 7. Pre-registered alternatives (realistic cost, default 2/4 ATR exits + breakeven) ===")
    alt_names = None
    alt_sigs: dict[str, dict[str, list[np.ndarray]]] = {}
    alt_events = []
    for pair, segs in frames.items():
        for f in segs:
            alts = alternative_signals(f, cfg)
            alt_names = list(alts)
            for name, s in alts.items():
                alt_sigs.setdefault(name, {}).setdefault(pair, []).append(s)
                for d in (1, -1):
                    ev = event_rows(f, declustered(s == d), d, name)
                    if not ev.empty:
                        ev["half"] = np.where(ev["time"] < split, "H1", "H2")
                        alt_events.append(ev)
    assert alt_names is not None
    alt_rows = []
    for name in alt_names:
        tt = trades_for(frames, real, alt_sigs[name])
        hh = halves(tt, split)
        s = trade_stats(tt)
        alt_rows.append({"strategy": name, **s.to_dict(),
                         "H1_avg": hh.loc["H1", "avg_net_pct"] if "H1" in hh.index else np.nan,
                         "H2_avg": hh.loc["H2", "avg_net_pct"] if "H2" in hh.index else np.nan,
                         "H2_sum": hh.loc["H2", "sum_net_pct"] if "H2" in hh.index else np.nan})
    cur = trade_stats(t_real)
    hh = halves(t_real, split)
    alt_rows.insert(0, {"strategy": "current", **cur.to_dict(), "H1_avg": hh.loc["H1", "avg_net_pct"],
                        "H2_avg": hh.loc["H2", "avg_net_pct"], "H2_sum": hh.loc["H2", "sum_net_pct"]})
    alt_df = pd.DataFrame(alt_rows)
    alt_df.to_csv(OUT_DIR / "alternatives.csv", index=False)
    print(fmt(alt_df))
    alt_ev = pd.concat(alt_events, ignore_index=True)
    alt_ev["side"] = np.where(alt_ev["dir"] == 1, "long", "short")
    print(fmt(summarize_events(alt_ev, REALISTIC_COST, ["label", "half"])))

    # 8. Same rules on slower bars (cost becomes a smaller fraction of ATR).
    print("\n=== 8. Same strategy on slower bars (realistic cost) ===")
    tf_rows = []
    for minutes, htf in [(15, "1h"), (60, "4h"), (240, "1D")]:
        tf_cfg = replace(real, htf_rule=htf)
        tf_frames = frames if minutes == 15 else build_frames(args.pairs, args.days, tf_cfg, minutes, 200, False)
        med_atr = float(np.median(np.concatenate([
            (f["atr14"] / f["close"]).to_numpy()[f["valid"].to_numpy()] for segs in tf_frames.values() for f in segs
        ])) * 100)
        for be in (True, False):
            tt = trades_for(tf_frames, tf_cfg, trailing=be)
            hh = halves(tt, split)
            tf_rows.append({"bars": f"{minutes}m", "htf": htf, "breakeven": be, "median_atr_pct": med_atr,
                            "cost_in_atr": REALISTIC_COST * 100 / med_atr, **trade_stats(tt).to_dict(),
                            "H1_avg": hh.loc["H1", "avg_net_pct"] if "H1" in hh.index else np.nan,
                            "H2_avg": hh.loc["H2", "avg_net_pct"] if "H2" in hh.index else np.nan})
    tf_df = pd.DataFrame(tf_rows)
    tf_df.to_csv(OUT_DIR / "timeframes.csv", index=False)
    print(fmt(tf_df))
    print(f"\nSaved CSVs to {OUT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

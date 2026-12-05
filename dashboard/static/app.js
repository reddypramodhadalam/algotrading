(function () {
  "use strict";

  const POLL_MS = 2000;
  const FETCH_TIMEOUT_MS = 8000;
  const STORE_KEY = "regime-engine.pair";
  const LWC = window.LightweightCharts;

  const COLORS = {
    text: "#94a3b8",
    grid: "rgba(148,163,184,0.06)",
    border: "rgba(148,163,184,0.14)",
    up: "#22c55e",
    down: "#f43f5e",
    upVol: "rgba(34,197,94,0.35)",
    downVol: "rgba(244,63,94,0.35)",
    vwap: "#f59e0b",
    band: "rgba(245,158,11,0.45)",
    ema20: "#22d3ee",
    ema50: "#a78bfa",
    bb: "rgba(148,163,184,0.55)",
    signal: "#818cf8",
    entry: "#e2e8f0",
  };

  const STATUS_TEXT = {
    starting: "Starting",
    warming_up: "Warming up",
    live: "Live",
    degraded: "Degraded",
    error: "Error",
    offline: "Offline",
  };

  const REASON_SHORT = {
    take_profit: "TP",
    stop_loss: "SL",
    breakeven_stop: "BE",
    end_of_data: "END",
    session_end: "END",
    eod_squareoff: "EOD",
  };

  const BULL_PATTERNS = new Set(["ascending_triangle", "double_bottom", "bull_flag", "bullish_engulfing", "hammer"]);

  const $ = (id) => document.getElementById(id);

  const ui = {
    selected: readStoredPair(),
    pollTimer: 0,
    inFlight: false,
    refetch: false,
    coinKey: "",
    coinCards: {},
    started: null,
    precision: 2,
    lastPrice: null,
    serverOffset: 0,
    charts: null,
    lastTimes: {},
    toggles: { vwap: true, vwapBands: true, ema20: true, ema50: true, bb: false, signals: true },
    priceLines: [],
    priceLineKey: "",
    feedKey: "",
    tradesKey: "",
    snapshot: null,
  };

  // ------------------------------------------------------------------ formatting
  function readStoredPair() {
    try { return window.localStorage.getItem(STORE_KEY); } catch (e) { return null; }
  }
  function storePair(pair) {
    try {
      if (pair) window.localStorage.setItem(STORE_KEY, pair);
      else window.localStorage.removeItem(STORE_KEY);
    } catch (e) { /* storage disabled: selection simply is not remembered */ }
  }
  function pairParts(pair) {
    const core = String(pair || "").replace(/^[A-Z]-/, "");
    const idx = core.lastIndexOf("_");
    return idx > 0 ? { base: core.slice(0, idx), quote: core.slice(idx + 1) } : { base: core, quote: "" };
  }

  function isNum(v) { return typeof v === "number" && Number.isFinite(v); }

  function fmtNum(v, digits) {
    if (!isNum(v)) return "--";
    return v.toLocaleString("en-US", { minimumFractionDigits: digits, maximumFractionDigits: digits });
  }
  function fmtPrice(v) { return fmtNum(v, ui.precision); }
  function fmtMoney(v) { return isNum(v) ? (v < 0 ? "-" : "") + "$" + fmtNum(Math.abs(v), 2) : "--"; }
  function fmtSignedMoney(v) { return isNum(v) ? (v >= 0 ? "+" : "-") + "$" + fmtNum(Math.abs(v), 2) : "--"; }
  function fmtPct(v, digits) {
    if (!isNum(v)) return "--";
    const d = digits === undefined ? 2 : digits;
    return (v > 0 ? "+" : "") + v.toFixed(d) + "%";
  }
  function fmtCompact(v) {
    if (!isNum(v)) return "--";
    return v.toLocaleString("en-US", { notation: "compact", maximumFractionDigits: 2 });
  }
  function fmtTime(iso, withDate) {
    if (!iso) return "--";
    const d = new Date(iso);
    if (Number.isNaN(d.getTime())) return "--";
    const hms = d.toISOString().slice(11, 19);
    return withDate ? d.toISOString().slice(5, 10) + " " + hms.slice(0, 5) : hms;
  }
  function signClass(v) { return !isNum(v) || v === 0 ? "" : v > 0 ? "up" : "down"; }
  function setText(id, text, cls) {
    const el = $(id);
    el.textContent = text;
    if (cls !== undefined) {
      el.classList.remove("up", "down");
      if (cls) el.classList.add(cls);
    }
  }
  function precisionFor(price) {
    if (!isNum(price) || price <= 0) return 2;
    if (price < 0.01) return 8;
    if (price < 1) return 6;
    if (price < 100) return 4;
    return 2;
  }

  // ------------------------------------------------------------------ charts
  function baseChartOptions() {
    return {
      autoSize: true,
      layout: { background: { type: "solid", color: "transparent" }, textColor: COLORS.text, fontFamily: getComputedStyle(document.body).fontFamily, fontSize: 11 },
      grid: { vertLines: { color: COLORS.grid }, horzLines: { color: COLORS.grid } },
      rightPriceScale: { borderColor: COLORS.border },
      timeScale: { borderColor: COLORS.border, timeVisible: true, secondsVisible: false },
      crosshair: {
        mode: LWC.CrosshairMode.Normal,
        vertLine: { color: "rgba(148,163,184,0.35)", labelBackgroundColor: "#1e293b" },
        horzLine: { color: "rgba(148,163,184,0.35)", labelBackgroundColor: "#1e293b" },
      },
    };
  }

  function initCharts() {
    const priceEl = $("price-chart");
    const price = LWC.createChart(priceEl, Object.assign(baseChartOptions(), {
      timeScale: { borderColor: COLORS.border, timeVisible: true, secondsVisible: false, rightOffset: 8, barSpacing: 7 },
    }));
    const candles = price.addCandlestickSeries({
      upColor: COLORS.up, downColor: COLORS.down, borderVisible: false,
      wickUpColor: COLORS.up, wickDownColor: COLORS.down,
    });
    candles.priceScale().applyOptions({ scaleMargins: { top: 0.06, bottom: 0.24 } });

    const volume = price.addHistogramSeries({ priceScaleId: "vol", priceFormat: { type: "volume" }, lastValueVisible: false, priceLineVisible: false });
    price.priceScale("vol").applyOptions({ scaleMargins: { top: 0.82, bottom: 0 } });

    const line = (color, width, style) => price.addLineSeries({
      color, lineWidth: width, lineStyle: style, priceLineVisible: false, lastValueVisible: false, crosshairMarkerVisible: false,
    });
    const overlays = {
      vwap: line(COLORS.vwap, 2, LWC.LineStyle.Solid),
      vwap_std1_upper: line(COLORS.band, 1, LWC.LineStyle.Dashed),
      vwap_std1_lower: line(COLORS.band, 1, LWC.LineStyle.Dashed),
      ema20: line(COLORS.ema20, 1, LWC.LineStyle.Solid),
      ema50: line(COLORS.ema50, 1, LWC.LineStyle.Solid),
      bb_upper: line(COLORS.bb, 1, LWC.LineStyle.Dotted),
      bb_lower: line(COLORS.bb, 1, LWC.LineStyle.Dotted),
    };

    const ohlc = document.createElement("div");
    ohlc.className = "ohlc num";
    priceEl.appendChild(ohlc);
    price.subscribeCrosshairMove((param) => {
      const bar = param && param.seriesData ? param.seriesData.get(candles) : null;
      renderOhlc(bar || null);
    });

    const equityChart = LWC.createChart($("equity-chart"), baseChartOptions());
    const equity = equityChart.addBaselineSeries({
      baseValue: { type: "price", price: 100000 },
      topLineColor: COLORS.up, topFillColor1: "rgba(34,197,94,0.28)", topFillColor2: "rgba(34,197,94,0.02)",
      bottomLineColor: COLORS.down, bottomFillColor1: "rgba(244,63,94,0.02)", bottomFillColor2: "rgba(244,63,94,0.28)",
      lineWidth: 2, priceLineVisible: false,
    });

    ui.charts = { price, candles, volume, overlays, ohlc, equityChart, equity };
    applyToggles();
  }

  function renderOhlc(bar) {
    const c = ui.charts;
    const snap = ui.snapshot;
    let b = bar;
    if (!b && snap && snap.chart) {
      const ch = snap.chart;
      b = ch.forming || ch.candles[ch.candles.length - 1] || null;
    }
    c.ohlc.replaceChildren();
    if (!b) return;
    const up = b.close >= b.open;
    const parts = [["O", b.open], ["H", b.high], ["L", b.low], ["C", b.close]];
    for (const [k, v] of parts) {
      const span = document.createElement("span");
      const key = document.createElement("b");
      key.textContent = k;
      span.appendChild(key);
      span.appendChild(document.createTextNode(" " + fmtPrice(v)));
      span.className = up ? "up" : "down";
      c.ohlc.appendChild(span);
    }
    const chg = document.createElement("span");
    chg.className = up ? "up" : "down";
    chg.textContent = fmtPct((b.close / b.open - 1) * 100, 3);
    c.ohlc.appendChild(chg);
  }

  function applyToggles() {
    const o = ui.charts.overlays;
    const t = ui.toggles;
    o.vwap.applyOptions({ visible: t.vwap });
    o.vwap_std1_upper.applyOptions({ visible: t.vwapBands });
    o.vwap_std1_lower.applyOptions({ visible: t.vwapBands });
    o.ema20.applyOptions({ visible: t.ema20 });
    o.ema50.applyOptions({ visible: t.ema50 });
    o.bb_upper.applyOptions({ visible: t.bb });
    o.bb_lower.applyOptions({ visible: t.bb });
  }

  function syncSeries(key, series, points) {
    if (!points || points.length === 0) return;
    const last = ui.lastTimes[key];
    if (last === undefined) {
      series.setData(points);
    } else {
      for (const p of points) {
        if (p.time >= last) series.update(p);
      }
    }
    ui.lastTimes[key] = Math.max(last === undefined ? -Infinity : last, points[points.length - 1].time);
  }

  function resetCharts() {
    ui.lastTimes = {};
    ui.priceLineKey = "";
    const c = ui.charts;
    ui.priceLines.forEach((l) => c.candles.removePriceLine(l));
    ui.priceLines = [];
    c.candles.setMarkers([]);
    c.candles.setData([]);
    c.volume.setData([]);
    Object.values(c.overlays).forEach((s) => s.setData([]));
    c.equity.setData([]);
  }

  function renderChart(snap) {
    const c = ui.charts;
    const ch = snap.chart;
    if (ui.lastTimes.__fmt !== ui.precision) {
      const precision = ui.precision;
      const pf = { type: "price", precision, minMove: Math.pow(10, -precision) };
      c.candles.applyOptions({ priceFormat: pf });
      Object.values(c.overlays).forEach((s) => s.applyOptions({ priceFormat: pf }));
      ui.lastTimes.__fmt = precision;
    }

    const candles = ch.candles.slice();
    const volume = ch.volume.map((v) => ({ time: v.time, value: v.value, color: v.up ? COLORS.upVol : COLORS.downVol }));
    if (ch.forming) {
      candles.push({ time: ch.forming.time, open: ch.forming.open, high: ch.forming.high, low: ch.forming.low, close: ch.forming.close });
      volume.push({ time: ch.forming.time, value: ch.forming.volume, color: ch.forming.close >= ch.forming.open ? COLORS.upVol : COLORS.downVol });
    }
    syncSeries("candles", c.candles, candles);
    syncSeries("volume", c.volume, volume);
    for (const [name, series] of Object.entries(c.overlays)) {
      syncSeries(name, series, ch.overlays[name]);
    }
    renderMarkers(ch);
    renderPriceLines(snap.position);
    renderOhlc(null);
  }

  function renderMarkers(ch) {
    const markers = [];
    if (ui.toggles.signals) {
      for (const s of ch.signals) {
        markers.push({
          time: s.time,
          position: s.dir > 0 ? "belowBar" : "aboveBar",
          color: COLORS.signal,
          shape: "circle",
          size: 0.6,
        });
      }
    }
    for (const m of ch.trade_markers) {
      if (m.kind === "entry") {
        markers.push({
          time: m.time,
          position: m.dir > 0 ? "belowBar" : "aboveBar",
          color: m.dir > 0 ? COLORS.up : COLORS.down,
          shape: m.dir > 0 ? "arrowUp" : "arrowDown",
          text: m.dir > 0 ? "BUY" : "SELL",
          size: 1.4,
        });
      } else {
        const win = isNum(m.pnl) && m.pnl > 0;
        markers.push({
          time: m.time,
          position: m.dir > 0 ? "aboveBar" : "belowBar",
          color: win ? COLORS.up : COLORS.down,
          shape: "square",
          text: (REASON_SHORT[m.reason] || "EXIT") + " " + fmtSignedMoney(m.pnl),
          size: 0.9,
        });
      }
    }
    markers.sort((a, b) => a.time - b.time);
    ui.charts.candles.setMarkers(markers);
  }

  function renderPriceLines(pos) {
    const key = pos ? [pos.entry_price, pos.stop, pos.take_profit].join("|") : "";
    if (key === ui.priceLineKey) return;
    ui.priceLineKey = key;
    const series = ui.charts.candles;
    ui.priceLines.forEach((l) => series.removePriceLine(l));
    ui.priceLines = [];
    if (!pos) return;
    const mk = (price, color, title, style) => series.createPriceLine({
      price, color, title, lineWidth: 1, lineStyle: style, axisLabelVisible: true,
    });
    ui.priceLines.push(mk(pos.entry_price, COLORS.entry, "ENTRY", LWC.LineStyle.Solid));
    ui.priceLines.push(mk(pos.stop, COLORS.down, pos.breakeven ? "SL (BE)" : "SL", LWC.LineStyle.Dashed));
    ui.priceLines.push(mk(pos.take_profit, COLORS.up, "TP", LWC.LineStyle.Dashed));
  }

  function renderEquity(snap) {
    const c = ui.charts;
    const initial = snap.params.initial_capital;
    c.equity.applyOptions({ baseValue: { type: "price", price: initial } });
    const pts = snap.equity || [];
    const mtm = snap.metrics && snap.metrics.equity_mtm;
    const live = pts.slice();
    if (isNum(mtm) && snap.chart && snap.chart.forming && live.length && snap.chart.forming.time > live[live.length - 1].time) {
      live.push({ time: snap.chart.forming.time, value: mtm });
    }
    syncSeries("equity", c.equity, live);
    c.equityChart.timeScale().fitContent();
    setText("equity-sub", pts.length ? pts.length.toLocaleString() + " bars | start " + fmtMoney(initial) : "");
  }

  // ------------------------------------------------------------------ panels
  function renderHeader(snap) {
    setText("pair", snap.pair || "--");
    const st = $("status");
    st.className = "status " + (snap.status || "offline");
    setText("status-text", STATUS_TEXT[snap.status] || snap.status || "--");
    st.title = snap.last_error || "";

    const p = snap.price;
    if (!p) return;
    const priceEl = $("price");
    priceEl.textContent = fmtPrice(p.live);
    if (isNum(ui.lastPrice) && p.live !== ui.lastPrice) {
      priceEl.classList.remove("flash-up", "flash-down");
      void priceEl.offsetWidth;
      priceEl.classList.add(p.live > ui.lastPrice ? "flash-up" : "flash-down");
      window.setTimeout(() => priceEl.classList.remove("flash-up", "flash-down"), 900);
    }
    ui.lastPrice = p.live;
    const chg = $("chg");
    chg.textContent = fmtPct(p.change_24h_pct) + " 24h";
    chg.className = "chip num " + signClass(p.change_24h_pct);
    setText("hi24", fmtPrice(p.high_24h));
    setText("lo24", fmtPrice(p.low_24h));
    setText("vol24", fmtCompact(p.volume_24h));
    document.title = fmtPrice(p.live) + " " + snap.pair + " | Regime Engine";
  }

  function renderKpis(snap) {
    const m = snap.metrics;
    if (!m) return;
    setText("k-equity", fmtMoney(m.equity_mtm), signClass(m.equity_mtm - m.initial_capital));
    setText("k-equity-sub", "Allocation " + fmtMoney(m.initial_capital) + " | realized " + fmtMoney(m.final_equity));
    setText("k-return", fmtPct(m.return_mtm_pct, 3), signClass(m.return_mtm_pct));
    setText("k-return-sub", "Realized " + fmtPct(m.net_return_pct, 3));
    const total = m.total_trades || 0;
    const wins = total && isNum(m.win_rate_pct) ? Math.round((m.win_rate_pct / 100) * total) : 0;
    setText("k-winrate", total ? fmtNum(m.win_rate_pct, 1) + "%" : "--");
    $("k-winrate-bar").style.width = total ? m.win_rate_pct + "%" : "0%";
    let pf = "--";
    if (total) pf = isNum(m.profit_factor) ? fmtNum(m.profit_factor, 2) : (wins === total ? "\u221E" : "--");
    setText("k-pf", pf, total && isNum(m.profit_factor) ? (m.profit_factor >= 1 ? "up" : "down") : "");
    setText("k-pf-sub", "Avg trade " + fmtPct(m.avg_trade_net_pct, 3));
    setText("k-dd", fmtPct(m.max_drawdown_pct, 2), m.max_drawdown_pct < 0 ? "down" : "");
    setText("k-dd-sub", "Sharpe " + (isNum(m.sharpe_ratio) ? fmtNum(m.sharpe_ratio, 2) : "n/a"));
    setText("k-trades", String(total));
    setText("k-trades-sub", wins + "W / " + (total - wins) + "L | " + (snap.stats.signals_seen || 0) + " signals");
  }

  function renderPosition(snap) {
    const pos = snap.position;
    const badge = $("pos-badge");
    if (!pos) {
      $("pos-empty").classList.remove("hidden");
      $("pos-body").classList.add("hidden");
      badge.textContent = "FLAT";
      badge.className = "badge";
      const st = snap.stats || {};
      setText("pos-empty-sub", (st.bars_processed || 0).toLocaleString() + " live bars processed");
      return;
    }
    $("pos-empty").classList.add("hidden");
    $("pos-body").classList.remove("hidden");
    badge.textContent = pos.direction;
    badge.className = "badge " + pos.direction.toLowerCase();

    setText("pos-pnl", fmtSignedMoney(pos.unrealized_pnl), signClass(pos.unrealized_pnl));
    setText("pos-pnl-pct", fmtPct(pos.unrealized_pct, 3), signClass(pos.unrealized_pct));

    const span = pos.take_profit - pos.stop;
    const entryFrac = span !== 0 ? Math.min(Math.max((pos.entry_price - pos.stop) / span, 0), 1) : 0.5;
    const nowFrac = pos.progress;
    const fill = $("pos-fill");
    const lo = Math.min(entryFrac, nowFrac);
    fill.style.left = (lo * 100) + "%";
    fill.style.width = (Math.abs(nowFrac - entryFrac) * 100) + "%";
    fill.style.background = pos.unrealized_pnl >= 0 ? "var(--green)" : "var(--red)";
    $("pos-entry-mark").style.left = (entryFrac * 100) + "%";
    $("pos-now").style.left = (nowFrac * 100) + "%";
    setText("pos-sl-label", (pos.breakeven ? "BE " : "SL ") + fmtPrice(pos.stop));
    setText("pos-tp-label", "TP " + fmtPrice(pos.take_profit));

    setText("pos-entry", fmtPrice(pos.entry_price) + "  @ " + fmtTime(pos.entry_time));
    setText("pos-live", fmtPrice(pos.live_price));
    const stopEl = $("pos-stop");
    stopEl.replaceChildren(document.createTextNode(fmtPrice(pos.stop)));
    if (pos.breakeven) {
      const be = document.createElement("span");
      be.className = "badge be";
      be.textContent = "BREAKEVEN";
      stopEl.appendChild(be);
    }
    setText("pos-tp", fmtPrice(pos.take_profit));
    setText("pos-atr", fmtPrice(pos.atr));
    setText("pos-held", pos.bars_held + (pos.bars_held === 1 ? " bar" : " bars"));
    setText("pos-regime", pos.regime === "MEAN_REVERSION" ? "Mean reversion" : "Trend");
  }

  function trendSpan(el, label, up) {
    el.replaceChildren();
    const s = document.createElement("span");
    s.className = up === null ? "" : up ? "up" : "down";
    s.textContent = label;
    el.appendChild(s);
  }

  function renderMarketState(snap) {
    const ms = snap.market_state;
    if (!ms) return;
    const badge = $("regime-badge");
    if (ms.regime === "TREND") { badge.textContent = "TREND"; badge.className = "badge trend"; }
    else if (ms.regime === "MEAN_REVERSION") { badge.textContent = "MEAN REVERSION"; badge.className = "badge mr"; }
    else { badge.textContent = "NEUTRAL"; badge.className = "badge"; }

    setText("m-adx", isNum(ms.adx) ? fmtNum(ms.adx, 1) + "  (+DI " + fmtNum(ms.plus_di, 0) + " / -DI " + fmtNum(ms.minus_di, 0) + ")" : "--");
    $("m-adx-pin").style.left = (isNum(ms.adx) ? Math.min(ms.adx / 50, 1) * 100 : 0) + "%";
    setText("m-rsi", isNum(ms.rsi) ? fmtNum(ms.rsi, 1) : "--");
    $("m-rsi-pin").style.left = (isNum(ms.rsi) ? Math.min(Math.max(ms.rsi, 0), 100) : 0) + "%";

    trendSpan($("m-htf"), ms.htf_trend === null ? "--" : ms.htf_trend === "UP" ? "Uptrend" : "Downtrend", ms.htf_trend === null ? null : ms.htf_trend === "UP");
    trendSpan($("m-ema"), ms.ema_trend === "UP" ? "Bullish" : "Bearish", ms.ema_trend === "UP");
    const dist = isNum(ms.vwap) && isNum(ms.close) ? (ms.close / ms.vwap - 1) * 100 : null;
    trendSpan($("m-vwap"), (ms.above_vwap ? "Above " : "Below ") + (dist === null ? "" : fmtPct(dist, 3)), ms.above_vwap);
    trendSpan($("m-squeeze"), ms.bb_squeeze ? "Active" : "No", null);
    setText("m-volratio", isNum(ms.volume_ratio) ? fmtNum(ms.volume_ratio, 2) + "x" : "--");
    setText("m-atr", fmtPrice(ms.atr));

    const box = $("m-patterns");
    box.replaceChildren();
    if (!ms.patterns || ms.patterns.length === 0) {
      const n = document.createElement("span");
      n.className = "none";
      n.textContent = "No chart patterns on the last closed bar";
      box.appendChild(n);
    } else {
      for (const p of ms.patterns) {
        const chip = document.createElement("span");
        chip.className = "pchip " + (BULL_PATTERNS.has(p) ? "bull" : "bear");
        chip.textContent = p.replace(/_/g, " ");
        box.appendChild(chip);
      }
    }
  }

  function renderFeed(snap) {
    const events = snap.events || [];
    const key = events.length + "|" + (events[0] ? events[0].time + events[0].message : "");
    if (key === ui.feedKey) return;
    ui.feedKey = key;
    const ul = $("feed");
    ul.replaceChildren();
    for (const e of events) {
      const li = document.createElement("li");
      li.className = e.level;
      const dot = document.createElement("span");
      dot.className = "ldot";
      const t = document.createElement("span");
      t.className = "t";
      t.textContent = fmtTime(e.time);
      const m = document.createElement("span");
      m.className = "m";
      m.textContent = e.message;
      li.append(dot, t, m);
      ul.appendChild(li);
    }
    setText("feed-sub", events.length + " events");
  }

  function cell(text, cls) {
    const td = document.createElement("td");
    if (cls) td.className = cls;
    td.textContent = text;
    return td;
  }

  function renderTrades(snap) {
    const trades = snap.trades || [];
    const key = trades.length + "|" + (trades[0] ? trades[0].trade_id : "");
    if (key === ui.tradesKey) return;
    ui.tradesKey = key;
    const body = $("trades-body");
    body.replaceChildren();
    $("trades-empty").classList.toggle("hidden", trades.length > 0);
    for (const t of trades) {
      const tr = document.createElement("tr");
      tr.appendChild(cell(String(t.trade_id)));
      const side = document.createElement("td");
      const pill = document.createElement("span");
      pill.className = "pill " + String(t.direction).toLowerCase();
      pill.textContent = t.direction;
      side.appendChild(pill);
      tr.appendChild(side);
      tr.appendChild(cell(t.regime === "MEAN_REVERSION" ? "Mean rev." : "Trend"));
      tr.appendChild(cell(fmtTime(t.entry_time, true)));
      tr.appendChild(cell(fmtPrice(t.entry_price), "r"));
      tr.appendChild(cell(fmtTime(t.exit_time, true)));
      tr.appendChild(cell(fmtPrice(t.exit_price), "r"));
      const reason = document.createElement("td");
      const rp = document.createElement("span");
      rp.className = "pill reason";
      rp.textContent = String(t.exit_reason).replace(/_/g, " ").toUpperCase();
      reason.appendChild(rp);
      tr.appendChild(reason);
      tr.appendChild(cell(String(t.bars_held), "r"));
      tr.appendChild(cell(fmtPct(t.net_return_pct, 3), "r " + signClass(t.net_return_pct)));
      tr.appendChild(cell(fmtSignedMoney(t.pnl), "r " + signClass(t.pnl)));
      tr.appendChild(cell(fmtMoney(t.equity_after), "r"));
      body.appendChild(tr);
    }
    const m = snap.metrics || {};
    setText("trades-sub", trades.length ? "Net P&L " + fmtSignedMoney(m.final_equity - m.initial_capital) : "");
  }

  function renderFooter(snap) {
    const p = snap.params;
    const o = snap.orders;
    setText("footer-mode", !o ? "Paper trading only - no orders are sent to CoinDCX."
      : o.mode === "live" ? (o.venue === "futures"
        ? "LIVE: real CoinDCX futures orders (" + (o.leverage || 1) + "x isolated, long + short) are being placed."
        : "LIVE: real CoinDCX spot orders are being placed (long only).")
      : "Dry-run " + (o.venue || "spot") + " orders: simulated fills at the live price, nothing is sent to CoinDCX.");
    if (!p) return;
    const filters = (p.max_signal_range_atr > 0 ? " | chase filter " + p.max_signal_range_atr + "x ATR" : "") +
      (p.entry_pullback_atr > 0 ? " | pullback " + p.entry_pullback_atr + "x ATR" : "") +
      (p.mr_trend_filter ? " | MR with HTF trend" : "");
    setText("params",
      (snap.timeframe || "--") + " bars | SL " + p.atr_sl_mult + "x ATR | TP " + p.atr_tp_mult + "x ATR | BE trail @ " + p.breakeven_trigger_atr +
      "x ATR" + (p.trailing_stop ? "" : " (off)") + filters + " | cost " + fmtNum(p.round_trip_cost_pct, 2) + "% round trip | allocation " + fmtMoney(p.initial_capital));
  }

  function renderTimeframe(snap) {
    const tf = snap.timeframe || "--";
    setText("tf-brand", tf);
    setText("tf-chart", tf);
    setText("tf-scan", tf);
    setText("htf-label", snap.htf_label || "HTF");
  }

  // ------------------------------------------------------------------ orders
  function modeLabel(mode, venue, leverage) {
    const base = mode === "live" ? "LIVE" : mode === "dry_run" ? "DRY-RUN" : "OFF";
    if (!venue) return base;
    return base + " | " + venue.toUpperCase() + (venue === "futures" ? " " + (leverage || 1) + "x" : "");
  }
  function fmtQuote(v, quote) {
    return isNum(v) ? (v > 0 ? "+" : v < 0 ? "-" : "") + fmtNum(Math.abs(v), 4) + " " + (quote || "") : "--";
  }

  function renderOrders(snap) {
    const o = snap.orders;
    $("orders-card").classList.toggle("hidden", !o);
    if (!o) return;
    const q = o.quote_asset;
    setText("ord-symbol", o.symbol || "");
    const badge = $("ord-mode");
    const label = modeLabel(o.mode, o.venue, o.leverage);
    badge.textContent = o.status === "halted" ? label + " | HALTED" : label;
    badge.className = "badge " + (o.status === "halted" ? "short" : o.mode === "live" ? "live" : "mr");
    const alert = $("ord-alert");
    const problem = o.halted_reason || o.last_error;
    alert.classList.toggle("hidden", !problem);
    alert.textContent = problem ? (o.halted_reason ? "Entries blocked: " : "Last error: ") + problem : "";
    const pos = o.position;
    if (pos) {
      setText("ord-pos", (pos.direction || "LONG") + " " + pos.qty + " " + o.base_asset + " (" + fmtNum(pos.notional, 2) + " " + q + ")",
        pos.direction === "SHORT" ? "down" : "up");
      setText("ord-levels", fmtPrice(pos.entry_price) + " / " + fmtPrice(pos.stop) + " / " + fmtPrice(pos.take_profit));
      setText("ord-unreal", fmtQuote(pos.unrealized_pnl, q), signClass(pos.unrealized_pnl));
    } else {
      setText("ord-pos", "FLAT", "");
      setText("ord-levels", "--");
      setText("ord-unreal", "--", "");
    }
    setText("ord-pnl", fmtQuote(o.realized_pnl, q), signClass(o.realized_pnl));
    setText("ord-fees", fmtNum(o.fees, 4) + " " + q);
    setText("ord-slip", isNum(o.avg_slippage_bps) ? fmtNum(o.avg_slippage_bps, 1) + " bps" : "--");
    setText("ord-trades", o.closed_trades + (o.closed_trades ? " (" + o.wins + " won)" : ""));
    const g = o.guard || {};
    setText("ord-size", fmtNum(o.order_quote, 2) + " " + q + " / " + fmtNum(g.max_loss, 2) + " " + q +
      " (session " + fmtQuote(g.realized, q) + ")");
    const ul = $("ord-log");
    ul.replaceChildren();
    for (const r of o.log || []) {
      const li = el("li", r.status === "error" ? "error" : "order");
      const text = r.status === "error"
        ? r.action + " " + r.side + " failed: " + (r.error || "")
        : r.action + " " + r.side + " " + r.qty + " @ " + fmtPrice(r.fill_price) +
          (isNum(r.slippage_bps) ? " (" + fmtNum(r.slippage_bps, 1) + " bps)" : "") +
          (isNum(r.pnl) ? " P&L " + fmtQuote(r.pnl, q) : "") + " | " + String(r.reason || "").replace(/_/g, " ");
      li.append(el("span", "ldot"), el("span", "t", fmtTime(r.time)), el("span", "m", text));
      ul.appendChild(li);
    }
    if (!(o.log || []).length) ul.appendChild(el("li", "info", o.can_short
      ? "No orders yet - waiting for a LONG or SHORT signal." : "No orders yet - waiting for a LONG signal (spot cannot short)."));
  }

  // ------------------------------------------------------------------ portfolio / coin strip
  function el(tag, cls, text) {
    const node = document.createElement(tag);
    if (cls) node.className = cls;
    if (text !== undefined) node.textContent = text;
    return node;
  }

  function buildCoinCards(rows) {
    const list = $("coin-list");
    list.replaceChildren();
    ui.coinCards = {};
    for (const row of rows) {
      const parts = pairParts(row.pair);
      const btn = el("button", "coin");
      btn.type = "button";
      btn.setAttribute("role", "tab");
      btn.title = row.pair;
      const top = el("div", "coin-top");
      const sym = el("span", "coin-sym", parts.base);
      if (parts.quote) sym.appendChild(el("span", "quote", "/" + parts.quote));
      const dot = el("span", "sdot");
      top.append(sym, dot);
      const price = el("div", "coin-price num", "--");
      const meta = el("div", "coin-meta");
      const chg = el("span", "chip num", "--");
      const regime = el("span", "badge", "--");
      const pos = el("span", "badge", "FLAT");
      meta.append(chg, regime, pos);
      const foot = el("div", "coin-foot num");
      const ret = el("span", "", "--");
      const trades = el("span", "", "--");
      foot.append(ret, trades);
      btn.append(top, price, meta, foot);
      btn.addEventListener("click", () => selectPair(row.pair));
      list.appendChild(btn);
      ui.coinCards[row.pair] = { btn, dot, price, chg, regime, pos, ret, trades };
    }
  }

  function updateCoinCard(row) {
    const c = ui.coinCards[row.pair];
    if (!c) return;
    c.dot.className = "sdot " + (row.status || "");
    c.dot.title = STATUS_TEXT[row.status] || "";
    c.price.textContent = isNum(row.price) ? fmtNum(row.price, precisionFor(row.price)) : "--";
    c.chg.textContent = fmtPct(row.change_24h_pct) + " 24h";
    c.chg.className = "chip num " + signClass(row.change_24h_pct);
    if (row.regime === "TREND") { c.regime.textContent = "TREND"; c.regime.className = "badge trend"; }
    else if (row.regime === "MEAN_REVERSION") { c.regime.textContent = "RANGE"; c.regime.className = "badge mr"; }
    else { c.regime.textContent = row.regime ? "NEUTRAL" : "--"; c.regime.className = "badge"; }
    if (row.position) {
      c.pos.textContent = row.position + " " + fmtPct(row.unrealized_pct, 2);
      c.pos.className = "badge " + row.position.toLowerCase();
    } else {
      c.pos.textContent = "FLAT";
      c.pos.className = "badge";
    }
    c.ret.textContent = fmtMoney(row.equity_mtm) + "  " + fmtPct(row.return_mtm_pct, 2);
    c.ret.className = signClass(row.return_mtm_pct);
    let t = row.trades + (row.trades === 1 ? " trade" : " trades");
    if (row.trades && isNum(row.win_rate_pct)) t += " | " + fmtNum(row.win_rate_pct, 0) + "% win";
    if (row.order_position) t += " | order " + String(row.order_position).toLowerCase();
    c.trades.textContent = t;
    const active = row.pair === ui.selected;
    c.btn.classList.toggle("active", active);
    c.btn.setAttribute("aria-selected", active ? "true" : "false");
  }

  function renderOverview(ov) {
    if (!ov) return;
    const pf = ov.portfolio;
    setText("pf-title", "Portfolio | " + pf.count + (pf.count === 1 ? " coin" : " coins"));
    setText("pf-live", pf.live + "/" + pf.count + " live");
    setText("pf-equity", fmtMoney(pf.equity_mtm));
    const r = $("pf-return");
    r.textContent = fmtPct(pf.return_mtm_pct, 3);
    r.className = "chip num " + signClass(pf.return_mtm_pct);
    setText("pf-realized", "Realized " + fmtSignedMoney(pf.realized_pnl), signClass(pf.realized_pnl));
    setText("pf-open", pf.open_positions + (pf.open_positions === 1 ? " open position" : " open positions"));
    setText("pf-trades", pf.trades + (pf.trades === 1 ? " trade" : " trades") + " | start " + fmtMoney(pf.capital));
    const ord = ov.orders;
    const pill = $("mode-pill");
    pill.classList.toggle("hidden", !ord);
    $("pf-orders").classList.toggle("hidden", !ord);
    if (ord) {
      pill.textContent = (ord.mode === "live" ? "LIVE ORDERS" : "DRY-RUN ORDERS") + (ord.halted_reason ? " | HALTED" : "");
      pill.className = "mode-pill " + (ord.mode === "live" ? "live" : "dry") + (ord.halted_reason ? " halted" : "");
      setText("pf-orders-mode", modeLabel(ord.mode, ord.venue, ord.leverage) + " | " + ord.open_positions + " open | " + ord.closed_trades + " closed");
      setText("pf-orders-pnl", "Orders P&L " + fmtQuote(ord.realized_pnl, "USDT"), signClass(ord.realized_pnl));
    }
    const key = ov.pairs.map((p) => p.pair).join(",");
    if (key !== ui.coinKey) {
      buildCoinCards(ov.pairs);
      ui.coinKey = key;
    }
    ov.pairs.forEach(updateCoinCard);
  }

  function selectPair(pair) {
    if (pair === ui.selected) return;
    ui.selected = pair;
    storePair(pair);
    resetCharts();
    ui.started = null;
    ui.lastPrice = null;
    ui.feedKey = "";
    ui.tradesKey = "";
    ui.snapshot = null;
    Object.entries(ui.coinCards).forEach(([p, c]) => {
      c.btn.classList.toggle("active", p === pair);
      c.btn.setAttribute("aria-selected", p === pair ? "true" : "false");
    });
    requestNow();
  }

  function requestNow() {
    if (ui.inFlight) {
      ui.refetch = true;
      return;
    }
    window.clearTimeout(ui.pollTimer);
    poll();
  }

  function render(snap) {
    ui.snapshot = snap;
    if (isNum(snap.server_epoch)) ui.serverOffset = snap.server_epoch - Date.now() / 1000;
    if (ui.started !== null && snap.started_at !== ui.started) resetCharts();
    ui.started = snap.started_at;
    if (snap.price && isNum(snap.price.live)) ui.precision = precisionFor(snap.price.live);
    renderOverview(snap.overview);
    renderTimeframe(snap);
    renderHeader(snap);
    renderFooter(snap);
    renderFeed(snap);
    renderOrders(snap);
    if (snap.chart) {
      renderChart(snap);
      renderEquity(snap);
      renderKpis(snap);
      renderPosition(snap);
      renderMarketState(snap);
      renderTrades(snap);
    }
  }

  // ------------------------------------------------------------------ clock & polling
  function tick() {
    const now = Date.now() / 1000 + ui.serverOffset;
    const d = new Date(now * 1000);
    setText("clock", d.toISOString().slice(11, 19) + " UTC");
    const bar = ui.snapshot && isNum(ui.snapshot.bar_seconds) && ui.snapshot.bar_seconds > 0 ? ui.snapshot.bar_seconds : 60;
    const remaining = bar - (now % bar);
    const whole = Math.floor(remaining);
    setText("countdown", Math.floor(whole / 60) + ":" + String(whole % 60).padStart(2, "0"));
    $("countdown-fill").style.width = ((bar - remaining) / bar * 100) + "%";
  }

  function setOffline(message) {
    const st = $("status");
    st.className = "status offline";
    setText("status-text", STATUS_TEXT.offline);
    st.title = message;
  }

  async function poll() {
    ui.inFlight = true;
    const ctrl = new AbortController();
    const timer = window.setTimeout(() => ctrl.abort(), FETCH_TIMEOUT_MS);
    try {
      const url = "/api/state" + (ui.selected ? "?pair=" + encodeURIComponent(ui.selected) : "");
      const res = await fetch(url, { cache: "no-store", signal: ctrl.signal });
      if (res.status === 404 && ui.selected) {
        // Remembered pair is no longer configured on the server: fall back to the default.
        ui.selected = null;
        storePair(null);
        ui.refetch = true;
        return;
      }
      if (!res.ok) throw new Error("HTTP " + res.status);
      const snap = await res.json();
      if (ui.selected && snap.pair !== ui.selected) return; // stale response from before a switch
      if (!ui.selected) ui.selected = snap.pair;
      render(snap);
    } catch (err) {
      setOffline(String(err && err.message ? err.message : err));
    } finally {
      window.clearTimeout(timer);
      ui.inFlight = false;
      const delay = ui.refetch ? 0 : POLL_MS;
      ui.refetch = false;
      ui.pollTimer = window.setTimeout(poll, delay);
    }
  }

  function bindToggles() {
    $("legend").addEventListener("click", (ev) => {
      const btn = ev.target.closest("button.toggle");
      if (!btn) return;
      const key = btn.dataset.key;
      ui.toggles[key] = !ui.toggles[key];
      btn.classList.toggle("on", ui.toggles[key]);
      if (key === "signals") {
        if (ui.snapshot && ui.snapshot.chart) renderMarkers(ui.snapshot.chart);
      } else {
        applyToggles();
      }
    });
  }

  function main() {
    if (!LWC) {
      setOffline("Chart library failed to load");
      return;
    }
    document.querySelectorAll("#legend .toggle").forEach((b) => b.classList.toggle("on", !!ui.toggles[b.dataset.key]));
    initCharts();
    bindToggles();
    tick();
    window.setInterval(tick, 250);
    poll();
  }

  main();
})();

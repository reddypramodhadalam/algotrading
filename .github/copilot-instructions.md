Quantitative Trading System Rules (Zero-Assumption Standard)
- Complete Code Only: Never leave `TODO`, `pass`, ellipsis (`...`), or placeholder comments. Every function must contain complete, runnable mathematical implementations.
- Zero Lookahead Bias: Never use future bars (`shift(-1)`), centered rolling windows (`center=True`), or unshifted higher-timeframe resampled candles. All higher-timeframe indicators must use `.shift(1)` before forward-filling to 1-minute timestamps.
- Market-Specific Session & VWAP Handling:
  - `NSE` (Indian Equities/F&O): Timezone `Asia/Kolkata`. Active session `09:15` to `15:30`. Trade window `09:30` to `15:10`. VWAP resets daily at `09:15 IST`.
  - `US` (US Equities): Timezone `America/New_York`. Active session `09:30` to `16:00`. Trade window `09:45` to `15:45`. VWAP resets daily at `09:30 EST`.
  - `CRYPTO` (24/7 Spot & Perpetual Futures): Timezone `UTC`. Active 24/7 (no session open/close cutoff). VWAP resets daily at `00:00 UTC`.
- Dependencies: Use strictly Python 3.11+, `pandas`, `numpy`, and `scipy` (no `TA-Lib` C-library dependencies).
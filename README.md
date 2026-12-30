# Kotak Neo AI Pro Terminal — Stock Prediction & Intraday Execution

An institutional-grade Streamlit intraday trading terminal for NSE/BSE equities powered by **Kotak Neo API**, **Google Gemini AI**, and a strictly causal multi-factor prediction, Time Machine replay, and auto-backtesting engine.

> **Disclaimer:** This project is for educational, research, and paper-trading purposes. Intraday equity trading carries substantial financial risk. Always validate strategies in Paper Mode before risking real capital.

## Architecture

```mermaid
flowchart LR
    UI["app.py (Streamlit 1.69 UI)"] --> DH["data_hub.py (Kotak Neo, Macro, News, Fundamentals)"]
    UI --> AI["ai_predictor.py (Multi-Factor Causal Engine)"]
    UI --> BT["backtester.py (Time Machine & Backtester)"]
    UI --> EX["execution_engine.py (PaperBroker & KotakLiveBroker)"]
    UI --> CH["charts.py (Plotly 3-Panel & Equity Charts)"]
    AI --> GA["gemini_analyst.py (Gemini Structured Review)"]
    AI --> RM["risk_manager.py (Tick, Taxes, Sizing, Session)"]
    BT --> AI
    EX --> RM
    CFG["config.py (.env readiness & defaults)"] --> UI
```

## Key Features

1. **Trading Desk & Persistent Paper Ledger**
   - Multi-factor AI signal (`BUY (LONG)`, `SELL (SHORT)`, `WAIT / NO TRADE`, `WAIT (SESSION GUARD)`, `VETOED / WAIT`) with calibrated confidence and layer-agreement indicator.
   - Structural **Entry**, **tick-rounded Stop-Loss (₹0.05)** anchored to swing high/low + ATR bounds, and **tiered Targets (T1, T2, T3)** with T1 breakeven trailing rule.
   - Post-tax **Net R:R** and Indian intraday statutory charges (STT, Exchange Txn, SEBI Fee, Stamp Duty, GST, Brokerage).
   - Auto-refreshing 15s **Paper Trade Ledger** fragment using batched Kotak Neo LTP calls, CSV export, and square-off controls.
2. **Multi-Stock Opportunity Scanner**
   - Parallel watchlist scanning across NSE/BSE equities using each stock's own fundamentals (fixed from earlier versions).
3. **Time Machine & Causal Auto-Backtester**
   - Bar-by-bar point-in-time replay slider (`Start`, `-1 bar`, `+1 bar`, `Jump to next signal`, `Latest`), **Reveal future outcome** grading, and optional point-in-time historical news lookup.
   - Fast O(N) causal full-history backtester with conservative intra-bar SL-before-target checking, T1 breakeven trailing stop, 15:15 IST square-off, slippage (bps), taxes, equity curve, drawdown chart, and trade-by-trade CSV export.
4. **Fundamentals, Macro & News Feed**
   - Enriched Yahoo Finance ratios (Market Cap, P/E, P/B, ROE, Margin, Growth, Debt/Equity, Beta, 52W range) + clickable Google News RSS headlines with sentiment tags.
5. **Live Trade Readiness & Safety Gates**
   - Pre-flight check modal (`@st.dialog`) before any real Kotak Neo MIS order: kill switch, IST market-hours check, exact `pTrdSymbol` (e.g., `HDFCBANK-EQ`), duplicate position check, margin/limits check, ₹0.05 tick rounding, Limit entry + SL-Limit buffer, and local audit log (`live_orders_audit.json`).

## Setup & Run (Local)

```bash
python -m venv venv
# Windows
venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env
# Fill in KOTAK_CONSUMER_KEY (required) and optional GEMINI_API_KEY / live creds

streamlit run app.py
```

## Run Unit Tests

```bash
python -m unittest discover -s tests -v
```

## Live Trading Setup Checklist (Kotak Neo)

To enable **Live MIS** execution safely:

1. **Populate `.env`**:
   - `KOTAK_CONSUMER_KEY`
   - `KOTAK_MOBILE` (with `+91`)
   - `KOTAK_UCC`
   - `KOTAK_TOTP_SECRET` (Base32 secret from Kotak Neo API portal)
   - `KOTAK_MPIN` (6-digit trading PIN)
2. **Verify Static IP / API Compliance**: Register your static IP in the Kotak Neo Trade API portal per current SEBI retail algorithmic trading requirements.
3. **Run the Readiness Test**: Open **Live readiness** tab → click **Authenticate & inspect live account** to confirm limits, positions, and order book access.
4. **Start Small**: Complete 20–30 paper trades first, confirm positive net post-tax expectancy, then test live with **1 share** and a strict daily loss cap.
5. **Monitor OCO Exits**: Because separate MIS Entry + SL-L legs do not guarantee atomic OCO cancellation with Target orders, add a WebSocket order-feed listener or cancel the opposing leg immediately when either target or SL fills.

## AI Scoring Weights

| Layer | Weight | Signals |
|-------|--------|---------|
| Trend & Structure | 30% | Session VWAP, EMA 9/21/50 stack, SuperTrend(10,3), ADX(14) |
| Momentum & Volume | 20% | RSI(14), MACD histogram & slope, RVOL, Engulfing / Pin Bar |
| Gemini AI News/Context | 25% | Structured Pydantic review (`gemini-3.5-flash-lite` → `gemini-3.8-flash` → `gemini-helium`) |
| Global Macro & Fundamentals | 15% | S&P 500, NASDAQ, Nikkei, Brent, USD/INR, India VIX, ROE, Growth, D/E |
| Key-Level Price Action | 10% | ORH/ORL breakouts, PDH/PDL breakouts, rolling swing S/R |

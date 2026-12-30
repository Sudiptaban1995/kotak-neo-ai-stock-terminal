"""Kotak Neo AI Pro Terminal — Streamlit 1.69 UI entry point."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import pandas as pd
import streamlit as st

from ai_predictor import compute_candle_features, evaluate_bar_signal, generate_ai_trade_plan
from backtester import run_causal_backtest, simulate_trade_outcome
from charts import (
    build_equity_curve_chart,
    build_factor_breakdown_chart,
    build_trading_desk_chart,
)
from config import (
    APP_TITLE,
    CANDLE_INTERVALS,
    DEFAULT_STRATEGY_CONFIG,
    DEFAULT_TICK_SIZE,
    GEMINI_MODELS,
    STOCK_UNIVERSE,
    check_env_readiness,
    has_all_live_credentials,
)
from data_hub import (
    fetch_batch_ltp,
    fetch_company_fundamentals,
    fetch_global_market_data,
    fetch_kotak_candles,
    fetch_point_in_time_news,
    get_kotak_client,
    search_kotak_stocks,
)
from execution_engine import KotakLiveBroker, PaperBroker
from risk_manager import classify_session_phase, compute_equity_metrics

st.set_page_config(
    page_title=APP_TITLE,
    page_icon=":material/candlestick_chart:",
    layout="wide",
)

paper_broker = PaperBroker()
live_broker = KotakLiveBroker()

# ---------------------------------------------------------------------------
# Session state initialization
# ---------------------------------------------------------------------------
if "paper_trades" not in st.session_state:
    st.session_state.paper_trades = paper_broker.load_trades()
if "tm_index" not in st.session_state:
    st.session_state.tm_index = None
if "kill_switch" not in st.session_state:
    st.session_state.kill_switch = False
if "stock_catalog" not in st.session_state:
    st.session_state.stock_catalog = dict(STOCK_UNIVERSE)
if "active_stock" not in st.session_state:
    st.session_state.active_stock = next(iter(STOCK_UNIVERSE.keys()))
if "last_scan_df" not in st.session_state:
    st.session_state.last_scan_df = None
if "last_backtest" not in st.session_state:
    st.session_state.last_backtest = None
if "tm_news_cache" not in st.session_state:
    st.session_state.tm_news_cache = {}
if "live_client_ready" not in st.session_state:
    st.session_state.live_client_ready = False
if "live_status_msg" not in st.session_state:
    st.session_state.live_status_msg = "Not authenticated (Paper Mode active)"


# ---------------------------------------------------------------------------
# Cached resources & loaders
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def get_market_client():
    return get_kotak_client(live_auth=False)


@st.cache_resource(show_spinner=False)
def get_authenticated_live_client():
    return get_kotak_client(live_auth=True)


@st.cache_data(ttl=120, show_spinner=False)
def load_candles(meta_tuple: tuple, interval: str, lookback_days: int) -> pd.DataFrame:
    meta = dict(meta_tuple)
    client = get_market_client()
    return fetch_kotak_candles(client, meta, interval=interval, lookback_days=lookback_days)


@st.cache_data(ttl=180, show_spinner=False)
def load_global_macro() -> dict:
    return fetch_global_market_data()


@st.cache_data(ttl=600, show_spinner=False)
def load_fundamentals(meta_tuple: tuple) -> dict:
    return fetch_company_fundamentals(dict(meta_tuple))


@st.cache_data(ttl=300, show_spinner=False)
def load_news(company_name: str, as_of_date: str | None = None) -> list[dict]:
    stock_news = fetch_point_in_time_news(f"{company_name} share price India", as_of_date=as_of_date, limit=8)
    macro_news = fetch_point_in_time_news("Nifty Sensex RBI US Fed crude oil India", as_of_date=as_of_date, limit=5)
    return stock_news + macro_news


@st.cache_data(ttl=180, show_spinner=False)
def load_ai_plan(
    sym_key: str,
    last_ts: str,
    interval: str,
    capital: float,
    use_gemini: bool,
    model_name: str,
    cfg_tuple: tuple,
    meta_tuple: tuple,
    _df: pd.DataFrame,
    _macro: dict,
    _news: list[dict],
    _fund: dict,
) -> dict:
    meta = dict(meta_tuple)
    return generate_ai_trade_plan(
        symbol=sym_key,
        df=_df,
        global_data=_macro,
        news_articles=_news,
        fundamentals=_fund,
        capital=capital,
        use_gemini=use_gemini,
        model_name=model_name,
        strategy_config=dict(cfg_tuple),
        segment=meta.get("segment", "nse_cm"),
        tick_size=float(meta.get("tick_size", DEFAULT_TICK_SIZE)),
        enforce_session_guard=True,
    )


try:
    market_client = get_market_client()
except Exception as init_err:
    st.error(f"Kotak Neo initialization error: {init_err}", icon=":material/error:")
    st.stop()


# ---------------------------------------------------------------------------
# Sidebar controls
# ---------------------------------------------------------------------------
with st.sidebar:
    st.subheader("Terminal & risk controls", icon=":material/tune:")

    trade_mode = st.segmented_control(
        "Execution mode",
        ["Paper trade", "Live MIS"],
        default="Paper trade",
        required=True,
        key="trade_mode_ctrl",
    )
    is_live_mode = trade_mode == "Live MIS"
    if is_live_mode:
        if has_all_live_credentials():
            st.warning("Live mode selected — every order requires pre-flight & dialog confirmation.", icon=":material/shield:")
        else:
            st.error("Missing Kotak live credentials in `.env`. Open Live Readiness tab.", icon=":material/lock:")

    st.caption("Find any NSE / BSE equity")
    with st.form("stock_search_form", border=False):
        s1, s2 = st.columns([1, 2])
        with s1:
            exch_choice = st.selectbox(
                "Exchange",
                ["nse_cm", "bse_cm"],
                format_func=lambda x: "NSE" if x == "nse_cm" else "BSE",
                label_visibility="collapsed",
            )
        with s2:
            search_query = st.text_input(
                "Stock ticker",
                placeholder="e.g. ZOMATO, LT",
                label_visibility="collapsed",
            )
        if st.form_submit_button("Search & load stock", icon=":material/search:", width="stretch"):
            matches = search_kotak_stocks(market_client, exch_choice, search_query)
            if matches:
                st.session_state.stock_catalog.update(matches)
                st.session_state.active_stock = next(iter(matches.keys()))
                st.session_state.tm_index = None
                st.rerun()
            else:
                st.warning("No matching equity found.")

    catalog_keys = list(st.session_state.stock_catalog.keys())
    default_idx = catalog_keys.index(st.session_state.active_stock) if st.session_state.active_stock in catalog_keys else 0
    stock_key = st.selectbox("Active stock", catalog_keys, index=default_idx)
    if stock_key != st.session_state.active_stock:
        st.session_state.active_stock = stock_key
        st.session_state.tm_index = None
        st.session_state.last_backtest = None
    active_meta = st.session_state.stock_catalog[stock_key]

    tf_col, lb_col = st.columns(2)
    with tf_col:
        interval = st.selectbox("Timeframe", CANDLE_INTERVALS, index=0)
    with lb_col:
        lookback_days = st.number_input("Lookback (days)", min_value=5, max_value=45, value=14, step=1)

    capital = st.number_input("Trading capital (₹)", min_value=10000, max_value=50000000, value=100000, step=10000)
    risk_pct = st.slider("Risk per trade (%)", min_value=0.25, max_value=3.0, value=1.0, step=0.25)
    max_leverage = st.slider("Max capital exposure (x)", min_value=0.5, max_value=5.0, value=1.0, step=0.5)
    brokerage_fee = st.number_input("Brokerage / order (₹)", min_value=0.0, max_value=20.0, value=0.0, step=5.0)

    with st.expander("Strategy parameters", icon=":material/psychology:"):
        score_threshold = st.slider("Min composite score", min_value=10, max_value=60, value=25, step=5)
        sl_atr_mult = st.slider("Default SL (x ATR)", min_value=1.0, max_value=2.5, value=1.5, step=0.1)
        rr_t2 = st.slider("Target T2 (R:R)", min_value=1.5, max_value=4.0, value=2.0, step=0.25)
        slippage_bps = st.number_input("Backtest slippage (bps)", min_value=0.0, max_value=25.0, value=2.0, step=0.5)
        use_trailing_be = st.toggle("Move SL to breakeven at T1", value=True)
        max_trades_day = st.number_input("Max trades / day", min_value=1, max_value=12, value=4, step=1)

    strategy_config = {
        **DEFAULT_STRATEGY_CONFIG,
        "score_threshold": float(score_threshold),
        "sl_atr_mult": float(sl_atr_mult),
        "rr_t2": float(rr_t2),
        "risk_pct": float(risk_pct),
        "max_leverage": float(max_leverage),
        "brokerage_per_order": float(brokerage_fee),
        "slippage_bps": float(slippage_bps),
        "use_trailing_breakeven": bool(use_trailing_be),
        "max_trades_per_day": int(max_trades_day),
    }

    selected_model = st.selectbox("Gemini analyst model", GEMINI_MODELS, index=0)
    use_gemini = st.toggle("Enable Gemini AI analyst", value=True)
    auto_live_ltp = st.toggle("Auto-sync paper LTP (15s)", value=True)

    if not st.session_state.kill_switch:
        if st.button("Emergency kill switch", type="primary", icon=":material/emergency:", width="stretch"):
            st.session_state.kill_switch = True
            st.rerun()
    else:
        st.error("Kill switch active — all orders locked.", icon=":material/block:")
        if st.button("Reset kill switch", icon=":material/restart_alt:", width="stretch"):
            st.session_state.kill_switch = False
            st.rerun()


# ---------------------------------------------------------------------------
# Header & live data loading
# ---------------------------------------------------------------------------
phase_label, session_ok, session_msg = classify_session_phase()
with st.container(horizontal=True, vertical_alignment="center"):
    st.title(f"{APP_TITLE}", icon=":material/candlestick_chart:", anchor=False)
    st.badge(stock_key, icon=":material/show_chart:", color="blue")
    st.badge(
        "PAPER MODE" if not is_live_mode else "LIVE MIS",
        icon=":material/science:" if not is_live_mode else ":material/bolt:",
        color="green" if not is_live_mode else "orange",
    )
    st.badge(
        phase_label,
        icon=":material/schedule:",
        color="green" if session_ok else "orange",
    )

st.caption(
    f"Trading symbol: `{active_meta.get('trd_symbol', active_meta['symbol'])}`  •  "
    f"Tick size: ₹{active_meta.get('tick_size', DEFAULT_TICK_SIZE):.2f}  •  "
    f"Timeframe: `{interval}` ({lookback_days}d)  •  {session_msg}"
)

meta_tuple = tuple(sorted(active_meta.items()))
cfg_tuple = tuple(sorted(strategy_config.items()))

with st.spinner("Syncing Kotak Neo candles, macro indices, fundamentals & news..."):
    df_all = load_candles(meta_tuple, interval, int(lookback_days))
    global_macro = load_global_macro()
    fundamentals = load_fundamentals(meta_tuple)
    all_news = load_news(active_meta["name"])

# Global macro ribbon
if global_macro:
    macro_cols = st.columns(len(global_macro))
    for i, (label, vals) in enumerate(global_macro.items()):
        macro_cols[i].metric(label, f"{vals['price']:,.2f}", f"{vals['chg_pct']:+.2f}%", border=True)


# ---------------------------------------------------------------------------
# Live Trade Confirmation Dialog (Safety Gate)
# ---------------------------------------------------------------------------
@st.dialog("Confirm live Kotak Neo MIS order", width="large")
def confirm_live_order_dialog(meta: dict, plan: dict):
    st.warning(
        "You are about to send a **real-money intraday MIS order** to Kotak Neo. "
        "Review every pre-flight check carefully before confirming.",
        title="Real-money execution guard",
        icon=":material/warning:",
    )

    try:
        live_client = get_authenticated_live_client()
        st.session_state.live_client_ready = True
        st.session_state.live_status_msg = "Authenticated (Live Session Ready)"
    except Exception as auth_err:
        st.error(f"Live authentication failed: {auth_err}", icon=":material/error:")
        return

    allow_after = st.checkbox("Allow testing pre-flight outside market hours (not recommended for real orders)")
    checks = live_broker.run_preflight_checks(
        live_client, meta, plan, kill_switch=st.session_state.kill_switch, allow_after_hours=allow_after
    )
    st.dataframe(
        pd.DataFrame(checks),
        hide_index=True,
        width="stretch",
        alt="Live order pre-flight safety check results",
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Action", plan["action"], border=True)
    c2.metric("Qty & notional", f"{plan['qty']}", f"₹{plan['entry'] * plan['qty']:,.0f}", border=True)
    c3.metric("Stop-loss (SL-L)", f"₹{plan['stop_loss']:,.2f}", f"Risk ₹{plan['risk_rs']:,.0f}", border=True)
    c4.metric("Target T2", f"₹{plan['exit_target']:,.2f}", f"Net R:R {plan['net_rr']:.2f}", border=True)

    entry_type = st.segmented_control(
        "Entry order type",
        ["Limit (L)", "Market (MKT)"],
        default="Limit (L)",
        required=True,
    )
    sl_buf_pct = st.number_input("SL-Limit buffer (%)", min_value=0.05, max_value=1.0, value=0.20, step=0.05) / 100.0
    all_passed = all(c["Passed"] for c in checks)
    ack = st.checkbox("I confirm the symbol, quantity, stop-loss, and intraday MIS risk for this real order.")

    if st.button(
        f"Submit live {plan['action']} + SL-L order",
        type="primary",
        disabled=not (all_passed and ack),
        width="stretch",
        icon=":material/bolt:",
    ):
        result = live_broker.place_mis_with_sl(
            live_client,
            meta,
            plan,
            use_limit_entry=(entry_type == "Limit (L)"),
            sl_buffer_pct=sl_buf_pct,
        )
        if result["entry_ok"] and result["sl_ok"]:
            st.success(
                f"Live entry & SL-L placed successfully! Entry: `{result['entry_resp']}` | SL: `{result['sl_resp']}`",
                icon=":material/check_circle:",
            )
        elif result["entry_ok"] and not result["sl_ok"]:
            st.error(
                f"Entry filled/accepted BUT SL-L order FAILED! Immediately place SL manually in Kotak Neo. "
                f"SL response: `{result['sl_resp']}`",
                icon=":material/error:",
            )
        else:
            st.error(f"Entry order rejected: `{result['entry_resp']}`", icon=":material/error:")


# ---------------------------------------------------------------------------
# Dynamic tabs (only selected tab computes expensive work)
# ---------------------------------------------------------------------------
tab_desk, tab_scanner, tab_tm, tab_intel, tab_live = st.tabs(
    [
        ":material/candlestick_chart: Trading desk",
        ":material/radar: Scanner",
        ":material/history: Time machine & backtest",
        ":material/newspaper: Fundamentals & news",
        ":material/verified_user: Live readiness",
    ],
    on_change="rerun",
)


# ===========================================================================
# TAB 1: TRADING DESK & LIVE PERSISTENT LEDGER
# ===========================================================================
if tab_desk.open:
    with tab_desk:
        if df_all.empty:
            st.error(
                f"No candles returned from Kotak Neo for `{stock_key}`. Check symbol or market feed connectivity.",
                icon=":material/error:",
            )
        else:
            last_ts = str(df_all["dt"].iloc[-1])
            with st.skeleton(height=120):
                plan = load_ai_plan(
                    sym_key=stock_key,
                    last_ts=last_ts,
                    interval=interval,
                    capital=float(capital),
                    use_gemini=use_gemini,
                    model_name=selected_model,
                    cfg_tuple=cfg_tuple,
                    meta_tuple=meta_tuple,
                    _df=df_all,
                    _macro=global_macro,
                    _news=all_news,
                    _fund=fundamentals,
                )

                # Row of 5 native bordered KPI cards
                k1, k2, k3, k4, k5 = st.columns(5)
                k1.metric(
                    "AI signal",
                    plan["action"],
                    f"Score {plan['composite_score']:+.1f} • {plan['confidence']}% conf",
                    delta_color="normal" if "BUY" in plan["action"] else ("inverse" if "SELL" in plan["action"] else "off"),
                    border=True,
                )
                entry_delta = (
                    f"{plan['qty']} qty • {plan['setup_type']}"
                    if plan["action"] in ("BUY (LONG)", "SELL (SHORT)")
                    else f"Trigger ₹{plan['trigger_entry']:,.2f}"
                )
                k2.metric("Entry / trigger", f"₹{plan['entry']:,.2f}", entry_delta, delta_color="off", border=True)
                k3.metric(
                    "Stop-loss (structural)",
                    f"₹{plan['stop_loss']:,.2f}",
                    f"Risk ₹{plan['risk_rs']:,.0f} ({risk_pct:.2f}%)",
                    delta_color="inverse",
                    border=True,
                )
                k4.metric(
                    "Targets T1 / T2 / T3",
                    f"₹{plan['exit_target']:,.2f}",
                    f"T1 ₹{plan['target_t1']:,.2f} • T3 ₹{plan['target_t3']:,.2f}",
                    delta_color="normal",
                    border=True,
                )
                k5.metric(
                    "Net est. profit (T2)",
                    f"₹{plan['net_expected_profit_rs']:,.2f}",
                    f"Net R:R {plan['net_rr']:.2f} • fees ₹{plan['est_charges_rs']:.0f}",
                    delta_color="normal" if plan["net_expected_profit_rs"] > 0 else "inverse",
                    border=True,
                )

            # AI Rationale & Setup card
            with st.card(
                f"AI trade thesis — {plan['regime']} ({plan['layer_agreement']})",
                icon=":material/psychology:",
                caption=f"Last candle: {last_ts} IST  •  Gross R:R {plan['gross_rr']:.2f}  •  BE move {plan['breakeven_move_pct']:.3f}%",
            ):
                st.markdown(plan["rationale"])
                if plan["confluence_notes"]:
                    badges = " ".join(f":blue-badge[{n}]" for n in plan["confluence_notes"])
                    st.markdown(badges)
                st.caption(f"Trailing rule: {plan['trailing_sl_rule']}")
                if plan["warnings"]:
                    st.warning(" • ".join(plan["warnings"]), icon=":material/info:")

            # Execution bar
            act1, act2, act3, act4 = st.columns([2, 1.4, 1.4, 1.6], vertical_alignment="bottom")
            can_execute = (not st.session_state.kill_switch) and (plan["action"] in ("BUY (LONG)", "SELL (SHORT)"))
            with act1:
                btn_label = f"Execute {plan['action']} ({'Paper' if not is_live_mode else 'Live MIS'})"
                if st.button(btn_label, type="primary", disabled=not can_execute, width="stretch", icon=":material/play_arrow:"):
                    if not is_live_mode:
                        placed = paper_broker.place_trade(stock_key, active_meta, plan, st.session_state.paper_trades)
                        st.toast(f"Paper trade opened: {placed['Side']} {placed['Qty']} {stock_key} @ ₹{placed['Entry']:,.2f}")
                    else:
                        confirm_live_order_dialog(active_meta, plan)
            with act2:
                osc_choice = st.selectbox("Lower panel", ["RSI (14)", "MACD (12,26,9)"], label_visibility="collapsed")
            with act3:
                show_st = st.toggle("SuperTrend", value=True)
            with act4:
                if st.button("Refresh live data", icon=":material/refresh:", width="stretch"):
                    st.cache_data.clear()
                    st.rerun()

            # Main 3-panel candlestick chart
            df_plot = plan["df_indicators"].tail(110)
            fig_main = build_trading_desk_chart(
                df_plot,
                stock_key,
                plan,
                oscillator=osc_choice,
                show_supertrend=show_st,
                show_key_levels=True,
                height=650,
            )
            st.plotly_chart(
                fig_main,
                width="stretch",
                alt=f"{stock_key} {interval} intraday candlestick chart with VWAP, EMAs, SuperTrend, and Entry/SL/Target zones",
            )

            # Factor breakdown + Live Paper Ledger
            c_left, c_right = st.columns([1.15, 2.25])
            with c_left:
                with st.card("Factor score breakdown", icon=":material/analytics:", caption="Weighted -100 to +100"):
                    st.plotly_chart(
                        build_factor_breakdown_chart(plan["breakdown"]),
                        width="stretch",
                        alt="Horizontal bar chart of weighted AI factor scores from -100 bearish to +100 bullish",
                    )
                    lvls = plan["key_levels"]
                    lvl_rows = [{"Level": k, "Price (₹)": v} for k, v in lvls.items() if v is not None]
                    st.dataframe(
                        pd.DataFrame(lvl_rows),
                        hide_index=True,
                        width="stretch",
                        alt="Key intraday structural price levels including PDH, PDL, Pivot, R1, S1, ORH, ORL, and VWAP",
                    )

            with c_right:
                with st.card(
                    "Paper trade ledger (auto SL / T1 trail / target)",
                    icon=":material/receipt_long:",
                    caption="Batch LTP sync every 15s • post-tax Indian intraday charges",
                ):
                    @st.fragment(run_every="15s" if auto_live_ltp else None)
                    def render_live_ledger():
                        trades = st.session_state.paper_trades
                        if not trades:
                            st.caption("No paper trades yet. Execute an actionable BUY/SELL signal to start tracking live P&L.")
                            return

                        open_trades = [t for t in trades if t.get("Status") == "OPEN"]
                        ltp_map = {}
                        if open_trades:
                            ltp_map = fetch_batch_ltp(
                                market_client,
                                [{"segment": t.get("Segment", "nse_cm"), "token": t.get("Token", "")} for t in open_trades],
                            )
                        _, total_net = paper_broker.mark_to_market(
                            trades,
                            ltp_map,
                            fallback_prices={stock_key: float(plan["entry"])},
                            brokerage_per_order=float(brokerage_fee),
                            use_trailing_breakeven=bool(use_trailing_be),
                        )

                        perf = compute_equity_metrics(trades, float(capital))
                        realized = perf["net_pnl"]
                        unrealized = round(total_net - realized, 2)

                        m1, m2, m3, m4 = st.columns(4)
                        m1.metric("Total net P&L", f"₹{total_net:,.2f}", delta_color="normal" if total_net >= 0 else "inverse")
                        m2.metric("Realized / unrealized", f"₹{realized:,.0f}", f"Open ₹{unrealized:,.0f}", delta_color="off")
                        m3.metric("Open / total", f"{len(open_trades)} / {len(trades)}")
                        m4.metric("Win rate", f"{perf['win_rate']:.1f}%", f"{perf['wins']}W / {perf['losses']}L", delta_color="off")

                        display_rows = []
                        for tr in trades:
                            display_rows.append(
                                {
                                    "ID": tr["id"],
                                    "Time": tr["Time"],
                                    "Symbol": tr["Symbol"],
                                    "Side": tr["Side"],
                                    "Qty": tr["Qty"],
                                    "Entry": tr["Entry"],
                                    "LTP / Exit": tr["Exit Price"] if tr["Status"] != "OPEN" else tr.get("Last LTP", tr["Entry"]),
                                    "SL": tr["Stop-Loss"],
                                    "T1": tr.get("Target T1", tr["Target"]),
                                    "T2": tr["Target"],
                                    "Status": tr["Status"],
                                    "Net P&L (₹)": tr.get("Net P&L (₹)", 0.0),
                                }
                            )
                        ledger_df = pd.DataFrame(display_rows)
                        st.dataframe(
                            ledger_df,
                            hide_index=True,
                            width="stretch",
                            alt="Paper trade ledger showing entry, stop-loss, targets, live LTP or exit price, status, and post-tax net P&L",
                        )

                        b1, b2, b3 = st.columns([1.4, 1.4, 1.2])
                        with b1:
                            if open_trades and st.button("Square off all open", icon=":material/close:", width="stretch"):
                                for tr in open_trades:
                                    k_ltp = f"{tr.get('Segment', 'nse_cm')}|{tr.get('Token', '')}"
                                    px = ltp_map.get(k_ltp) or tr.get("Last LTP") or float(tr["Entry"])
                                    paper_broker.close_trade(tr, px, "MANUAL EXIT", float(brokerage_fee))
                                paper_broker.save_trades(trades)
                                st.rerun()
                        with b2:
                            st.download_button(
                                "Export CSV",
                                data=ledger_df.to_csv(index=False).encode("utf-8"),
                                file_name="kotak_ai_paper_ledger.csv",
                                mime="text/csv",
                                icon=":material/download:",
                                width="stretch",
                            )
                        with b3:
                            if st.button("Clear closed", icon=":material/delete:", width="stretch"):
                                st.session_state.paper_trades = [t for t in trades if t.get("Status") == "OPEN"]
                                paper_broker.save_trades(st.session_state.paper_trades)
                                st.rerun()

                    render_live_ledger()


# ===========================================================================
# TAB 2: MULTI-STOCK OPPORTUNITY SCANNER
# ===========================================================================
if tab_scanner.open:
    with tab_scanner:
        st.subheader("Multi-stock opportunity scanner", icon=":material/radar:")
        st.caption(
            "Fetches candles and each stock's own fundamentals in parallel (fixes the old single-stock fundamentals bug) "
            "and ranks setups by conviction score."
        )

        if st.button("Scan watchlist now", type="primary", icon=":material/search:"):
            items = list(st.session_state.stock_catalog.items())
            progress = st.progress(0.0, text="Scanning watchlist equities...")
            results: list[dict] = []

            def _scan_one(item_pair):
                s_key, s_meta = item_pair
                s_df = fetch_kotak_candles(market_client, s_meta, interval=interval, lookback_days=min(10, int(lookback_days)))
                if len(s_df) < 30:
                    return None
                s_fund = fetch_company_fundamentals(s_meta)
                s_plan = generate_ai_trade_plan(
                    symbol=s_key,
                    df=s_df,
                    global_data=global_macro,
                    news_articles=[],
                    fundamentals=s_fund,
                    capital=float(capital),
                    use_gemini=False,
                    strategy_config=strategy_config,
                    segment=s_meta.get("segment", "nse_cm"),
                    tick_size=float(s_meta.get("tick_size", DEFAULT_TICK_SIZE)),
                    enforce_session_guard=True,
                )
                return {
                    "Stock": s_key,
                    "Signal": s_plan["action"],
                    "Setup": s_plan["setup_type"],
                    "Score": s_plan["composite_score"],
                    "Conf %": s_plan["confidence"],
                    "Entry (₹)": s_plan["entry"],
                    "SL (₹)": s_plan["stop_loss"],
                    "T1 (₹)": s_plan["target_t1"],
                    "T2 (₹)": s_plan["exit_target"],
                    "Net R:R": s_plan["net_rr"],
                    "Est. Gain %": s_plan["expected_gain_pct"],
                    "Qty": s_plan["qty"],
                }

            with ThreadPoolExecutor(max_workers=4) as pool:
                futures = [pool.submit(_scan_one, item) for item in items]
                for idx, fut in enumerate(futures):
                    try:
                        row = fut.result(timeout=25)
                        if row is not None:
                            results.append(row)
                    except Exception:
                        pass
                    progress.progress((idx + 1) / max(1, len(items)), text=f"Scanned {idx + 1}/{len(items)} equities")

            progress.empty()
            if results:
                st.session_state.last_scan_df = pd.DataFrame(results).sort_values(
                    by="Score", key=abs, ascending=False
                ).reset_index(drop=True)
            else:
                st.warning("No candle data returned during scan.")

        if st.session_state.last_scan_df is not None:
            scan_df = st.session_state.last_scan_df
            st.dataframe(
                scan_df,
                hide_index=True,
                width="stretch",
                alt="Ranked multi-stock scanner results showing signal, setup, score, entry, stop-loss, targets, net R:R, and position size",
            )
            pick_col, btn_col = st.columns([2, 1], vertical_alignment="bottom")
            with pick_col:
                chosen = st.selectbox("Open scanned stock in Trading Desk", scan_df["Stock"].tolist())
            with btn_col:
                if st.button("Load in desk", icon=":material/open_in_new:", width="stretch"):
                    st.session_state.active_stock = chosen
                    st.session_state.tm_index = None
                    st.rerun()


# ===========================================================================
# TAB 3: TIME MACHINE & CAUSAL AUTO-BACKTESTER
# ===========================================================================
if tab_tm.open:
    with tab_tm:
        st.subheader("Time machine & causal auto-backtester", icon=":material/history:")
        if len(df_all) < 55:
            st.warning("At least 55 historical candles are needed for Time Machine replay and backtesting.")
        else:
            df_feat_full = compute_candle_features(df_all)
            min_idx = 35
            max_idx = len(df_feat_full) - 2
            if st.session_state.tm_index is None or not (min_idx <= st.session_state.tm_index <= max_idx):
                st.session_state.tm_index = max(min_idx, len(df_feat_full) - 45)

            # Replay controls
            with st.card(
                "Point-in-time replay cursor",
                icon=":material/timeline:",
                caption="All technical indicators are strictly causal (zero future candle leakage). Toggle 'Reveal future' to grade the AI call.",
            ):
                ctrl1, ctrl2, ctrl3, ctrl4, ctrl5, ctrl6 = st.columns([0.9, 0.9, 0.9, 1.5, 1.0, 1.3], vertical_alignment="center")
                with ctrl1:
                    if st.button("Start", width="stretch"):
                        st.session_state.tm_index = min_idx
                        st.rerun()
                with ctrl2:
                    if st.button("−1 bar", width="stretch"):
                        st.session_state.tm_index = max(min_idx, st.session_state.tm_index - 1)
                        st.rerun()
                with ctrl3:
                    if st.button("+1 bar", width="stretch"):
                        st.session_state.tm_index = min(max_idx, st.session_state.tm_index + 1)
                        st.rerun()
                with ctrl4:
                    if st.button("Jump to next signal", icon=":material/fast_forward:", width="stretch"):
                        found_idx = None
                        for cand_i in range(st.session_state.tm_index + 1, max_idx + 1):
                            p_cand = evaluate_bar_signal(
                                stock_key,
                                df_feat_full.iloc[cand_i],
                                global_macro,
                                [],
                                fundamentals,
                                capital=float(capital),
                                use_gemini=False,
                                strategy_config=strategy_config,
                                segment=active_meta.get("segment", "nse_cm"),
                                tick_size=float(active_meta.get("tick_size", DEFAULT_TICK_SIZE)),
                                enforce_session_guard=True,
                            )
                            if p_cand["action"] in ("BUY (LONG)", "SELL (SHORT)"):
                                found_idx = cand_i
                                break
                        if found_idx is not None:
                            st.session_state.tm_index = found_idx
                            st.rerun()
                        else:
                            st.toast("No further actionable signal found after this bar.")
                with ctrl5:
                    if st.button("Latest", width="stretch"):
                        st.session_state.tm_index = max_idx
                        st.rerun()
                with ctrl6:
                    reveal_future = st.toggle("Reveal future outcome", value=True)

                tm_idx = st.slider(
                    "Replay candle index",
                    min_value=min_idx,
                    max_value=max_idx,
                    value=int(st.session_state.tm_index),
                    key="tm_slider",
                )
                st.session_state.tm_index = int(tm_idx)

                cursor_dt = df_feat_full.iloc[tm_idx]["dt"]
                cursor_date_str = pd.to_datetime(cursor_dt).strftime("%Y-%m-%d")
                use_pit_news = st.checkbox(f"Fetch historical headlines around {cursor_date_str} (point-in-time)")
                tm_news = []
                if use_pit_news:
                    cache_k = f"{active_meta['name']}|{cursor_date_str}"
                    if cache_k not in st.session_state.tm_news_cache:
                        st.session_state.tm_news_cache[cache_k] = fetch_point_in_time_news(
                            f"{active_meta['name']} share price India", as_of_date=cursor_date_str, limit=6
                        )
                    tm_news = st.session_state.tm_news_cache[cache_k]

            tm_plan = evaluate_bar_signal(
                symbol=stock_key,
                last=df_feat_full.iloc[tm_idx],
                global_data=global_macro,
                news_articles=tm_news,
                fundamentals=fundamentals,
                capital=float(capital),
                use_gemini=False,
                strategy_config=strategy_config,
                segment=active_meta.get("segment", "nse_cm"),
                tick_size=float(active_meta.get("tick_size", DEFAULT_TICK_SIZE)),
                enforce_session_guard=True,
            )

            # Time Machine Scorecard
            tm_past = df_feat_full.iloc[max(0, tm_idx - 80) : tm_idx + 1]
            tm_future = df_feat_full.iloc[tm_idx + 1 : min(len(df_feat_full), tm_idx + 45)] if reveal_future else None

            t1_c, t2_c, t3_c, t4_c, t5_c = st.columns(5)
            t1_c.metric("Replay timestamp", pd.to_datetime(cursor_dt).strftime("%d %b %H:%M"), tm_plan["session_phase"], delta_color="off", border=True)
            t2_c.metric("AI call at bar", tm_plan["action"], f"Score {tm_plan['composite_score']:+.1f}", delta_color="off", border=True)
            t3_c.metric("Entry / SL", f"₹{tm_plan['entry']:,.2f}", f"SL ₹{tm_plan['stop_loss']:,.2f}", delta_color="inverse", border=True)
            t4_c.metric("T1 / T2 target", f"₹{tm_plan['exit_target']:,.2f}", f"T1 ₹{tm_plan['target_t1']:,.2f}", delta_color="normal", border=True)

            if reveal_future:
                outcome = simulate_trade_outcome(
                    df_feat=df_feat_full,
                    entry_idx=tm_idx,
                    plan=tm_plan,
                    segment=active_meta.get("segment", "nse_cm"),
                    brokerage_per_order=float(brokerage_fee),
                    slippage_bps=float(slippage_bps),
                    use_trailing_breakeven=bool(use_trailing_be),
                )
                t5_c.metric(
                    "Actual outcome",
                    outcome["Status"],
                    f"Net ₹{outcome['Net P&L (₹)']:+,.2f} ({outcome['Bars Held']} bars)",
                    delta_color="normal" if outcome["Net P&L (₹)"] > 0 else "inverse",
                    border=True,
                )
            else:
                t5_c.metric("Actual outcome", "Hidden", "Toggle reveal to grade", delta_color="off", border=True)

            st.plotly_chart(
                build_trading_desk_chart(
                    tm_past,
                    f"{stock_key} @ {pd.to_datetime(cursor_dt).strftime('%d %b %H:%M IST')}",
                    tm_plan,
                    oscillator="RSI (14)",
                    show_supertrend=True,
                    show_key_levels=True,
                    future_df=tm_future,
                    height=560,
                ),
                width="stretch",
                alt=f"Time machine replay chart for {stock_key} as of {cursor_dt}",
            )

            # Fast Full-History Causal Auto-Backtest
            st.subheader("Full-history causal auto-backtest", icon=":material/query_stats:")
            st.caption(
                "Simulates every eligible signal bar with zero overlapping positions, conservative SL-before-target intra-bar check, "
                "T1 breakeven trailing stop, 15:15 IST square-off, Indian statutory taxes, and slippage. "
                "Caveat: live macro/fundamental snapshots are held constant across the window (no free historical archive)."
            )

            if st.button("Run full auto-backtest", type="primary", icon=":material/play_circle:"):
                with st.spinner("Running fast causal backtest..."):
                    st.session_state.last_backtest = run_causal_backtest(
                        symbol=stock_key,
                        df=df_all,
                        global_data=global_macro,
                        fundamentals=fundamentals,
                        starting_capital=float(capital),
                        strategy_config=strategy_config,
                        segment=active_meta.get("segment", "nse_cm"),
                        tick_size=float(active_meta.get("tick_size", DEFAULT_TICK_SIZE)),
                        df_feat=df_feat_full,
                    )

            bt = st.session_state.last_backtest
            if bt is not None:
                m = bt["metrics"]
                b1, b2, b3, b4, b5, b6 = st.columns(6)
                b1.metric("Trades", f"{m['total_trades']}", f"{m['wins']}W / {m['losses']}L", delta_color="off", border=True)
                b2.metric("Win rate", f"{m['win_rate']:.1f}%", border=True)
                b3.metric("Net P&L", f"₹{m['net_pnl']:,.2f}", f"{m['return_pct']:+.2f}%", delta_color="normal" if m["net_pnl"] >= 0 else "inverse", border=True)
                b4.metric("Profit factor", f"{m['profit_factor']:.2f}", border=True)
                b5.metric("Max drawdown", f"{m['max_drawdown_pct']:.2f}%", border=True)
                b6.metric("Expectancy / trade", f"₹{m['expectancy_rs']:,.2f}", f"Fees ₹{m['total_charges']:,.0f}", delta_color="off", border=True)

                if not bt["equity_df"].empty:
                    st.plotly_chart(
                        build_equity_curve_chart(bt["equity_df"], float(capital)),
                        width="stretch",
                        alt=f"Backtest net equity curve and drawdown chart for {stock_key}",
                    )
                if not bt["trades_df"].empty:
                    st.dataframe(
                        bt["trades_df"].drop(columns=["Exit Index"], errors="ignore"),
                        hide_index=True,
                        width="stretch",
                        alt="Trade-by-trade intraday backtest log showing entry, stop-loss, targets, exit reason, charges, and net P&L",
                    )
                    st.download_button(
                        "Export backtest CSV",
                        data=bt["trades_df"].to_csv(index=False).encode("utf-8"),
                        file_name=f"backtest_{active_meta['symbol']}_{interval}.csv",
                        mime="text/csv",
                        icon=":material/download:",
                    )
                else:
                    st.info("No trades triggered under current strategy parameters. Try lowering 'Min composite score' in the sidebar.")


# ===========================================================================
# TAB 4: FUNDAMENTALS, MACRO & NEWS INTELLIGENCE
# ===========================================================================
if tab_intel.open:
    with tab_intel:
        st.subheader(f"Fundamentals & news intelligence — {active_meta['name']}", icon=":material/newspaper:")

        f1, f2, f3, f4, f5 = st.columns(5)
        f1.metric("Market cap (₹ Cr)", f"{fundamentals.get('Market Cap (₹ Cr)', 0):,.0f}", border=True)
        f2.metric("Trailing P/E", f"{fundamentals.get('Trailing PE', 0):.2f}", border=True)
        f3.metric("ROE (%)", f"{fundamentals.get('ROE (%)', 0):.2f}%", border=True)
        f4.metric("Earnings growth", f"{fundamentals.get('Earnings Growth (%)', 0):.2f}%", border=True)
        f5.metric("Debt / equity", f"{fundamentals.get('Debt/Equity', 0):.2f}", border=True)

        left_i, right_i = st.columns([1.2, 2.0])
        with left_i:
            with st.card("Company profile & ratios", icon=":material/business:"):
                profile_rows = [
                    {"Metric": k, "Value": f"{v:,.2f}" if isinstance(v, (int, float)) else str(v)}
                    for k, v in fundamentals.items()
                    if k != "Summary"
                ]
                st.dataframe(
                    pd.DataFrame(profile_rows),
                    hide_index=True,
                    width="stretch",
                    alt="Company fundamental ratios and valuation metrics",
                )
                if fundamentals.get("Summary"):
                    st.caption(fundamentals["Summary"])

        with right_i:
            with st.card("Latest stock & macro headlines", icon=":material/article:", caption="Deterministic keyword sentiment tags"):
                if not all_news:
                    st.caption("No RSS headlines returned.")
                else:
                    for art in all_news:
                        lbl = art.get("sentiment_label", "Neutral")
                        color = "green" if lbl == "Bullish" else ("red" if lbl == "Bearish" else "gray")
                        with st.container(border=True):
                            h_top, h_badge = st.columns([4.5, 1.0], vertical_alignment="center")
                            with h_top:
                                link = art.get("link", "")
                                title = art.get("title", "Headline")
                                st.markdown(f"[{title}]({link})" if link else title)
                                st.caption(f"{art.get('source', 'News')}  •  {art.get('published', '')}")
                            with h_badge:
                                st.badge(lbl, color=color)


# ===========================================================================
# TAB 5: LIVE TRADE READINESS & IMPLEMENTATION GUIDE
# ===========================================================================
if tab_live.open:
    with tab_live:
        st.subheader("Live trading readiness — Kotak Neo API", icon=":material/verified_user:")
        st.caption("Secrets are checked locally for presence only and never printed or logged.")

        env_rows = check_env_readiness()
        st.dataframe(
            pd.DataFrame(env_rows),
            hide_index=True,
            width="stretch",
            alt="Checklist of required Kotak Neo live trading environment variables and optional Gemini API key",
        )

        auth_col, info_col = st.columns([1.4, 2.0])
        with auth_col:
            with st.card("Live broker session test", icon=":material/vpn_key:", caption=st.session_state.live_status_msg):
                if st.button("Authenticate & inspect live account", type="primary", icon=":material/login:", width="stretch"):
                    try:
                        lc = get_authenticated_live_client()
                        st.session_state.live_client_ready = True
                        st.session_state.live_status_msg = f"Connected at {datetime.now().strftime('%H:%M:%S IST')}"
                        st.success("TOTP + MPIN authentication succeeded!", icon=":material/check_circle:")
                        lim = lc.limits()
                        pos = lc.positions()
                        ords = lc.order_report()
                        with st.expander("Available limits / margin"):
                            st.json(lim)
                        with st.expander("Open live positions"):
                            st.json(pos)
                        with st.expander("Today's order book"):
                            st.json(ords)
                    except Exception as err:
                        st.session_state.live_client_ready = False
                        st.session_state.live_status_msg = "Authentication failed"
                        st.error(f"Live auth failed: {err}", icon=":material/error:")

                audit_rows = live_broker.load_audit_log()
                st.caption(f"Live orders logged locally (`live_orders_audit.json`, gitignored): **{len(audit_rows)}**")
                if audit_rows:
                    st.dataframe(
                        pd.DataFrame(audit_rows).head(15),
                        hide_index=True,
                        width="stretch",
                        alt="Recent live order audit log",
                    )

        with info_col:
            with st.card("Checklist before switching from paper to live", icon=":material/checklist:"):
                st.markdown(
                    """
                    1. **Kotak Neo API credentials (`.env`)**: `KOTAK_CONSUMER_KEY`, `KOTAK_MOBILE` (`+91...`), `KOTAK_UCC`, `KOTAK_TOTP_SECRET` (Base32), and 6-digit `KOTAK_MPIN`.
                    2. **Static IP & SEBI retail algo compliance**: Register your static IP in the Kotak Neo API portal if required for automated/semi-automated order placement and keep rate limits well within exchange caps.
                    3. **Exact trading symbol (`pTrdSymbol`)**: NSE cash orders require `-EQ` (e.g., `HDFCBANK-EQ`), already fixed in this version via `search_kotak_stocks`.
                    4. **Order safety**: This terminal uses **Limit entry (`L`) + Stop-Loss Limit (`SL`)** with ₹0.05 tick rounding and a configurable buffer instead of unprotected naked market orders.
                    5. **Target / OCO handling**: Kotak Neo MIS cash API does not guarantee atomic OCO bracket exit across separate legs — monitor open live positions via Kotak Neo WebSocket order feed or cancel the unused leg immediately when SL/Target fills.
                    6. **Recommended rollout**: Run **20–30 paper trades** across trending and choppy days → validate positive net post-tax expectancy → start live with **1 share / ₹500 max risk** before scaling capital.
                    """
                )

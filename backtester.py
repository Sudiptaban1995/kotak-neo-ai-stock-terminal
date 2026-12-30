"""Fast causal intraday backtester and Time Machine outcome evaluator."""

from __future__ import annotations

import pandas as pd

from ai_predictor import compute_candle_features, evaluate_bar_signal
from config import AUTO_SQUARE_OFF_IST, DEFAULT_STRATEGY_CONFIG, DEFAULT_TICK_SIZE
from risk_manager import calc_indian_intraday_charges, compute_equity_metrics


def simulate_trade_outcome(
    df_feat: pd.DataFrame,
    entry_idx: int,
    plan: dict,
    segment: str = "nse_cm",
    brokerage_per_order: float = 0.0,
    slippage_bps: float = 2.0,
    use_trailing_breakeven: bool = True,
) -> dict:
    """Walks forward causally from entry_idx + 1 until SL, T2, trailing BE, or 15:15 IST square-off."""
    entry_row = df_feat.iloc[entry_idx]
    entry_date = entry_row["session_date"]
    is_buy = "BUY" in plan["action"] or (plan["action"] not in ("BUY (LONG)", "SELL (SHORT)") and plan["bias"] == "BULLISH")
    entry_p = float(plan["entry"])
    sl_p = float(plan["stop_loss"])
    t1_p = float(plan["target_t1"])
    t2_p = float(plan["exit_target"])
    qty = int(plan["qty"])

    active_sl = sl_p
    t1_hit = False
    exit_idx = entry_idx
    exit_p = entry_p
    exit_reason = "OPEN / END OF DATA"

    slip_factor = float(slippage_bps) / 10000.0
    eff_entry = entry_p * (1.0 + slip_factor) if is_buy else entry_p * (1.0 - slip_factor)

    for j in range(entry_idx + 1, len(df_feat)):
        bar = df_feat.iloc[j]
        bar_dt = pd.to_datetime(bar["dt"])
        # New session gap protection: exit at previous close if session flipped
        if bar["session_date"] != entry_date:
            prev_bar = df_feat.iloc[j - 1]
            exit_idx = j - 1
            exit_p = float(prev_bar["close"])
            exit_reason = "EOD SQUARE-OFF"
            break

        hi = float(bar["high"])
        lo = float(bar["low"])
        cl = float(bar["close"])
        exit_idx = j

        # Conservative intra-bar order: check stop-loss FIRST before target
        if is_buy:
            if lo <= active_sl:
                exit_p = active_sl
                exit_reason = "TRAILING BE" if (t1_hit and abs(active_sl - entry_p) < 1e-6) else "SL HIT"
                break
            if hi >= t2_p:
                exit_p = t2_p
                exit_reason = "TARGET T2 HIT"
                break
            if not t1_hit and hi >= t1_p:
                t1_hit = True
                if use_trailing_breakeven:
                    active_sl = entry_p
        else:
            if hi >= active_sl:
                exit_p = active_sl
                exit_reason = "TRAILING BE" if (t1_hit and abs(active_sl - entry_p) < 1e-6) else "SL HIT"
                break
            if lo <= t2_p:
                exit_p = t2_p
                exit_reason = "TARGET T2 HIT"
                break
            if not t1_hit and lo <= t1_p:
                t1_hit = True
                if use_trailing_breakeven:
                    active_sl = entry_p

        if bar_dt.time() >= AUTO_SQUARE_OFF_IST:
            exit_p = cl
            exit_reason = "15:15 SQUARE-OFF"
            break

    if exit_reason == "OPEN / END OF DATA" and exit_idx > entry_idx:
        exit_p = float(df_feat.iloc[exit_idx]["close"])

    eff_exit = exit_p * (1.0 - slip_factor) if is_buy else exit_p * (1.0 + slip_factor)
    gross_pnl = (eff_exit - eff_entry) * qty if is_buy else (eff_entry - eff_exit) * qty
    buy_val = (eff_entry * qty) if is_buy else (eff_exit * qty)
    sell_val = (eff_exit * qty) if is_buy else (eff_entry * qty)
    charges = calc_indian_intraday_charges(buy_val, sell_val, segment, brokerage_per_order)
    net_pnl = round(gross_pnl - charges, 2)

    return {
        "Entry Time": str(entry_row["dt"]),
        "Exit Time": str(df_feat.iloc[exit_idx]["dt"]),
        "Exit Index": exit_idx,
        "Side": "BUY (LONG)" if is_buy else "SELL (SHORT)",
        "Setup": plan["setup_type"],
        "Score": plan["composite_score"],
        "Qty": qty,
        "Entry": round(entry_p, 2),
        "SL": round(sl_p, 2),
        "T1": round(t1_p, 2),
        "T2": round(t2_p, 2),
        "Exit": round(exit_p, 2),
        "T1 Hit": "Yes" if t1_hit else "No",
        "Bars Held": exit_idx - entry_idx,
        "Status": exit_reason,
        "Gross P&L (₹)": round(gross_pnl, 2),
        "Charges (₹)": charges,
        "Net P&L (₹)": net_pnl,
    }


def run_causal_backtest(
    symbol: str,
    df: pd.DataFrame,
    global_data: dict,
    fundamentals: dict,
    starting_capital: float = 100000.0,
    strategy_config: dict | None = None,
    segment: str = "nse_cm",
    tick_size: float = DEFAULT_TICK_SIZE,
    df_feat: pd.DataFrame | None = None,
) -> dict:
    """Runs a fast O(N) causal intraday backtest across the loaded candle history.

    Note: Technical indicators & price exits are strictly causal point-in-time.
    Because historical macro/fundamentals snapshots aren't archived in free feeds,
    set `macro_neutral` or interpret macro/fundamental weighting with that caveat.
    """
    cfg = {**DEFAULT_STRATEGY_CONFIG, **(strategy_config or {})}
    if df_feat is None:
        df_feat = compute_candle_features(df)

    trades: list[dict] = []
    equity = float(starting_capital)
    equity_curve: list[dict] = [
        {"Time": str(df_feat.iloc[0]["dt"]), "Equity (₹)": equity, "Drawdown (%)": 0.0}
    ]
    peak = equity

    trades_per_day: dict[str, int] = {}
    daily_pnl: dict[str, float] = {}
    max_trades_day = int(cfg.get("max_trades_per_day", 4))
    max_daily_loss = float(starting_capital) * (float(cfg.get("daily_max_loss_pct", 3.0)) / 100.0)

    i = 30
    while i < len(df_feat) - 2:
        row = df_feat.iloc[i]
        day = str(row["session_date"])
        if trades_per_day.get(day, 0) >= max_trades_day:
            i += 1
            continue
        if daily_pnl.get(day, 0.0) <= -max_daily_loss:
            i += 1
            continue

        plan = evaluate_bar_signal(
            symbol=symbol,
            last=row,
            global_data=global_data,
            news_articles=[],
            fundamentals=fundamentals,
            capital=max(1000.0, equity),
            use_gemini=False,
            strategy_config=cfg,
            segment=segment,
            tick_size=tick_size,
            enforce_session_guard=True,
        )

        if plan["action"] in ("BUY (LONG)", "SELL (SHORT)") and plan["qty"] > 0:
            outcome = simulate_trade_outcome(
                df_feat=df_feat,
                entry_idx=i,
                plan=plan,
                segment=segment,
                brokerage_per_order=float(cfg.get("brokerage_per_order", 0.0)),
                slippage_bps=float(cfg.get("slippage_bps", 2.0)),
                use_trailing_breakeven=bool(cfg.get("use_trailing_breakeven", True)),
            )
            trades.append(outcome)
            trades_per_day[day] = trades_per_day.get(day, 0) + 1
            daily_pnl[day] = daily_pnl.get(day, 0.0) + outcome["Net P&L (₹)"]
            equity = round(equity + outcome["Net P&L (₹)"], 2)
            peak = max(peak, equity)
            dd_pct = round(((peak - equity) / peak) * 100.0, 2) if peak > 0 else 0.0
            equity_curve.append({"Time": outcome["Exit Time"], "Equity (₹)": equity, "Drawdown (%)": -dd_pct})
            # Jump past exit candle (no overlapping positions)
            i = max(i + 1, int(outcome["Exit Index"]) + 1)
        else:
            i += 1

    metrics = compute_equity_metrics(trades, starting_capital)
    return {
        "metrics": metrics,
        "trades": trades,
        "trades_df": pd.DataFrame(trades),
        "equity_df": pd.DataFrame(equity_curve),
        "df_feat": df_feat,
    }

"""Risk sizing, tick rounding, Indian intraday charge model, and session guards."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import math

from config import (
    AUTO_SQUARE_OFF_IST,
    DEFAULT_TICK_SIZE,
    MARKET_CLOSE_IST,
    MARKET_OPEN_IST,
    NEW_ENTRY_CUTOFF_IST,
    OPENING_CHOP_END_IST,
)

IST = timezone(timedelta(hours=5, minutes=30))


def round_to_tick(price: float, tick_size: float = DEFAULT_TICK_SIZE) -> float:
    """Rounds a price to the nearest exchange tick (default ₹0.05 for NSE/BSE EQ)."""
    if tick_size <= 0:
        return round(float(price), 2)
    return round(round(float(price) / tick_size) * tick_size, 2)


def get_ist_now() -> datetime:
    """Current naive timestamp in Asia/Kolkata (IST)."""
    return datetime.now(IST).replace(tzinfo=None)


def classify_session_phase(dt: datetime | None = None) -> tuple[str, bool, str]:
    """Classifies an IST timestamp into an intraday session phase.

    Returns:
        (phase_label, allow_new_entry, guidance_message)
    """
    ts = dt if dt is not None else get_ist_now()
    if ts.weekday() >= 5:
        return "Market Closed (Weekend)", False, "NSE/BSE equity market is closed on weekends."
    t = ts.time()
    if t < MARKET_OPEN_IST or t >= MARKET_CLOSE_IST:
        return "After Hours", False, "Market hours are 09:15–15:30 IST. Live MIS orders are blocked."
    if t < OPENING_CHOP_END_IST:
        return "Opening Volatility (09:15–09:20)", False, "Wait for initial 5-min auction spread to settle."
    if t < NEW_ENTRY_CUTOFF_IST:
        return "Prime Intraday Window", True, "Normal intraday liquidity and momentum regime."
    if t < AUTO_SQUARE_OFF_IST:
        return "Late Session (Cutoff Passed)", False, "Past 14:45 IST entry cutoff; manage open trades only."
    return "Square-Off Window (15:15–15:30)", False, "MIS positions must be squared off before broker RMS close."


def calc_indian_intraday_charges(
    buy_val: float,
    sell_val: float,
    segment: str = "nse_cm",
    brokerage_per_order: float = 0.0,
) -> float:
    """Calculates realistic Indian intraday equity statutory taxes + brokerage.

    Includes Brokerage (capped at 0.03% per leg or flat per order), STT (0.025% sell),
    Exchange Transaction Charge, SEBI Turnover Fee, Stamp Duty (0.003% buy), and 18% GST.
    """
    buy_val = max(0.0, float(buy_val))
    sell_val = max(0.0, float(sell_val))
    if buy_val == 0.0 and sell_val == 0.0:
        return 0.0
    turnover = buy_val + sell_val
    brokerage = min(brokerage_per_order, 0.0003 * buy_val) + min(brokerage_per_order, 0.0003 * sell_val)
    stt = round(0.00025 * sell_val)
    exch_rate = 0.0000307 if segment == "nse_cm" else 0.000375
    exch_txn = exch_rate * turnover
    sebi_fee = 0.000001 * turnover
    stamp_duty = round(0.00003 * buy_val)
    gst = 0.18 * (brokerage + exch_txn + sebi_fee)
    return round(brokerage + stt + exch_txn + sebi_fee + stamp_duty + gst, 2)


def calc_position_size(
    capital: float,
    entry: float,
    stop_loss: float,
    risk_pct: float = 1.0,
    max_leverage: float = 1.0,
) -> tuple[int, float]:
    """Sizes intraday quantity using BOTH risk-per-trade and max notional exposure cap.

    Returns:
        (quantity, actual_risk_rs)
    """
    if capital <= 0 or entry <= 0:
        return 0, 0.0
    risk_per_share = max(abs(entry - stop_loss), 0.05)
    risk_budget = capital * (max(0.1, float(risk_pct)) / 100.0)
    qty_by_risk = int(math.floor(risk_budget / risk_per_share))
    max_notional = capital * max(0.25, float(max_leverage))
    qty_by_cap = int(math.floor(max_notional / entry))
    qty = max(1, min(qty_by_risk, qty_by_cap)) if qty_by_cap >= 1 else 0
    return qty, round(qty * risk_per_share, 2)


def calc_sl_limit_price(
    trigger_price: float,
    is_long_entry: bool,
    buffer_pct: float = 0.002,
    tick_size: float = DEFAULT_TICK_SIZE,
) -> float:
    """Computes a safe limit price for a stop-loss (SL-L) exit order.

    For a LONG position, the SL exit is a SELL order -> limit price slightly below trigger.
    For a SHORT position, the SL exit is a BUY order -> limit price slightly above trigger.
    """
    buffer = max(tick_size * 2, trigger_price * buffer_pct)
    limit = (trigger_price - buffer) if is_long_entry else (trigger_price + buffer)
    return max(tick_size, round_to_tick(limit, tick_size))


def calc_trade_economics(
    entry: float,
    stop_loss: float,
    target: float,
    qty: int,
    is_buy: bool,
    segment: str = "nse_cm",
    brokerage_per_order: float = 0.0,
    slippage_bps: float = 0.0,
) -> dict:
    """Computes gross/net profit, charges, slippage, gross R:R, and net post-tax R:R."""
    if qty <= 0 or entry <= 0:
        return {
            "gross_profit": 0.0,
            "gross_risk": 0.0,
            "charges_target": 0.0,
            "charges_sl": 0.0,
            "slippage_rs": 0.0,
            "net_profit": 0.0,
            "net_risk": 0.0,
            "gross_rr": 0.0,
            "net_rr": 0.0,
            "breakeven_move_pct": 0.0,
        }

    slip_per_leg = entry * (slippage_bps / 10000.0)
    total_slip = round(2.0 * slip_per_leg * qty, 2)

    gross_profit = abs(target - entry) * qty
    gross_risk = abs(entry - stop_loss) * qty

    if is_buy:
        tgt_charges = calc_indian_intraday_charges(entry * qty, target * qty, segment, brokerage_per_order)
        sl_charges = calc_indian_intraday_charges(entry * qty, stop_loss * qty, segment, brokerage_per_order)
    else:
        tgt_charges = calc_indian_intraday_charges(target * qty, entry * qty, segment, brokerage_per_order)
        sl_charges = calc_indian_intraday_charges(stop_loss * qty, entry * qty, segment, brokerage_per_order)

    net_profit = round(gross_profit - tgt_charges - total_slip, 2)
    net_risk = round(gross_risk + sl_charges + total_slip, 2)
    gross_rr = round(gross_profit / gross_risk, 2) if gross_risk > 0 else 0.0
    net_rr = round(net_profit / net_risk, 2) if net_risk > 0 else 0.0
    be_pct = round(((tgt_charges + total_slip) / (entry * qty)) * 100.0, 3)

    return {
        "gross_profit": round(gross_profit, 2),
        "gross_risk": round(gross_risk, 2),
        "charges_target": tgt_charges,
        "charges_sl": sl_charges,
        "slippage_rs": total_slip,
        "net_profit": net_profit,
        "net_risk": net_risk,
        "gross_rr": gross_rr,
        "net_rr": net_rr,
        "breakeven_move_pct": be_pct,
    }


def compute_equity_metrics(trades: list[dict], starting_capital: float) -> dict:
    """Computes summary performance metrics from closed trades with 'Net P&L (₹)'."""
    closed = [t for t in trades if t.get("Status") not in ("OPEN", "PENDING")]
    if not closed:
        return {
            "total_trades": 0,
            "wins": 0,
            "losses": 0,
            "win_rate": 0.0,
            "gross_pnl": 0.0,
            "total_charges": 0.0,
            "net_pnl": 0.0,
            "return_pct": 0.0,
            "profit_factor": 0.0,
            "max_drawdown_pct": 0.0,
            "expectancy_rs": 0.0,
            "avg_win": 0.0,
            "avg_loss": 0.0,
            "best_trade": 0.0,
            "worst_trade": 0.0,
        }

    pnls = [float(t.get("Net P&L (₹)", 0.0)) for t in closed]
    gross_total = sum(float(t.get("Gross P&L (₹)", t.get("Net P&L (₹)", 0.0))) for t in closed)
    charges_total = sum(float(t.get("Charges (₹)", 0.0)) for t in closed)
    wins = [p for p in pnls if p > 0]
    losses = [p for p in pnls if p <= 0]

    equity = [starting_capital]
    for p in pnls:
        equity.append(equity[-1] + p)

    peak = equity[0]
    max_dd = 0.0
    for val in equity:
        if val > peak:
            peak = val
        if peak > 0:
            dd = ((peak - val) / peak) * 100.0
            if dd > max_dd:
                max_dd = dd

    sum_wins = sum(wins)
    sum_losses = abs(sum(losses))
    profit_factor = round(sum_wins / sum_losses, 2) if sum_losses > 0 else (99.9 if sum_wins > 0 else 0.0)
    net_pnl = round(sum(pnls), 2)

    return {
        "total_trades": len(closed),
        "wins": len(wins),
        "losses": len(losses),
        "win_rate": round((len(wins) / len(closed)) * 100.0, 1),
        "gross_pnl": round(gross_total, 2),
        "total_charges": round(charges_total, 2),
        "net_pnl": net_pnl,
        "return_pct": round((net_pnl / starting_capital) * 100.0, 2) if starting_capital > 0 else 0.0,
        "profit_factor": profit_factor,
        "max_drawdown_pct": round(max_dd, 2),
        "expectancy_rs": round(net_pnl / len(closed), 2),
        "avg_win": round(sum_wins / len(wins), 2) if wins else 0.0,
        "avg_loss": round(sum(losses) / len(losses), 2) if losses else 0.0,
        "best_trade": round(max(pnls), 2),
        "worst_trade": round(min(pnls), 2),
    }

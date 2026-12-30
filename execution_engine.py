"""Unified Paper & Kotak Neo Live Execution Engine with pre-trade safety gates."""

from __future__ import annotations

from datetime import datetime
import json
import os
import time
from typing import Any

from config import DEFAULT_TICK_SIZE, LEDGER_FILE, LIVE_AUDIT_FILE
from risk_manager import (
    calc_indian_intraday_charges,
    calc_sl_limit_price,
    classify_session_phase,
    round_to_tick,
)


def _read_json_list(path: str) -> list[dict]:
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
                return data if isinstance(data, list) else []
        except Exception:
            return []
    return []


def _write_json_list(path: str, rows: list[dict]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)


class PaperBroker:
    """Persistent simulated intraday broker supporting T1 trailing BE, SL, target & taxes."""

    def __init__(self, ledger_path: str = LEDGER_FILE):
        self.ledger_path = ledger_path

    def load_trades(self) -> list[dict]:
        return _read_json_list(self.ledger_path)

    def save_trades(self, trades: list[dict]) -> None:
        _write_json_list(self.ledger_path, trades)

    def place_trade(self, symbol_key: str, meta: dict, plan: dict, trades: list[dict]) -> dict:
        new_trade = {
            "id": f"P-{int(time.time() * 1000)}",
            "Time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "Symbol": symbol_key,
            "TrdSymbol": meta.get("trd_symbol", meta.get("symbol", symbol_key)),
            "Segment": meta.get("segment", "nse_cm"),
            "Token": str(meta.get("token", "")),
            "Side": plan["action"],
            "Setup": plan.get("setup_type", "Manual"),
            "Qty": int(plan["qty"]),
            "Entry": float(plan["entry"]),
            "Initial SL": float(plan["stop_loss"]),
            "Stop-Loss": float(plan["stop_loss"]),
            "Target T1": float(plan.get("target_t1", plan["exit_target"])),
            "Target": float(plan["exit_target"]),
            "T1 Hit": False,
            "Status": "OPEN",
            "Exit Price": None,
            "Exit Time": None,
            "Gross P&L (₹)": 0.0,
            "Charges (₹)": 0.0,
            "Net P&L (₹)": 0.0,
        }
        trades.insert(0, new_trade)
        self.save_trades(trades)
        return new_trade

    def close_trade(
        self,
        trade: dict,
        exit_price: float,
        reason: str = "MANUAL EXIT",
        brokerage_per_order: float = 0.0,
    ) -> dict:
        is_buy = "BUY" in str(trade.get("Side", ""))
        qty = int(trade["Qty"])
        entry = float(trade["Entry"])
        exit_p = round(float(exit_price), 2)
        gross = (exit_p - entry) * qty if is_buy else (entry - exit_p) * qty
        buy_val = (entry * qty) if is_buy else (exit_p * qty)
        sell_val = (exit_p * qty) if is_buy else (entry * qty)
        charges = calc_indian_intraday_charges(buy_val, sell_val, trade.get("Segment", "nse_cm"), brokerage_per_order)
        net = round(gross - charges, 2)

        trade["Status"] = reason
        trade["Exit Price"] = exit_p
        trade["Exit Time"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        trade["Gross P&L (₹)"] = round(gross, 2)
        trade["Charges (₹)"] = charges
        trade["Net P&L (₹)"] = net
        return trade

    def mark_to_market(
        self,
        trades: list[dict],
        ltp_map: dict[str, float],
        fallback_prices: dict[str, float] | None = None,
        brokerage_per_order: float = 0.0,
        use_trailing_breakeven: bool = True,
    ) -> tuple[bool, float]:
        """Updates open trades against latest LTP map, triggering T1 BE trail, SL, or Target."""
        changed = False
        total_net = 0.0
        fallbacks = fallback_prices or {}

        for tr in trades:
            if tr.get("Status") == "OPEN":
                seg = tr.get("Segment", "nse_cm")
                tok = str(tr.get("Token", ""))
                key = f"{seg}|{tok}"
                ltp = ltp_map.get(key) or fallbacks.get(tr.get("Symbol", "")) or float(tr["Entry"])
                is_buy = "BUY" in str(tr.get("Side", ""))
                qty = int(tr["Qty"])
                entry = float(tr["Entry"])
                sl = float(tr["Stop-Loss"])
                t1 = float(tr.get("Target T1", tr["Target"]))
                tgt = float(tr["Target"])

                hit_t1 = (ltp >= t1) if is_buy else (ltp <= t1)
                if hit_t1 and not tr.get("T1 Hit", False):
                    tr["T1 Hit"] = True
                    if use_trailing_breakeven:
                        tr["Stop-Loss"] = entry
                        sl = entry
                    changed = True

                hit_sl = (ltp <= sl) if is_buy else (ltp >= sl)
                hit_tgt = (ltp >= tgt) if is_buy else (ltp <= tgt)

                if hit_tgt:
                    self.close_trade(tr, tgt, "TARGET HIT", brokerage_per_order)
                    changed = True
                elif hit_sl:
                    reason = "TRAILING BE" if (tr.get("T1 Hit") and abs(sl - entry) < 1e-6) else "SL HIT"
                    self.close_trade(tr, sl, reason, brokerage_per_order)
                    changed = True
                else:
                    gross = (ltp - entry) * qty if is_buy else (entry - ltp) * qty
                    buy_val = (entry * qty) if is_buy else (ltp * qty)
                    sell_val = (ltp * qty) if is_buy else (entry * qty)
                    charges = calc_indian_intraday_charges(buy_val, sell_val, seg, brokerage_per_order)
                    tr["Gross P&L (₹)"] = round(gross, 2)
                    tr["Charges (₹)"] = charges
                    tr["Net P&L (₹)"] = round(gross - charges, 2)
                    tr["Last LTP"] = round(ltp, 2)

            total_net += float(tr.get("Net P&L (₹)", 0.0))

        if changed:
            self.save_trades(trades)
        return changed, round(total_net, 2)


class KotakLiveBroker:
    """Guarded Kotak Neo Live MIS Execution Adapter with pre-flight checks and audit log."""

    def __init__(self, audit_path: str = LIVE_AUDIT_FILE):
        self.audit_path = audit_path

    def load_audit_log(self) -> list[dict]:
        return _read_json_list(self.audit_path)

    def _append_audit(self, entry: dict) -> None:
        rows = self.load_audit_log()
        rows.insert(0, entry)
        _write_json_list(self.audit_path, rows[:500])

    @staticmethod
    def _is_response_ok(resp: Any) -> bool:
        if not isinstance(resp, dict):
            return False
        stat = str(resp.get("stat", "")).strip().lower()
        return stat in ("ok", "success") or (bool(resp.get("nOrdNo")) and "error" not in stat)

    def run_preflight_checks(
        self,
        live_client: Any,
        meta: dict,
        plan: dict,
        kill_switch: bool,
        allow_after_hours: bool = False,
    ) -> list[dict]:
        """Runs mandatory safety checks before submitting any live Kotak Neo order."""
        checks: list[dict] = []
        checks.append(
            {
                "Check": "Kill Switch",
                "Passed": not kill_switch,
                "Detail": "Armed (clear to trade)" if not kill_switch else "ACTIVE — orders locked",
            }
        )

        phase, ok_session, msg = classify_session_phase()
        checks.append(
            {
                "Check": "NSE/BSE Session Window",
                "Passed": ok_session or allow_after_hours,
                "Detail": f"{phase} — {msg}" if not ok_session else phase,
            }
        )

        trd_symbol = str(meta.get("trd_symbol") or "").strip()
        seg = meta.get("segment", "nse_cm")
        sym_valid = bool(trd_symbol) and (seg != "nse_cm" or trd_symbol.endswith("-EQ"))
        checks.append(
            {
                "Check": "Exact Trading Symbol",
                "Passed": sym_valid,
                "Detail": f"{trd_symbol} ({seg})" if sym_valid else f"Invalid pTrdSymbol '{trd_symbol}' — expected e.g. HDFCBANK-EQ",
            }
        )

        action_ok = plan.get("action") in ("BUY (LONG)", "SELL (SHORT)") and int(plan.get("qty", 0)) > 0
        checks.append(
            {
                "Check": "Actionable Signal & Qty",
                "Passed": action_ok,
                "Detail": f"{plan.get('action')} • {plan.get('qty')} qty" if action_ok else f"Signal is '{plan.get('action')}'",
            }
        )

        if live_client is not None:
            try:
                pos_res = live_client.positions()
                pos_items = pos_res.get("data", []) if isinstance(pos_res, dict) else []
                dup = any(
                    str(p.get("trdSym") or p.get("sym") or "").upper() == trd_symbol.upper()
                    and abs(int(float(p.get("flBuyQty") or 0)) - int(float(p.get("flSellQty") or 0))) > 0
                    for p in pos_items
                    if isinstance(p, dict)
                )
                checks.append(
                    {
                        "Check": "No Duplicate Open Position",
                        "Passed": not dup,
                        "Detail": f"Already holding open position in {trd_symbol}" if dup else "Clear",
                    }
                )
            except Exception as err:
                checks.append({"Check": "Positions Sync", "Passed": False, "Detail": f"Could not verify: {str(err)[:80]}"})

            try:
                lim_res = live_client.limits()
                avail = 0.0
                if isinstance(lim_res, dict):
                    raw_net = lim_res.get("Net") or (lim_res.get("data", {}) or {}).get("Net") or 0
                    avail = float(raw_net)
                req_val = float(plan.get("entry", 0)) * int(plan.get("qty", 0))
                checks.append(
                    {
                        "Check": "Margin / Available Limits",
                        "Passed": avail > 0,
                        "Detail": f"Available Net ₹{avail:,.2f} (1x notional ₹{req_val:,.2f})",
                    }
                )
            except Exception as err:
                checks.append({"Check": "Limits Check", "Passed": False, "Detail": f"Could not verify: {str(err)[:80]}"})
        return checks

    def place_mis_with_sl(
        self,
        live_client: Any,
        meta: dict,
        plan: dict,
        use_limit_entry: bool = True,
        sl_buffer_pct: float = 0.002,
    ) -> dict:
        """Places a live MIS Entry order + protective SL-L order (only after entry succeeds)."""
        tick_size = float(meta.get("tick_size", DEFAULT_TICK_SIZE))
        trd_symbol = str(meta.get("trd_symbol") or meta.get("symbol"))
        seg = meta.get("segment", "nse_cm")
        qty_str = str(int(plan["qty"]))
        is_buy = "BUY" in plan["action"]
        entry_tx = "B" if is_buy else "S"
        exit_tx = "S" if is_buy else "B"

        entry_price = round_to_tick(float(plan["entry"]), tick_size)
        sl_trigger = round_to_tick(float(plan["stop_loss"]), tick_size)
        sl_limit = calc_sl_limit_price(sl_trigger, is_long_entry=is_buy, buffer_pct=sl_buffer_pct, tick_size=tick_size)

        order_type = "L" if use_limit_entry else "MKT"
        price_str = f"{entry_price:.2f}" if use_limit_entry else "0"

        entry_resp = live_client.place_order(
            exchange_segment=seg,
            product="MIS",
            price=price_str,
            order_type=order_type,
            quantity=qty_str,
            validity="DAY",
            trading_symbol=trd_symbol,
            transaction_type=entry_tx,
            tag="KOTAK_AI_PRO",
        )

        entry_ok = self._is_response_ok(entry_resp)
        sl_resp = None
        sl_ok = False
        if entry_ok:
            sl_resp = live_client.place_order(
                exchange_segment=seg,
                product="MIS",
                price=f"{sl_limit:.2f}",
                trigger_price=f"{sl_trigger:.2f}",
                order_type="SL",
                quantity=qty_str,
                validity="DAY",
                trading_symbol=trd_symbol,
                transaction_type=exit_tx,
                tag="KOTAK_AI_SL",
            )
            sl_ok = self._is_response_ok(sl_resp)

        audit_row = {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "symbol": trd_symbol,
            "segment": seg,
            "side": plan["action"],
            "qty": int(plan["qty"]),
            "entry_type": order_type,
            "entry_price": entry_price,
            "sl_trigger": sl_trigger,
            "sl_limit": sl_limit,
            "target_t2": float(plan["exit_target"]),
            "entry_ok": entry_ok,
            "sl_ok": sl_ok,
            "entry_resp": str(entry_resp)[:240],
            "sl_resp": str(sl_resp)[:240] if sl_resp is not None else None,
        }
        self._append_audit(audit_row)
        return {
            "entry_ok": entry_ok,
            "sl_ok": sl_ok,
            "entry_resp": entry_resp,
            "sl_resp": sl_resp,
            "audit": audit_row,
        }

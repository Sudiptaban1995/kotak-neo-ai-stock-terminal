"""Unit tests for risk sizing, indicators, causal AI prediction, backtester & paper broker."""

from __future__ import annotations

from datetime import datetime, timedelta
import os
import tempfile
import unittest

import numpy as np
import pandas as pd

from ai_predictor import compute_candle_features, evaluate_bar_signal, generate_ai_trade_plan
from backtester import run_causal_backtest
from execution_engine import KotakLiveBroker, PaperBroker
from gemini_analyst import score_headline_sentiment
from risk_manager import (
    calc_indian_intraday_charges,
    calc_position_size,
    calc_sl_limit_price,
    calc_trade_economics,
    classify_session_phase,
    round_to_tick,
)


def _make_synthetic_candles(n: int = 180, trend: float = 0.25) -> pd.DataFrame:
    """Builds 2+ days of deterministic 5-minute IST candles for testing."""
    rng = np.random.default_rng(42)
    rows = []
    price = 1000.0
    base_day = datetime(2026, 12, 22, 9, 15)
    bars_per_day = 75
    for idx in range(n):
        day_offset = idx // bars_per_day
        bar_in_day = idx % bars_per_day
        dt = base_day + timedelta(days=day_offset, minutes=bar_in_day * 5)
        drift = trend + rng.normal(0, 0.8)
        o = price
        c = max(100.0, price + drift)
        h = max(o, c) + abs(rng.normal(0.5, 0.4))
        l = max(99.0, min(o, c) - abs(rng.normal(0.5, 0.4)))
        vol = int(50000 + rng.integers(5000, 35000))
        rows.append({"dt": dt, "open": o, "high": h, "low": l, "close": c, "volume": vol, "oi": 0})
        price = c
    return pd.DataFrame(rows)


class TestRiskManager(unittest.TestCase):
    def test_tick_rounding(self):
        self.assertEqual(round_to_tick(835.43, 0.05), 835.45)
        self.assertEqual(round_to_tick(835.41, 0.05), 835.40)

    def test_session_phase_guard(self):
        self.assertFalse(classify_session_phase(datetime(2026, 12, 26, 11, 0))[1])  # Saturday
        self.assertFalse(classify_session_phase(datetime(2026, 12, 29, 9, 17))[1])  # Opening chop
        self.assertTrue(classify_session_phase(datetime(2026, 12, 29, 10, 30))[1])  # Prime window
        self.assertFalse(classify_session_phase(datetime(2026, 12, 29, 15, 0))[1])  # Past cutoff

    def test_charges_and_sizing(self):
        chg = calc_indian_intraday_charges(100000, 101000, segment="nse_cm", brokerage_per_order=0.0)
        self.assertGreater(chg, 20.0)
        qty, risk_rs = calc_position_size(capital=100000, entry=1000, stop_loss=990, risk_pct=1.0, max_leverage=1.0)
        self.assertEqual(qty, 100)
        self.assertEqual(risk_rs, 1000.0)
        # Capped by leverage when stop is very tight
        qty_tight, _ = calc_position_size(capital=100000, entry=1000, stop_loss=999, risk_pct=1.0, max_leverage=1.0)
        self.assertEqual(qty_tight, 100)

    def test_sl_limit_buffer_direction(self):
        self.assertLess(calc_sl_limit_price(1000.0, is_long_entry=True), 1000.0)
        self.assertGreater(calc_sl_limit_price(1000.0, is_long_entry=False), 1000.0)

    def test_trade_economics(self):
        econ = calc_trade_economics(1000.0, 990.0, 1020.0, 50, is_buy=True)
        self.assertEqual(econ["gross_profit"], 1000.0)
        self.assertEqual(econ["gross_rr"], 2.0)
        self.assertLess(econ["net_rr"], econ["gross_rr"])


class TestAIPredictorAndBacktester(unittest.TestCase):
    def test_features_and_plan_structure(self):
        df = _make_synthetic_candles(180, trend=0.4)
        plan = generate_ai_trade_plan(
            "HDFCBANK (NSE)",
            df,
            {"S&P 500": {"price": 5900, "chg_pct": 0.8}},
            [{"title": "HDFC Bank posts strong record profit growth"}],
            {"ROE (%)": 17.0, "Earnings Growth (%)": 15.0, "Debt/Equity": 50.0},
            capital=100000,
            use_gemini=False,
        )
        for key in ("action", "entry", "stop_loss", "target_t1", "exit_target", "target_t3", "qty", "net_rr", "breakdown"):
            self.assertIn(key, plan)
        self.assertEqual(round(plan["entry"] * 20), plan["entry"] * 20)  # ₹0.05 tick aligned
        self.assertEqual(round(plan["stop_loss"] * 20), plan["stop_loss"] * 20)
        self.assertIn("df_indicators", plan)

    def test_causal_backtest_runs_fast_and_produces_metrics(self):
        df = _make_synthetic_candles(225, trend=0.35)
        df_feat = compute_candle_features(df)
        res = run_causal_backtest(
            "TEST (NSE)",
            df,
            {"S&P 500": {"price": 5900, "chg_pct": 0.6}},
            {"ROE (%)": 16.0},
            starting_capital=100000,
            strategy_config={"score_threshold": 15.0},
            df_feat=df_feat,
        )
        self.assertIn("metrics", res)
        self.assertIn("equity_df", res)
        self.assertGreaterEqual(len(res["equity_df"]), 1)

    def test_headline_sentiment(self):
        s_bull, l_bull = score_headline_sentiment("Infosys beats estimates with strong profit rally")
        s_bear, l_bear = score_headline_sentiment("Stock drops after probe and weak loss warning")
        self.assertGreater(s_bull, 0)
        self.assertEqual(l_bull, "Bullish")
        self.assertLess(s_bear, 0)
        self.assertEqual(l_bear, "Bearish")

    def test_no_future_leakage_in_evaluate_bar(self):
        df = _make_synthetic_candles(160, trend=0.2)
        feat_full = compute_candle_features(df)
        feat_trunc = compute_candle_features(df.iloc[:120].copy())
        p1 = evaluate_bar_signal("X", feat_full.iloc[119], {}, [], {}, use_gemini=False)
        p2 = evaluate_bar_signal("X", feat_trunc.iloc[119], {}, [], {}, use_gemini=False)
        self.assertEqual(p1["composite_score"], p2["composite_score"])
        self.assertEqual(p1["entry"], p2["entry"])
        self.assertEqual(p1["stop_loss"], p2["stop_loss"])


class TestBrokers(unittest.TestCase):
    def test_paper_broker_lifecycle(self):
        with tempfile.TemporaryDirectory() as tmp:
            ledger = os.path.join(tmp, "ledger.json")
            broker = PaperBroker(ledger_path=ledger)
            trades = broker.load_trades()
            meta = {"segment": "nse_cm", "token": "1333", "trd_symbol": "HDFCBANK-EQ"}
            plan = {
                "action": "BUY (LONG)",
                "setup_type": "Breakout",
                "qty": 10,
                "entry": 1000.0,
                "stop_loss": 990.0,
                "target_t1": 1012.0,
                "exit_target": 1020.0,
            }
            broker.place_trade("HDFCBANK (NSE)", meta, plan, trades)
            self.assertEqual(len(trades), 1)
            # Hit T1 -> SL trails to breakeven
            broker.mark_to_market(trades, {"nse_cm|1333": 1013.0}, use_trailing_breakeven=True)
            self.assertTrue(trades[0]["T1 Hit"])
            self.assertEqual(trades[0]["Stop-Loss"], 1000.0)
            # Pullback to entry -> TRAILING BE exit
            broker.mark_to_market(trades, {"nse_cm|1333": 999.5}, use_trailing_breakeven=True)
            self.assertEqual(trades[0]["Status"], "TRAILING BE")

    def test_live_broker_preflight_blocks_invalid_trd_symbol(self):
        broker = KotakLiveBroker(audit_path="unused_audit.json")
        checks = broker.run_preflight_checks(
            live_client=None,
            meta={"segment": "nse_cm", "trd_symbol": "HDFCBANK"},
            plan={"action": "BUY (LONG)", "qty": 10, "entry": 1000.0},
            kill_switch=True,
            allow_after_hours=False,
        )
        by_name = {c["Check"]: c["Passed"] for c in checks}
        self.assertFalse(by_name["Kill Switch"])
        self.assertFalse(by_name["Exact Trading Symbol"])


if __name__ == "__main__":
    unittest.main()

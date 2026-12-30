"""Central configuration, defaults, and environment readiness checks."""

from __future__ import annotations

import os
from datetime import time as dtime

from dotenv import load_dotenv

load_dotenv()

APP_TITLE = "Kotak Neo AI Pro Terminal"
LEDGER_FILE = "paper_ledger.json"
LIVE_AUDIT_FILE = "live_orders_audit.json"

DEFAULT_TICK_SIZE = 0.05
MARKET_OPEN_IST = dtime(9, 15)
OPENING_CHOP_END_IST = dtime(9, 20)
NEW_ENTRY_CUTOFF_IST = dtime(14, 45)
AUTO_SQUARE_OFF_IST = dtime(15, 15)
MARKET_CLOSE_IST = dtime(15, 30)

GEMINI_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-3.8-flash",
    "gemini-helium",
]

CANDLE_INTERVALS = ["5min", "15min", "30min", "1min"]

# Curated liquid NSE/BSE watchlist with verified Kotak tokens and exact trading symbols.
STOCK_UNIVERSE: dict[str, dict] = {
    "HDFCBANK (NSE)": {
        "segment": "nse_cm",
        "token": "1333",
        "symbol": "HDFCBANK",
        "trd_symbol": "HDFCBANK-EQ",
        "yf": "HDFCBANK.NS",
        "name": "HDFC Bank",
        "tick_size": 0.05,
    },
    "RELIANCE (NSE)": {
        "segment": "nse_cm",
        "token": "2885",
        "symbol": "RELIANCE",
        "trd_symbol": "RELIANCE-EQ",
        "yf": "RELIANCE.NS",
        "name": "Reliance Industries",
        "tick_size": 0.05,
    },
    "ICICIBANK (NSE)": {
        "segment": "nse_cm",
        "token": "4963",
        "symbol": "ICICIBANK",
        "trd_symbol": "ICICIBANK-EQ",
        "yf": "ICICIBANK.NS",
        "name": "ICICI Bank",
        "tick_size": 0.05,
    },
    "INFY (NSE)": {
        "segment": "nse_cm",
        "token": "1594",
        "symbol": "INFY",
        "trd_symbol": "INFY-EQ",
        "yf": "INFY.NS",
        "name": "Infosys",
        "tick_size": 0.05,
    },
    "SBIN (NSE)": {
        "segment": "nse_cm",
        "token": "3045",
        "symbol": "SBIN",
        "trd_symbol": "SBIN-EQ",
        "yf": "SBIN.NS",
        "name": "State Bank of India",
        "tick_size": 0.05,
    },
    "TATAMOTORS (NSE)": {
        "segment": "nse_cm",
        "token": "3456",
        "symbol": "TATAMOTORS",
        "trd_symbol": "TATAMOTORS-EQ",
        "yf": "TATAMOTORS.NS",
        "name": "Tata Motors",
        "tick_size": 0.05,
    },
    "SUNPHARMA (NSE)": {
        "segment": "nse_cm",
        "token": "3351",
        "symbol": "SUNPHARMA",
        "trd_symbol": "SUNPHARMA-EQ",
        "yf": "SUNPHARMA.NS",
        "name": "Sun Pharmaceutical",
        "tick_size": 0.05,
    },
    "IRFC (NSE)": {
        "segment": "nse_cm",
        "token": "2029",
        "symbol": "IRFC",
        "trd_symbol": "IRFC-EQ",
        "yf": "IRFC.NS",
        "name": "Indian Railway Finance Corp",
        "tick_size": 0.05,
    },
    "TCS (BSE)": {
        "segment": "bse_cm",
        "token": "532540",
        "symbol": "TCS",
        "trd_symbol": "TCS",
        "yf": "TCS.BO",
        "name": "Tata Consultancy Services",
        "tick_size": 0.05,
    },
}

DEFAULT_STRATEGY_CONFIG = {
    "score_threshold": 25.0,
    "min_sl_atr": 1.0,
    "max_sl_atr": 2.4,
    "sl_atr_mult": 1.5,
    "rr_t1": 1.25,
    "rr_t2": 2.0,
    "rr_t3": 3.0,
    "risk_pct": 1.0,
    "max_leverage": 1.0,
    "daily_max_loss_pct": 3.0,
    "max_trades_per_day": 4,
    "brokerage_per_order": 0.0,
    "slippage_bps": 2.0,
    "use_trailing_breakeven": True,
    "min_net_rr": 1.0,
}

REQUIRED_LIVE_ENV_VARS = [
    ("KOTAK_CONSUMER_KEY", "Kotak Neo API consumer key (historical data, quotes & orders)"),
    ("KOTAK_MOBILE", "Registered mobile number with +91 country code"),
    ("KOTAK_UCC", "Unique Client Code (UCC) from Kotak Neo profile"),
    ("KOTAK_TOTP_SECRET", "Base32 TOTP authenticator secret (from Kotak Neo API portal)"),
    ("KOTAK_MPIN", "6-digit Kotak Neo trading MPIN"),
]

OPTIONAL_ENV_VARS = [
    ("GEMINI_API_KEY", "Google Gemini API key for AI news/context review"),
]


def check_env_readiness() -> list[dict]:
    """Returns presence status of required/optional env vars without exposing secrets."""
    rows = []
    for var, purpose in REQUIRED_LIVE_ENV_VARS:
        val = os.getenv(var, "").strip()
        rows.append(
            {
                "Variable": var,
                "Required For": "Live Trading",
                "Configured": bool(val),
                "Purpose": purpose,
            }
        )
    for var, purpose in OPTIONAL_ENV_VARS:
        val = os.getenv(var, "").strip()
        rows.append(
            {
                "Variable": var,
                "Required For": "AI Analyst (Optional)",
                "Configured": bool(val),
                "Purpose": purpose,
            }
        )
    return rows


def has_all_live_credentials() -> bool:
    """True when all mandatory Kotak Neo live-trading credentials are present."""
    return all(bool(os.getenv(var, "").strip()) for var, _ in REQUIRED_LIVE_ENV_VARS)

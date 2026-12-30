"""Market data, Kotak Neo client, stock search, macro, fundamentals & news hub."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
import os
from urllib.parse import quote_plus

import feedparser
import pandas as pd
import yfinance as yf
from dotenv import load_dotenv
from neo_api_client import NeoAPI

from config import DEFAULT_TICK_SIZE, STOCK_UNIVERSE
from gemini_analyst import score_headline_sentiment

load_dotenv()

__all__ = [
    "STOCK_UNIVERSE",
    "get_kotak_client",
    "search_kotak_stocks",
    "fetch_kotak_candles",
    "fetch_live_ltp",
    "fetch_batch_ltp",
    "fetch_global_market_data",
    "fetch_company_fundamentals",
    "fetch_point_in_time_news",
]


def get_kotak_client(live_auth: bool = False) -> NeoAPI:
    """Initializes a Kotak Neo API client. Performs TOTP + MPIN auth only when live_auth=True."""
    consumer_key = os.getenv("KOTAK_CONSUMER_KEY", "").strip()
    if not consumer_key:
        raise ValueError("KOTAK_CONSUMER_KEY is missing in your .env file.")

    client = NeoAPI(consumer_key=consumer_key, environment="prod")
    if live_auth:
        import pyotp

        mobile = os.getenv("KOTAK_MOBILE", "").strip()
        ucc = os.getenv("KOTAK_UCC", "").strip()
        totp_secret = os.getenv("KOTAK_TOTP_SECRET", "").strip()
        mpin = os.getenv("KOTAK_MPIN", "").strip()
        missing = [
            name
            for name, val in [
                ("KOTAK_MOBILE", mobile),
                ("KOTAK_UCC", ucc),
                ("KOTAK_TOTP_SECRET", totp_secret),
                ("KOTAK_MPIN", mpin),
            ]
            if not val
        ]
        if missing:
            raise ValueError(f"Missing required live credentials in .env: {', '.join(missing)}")

        totp = pyotp.TOTP(totp_secret).now()
        login_res = client.totp_login(mobile_number=mobile, ucc=ucc, totp=totp)
        if isinstance(login_res, dict) and str(login_res.get("stat", "")).lower() in ("not ok", "error"):
            raise RuntimeError(f"Kotak TOTP login failed: {login_res}")
        val_res = client.totp_validate(mpin=mpin)
        if isinstance(val_res, dict) and str(val_res.get("stat", "")).lower() in ("not ok", "error"):
            raise RuntimeError(f"Kotak MPIN validation failed: {val_res}")
    return client


def search_kotak_stocks(client: NeoAPI, exchange_segment: str, query: str) -> dict[str, dict]:
    """Searches NSE/BSE cash equities and preserves exact pTrdSymbol & tick_size for live orders."""
    clean_q = query.strip().upper()
    if not clean_q:
        return {}

    res = client.search_scrip(exchange_segment=exchange_segment, symbol=clean_q)
    items = res if isinstance(res, list) else (res.get("data", []) if isinstance(res, dict) else [])

    found: dict[str, dict] = {}
    ex_tag = "NSE" if exchange_segment == "nse_cm" else "BSE"
    yf_suffix = ".NS" if exchange_segment == "nse_cm" else ".BO"

    for row in items:
        group = str(row.get("pGroup") or "")
        if exchange_segment == "nse_cm" and group not in ("EQ", ""):
            continue
        sym_name = str(row.get("pSymbolName") or row.get("pTrdSymbol") or "").replace("-EQ", "").strip()
        trd_symbol = str(row.get("pTrdSymbol") or (f"{sym_name}-EQ" if exchange_segment == "nse_cm" else sym_name)).strip()
        token = str(row.get("pSymbol") or "").strip()
        if not sym_name or not token:
            continue

        raw_tick = row.get("dTickSize")
        try:
            tick_val = float(raw_tick)
            tick_size = round(tick_val / 100.0, 4) if tick_val >= 1.0 else (tick_val if tick_val > 0 else DEFAULT_TICK_SIZE)
        except Exception:
            tick_size = DEFAULT_TICK_SIZE

        label = f"{sym_name} ({ex_tag})"
        found[label] = {
            "segment": exchange_segment,
            "token": token,
            "symbol": sym_name,
            "trd_symbol": trd_symbol,
            "yf": f"{sym_name}{yf_suffix}",
            "name": str(row.get("pDesc") or sym_name).title(),
            "tick_size": tick_size,
            "isin": str(row.get("pISIN") or ""),
            "freeze_qty": int(float(row.get("lFreezeQty") or 0)),
        }
        if len(found) >= 15:
            break
    return found


def _parse_candle_timestamps(series: pd.Series) -> pd.Series:
    """Normalizes epoch or ISO-8601 (+0530 / UTC) timestamps to naive Asia/Kolkata (IST)."""
    numeric_ts = pd.to_numeric(series, errors="coerce")
    if numeric_ts.notna().all() and len(numeric_ts) > 0:
        unit = "ms" if numeric_ts.iloc[0] > 1e11 else "s"
        return pd.to_datetime(numeric_ts, unit=unit, utc=True).dt.tz_convert("Asia/Kolkata").dt.tz_localize(None)

    parsed = pd.to_datetime(series, errors="coerce", utc=False)
    if getattr(parsed.dt, "tz", None) is not None:
        return parsed.dt.tz_convert("Asia/Kolkata").dt.tz_localize(None)

    # Mixed offset strings fallback: parse as UTC then convert to IST
    parsed_utc = pd.to_datetime(series, errors="coerce", utc=True)
    return parsed_utc.dt.tz_convert("Asia/Kolkata").dt.tz_localize(None)


def fetch_kotak_candles(
    client: NeoAPI,
    meta: dict,
    interval: str = "5min",
    lookback_days: int = 14,
) -> pd.DataFrame:
    """Fetches historical OHLCV candles from Kotak Neo with normalized IST timestamps."""
    to_date = datetime.now().strftime("%Y-%m-%d")
    from_date = (datetime.now() - timedelta(days=int(lookback_days))).strftime("%Y-%m-%d")

    res = client.historical_data(
        neosymbol=f"{meta['segment']}|{meta['token']}",
        interval=interval,
        from_date=from_date,
        to_date=to_date,
    )
    candles = res.get("data", {}).get("candles", []) if isinstance(res, dict) else []
    if not candles:
        return pd.DataFrame()

    base_cols = ["timestamp", "open", "high", "low", "close", "volume", "oi"]
    col_count = len(candles[0])
    df = pd.DataFrame(candles, columns=base_cols[:col_count])
    if "oi" not in df.columns:
        df["oi"] = 0

    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["dt"] = _parse_candle_timestamps(df["timestamp"])
    df = (
        df.dropna(subset=["open", "high", "low", "close", "dt"])
        .drop_duplicates(subset=["dt"], keep="last")
        .sort_values("dt")
        .reset_index(drop=True)
    )
    return df


def _extract_ltp_from_quote(item: dict) -> float | None:
    for key in ("ltp", "last_traded_price", "lp"):
        val = item.get(key)
        if val is not None:
            try:
                num = float(val)
                if num > 0:
                    return num
            except (TypeError, ValueError):
                continue
    return None


def fetch_batch_ltp(client: NeoAPI, instruments: list[dict]) -> dict[str, float]:
    """Fetches LTP for multiple instruments in a single batched quotes call.

    Returns mapping keyed by "{segment}|{token}".
    """
    unique_tokens: dict[str, dict[str, str]] = {}
    for inst in instruments:
        seg = str(inst.get("segment") or "nse_cm")
        tok = str(inst.get("token") or "")
        if tok:
            unique_tokens[f"{seg}|{tok}"] = {"instrument_token": tok, "exchange_segment": seg}
    if not unique_tokens:
        return {}

    prices: dict[str, float] = {}
    try:
        res = client.quotes(instrument_tokens=list(unique_tokens.values()), quote_type="ltp")
        items = res if isinstance(res, list) else (res.get("message") or res.get("data") or [])
        if isinstance(items, list):
            for row in items:
                if not isinstance(row, dict):
                    continue
                tok = str(row.get("exchange_token") or row.get("instrument_token") or row.get("tk") or "")
                seg = str(row.get("exchange_segment") or row.get("exch_seg") or row.get("e") or "nse_cm")
                ltp = _extract_ltp_from_quote(row)
                if tok and ltp is not None:
                    prices[f"{seg}|{tok}"] = ltp
                elif ltp is not None and len(unique_tokens) == 1:
                    only_key = next(iter(unique_tokens.keys()))
                    prices[only_key] = ltp
    except Exception:
        pass
    return prices


def fetch_live_ltp(client: NeoAPI, meta: dict) -> float | None:
    """Fetches LTP for a single instrument."""
    key = f"{meta.get('segment', 'nse_cm')}|{meta.get('token', '')}"
    return fetch_batch_ltp(client, [meta]).get(key)


def fetch_global_market_data() -> dict[str, dict]:
    """Fetches global macro indices in parallel (~1.5s total)."""
    tickers = {
        "S&P 500": "^GSPC",
        "NASDAQ": "^IXIC",
        "Nikkei 225": "^N225",
        "Brent Crude": "BZ=F",
        "USD/INR": "INR=X",
        "India VIX": "^INDIAVIX",
    }

    def _pull_one(item: tuple[str, str]):
        label, ticker = item
        try:
            hist = yf.Ticker(ticker).history(period="5d")
            if len(hist) >= 2:
                prev_c = float(hist["Close"].iloc[-2])
                last_c = float(hist["Close"].iloc[-1])
                if prev_c > 0:
                    chg_pct = ((last_c - prev_c) / prev_c) * 100.0
                    return label, {"price": round(last_c, 2), "chg_pct": round(chg_pct, 2)}
        except Exception:
            pass
        return label, None

    snapshot: dict[str, dict] = {}
    with ThreadPoolExecutor(max_workers=6) as pool:
        for label, val in pool.map(_pull_one, tickers.items()):
            if val is not None:
                snapshot[label] = val
    return snapshot


def _safe_round(val, scale: float = 1.0, digits: int = 2) -> float:
    try:
        if val is None:
            return 0.0
        return round(float(val) * scale, digits)
    except (TypeError, ValueError):
        return 0.0


def fetch_company_fundamentals(meta: dict) -> dict:
    """Fetches enriched company fundamentals from Yahoo Finance with safe defaults."""
    fallback = {
        "Sector": "N/A",
        "Industry": "N/A",
        "Market Cap (₹ Cr)": 0.0,
        "Trailing PE": 0.0,
        "Price/Book": 0.0,
        "ROE (%)": 0.0,
        "Profit Margin (%)": 0.0,
        "Revenue Growth (%)": 0.0,
        "Earnings Growth (%)": 0.0,
        "Debt/Equity": 0.0,
        "Beta": 0.0,
        "Dividend Yield (%)": 0.0,
        "52W High": 0.0,
        "52W Low": 0.0,
        "Summary": "",
    }
    try:
        info = yf.Ticker(meta["yf"]).info or {}
        mcap = info.get("marketCap") or 0
        div_raw = info.get("dividendYield") or 0
        # yfinance sometimes returns dividendYield already as percentage (e.g. 1.2) vs decimal (0.012)
        div_pct = float(div_raw) * 100.0 if 0 < float(div_raw) < 0.2 else float(div_raw)
        return {
            "Sector": info.get("sector") or "N/A",
            "Industry": info.get("industry") or "N/A",
            "Market Cap (₹ Cr)": round(float(mcap) / 1e7, 0) if mcap else 0.0,
            "Trailing PE": _safe_round(info.get("trailingPE")),
            "Price/Book": _safe_round(info.get("priceToBook")),
            "ROE (%)": _safe_round(info.get("returnOnEquity"), scale=100.0),
            "Profit Margin (%)": _safe_round(info.get("profitMargins"), scale=100.0),
            "Revenue Growth (%)": _safe_round(info.get("revenueGrowth"), scale=100.0),
            "Earnings Growth (%)": _safe_round(info.get("earningsGrowth"), scale=100.0),
            "Debt/Equity": _safe_round(info.get("debtToEquity")),
            "Beta": _safe_round(info.get("beta")),
            "Dividend Yield (%)": round(div_pct, 2),
            "52W High": _safe_round(info.get("fiftyTwoWeekHigh")),
            "52W Low": _safe_round(info.get("fiftyTwoWeekLow")),
            "Summary": str(info.get("longBusinessSummary") or "")[:600],
        }
    except Exception:
        return fallback


def fetch_point_in_time_news(query: str, as_of_date: str | None = None, limit: int = 8) -> list[dict]:
    """Fetches Google News RSS headlines (strictly dated when as_of_date is supplied)."""
    q = query
    if as_of_date:
        dt = datetime.strptime(as_of_date, "%Y-%m-%d")
        start_str = (dt - timedelta(days=4)).strftime("%Y-%m-%d")
        end_str = (dt + timedelta(days=1)).strftime("%Y-%m-%d")
        q = f"{query} after:{start_str} before:{end_str}"

    rss_url = f"https://news.google.com/rss/search?q={quote_plus(q)}&hl=en-IN&gl=IN&ceid=IN:en"
    try:
        feed = feedparser.parse(rss_url)
    except Exception:
        return []

    articles: list[dict] = []
    for entry in getattr(feed, "entries", [])[:limit]:
        title = entry.get("title", "")
        score, label = score_headline_sentiment(title)
        articles.append(
            {
                "title": title,
                "published": entry.get("published", ""),
                "source": entry.get("source", {}).get("title", "News"),
                "link": entry.get("link", ""),
                "sentiment_score": score,
                "sentiment_label": label,
            }
        )
    return articles

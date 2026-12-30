"""Multi-factor intraday AI prediction engine with structural Entry, SL & tiered Targets."""

from __future__ import annotations

import numpy as np
import pandas as pd

from config import DEFAULT_STRATEGY_CONFIG, DEFAULT_TICK_SIZE
from gemini_analyst import analyze_with_gemini
from risk_manager import (
    calc_position_size,
    calc_trade_economics,
    classify_session_phase,
    round_to_tick,
)


def _compute_supertrend(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    atr: pd.Series,
    multiplier: float = 3.0,
) -> tuple[pd.Series, pd.Series]:
    """Causal SuperTrend indicator using precomputed ATR."""
    n = len(close)
    hl2 = ((high + low) / 2.0).to_numpy(dtype=float)
    c = close.to_numpy(dtype=float)
    a = atr.fillna(0.0).to_numpy(dtype=float)

    upper = hl2 + multiplier * a
    lower = hl2 - multiplier * a

    final_upper = upper.copy()
    final_lower = lower.copy()
    direction = np.ones(n, dtype=int)
    st_line = np.empty(n, dtype=float)
    st_line[0] = lower[0] if n > 0 else 0.0

    for i in range(1, n):
        if upper[i] < final_upper[i - 1] or c[i - 1] > final_upper[i - 1]:
            final_upper[i] = upper[i]
        else:
            final_upper[i] = final_upper[i - 1]

        if lower[i] > final_lower[i - 1] or c[i - 1] < final_lower[i - 1]:
            final_lower[i] = lower[i]
        else:
            final_lower[i] = final_lower[i - 1]

        if direction[i - 1] == 1:
            if c[i] < final_lower[i]:
                direction[i] = -1
                st_line[i] = final_upper[i]
            else:
                direction[i] = 1
                st_line[i] = final_lower[i]
        else:
            if c[i] > final_upper[i]:
                direction[i] = 1
                st_line[i] = final_lower[i]
            else:
                direction[i] = -1
                st_line[i] = final_upper[i]

    return pd.Series(st_line, index=close.index), pd.Series(direction, index=close.index)


def compute_candle_features(df: pd.DataFrame) -> pd.DataFrame:
    """Computes strictly causal (zero look-ahead) intraday technical & structural features.

    Includes: Session VWAP (±1σ), EMA 9/21/50, RSI(14), MACD(12,26,9), ATR(14)/ATR%,
    ADX(14) (+DI/-DI), SuperTrend(10,3), Bollinger(20,2), RVOL, Swing High/Low (12-bar),
    Previous Day High/Low/Close (PDH/PDL/PDC), Classic Pivot/R1/S1, Opening Range (first 15m),
    and candlestick reversal patterns.
    """
    out = df.copy().sort_values("dt").reset_index(drop=True)
    out["session_date"] = out["dt"].dt.strftime("%Y-%m-%d")

    # Session-scoped VWAP & ±1σ band
    tp = (out["high"] + out["low"] + out["close"]) / 3.0
    out["pv"] = tp * out["volume"]
    out["pv2"] = (tp ** 2) * out["volume"]
    cum_vol = out.groupby("session_date")["volume"].cumsum().replace(0, np.nan)
    vwap = out.groupby("session_date")["pv"].cumsum() / cum_vol
    out["vwap"] = vwap.fillna(out["close"])
    mean_tp2 = out.groupby("session_date")["pv2"].cumsum() / cum_vol
    var_vwap = (mean_tp2 - out["vwap"] ** 2).clip(lower=0.0).fillna(0.0)
    vwap_std = np.sqrt(var_vwap)
    out["vwap_upper"] = out["vwap"] + vwap_std
    out["vwap_lower"] = out["vwap"] - vwap_std

    # EMAs
    out["ema_9"] = out["close"].ewm(span=9, adjust=False).mean()
    out["ema_21"] = out["close"].ewm(span=21, adjust=False).mean()
    out["ema_50"] = out["close"].ewm(span=50, adjust=False).mean()

    # RSI(14)
    delta = out["close"].diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    out["rsi"] = (100.0 - (100.0 / (1.0 + rs))).fillna(50.0)

    # MACD(12, 26, 9)
    ema12 = out["close"].ewm(span=12, adjust=False).mean()
    ema26 = out["close"].ewm(span=26, adjust=False).mean()
    out["macd"] = ema12 - ema26
    out["macd_signal"] = out["macd"].ewm(span=9, adjust=False).mean()
    out["macd_hist"] = out["macd"] - out["macd_signal"]
    out["macd_hist_slope"] = out["macd_hist"].diff().fillna(0.0)

    # ATR(14) & ATR%
    prev_c = out["close"].shift(1)
    tr = pd.concat(
        [out["high"] - out["low"], (out["high"] - prev_c).abs(), (out["low"] - prev_c).abs()],
        axis=1,
    ).max(axis=1)
    out["atr"] = tr.ewm(alpha=1 / 14, adjust=False).mean().bfill()
    out["atr_pct"] = (out["atr"] / out["close"].replace(0, np.nan) * 100.0).fillna(0.3)

    # ADX(14) + DI
    up_move = out["high"].diff()
    down_move = -out["low"].diff()
    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)
    atr_sm = tr.ewm(alpha=1 / 14, adjust=False).mean().replace(0, np.nan)
    plus_di = 100.0 * pd.Series(plus_dm, index=out.index).ewm(alpha=1 / 14, adjust=False).mean() / atr_sm
    minus_di = 100.0 * pd.Series(minus_dm, index=out.index).ewm(alpha=1 / 14, adjust=False).mean() / atr_sm
    dx = (100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)).fillna(0.0)
    out["plus_di"] = plus_di.fillna(20.0)
    out["minus_di"] = minus_di.fillna(20.0)
    out["adx"] = dx.ewm(alpha=1 / 14, adjust=False).mean().fillna(20.0)

    # SuperTrend(10, 3)
    atr_10 = tr.ewm(alpha=1 / 10, adjust=False).mean().bfill()
    out["supertrend"], out["supertrend_dir"] = _compute_supertrend(
        out["high"], out["low"], out["close"], atr_10, multiplier=3.0
    )

    # Bollinger Bands(20, 2)
    bb_mid = out["close"].rolling(20, min_periods=5).mean().bfill()
    bb_std = out["close"].rolling(20, min_periods=5).std().fillna(0.0)
    out["bb_upper"] = bb_mid + 2.0 * bb_std
    out["bb_lower"] = bb_mid - 2.0 * bb_std
    out["bb_width_pct"] = ((out["bb_upper"] - out["bb_lower"]) / bb_mid.replace(0, np.nan) * 100.0).fillna(0.5)

    # Relative Volume (RVOL)
    out["vol_avg"] = out["volume"].rolling(20, min_periods=5).mean().replace(0, np.nan)
    out["rvol"] = (out["volume"] / out["vol_avg"]).replace([np.inf, -np.inf], np.nan).fillna(1.0).clip(0.0, 10.0)

    # Rolling structural swing high/low (strictly trailing 12 bars excluding current bar for breakout checks)
    out["swing_high"] = out["high"].rolling(12, min_periods=3).max().shift(1).bfill()
    out["swing_low"] = out["low"].rolling(12, min_periods=3).min().shift(1).bfill()
    out["recent_low_10"] = out["low"].rolling(10, min_periods=3).min().bfill()
    out["recent_high_10"] = out["high"].rolling(10, min_periods=3).max().bfill()

    # Previous Day High / Low / Close & Classic Intraday Pivots (strictly shifted by 1 day!)
    daily = (
        out.groupby("session_date")
        .agg(day_high=("high", "max"), day_low=("low", "min"), day_close=("close", "last"))
        .sort_index()
    )
    daily_prev = daily.shift(1).rename(columns={"day_high": "pdh", "day_low": "pdl", "day_close": "pdc"})
    daily_prev["pivot"] = (daily_prev["pdh"] + daily_prev["pdl"] + daily_prev["pdc"]) / 3.0
    daily_prev["r1"] = 2.0 * daily_prev["pivot"] - daily_prev["pdl"]
    daily_prev["s1"] = 2.0 * daily_prev["pivot"] - daily_prev["pdh"]
    out = out.merge(daily_prev, on="session_date", how="left")

    # Opening Range High/Low (first 15 min: bars with time < 09:30 IST, causally filled forward)
    is_or = out["dt"].dt.strftime("%H:%M") < "09:30"
    or_high_raw = out["high"].where(is_or, np.nan)
    or_low_raw = out["low"].where(is_or, np.nan)
    out["or_high"] = or_high_raw.groupby(out["session_date"]).cummax().groupby(out["session_date"]).ffill()
    out["or_low"] = or_low_raw.groupby(out["session_date"]).cummin().groupby(out["session_date"]).ffill()

    # Candlestick patterns
    out["body"] = out["close"] - out["open"]
    prev_body = out["body"].shift(1)
    candle_range = (out["high"] - out["low"]).replace(0, np.nan)
    upper_wick = out["high"] - out[["open", "close"]].max(axis=1)
    lower_wick = out[["open", "close"]].min(axis=1) - out["low"]

    out["bull_engulf"] = (
        (out["body"] > 0)
        & (prev_body < 0)
        & (out["close"] > out["open"].shift(1))
        & (out["open"] < out["close"].shift(1))
    )
    out["bear_engulf"] = (
        (out["body"] < 0)
        & (prev_body > 0)
        & (out["close"] < out["open"].shift(1))
        & (out["open"] > out["close"].shift(1))
    )
    out["bull_pin"] = (lower_wick >= 2.0 * out["body"].abs()) & (upper_wick <= 0.6 * out["body"].abs().clip(lower=0.01)) & ((lower_wick / candle_range) >= 0.55)
    out["bear_pin"] = (upper_wick >= 2.0 * out["body"].abs()) & (lower_wick <= 0.6 * out["body"].abs().clip(lower=0.01)) & ((upper_wick / candle_range) >= 0.55)
    return out


def _score_macro_and_fundamentals(global_data: dict, fund: dict) -> float:
    score = 0.0
    if "S&P 500" in global_data:
        score += float(np.clip(global_data["S&P 500"]["chg_pct"] * 18, -25, 25))
    if "NASDAQ" in global_data:
        score += float(np.clip(global_data["NASDAQ"]["chg_pct"] * 14, -20, 20))
    if "Nikkei 225" in global_data:
        score += float(np.clip(global_data["Nikkei 225"]["chg_pct"] * 10, -10, 10))
    if "Brent Crude" in global_data:
        score -= float(np.clip(global_data["Brent Crude"]["chg_pct"] * 10, -15, 15))
    if "USD/INR" in global_data:
        score -= float(np.clip(global_data["USD/INR"]["chg_pct"] * 15, -12, 12))
    if "India VIX" in global_data:
        vix_chg = global_data["India VIX"]["chg_pct"]
        if vix_chg > 5:
            score -= 18
        elif vix_chg < -4:
            score += 8
    if fund.get("ROE (%)", 0) > 15:
        score += 12
    if fund.get("Earnings Growth (%)", 0) > 10:
        score += 12
    if fund.get("Revenue Growth (%)", 0) > 10:
        score += 8
    if fund.get("Debt/Equity", 0) > 150:
        score -= 12
    return round(float(np.clip(score, -100, 100)), 1)


def _score_technical_layers(last: pd.Series) -> tuple[float, float, float, str, list[str]]:
    """Scores Trend/Structure, Momentum/Volume, and Key-Level Price Action from one causal bar."""
    notes: list[str] = []
    close = float(last["close"])
    vwap = float(last["vwap"])
    ema9 = float(last["ema_9"])
    ema21 = float(last["ema_21"])
    ema50 = float(last["ema_50"])
    adx = float(last["adx"])
    st_dir = int(last["supertrend_dir"])
    rsi = float(last["rsi"])
    macd_hist = float(last["macd_hist"])
    macd_slope = float(last["macd_hist_slope"])
    rvol = float(last["rvol"])

    # Layer 1: Trend & Structure (-100 to +100)
    trend = 0.0
    if close > vwap:
        trend += 30
        notes.append("Above VWAP")
    else:
        trend -= 30
        notes.append("Below VWAP")

    if ema9 > ema21 > ema50:
        trend += 35
        notes.append("EMA 9>21>50 stack")
    elif ema9 < ema21 < ema50:
        trend -= 35
        notes.append("EMA 9<21<50 stack")
    elif ema9 > ema21:
        trend += 18
    else:
        trend -= 18

    trend += 25 if st_dir > 0 else -25
    if adx >= 25:
        # Amplify conviction in strong trending regimes
        trend *= 1.15
        notes.append(f"Strong ADX ({adx:.1f})")
    elif adx < 16:
        # Dampen directional bias in choppy sideways regimes
        trend *= 0.70
        notes.append(f"Low ADX ({adx:.1f})")
    trend = float(np.clip(trend, -100, 100))

    # Layer 2: Momentum & Volume (-100 to +100)
    mom = 0.0
    if 55 <= rsi <= 72:
        mom += 25
    elif rsi > 75:
        mom -= 15  # Overbought mean-reversion caution
        notes.append("RSI overbought")
    elif 28 <= rsi <= 45:
        mom -= 25
    elif rsi < 25:
        mom += 15  # Oversold bounce caution
        notes.append("RSI oversold")

    if macd_hist > 0 and macd_slope >= 0:
        mom += 30
        notes.append("MACD accelerating up")
    elif macd_hist < 0 and macd_slope <= 0:
        mom -= 30
        notes.append("MACD accelerating down")
    elif macd_hist > 0:
        mom += 12
    elif macd_hist < 0:
        mom -= 12

    if last.get("bull_engulf"):
        mom += 25
        notes.append("Bullish engulfing")
    elif last.get("bear_engulf"):
        mom -= 25
        notes.append("Bearish engulfing")
    elif last.get("bull_pin"):
        mom += 15
        notes.append("Bullish pin bar")
    elif last.get("bear_pin"):
        mom -= 15
        notes.append("Bearish pin bar")

    if rvol >= 1.4:
        mom *= 1.2
        notes.append(f"High RVOL ({rvol:.1f}x)")
    elif rvol < 0.7:
        mom *= 0.85
    mom = float(np.clip(mom, -100, 100))

    # Layer 3: Key-Level Price Action (-100 to +100)
    levels = 0.0
    or_high = last.get("or_high")
    or_low = last.get("or_low")
    pdh = last.get("pdh")
    pdl = last.get("pdl")
    swing_h = last.get("swing_high")
    swing_l = last.get("swing_low")

    setup_type = "Trend Continuation"
    if pd.notna(or_high) and close > float(or_high):
        levels += 35
        setup_type = "OR Breakout (Long)"
        notes.append("Above ORH")
    elif pd.notna(or_low) and close < float(or_low):
        levels -= 35
        setup_type = "OR Breakdown (Short)"
        notes.append("Below ORL")

    if pd.notna(pdh) and close > float(pdh):
        levels += 35
        setup_type = "PDH Breakout"
        notes.append("Above PDH")
    elif pd.notna(pdl) and close < float(pdl):
        levels -= 35
        setup_type = "PDL Breakdown"
        notes.append("Below PDL")

    if pd.notna(swing_h) and close > float(swing_h):
        levels += 25
    elif pd.notna(swing_l) and close < float(swing_l):
        levels -= 25

    if adx < 18 and abs(levels) < 20:
        setup_type = "Range / Mean-Reversion"

    levels = float(np.clip(levels, -100, 100))
    return round(trend, 1), round(mom, 1), round(levels, 1), setup_type, notes


def _compute_structural_levels(
    last: pd.Series,
    is_buy: bool,
    cfg: dict,
    tick_size: float,
) -> tuple[float, float, float, float, float]:
    """Calculates tick-rounded Entry, structural Stop-Loss, and tiered Targets T1/T2/T3."""
    close = float(last["close"])
    atr = float(last["atr"]) if pd.notna(last["atr"]) and float(last["atr"]) > 0 else close * 0.004

    min_dist = float(cfg.get("min_sl_atr", 1.0)) * atr
    max_dist = float(cfg.get("max_sl_atr", 2.4)) * atr
    default_dist = float(cfg.get("sl_atr_mult", 1.5)) * atr

    rr_t1 = float(cfg.get("rr_t1", 1.25))
    rr_t2 = float(cfg.get("rr_t2", 2.0))
    rr_t3 = float(cfg.get("rr_t3", 3.0))

    entry = round_to_tick(close, tick_size)

    if is_buy:
        swing_anchor = float(last.get("recent_low_10", entry - default_dist))
        raw_struct_dist = (entry - (swing_anchor - 0.25 * atr)) if swing_anchor < entry else default_dist
        sl_dist = float(np.clip(raw_struct_dist, min_dist, max_dist))
        sl = round_to_tick(entry - sl_dist, tick_size)
        risk = max(entry - sl, tick_size * 2)

        t1 = round_to_tick(entry + rr_t1 * risk, tick_size)
        t2 = round_to_tick(entry + rr_t2 * risk, tick_size)
        t3 = round_to_tick(entry + rr_t3 * risk, tick_size)

        # Pull T2 slightly inside strong overhead daily resistance if close enough (>= 1.5R)
        for res_key in ("r1", "pdh"):
            lvl = last.get(res_key)
            if pd.notna(lvl) and (entry + 1.5 * risk) <= float(lvl) < t2:
                t2 = round_to_tick(float(lvl) - 0.1 * atr, tick_size)
    else:
        swing_anchor = float(last.get("recent_high_10", entry + default_dist))
        raw_struct_dist = ((swing_anchor + 0.25 * atr) - entry) if swing_anchor > entry else default_dist
        sl_dist = float(np.clip(raw_struct_dist, min_dist, max_dist))
        sl = round_to_tick(entry + sl_dist, tick_size)
        risk = max(sl - entry, tick_size * 2)

        t1 = round_to_tick(entry - rr_t1 * risk, tick_size)
        t2 = round_to_tick(entry - rr_t2 * risk, tick_size)
        t3 = round_to_tick(entry - rr_t3 * risk, tick_size)

        for sup_key in ("s1", "pdl"):
            lvl = last.get(sup_key)
            if pd.notna(lvl) and t2 < float(lvl) <= (entry - 1.5 * risk):
                t2 = round_to_tick(float(lvl) + 0.1 * atr, tick_size)

    return entry, sl, t1, t2, t3


def evaluate_bar_signal(
    symbol: str,
    last: pd.Series,
    global_data: dict,
    news_articles: list[dict],
    fundamentals: dict,
    capital: float = 100000.0,
    use_gemini: bool = False,
    model_name: str | None = None,
    strategy_config: dict | None = None,
    segment: str = "nse_cm",
    tick_size: float = DEFAULT_TICK_SIZE,
    enforce_session_guard: bool = True,
) -> dict:
    """Fast causal evaluation of a single precomputed feature row into a complete trade plan."""
    cfg = {**DEFAULT_STRATEGY_CONFIG, **(strategy_config or {})}
    trend_s, mom_s, level_s, setup_type, notes = _score_technical_layers(last)
    quant_macro_fund = _score_macro_and_fundamentals(global_data, fundamentals)

    tech_summary = {
        "timestamp": str(last.get("dt", "")),
        "close": round(float(last["close"]), 2),
        "vwap": round(float(last["vwap"]), 2),
        "above_vwap": bool(last["close"] > last["vwap"]),
        "ema_9": round(float(last["ema_9"]), 2),
        "ema_21": round(float(last["ema_21"]), 2),
        "ema_50": round(float(last["ema_50"]), 2),
        "supertrend_dir": int(last["supertrend_dir"]),
        "rsi_14": round(float(last["rsi"]), 1),
        "macd_hist": round(float(last["macd_hist"]), 3),
        "adx_14": round(float(last["adx"]), 1),
        "atr_14": round(float(last["atr"]), 2),
        "atr_pct": round(float(last["atr_pct"]), 3),
        "rvol": round(float(last["rvol"]), 2),
        "or_high": round(float(last["or_high"]), 2) if pd.notna(last.get("or_high")) else None,
        "or_low": round(float(last["or_low"]), 2) if pd.notna(last.get("or_low")) else None,
        "pdh": round(float(last["pdh"]), 2) if pd.notna(last.get("pdh")) else None,
        "pdl": round(float(last["pdl"]), 2) if pd.notna(last.get("pdl")) else None,
        "setup_type": setup_type,
    }

    headlines = [a.get("title", "") for a in news_articles if a.get("title")]
    ai_review = analyze_with_gemini(
        symbol=symbol,
        tech_summary=tech_summary,
        global_macro=global_data,
        headlines=headlines,
        fundamentals=fundamentals,
        use_gemini=use_gemini,
        model_name=model_name,
    )

    composite = round(
        (0.30 * trend_s)
        + (0.20 * mom_s)
        + (0.25 * float(ai_review.sentiment_score))
        + (0.15 * quant_macro_fund)
        + (0.10 * level_s),
        1,
    )

    bar_dt = pd.to_datetime(last["dt"]).to_pydatetime() if pd.notna(last.get("dt")) else None
    phase_label, session_ok, session_msg = classify_session_phase(bar_dt)

    threshold = float(cfg.get("score_threshold", 25.0))
    bias_is_buy = composite >= 0

    entry, sl, t1, t2, t3 = _compute_structural_levels(last, bias_is_buy, cfg, tick_size)
    qty, risk_rs = calc_position_size(
        capital=capital,
        entry=entry,
        stop_loss=sl,
        risk_pct=float(cfg.get("risk_pct", 1.0)),
        max_leverage=float(cfg.get("max_leverage", 1.0)),
    )
    econ = calc_trade_economics(
        entry=entry,
        stop_loss=sl,
        target=t2,
        qty=qty,
        is_buy=bias_is_buy,
        segment=segment,
        brokerage_per_order=float(cfg.get("brokerage_per_order", 0.0)),
        slippage_bps=float(cfg.get("slippage_bps", 2.0)),
    )

    warnings: list[str] = list(ai_review.key_risks)
    if not session_ok and enforce_session_guard:
        warnings.append(session_msg)
    if econ["net_rr"] < float(cfg.get("min_net_rr", 1.0)) and abs(composite) >= threshold:
        warnings.append(f"Low post-tax Net R:R ({econ['net_rr']:.2f}) — charges eat target move.")

    # Action determination with strict quality gates
    if not ai_review.approve_trade or ai_review.market_regime == "High-Volatility":
        action = "VETOED / WAIT"
    elif enforce_session_guard and not session_ok:
        action = "WAIT (SESSION GUARD)"
    elif composite >= threshold and econ["net_rr"] >= float(cfg.get("min_net_rr", 1.0)):
        action = "BUY (LONG)"
    elif composite <= -threshold and econ["net_rr"] >= float(cfg.get("min_net_rr", 1.0)):
        action = "SELL (SHORT)"
    else:
        action = "WAIT / NO TRADE"

    # Layer agreement bonus for more honest confidence calibration
    layer_vals = [trend_s, mom_s, float(ai_review.sentiment_score), quant_macro_fund, level_s]
    agree_count = sum(1 for v in layer_vals if (v > 0 and bias_is_buy) or (v < 0 and not bias_is_buy))
    agreement_pct = agree_count / len(layer_vals)
    confidence = int(np.clip(abs(composite) * 0.65 + agreement_pct * 32 + 12, 18, 95))

    expected_gain_pct = round((abs(t2 - entry) / entry) * 100.0, 2) if entry > 0 else 0.0
    trigger_entry = (
        round_to_tick(float(last["swing_high"]) + tick_size, tick_size)
        if bias_is_buy and pd.notna(last.get("swing_high"))
        else (
            round_to_tick(float(last["swing_low"]) - tick_size, tick_size)
            if (not bias_is_buy) and pd.notna(last.get("swing_low"))
            else entry
        )
    )

    return {
        "action": action,
        "bias": "BULLISH" if bias_is_buy else "BEARISH",
        "setup_type": setup_type,
        "composite_score": composite,
        "confidence": confidence,
        "layer_agreement": f"{agree_count}/5 layers aligned",
        "regime": ai_review.market_regime,
        "approve_trade": ai_review.approve_trade,
        "rationale": ai_review.rationale,
        "warnings": warnings[:4],
        "confluence_notes": notes[:6],
        "session_phase": phase_label,
        "session_ok": session_ok,
        "entry": entry,
        "trigger_entry": trigger_entry,
        "stop_loss": sl,
        "target_t1": t1,
        "exit_target": t2,
        "target_t3": t3,
        "qty": qty,
        "risk_rs": risk_rs,
        "expected_gain_pct": expected_gain_pct,
        "expected_profit_rs": econ["gross_profit"],
        "net_expected_profit_rs": econ["net_profit"],
        "est_charges_rs": econ["charges_target"],
        "est_slippage_rs": econ["slippage_rs"],
        "gross_rr": econ["gross_rr"],
        "net_rr": econ["net_rr"],
        "breakeven_move_pct": econ["breakeven_move_pct"],
        "trailing_sl_rule": "Move SL to Entry (breakeven) once T1 is hit; book 50% at T1, hold 50% for T2/T3.",
        "key_levels": {
            "PDH": round(float(last["pdh"]), 2) if pd.notna(last.get("pdh")) else None,
            "PDL": round(float(last["pdl"]), 2) if pd.notna(last.get("pdl")) else None,
            "Pivot": round(float(last["pivot"]), 2) if pd.notna(last.get("pivot")) else None,
            "R1": round(float(last["r1"]), 2) if pd.notna(last.get("r1")) else None,
            "S1": round(float(last["s1"]), 2) if pd.notna(last.get("s1")) else None,
            "ORH": round(float(last["or_high"]), 2) if pd.notna(last.get("or_high")) else None,
            "ORL": round(float(last["or_low"]), 2) if pd.notna(last.get("or_low")) else None,
            "VWAP": round(float(last["vwap"]), 2),
        },
        "breakdown": {
            "Trend & Structure (30%)": trend_s,
            "Momentum & Volume (20%)": mom_s,
            "Gemini AI News/Context (25%)": float(ai_review.sentiment_score),
            "Global Macro & Company (15%)": quant_macro_fund,
            "Key-Level Price Action (10%)": level_s,
        },
        "tech_summary": tech_summary,
    }


def generate_ai_trade_plan(
    symbol: str,
    df: pd.DataFrame,
    global_data: dict,
    news_articles: list[dict],
    fundamentals: dict,
    capital: float = 100000.0,
    use_gemini: bool = True,
    model_name: str | None = None,
    strategy_config: dict | None = None,
    segment: str = "nse_cm",
    tick_size: float = DEFAULT_TICK_SIZE,
    enforce_session_guard: bool = True,
) -> dict:
    """Computes features on df and returns the complete AI trade plan for the latest bar."""
    df_feat = compute_candle_features(df)
    plan = evaluate_bar_signal(
        symbol=symbol,
        last=df_feat.iloc[-1],
        global_data=global_data,
        news_articles=news_articles,
        fundamentals=fundamentals,
        capital=capital,
        use_gemini=use_gemini,
        model_name=model_name,
        strategy_config=strategy_config,
        segment=segment,
        tick_size=tick_size,
        enforce_session_guard=enforce_session_guard,
    )
    plan["df_indicators"] = df_feat
    return plan

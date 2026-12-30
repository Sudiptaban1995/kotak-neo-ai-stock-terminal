"""Gemini AI structured intraday market analyst with safe fallbacks."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeout
import os

from google import genai
from google.genai import types
from pydantic import BaseModel, Field

from config import GEMINI_MODELS

BULL_WORDS = {
    "surge", "surges", "profit", "profits", "beat", "beats", "growth", "upgrade",
    "buy", "rally", "order", "record", "gain", "gains", "strong", "jump", "bullish",
    "outperform", "expansion", "dividend", "approval", "high", "soar",
}
BEAR_WORDS = {
    "drop", "drops", "loss", "losses", "miss", "misses", "downgrade", "sell",
    "fall", "falls", "probe", "penalty", "weak", "cut", "slump", "bearish",
    "fraud", "default", "warning", "lawsuit", "crash", "decline", "low", "tariff",
}


class TradeAIReview(BaseModel):
    sentiment_score: int = Field(
        ge=-100,
        le=100,
        description="Directional intraday score from -100 (very bearish) to +100 (very bullish)",
    )
    market_regime: str = Field(
        description="One of: Trending Bullish, Trending Bearish, Range-Bound, High-Volatility"
    )
    approve_trade: bool = Field(
        description="False if breaking news, event risk, or extreme volatility makes intraday entry unsafe"
    )
    key_risks: list[str] = Field(
        default_factory=list,
        description="Up to 3 concise intraday risk factors to watch",
    )
    rationale: str = Field(
        description="Concise 2-3 sentence explanation fusing candles, key levels, news, macro, and fundamentals"
    )


def score_headline_sentiment(title: str) -> tuple[int, str]:
    """Deterministic keyword sentiment score and label for one headline."""
    tokens = set(
        title.lower()
        .replace(",", " ")
        .replace(".", " ")
        .replace(":", " ")
        .replace("-", " ")
        .replace("'", " ")
        .split()
    )
    delta = len(tokens & BULL_WORDS) - len(tokens & BEAR_WORDS)
    score = max(-100, min(100, delta * 25))
    if score > 0:
        return score, "Bullish"
    if score < 0:
        return score, "Bearish"
    return 0, "Neutral"


def _fallback_review(tech_summary: dict, headlines: list[str], note: str = "") -> TradeAIReview:
    scores = [score_headline_sentiment(h)[0] for h in headlines] if headlines else []
    news_score = int(sum(scores) / max(1, len(scores))) if scores else 0

    # Blend headline tone with intraday technical posture so fallback isn't purely noisy
    adx = float(tech_summary.get("adx_14", 18.0) or 18.0)
    above_vwap = bool(tech_summary.get("above_vwap", True))
    st_dir = int(tech_summary.get("supertrend_dir", 1) or 1)
    tech_bias = (20 if above_vwap else -20) + (15 if st_dir > 0 else -15)
    blended = max(-100, min(100, int(0.6 * tech_bias + 0.4 * news_score)))

    atr_pct = float(tech_summary.get("atr_pct", 0.3) or 0.3)
    if atr_pct > 1.2:
        regime = "High-Volatility"
    elif adx >= 22 and above_vwap and st_dir > 0:
        regime = "Trending Bullish"
    elif adx >= 22 and not above_vwap and st_dir < 0:
        regime = "Trending Bearish"
    else:
        regime = "Range-Bound"

    prefix = f"{note} " if note else ""
    risks = []
    if atr_pct > 0.9:
        risks.append("Elevated 5-min ATR% — wider stop-loss risk")
    if adx < 18:
        risks.append("Weak ADX trend strength — higher whipsaw chance")
    if not headlines:
        risks.append("No live news headlines supplied")

    return TradeAIReview(
        sentiment_score=blended,
        market_regime=regime,
        approve_trade=atr_pct <= 1.5,
        key_risks=risks[:3],
        rationale=(
            f"{prefix}Quantitative engine active: {regime} bias scored from VWAP posture, "
            f"SuperTrend, ADX ({adx:.1f}), and {len(headlines)} headline catalyst(s)."
        ),
    )


def _call_gemini_once(api_key: str, model_id: str, prompt: str) -> TradeAIReview:
    with genai.Client(api_key=api_key) as client:
        response = client.models.generate_content(
            model=model_id,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=TradeAIReview,
                temperature=0.1,
            ),
        )
        review = TradeAIReview.model_validate_json(response.text)
        review.rationale = f"[{model_id}] {review.rationale}"
        return review


def analyze_with_gemini(
    symbol: str,
    tech_summary: dict,
    global_macro: dict,
    headlines: list[str],
    fundamentals: dict,
    use_gemini: bool = True,
    model_name: str | None = None,
    timeout_sec: int = 8,
) -> TradeAIReview:
    """Runs structured Gemini intraday review with explicit model fallback chain."""
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not use_gemini or not api_key:
        return _fallback_review(tech_summary, headlines)

    preferred = (model_name or os.getenv("GEMINI_MODEL", GEMINI_MODELS[0])).strip()
    candidates = [preferred] + [m for m in GEMINI_MODELS if m != preferred]

    prompt = (
        f"You are an institutional NSE/BSE intraday trading analyst. Evaluate {symbol}.\n"
        f"Strictly assess conditions at the supplied timestamp; do not invent prices.\n"
        f"Technical & Structural Levels: {tech_summary}\n"
        f"Global Macro Snapshot: {global_macro}\n"
        f"Company Fundamentals: {fundamentals}\n"
        f"Recent Headlines: {headlines[:8]}\n"
        "Return JSON with sentiment_score (-100 to 100), market_regime "
        "(Trending Bullish / Trending Bearish / Range-Bound / High-Volatility), "
        "approve_trade (false if news/volatility makes intraday entry unsafe), "
        "key_risks (up to 3 short bullets), and a concise 2-3 sentence rationale."
    )

    last_error = ""
    for model_id in candidates:
        executor = ThreadPoolExecutor(max_workers=1)
        future = executor.submit(_call_gemini_once, api_key, model_id, prompt)
        try:
            review = future.result(timeout=timeout_sec)
            executor.shutdown(wait=False, cancel_futures=True)
            return review
        except FuturesTimeout:
            executor.shutdown(wait=False, cancel_futures=True)
            last_error = f"{model_id} timed out (>{timeout_sec}s)"
        except Exception as err:
            executor.shutdown(wait=False, cancel_futures=True)
            last_error = f"{model_id}: {str(err)[:60]}"

    return _fallback_review(tech_summary, headlines, note=f"[Fallback: {last_error}]")

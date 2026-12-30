"""Plotly chart builders matching the dark financial terminal theme."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

BG_TRANSPARENT = "rgba(0,0,0,0)"
GRID_COLOR = "rgba(148, 163, 184, 0.14)"
TEXT_COLOR = "#E2E8F0"
BULL = "#34D399"
BEAR = "#F87171"
BLUE = "#60A5FA"
AMBER = "#FBBF24"
VIOLET = "#A78BFA"
ORANGE = "#FB923C"


def build_trading_desk_chart(
    df_ind: pd.DataFrame,
    stock_key: str,
    plan: dict,
    oscillator: str = "RSI (14)",
    show_supertrend: bool = True,
    show_key_levels: bool = True,
    future_df: pd.DataFrame | None = None,
    height: int = 680,
) -> go.Figure:
    """Builds a 3-panel synchronized intraday chart with Entry/SL/T1/T2 zones."""
    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.045,
        row_heights=[0.60, 0.18, 0.22],
        subplot_titles=(
            f"{stock_key} — Price, VWAP, EMAs & Trade Plan",
            "Volume (with RVOL highlight)",
            oscillator,
        ),
    )

    # Main Candles (past / point-in-time)
    fig.add_trace(
        go.Candlestick(
            x=df_ind["dt"],
            open=df_ind["open"],
            high=df_ind["high"],
            low=df_ind["low"],
            close=df_ind["close"],
            increasing_line_color=BULL,
            decreasing_line_color=BEAR,
            increasing_fillcolor=BULL,
            decreasing_fillcolor=BEAR,
            name="OHLC",
        ),
        row=1,
        col=1,
    )

    # Optional future candles revealed in Time Machine mode
    if future_df is not None and not future_df.empty:
        fig.add_trace(
            go.Candlestick(
                x=future_df["dt"],
                open=future_df["open"],
                high=future_df["high"],
                low=future_df["low"],
                close=future_df["close"],
                increasing_line_color="#67E8F9",
                decreasing_line_color="#FDBA74",
                opacity=0.65,
                name="Future (Revealed)",
            ),
            row=1,
            col=1,
        )
        # Vertical marker at Time Machine cursor
        split_dt = df_ind["dt"].iloc[-1]
        fig.add_vline(
            x=split_dt,
            line_dash="dash",
            line_color=AMBER,
            line_width=1.5,
            row=1,
            col=1,
        )

    # VWAP & ±1σ band
    fig.add_trace(
        go.Scatter(x=df_ind["dt"], y=df_ind["vwap"], line=dict(color=ORANGE, width=1.6), name="VWAP"),
        row=1,
        col=1,
    )
    if "vwap_upper" in df_ind.columns and "vwap_lower" in df_ind.columns:
        fig.add_trace(
            go.Scatter(
                x=df_ind["dt"],
                y=df_ind["vwap_upper"],
                line=dict(color="rgba(251,146,60,0.35)", width=0.9, dash="dot"),
                showlegend=False,
                hoverinfo="skip",
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=df_ind["dt"],
                y=df_ind["vwap_lower"],
                line=dict(color="rgba(251,146,60,0.35)", width=0.9, dash="dot"),
                fill="tonexty",
                fillcolor="rgba(251,146,60,0.06)",
                name="VWAP ±1σ",
            ),
            row=1,
            col=1,
        )

    # EMAs
    fig.add_trace(
        go.Scatter(x=df_ind["dt"], y=df_ind["ema_9"], line=dict(color=BLUE, width=1.2), name="9 EMA"),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(x=df_ind["dt"], y=df_ind["ema_21"], line=dict(color=VIOLET, width=1.3), name="21 EMA"),
        row=1,
        col=1,
    )
    if "ema_50" in df_ind.columns:
        fig.add_trace(
            go.Scatter(
                x=df_ind["dt"],
                y=df_ind["ema_50"],
                line=dict(color="#94A3B8", width=1.1, dash="dot"),
                name="50 EMA",
            ),
            row=1,
            col=1,
        )

    # SuperTrend overlay (colored segments via NaN masking)
    if show_supertrend and "supertrend" in df_ind.columns and "supertrend_dir" in df_ind.columns:
        st_bull = df_ind["supertrend"].where(df_ind["supertrend_dir"] > 0)
        st_bear = df_ind["supertrend"].where(df_ind["supertrend_dir"] < 0)
        fig.add_trace(
            go.Scatter(x=df_ind["dt"], y=st_bull, line=dict(color=BULL, width=1.6), name="SuperTrend (+)"),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(x=df_ind["dt"], y=st_bear, line=dict(color=BEAR, width=1.6), name="SuperTrend (-)"),
            row=1,
            col=1,
        )

    # Risk / Reward shaded zones
    entry = float(plan["entry"])
    sl = float(plan["stop_loss"])
    t1 = float(plan.get("target_t1", plan["exit_target"]))
    t2 = float(plan["exit_target"])

    fig.add_hrect(
        y0=min(entry, t2),
        y1=max(entry, t2),
        fillcolor="rgba(52, 211, 153, 0.07)",
        line_width=0,
        row=1,
        col=1,
    )
    fig.add_hrect(
        y0=min(entry, sl),
        y1=max(entry, sl),
        fillcolor="rgba(248, 113, 113, 0.09)",
        line_width=0,
        row=1,
        col=1,
    )

    fig.add_hline(
        y=entry,
        line_dash="dash",
        line_color="#F8FAFC",
        line_width=1.2,
        annotation_text=f"Entry ₹{entry:,.2f}",
        annotation_position="top left",
        row=1,
        col=1,
    )
    fig.add_hline(
        y=sl,
        line_dash="dot",
        line_color=BEAR,
        line_width=1.3,
        annotation_text=f"SL ₹{sl:,.2f}",
        annotation_position="bottom left",
        row=1,
        col=1,
    )
    fig.add_hline(
        y=t1,
        line_dash="dot",
        line_color="#86EFAC",
        line_width=1.0,
        annotation_text=f"T1 ₹{t1:,.2f}",
        annotation_position="top right",
        row=1,
        col=1,
    )
    fig.add_hline(
        y=t2,
        line_dash="dash",
        line_color=BULL,
        line_width=1.3,
        annotation_text=f"T2 ₹{t2:,.2f}",
        annotation_position="top right",
        row=1,
        col=1,
    )

    if show_key_levels:
        lvls = plan.get("key_levels", {})
        for label, color in [("PDH", "#38BDF8"), ("PDL", "#F472B6")]:
            val = lvls.get(label)
            if val is not None:
                fig.add_hline(
                    y=float(val),
                    line_dash="dashdot",
                    line_color=color,
                    line_width=0.9,
                    opacity=0.65,
                    annotation_text=f"{label} ₹{float(val):,.2f}",
                    annotation_position="bottom right",
                    row=1,
                    col=1,
                )

    # Panel 2: Volume
    vol_colors = [BULL if c >= o else BEAR for c, o in zip(df_ind["close"], df_ind["open"])]
    fig.add_trace(
        go.Bar(x=df_ind["dt"], y=df_ind["volume"], marker_color=vol_colors, name="Volume", showlegend=False),
        row=2,
        col=1,
    )
    if "vol_avg" in df_ind.columns:
        fig.add_trace(
            go.Scatter(
                x=df_ind["dt"],
                y=df_ind["vol_avg"],
                line=dict(color=AMBER, width=1.1, dash="dot"),
                name="Vol MA(20)",
                showlegend=False,
            ),
            row=2,
            col=1,
        )

    # Panel 3: Oscillator (RSI or MACD)
    if oscillator == "MACD (12,26,9)" and "macd" in df_ind.columns:
        h_colors = [BULL if v >= 0 else BEAR for v in df_ind["macd_hist"]]
        fig.add_trace(
            go.Bar(x=df_ind["dt"], y=df_ind["macd_hist"], marker_color=h_colors, name="Histogram", showlegend=False),
            row=3,
            col=1,
        )
        fig.add_trace(
            go.Scatter(x=df_ind["dt"], y=df_ind["macd"], line=dict(color=BLUE, width=1.3), name="MACD", showlegend=False),
            row=3,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=df_ind["dt"], y=df_ind["macd_signal"], line=dict(color=AMBER, width=1.1), name="Signal", showlegend=False
            ),
            row=3,
            col=1,
        )
    else:
        fig.add_trace(
            go.Scatter(x=df_ind["dt"], y=df_ind["rsi"], line=dict(color="#7DD3FC", width=1.5), name="RSI 14", showlegend=False),
            row=3,
            col=1,
        )
        fig.add_hline(y=70, line_dash="dash", line_color=BEAR, line_width=0.9, row=3, col=1)
        fig.add_hline(y=50, line_dash="dot", line_color="#64748B", line_width=0.8, row=3, col=1)
        fig.add_hline(y=30, line_dash="dash", line_color=BULL, line_width=0.9, row=3, col=1)

    fig.update_layout(
        height=height,
        template="plotly_dark",
        paper_bgcolor=BG_TRANSPARENT,
        plot_bgcolor=BG_TRANSPARENT,
        font=dict(color=TEXT_COLOR, family="Inter, sans-serif", size=12),
        xaxis_rangeslider_visible=False,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, font=dict(size=11)),
        margin=dict(l=8, r=8, t=42, b=10),
        hovermode="x unified",
    )
    fig.update_xaxes(showgrid=True, gridcolor=GRID_COLOR, zeroline=False)
    fig.update_yaxes(showgrid=True, gridcolor=GRID_COLOR, zeroline=False)
    # Hide non-trading gaps between sessions for clean intraday flow
    fig.update_xaxes(rangebreaks=[dict(bounds=["sat", "mon"])])
    return fig


def build_factor_breakdown_chart(breakdown: dict[str, float]) -> go.Figure:
    """Horizontal diverged bar chart showing each AI layer score (-100 to +100)."""
    labels = list(breakdown.keys())[::-1]
    values = [float(breakdown[k]) for k in labels]
    colors = [BULL if v > 0 else (BEAR if v < 0 else "#64748B") for v in values]

    fig = go.Figure(
        go.Bar(
            x=values,
            y=labels,
            orientation="h",
            marker_color=colors,
            text=[f"{v:+.1f}" for v in values],
            textposition="outside",
        )
    )
    fig.add_vline(x=0, line_color="#94A3B8", line_width=1)
    fig.update_layout(
        height=240,
        template="plotly_dark",
        paper_bgcolor=BG_TRANSPARENT,
        plot_bgcolor=BG_TRANSPARENT,
        font=dict(color=TEXT_COLOR, family="Inter, sans-serif", size=11),
        xaxis=dict(range=[-115, 115], showgrid=True, gridcolor=GRID_COLOR, title="Score (-100 Bearish → +100 Bullish)"),
        yaxis=dict(showgrid=False),
        margin=dict(l=8, r=24, t=12, b=28),
    )
    return fig


def build_equity_curve_chart(equity_df: pd.DataFrame, starting_capital: float) -> go.Figure:
    """Two-panel equity curve and underwater drawdown chart."""
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        row_heights=[0.70, 0.30],
        subplot_titles=("Net Equity Curve (Post-Tax & Slippage)", "Drawdown (%)"),
    )
    fig.add_trace(
        go.Scatter(
            x=equity_df["Time"],
            y=equity_df["Equity (₹)"],
            mode="lines+markers",
            line=dict(color=BLUE, width=2.2),
            marker=dict(size=5),
            name="Equity (₹)",
        ),
        row=1,
        col=1,
    )
    fig.add_hline(y=starting_capital, line_dash="dash", line_color="#64748B", line_width=1, row=1, col=1)

    fig.add_trace(
        go.Scatter(
            x=equity_df["Time"],
            y=equity_df["Drawdown (%)"],
            mode="lines",
            fill="tozeroy",
            fillcolor="rgba(248, 113, 113, 0.25)",
            line=dict(color=BEAR, width=1.4),
            name="Drawdown (%)",
        ),
        row=2,
        col=1,
    )

    fig.update_layout(
        height=410,
        template="plotly_dark",
        paper_bgcolor=BG_TRANSPARENT,
        plot_bgcolor=BG_TRANSPARENT,
        font=dict(color=TEXT_COLOR, family="Inter, sans-serif", size=12),
        showlegend=False,
        margin=dict(l=8, r=8, t=34, b=10),
        hovermode="x unified",
    )
    fig.update_xaxes(showgrid=True, gridcolor=GRID_COLOR)
    fig.update_yaxes(showgrid=True, gridcolor=GRID_COLOR)
    return fig

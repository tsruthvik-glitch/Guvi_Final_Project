"""
=============================================================================
Financial Market Movement Prediction Dashboard
=============================================================================
Interactive Streamlit dashboard providing:
1. Stock Overview with candlestick charts and technical overlays
2. Sentiment Analysis trends and distributions
3. Prediction Engine with next-day signals
4. Model Explainability with SHAP visualizations
5. Model Comparison with metrics and ROC curves

Usage:
    streamlit run app/streamlit_app.py
=============================================================================
"""

import os
import sys
import json

# Add project root to path
project_root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, project_root)
os.chdir(project_root)

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import joblib
from datetime import datetime

# ── Page Configuration ──
st.set_page_config(
    page_title="Financial Market Prediction",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS for Premium Dark Theme ──
st.markdown("""
<style>
    /* Import Google Fonts */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

    /* Global styling */
    .stApp {
        font-family: 'Inter', sans-serif;
    }

    /* Main header */
    .main-header {
        background: linear-gradient(135deg, #0f0c29 0%, #302b63 50%, #24243e 100%);
        padding: 2rem 2.5rem;
        border-radius: 16px;
        margin-bottom: 2rem;
        border: 1px solid rgba(255,255,255,0.08);
        box-shadow: 0 8px 32px rgba(0,0,0,0.3);
    }
    .main-header h1 {
        color: #ffffff;
        font-weight: 800;
        font-size: 2.2rem;
        margin-bottom: 0.3rem;
        letter-spacing: -0.02em;
    }
    .main-header p {
        color: rgba(255,255,255,0.65);
        font-weight: 400;
        font-size: 1rem;
        margin: 0;
    }

    /* Metric Cards */
    .metric-card {
        background: linear-gradient(145deg, #1e1e2e 0%, #2a2a3e 100%);
        border: 1px solid rgba(255,255,255,0.08);
        border-radius: 14px;
        padding: 1.4rem;
        text-align: center;
        box-shadow: 0 4px 20px rgba(0,0,0,0.2);
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }
    .metric-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 30px rgba(0,0,0,0.35);
    }
    .metric-card .value {
        font-size: 1.8rem;
        font-weight: 700;
        margin: 0.4rem 0;
        letter-spacing: -0.01em;
    }
    .metric-card .label {
        font-size: 0.82rem;
        color: rgba(255,255,255,0.5);
        text-transform: uppercase;
        letter-spacing: 0.06em;
        font-weight: 500;
    }
    .metric-card .sublabel {
        font-size: 0.75rem;
        margin-top: 0.3rem;
        font-weight: 500;
    }

    /* Prediction Card */
    .prediction-card {
        background: linear-gradient(145deg, #1a1a2e 0%, #16213e 100%);
        border-radius: 16px;
        padding: 2rem;
        text-align: center;
        border: 1px solid rgba(255,255,255,0.1);
        box-shadow: 0 8px 32px rgba(0,0,0,0.3);
    }
    .prediction-card.bullish {
        border-color: rgba(76, 175, 80, 0.4);
        background: linear-gradient(145deg, #1a2e1a 0%, #16213e 100%);
    }
    .prediction-card.bearish {
        border-color: rgba(244, 67, 54, 0.4);
        background: linear-gradient(145deg, #2e1a1a 0%, #213e16 0%, #16213e 100%);
    }
    .prediction-card .signal {
        font-size: 3rem;
        font-weight: 800;
        margin: 0.5rem 0;
        letter-spacing: -0.02em;
    }
    .prediction-card .confidence {
        font-size: 1.1rem;
        font-weight: 500;
    }

    /* Section titles */
    .section-title {
        font-size: 1.3rem;
        font-weight: 700;
        color: #e0e0e0;
        margin: 1.5rem 0 1rem 0;
        padding-bottom: 0.5rem;
        border-bottom: 2px solid rgba(255,255,255,0.1);
        letter-spacing: -0.01em;
    }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0f0c29 0%, #1a1a2e 100%);
    }

    /* Tab styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 0.5rem;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px;
        font-weight: 600;
        font-size: 0.95rem;
    }

    /* Hide default streamlit footer */
    footer {visibility: hidden;}
    .stDeployButton {display: none;}
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════
# DATA LOADING FUNCTIONS
# ══════════════════════════════════════════════════════════════════════════

@st.cache_data(ttl=300)
def load_stock_data(ticker: str) -> pd.DataFrame:
    """Load processed stock data."""
    paths = [
        f"data/processed/{ticker}_featured.csv",
        f"data/processed/{ticker}_with_sentiment.csv",
        f"data/processed/{ticker}_processed.csv",
        f"data/processed/{ticker}_merged.csv",
    ]
    for path in paths:
        if os.path.exists(path):
            df = pd.read_csv(path)
            df["Date"] = pd.to_datetime(df["Date"])
            return df
    return None


@st.cache_data(ttl=300)
def load_news_data() -> pd.DataFrame:
    """Load analyzed news data."""
    paths = [
        "data/processed/news_vader_analyzed.csv",
        "data/processed/news_cleaned.csv",
    ]
    for path in paths:
        if os.path.exists(path):
            df = pd.read_csv(path)
            df["Date"] = pd.to_datetime(df["Date"])
            return df
    return None


@st.cache_data(ttl=300)
def load_daily_sentiment() -> pd.DataFrame:
    """Load daily sentiment data."""
    paths = [
        "data/processed/daily_vader_sentiment.csv",
        "data/processed/daily_sentiment.csv",
    ]
    for path in paths:
        if os.path.exists(path):
            df = pd.read_csv(path)
            df["Date"] = pd.to_datetime(df["Date"])
            return df
    return None


@st.cache_resource
def load_model_and_scaler():
    """Load trained model and scaler."""
    metadata_path = "models/metadata.json"
    if not os.path.exists(metadata_path):
        return None, None, None, None

    with open(metadata_path) as f:
        metadata = json.load(f)

    best_model_name = metadata.get("best_model", "XGBoost")
    model_filename = best_model_name.lower().replace(" ", "_") + ".joblib"
    model_path = os.path.join("models", model_filename)

    if not os.path.exists(model_path):
        return None, None, None, None

    model = joblib.load(model_path)
    scaler = joblib.load("models/scaler.joblib") if os.path.exists("models/scaler.joblib") else None

    feature_names = []
    if os.path.exists("models/feature_names.json"):
        with open("models/feature_names.json") as f:
            feature_names = json.load(f)

    return model, scaler, feature_names, metadata


@st.cache_data(ttl=300)
def load_model_results():
    """Load model comparison results."""
    results_path = "models/results_summary.json"
    if os.path.exists(results_path):
        with open(results_path) as f:
            return json.load(f)
    return None


# ══════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════════════════════

with st.sidebar:
    st.markdown("### 📊 Configuration")
    st.markdown("---")

    # Stock selector
    available_tickers = []
    for ticker in ["AAPL", "MSFT", "NVDA", "TSLA"]:
        if any(os.path.exists(f"data/processed/{ticker}_{suffix}.csv")
               for suffix in ["featured", "with_sentiment", "processed", "merged"]):
            available_tickers.append(ticker)

    if not available_tickers:
        st.error("⚠️ No data found. Run the pipeline first:\n```\npython run_pipeline.py\n```")
        st.stop()

    ticker_names = {
        "AAPL": "🍎 Apple (AAPL)",
        "MSFT": "🪟 Microsoft (MSFT)",
        "NVDA": "🎮 NVIDIA (NVDA)",
        "TSLA": "⚡ Tesla (TSLA)",
    }

    selected_ticker = st.selectbox(
        "Select Stock",
        available_tickers,
        format_func=lambda x: ticker_names.get(x, x),
    )

    st.markdown("---")

    # Date range filter
    stock_df = load_stock_data(selected_ticker)
    if stock_df is not None:
        min_date = stock_df["Date"].min().date()
        max_date = stock_df["Date"].max().date()

        date_range = st.date_input(
            "Date Range",
            value=(min_date, max_date),
            min_value=min_date,
            max_value=max_date,
        )

        if isinstance(date_range, tuple) and len(date_range) == 2:
            start_date, end_date = date_range
        else:
            start_date, end_date = min_date, max_date
    else:
        start_date, end_date = None, None

    st.markdown("---")
    st.markdown("### ℹ️ About")
    st.markdown(
        "AI-powered financial market prediction system combining "
        "technical indicators with news sentiment analysis."
    )
    st.markdown(f"**Data:** {len(stock_df) if stock_df is not None else 0} trading days")

    # Pipeline status
    st.markdown("---")
    st.markdown("### 🔧 Pipeline Status")

    pipeline_checks = {
        "📂 Stock Data": os.path.exists(f"data/processed/{selected_ticker}_processed.csv"),
        "📰 News Data": os.path.exists("data/processed/news_cleaned.csv"),
        "🧠 Sentiment": os.path.exists("data/processed/daily_vader_sentiment.csv"),
        "⚙️ Features": os.path.exists(f"data/processed/{selected_ticker}_featured.csv"),
        "🤖 Models": os.path.exists("models/metadata.json"),
        "📊 SHAP": os.path.exists("reports/shap_plots/shap_summary.png"),
    }

    for check, status in pipeline_checks.items():
        icon = "✅" if status else "❌"
        st.markdown(f"{icon} {check}")


# ══════════════════════════════════════════════════════════════════════════
# LOAD DATA
# ══════════════════════════════════════════════════════════════════════════

stock_df = load_stock_data(selected_ticker)
news_df = load_news_data()
daily_sentiment = load_daily_sentiment()
model, scaler, feature_names, model_metadata = load_model_and_scaler()
model_results = load_model_results()

# Filter by date range
if stock_df is not None and start_date and end_date:
    mask = (stock_df["Date"].dt.date >= start_date) & (stock_df["Date"].dt.date <= end_date)
    stock_df = stock_df[mask].copy()

if daily_sentiment is not None and start_date and end_date:
    mask = (daily_sentiment["Date"].dt.date >= start_date) & (daily_sentiment["Date"].dt.date <= end_date)
    daily_sentiment_filtered = daily_sentiment[mask].copy()
else:
    daily_sentiment_filtered = daily_sentiment


# ══════════════════════════════════════════════════════════════════════════
# MAIN HEADER
# ══════════════════════════════════════════════════════════════════════════

st.markdown("""
<div class="main-header">
    <h1>📈 Financial Market Prediction</h1>
    <p>AI-Powered Stock Movement Prediction using Technical Analysis & News Sentiment</p>
</div>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════
# TOP METRICS ROW
# ══════════════════════════════════════════════════════════════════════════

if stock_df is not None and len(stock_df) > 0:
    latest = stock_df.iloc[-1]
    prev = stock_df.iloc[-2] if len(stock_df) > 1 else latest

    current_price = latest["Close"]
    price_change = current_price - prev["Close"]
    price_change_pct = (price_change / prev["Close"]) * 100
    change_color = "#4CAF50" if price_change >= 0 else "#F44336"
    change_arrow = "▲" if price_change >= 0 else "▼"

    high_52w = stock_df["High"].max()
    low_52w = stock_df["Low"].min()
    avg_volume = stock_df["Volume"].mean()

    col1, col2, col3, col4, col5 = st.columns(5)

    with col1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="label">Current Price</div>
            <div class="value" style="color: {change_color}">${current_price:.2f}</div>
            <div class="sublabel" style="color: {change_color}">{change_arrow} {abs(price_change):.2f} ({abs(price_change_pct):.2f}%)</div>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="label">Period High</div>
            <div class="value" style="color: #4CAF50">${high_52w:.2f}</div>
            <div class="sublabel" style="color: rgba(255,255,255,0.4)">Highest in range</div>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown(f"""
        <div class="metric-card">
            <div class="label">Period Low</div>
            <div class="value" style="color: #F44336">${low_52w:.2f}</div>
            <div class="sublabel" style="color: rgba(255,255,255,0.4)">Lowest in range</div>
        </div>
        """, unsafe_allow_html=True)

    with col4:
        volume_str = f"{latest['Volume']/1e6:.1f}M" if latest['Volume'] > 1e6 else f"{latest['Volume']/1e3:.0f}K"
        st.markdown(f"""
        <div class="metric-card">
            <div class="label">Volume</div>
            <div class="value" style="color: #FF9800">{volume_str}</div>
            <div class="sublabel" style="color: rgba(255,255,255,0.4)">Latest trading day</div>
        </div>
        """, unsafe_allow_html=True)

    with col5:
        if model_metadata:
            best_f1 = model_metadata.get("results", {}).get(
                model_metadata.get("best_model", ""), {}
            ).get("f1", 0)
            st.markdown(f"""
            <div class="metric-card">
                <div class="label">Model F1 Score</div>
                <div class="value" style="color: #2196F3">{best_f1:.2%}</div>
                <div class="sublabel" style="color: rgba(255,255,255,0.4)">{model_metadata.get('best_model', 'N/A')}</div>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown("""
            <div class="metric-card">
                <div class="label">Model</div>
                <div class="value" style="color: #999">N/A</div>
                <div class="sublabel" style="color: rgba(255,255,255,0.4)">Run pipeline first</div>
            </div>
            """, unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════
# TABBED SECTIONS
# ══════════════════════════════════════════════════════════════════════════

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 Stock Overview",
    "💬 Sentiment Analysis",
    "🎯 Prediction Engine",
    "🔍 Model Explainability",
    "📈 Model Comparison",
])


# ── TAB 1: Stock Overview ──
with tab1:
    if stock_df is not None and len(stock_df) > 0:
        st.markdown('<div class="section-title">Price Chart & Technical Indicators</div>', unsafe_allow_html=True)

        # Chart type selector
        col_chart, col_overlay = st.columns([1, 3])
        with col_chart:
            chart_type = st.selectbox("Chart Type", ["Candlestick", "Line"], key="chart_type")
        with col_overlay:
            overlays = st.multiselect(
                "Technical Overlays",
                ["SMA 20", "EMA 12", "EMA 26", "Bollinger Bands"],
                default=["SMA 20"],
                key="overlays",
            )

        # Build chart
        fig = make_subplots(
            rows=3, cols=1,
            shared_xaxes=True,
            vertical_spacing=0.04,
            row_heights=[0.6, 0.2, 0.2],
            subplot_titles=("", "Volume", "RSI"),
        )

        # Price chart
        if chart_type == "Candlestick":
            fig.add_trace(go.Candlestick(
                x=stock_df["Date"],
                open=stock_df["Open"],
                high=stock_df["High"],
                low=stock_df["Low"],
                close=stock_df["Close"],
                name="OHLC",
                increasing_line_color="#26a69a",
                decreasing_line_color="#ef5350",
            ), row=1, col=1)
        else:
            fig.add_trace(go.Scatter(
                x=stock_df["Date"], y=stock_df["Close"],
                mode="lines", name="Close",
                line=dict(color="#2196F3", width=2),
            ), row=1, col=1)

        # Overlays
        if "SMA 20" in overlays and "SMA_20" in stock_df.columns:
            fig.add_trace(go.Scatter(
                x=stock_df["Date"], y=stock_df["SMA_20"],
                mode="lines", name="SMA 20",
                line=dict(color="#FF9800", width=1.5, dash="dot"),
            ), row=1, col=1)

        if "EMA 12" in overlays and "EMA_12" in stock_df.columns:
            fig.add_trace(go.Scatter(
                x=stock_df["Date"], y=stock_df["EMA_12"],
                mode="lines", name="EMA 12",
                line=dict(color="#4CAF50", width=1.5),
            ), row=1, col=1)

        if "EMA 26" in overlays and "EMA_26" in stock_df.columns:
            fig.add_trace(go.Scatter(
                x=stock_df["Date"], y=stock_df["EMA_26"],
                mode="lines", name="EMA 26",
                line=dict(color="#F44336", width=1.5),
            ), row=1, col=1)

        if "Bollinger Bands" in overlays:
            if "BB_Upper" in stock_df.columns:
                fig.add_trace(go.Scatter(
                    x=stock_df["Date"], y=stock_df["BB_Upper"],
                    mode="lines", name="BB Upper",
                    line=dict(color="rgba(156,39,176,0.5)", width=1),
                ), row=1, col=1)
                fig.add_trace(go.Scatter(
                    x=stock_df["Date"], y=stock_df["BB_Lower"],
                    mode="lines", name="BB Lower",
                    line=dict(color="rgba(156,39,176,0.5)", width=1),
                    fill="tonexty", fillcolor="rgba(156,39,176,0.08)",
                ), row=1, col=1)

        # Volume bars
        if "Volume" in stock_df.columns:
            colors_vol = ["#26a69a" if c >= o else "#ef5350"
                          for c, o in zip(stock_df["Close"], stock_df["Open"])]
            fig.add_trace(go.Bar(
                x=stock_df["Date"], y=stock_df["Volume"],
                name="Volume", marker_color=colors_vol, opacity=0.6,
            ), row=2, col=1)

        # RSI
        if "RSI_14" in stock_df.columns:
            fig.add_trace(go.Scatter(
                x=stock_df["Date"], y=stock_df["RSI_14"],
                mode="lines", name="RSI(14)",
                line=dict(color="#9C27B0", width=1.5),
            ), row=3, col=1)
            fig.add_hline(y=70, line_dash="dash", line_color="red", opacity=0.5, row=3, col=1)
            fig.add_hline(y=30, line_dash="dash", line_color="green", opacity=0.5, row=3, col=1)

        fig.update_layout(
            template="plotly_dark",
            height=700,
            showlegend=True,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            xaxis_rangeslider_visible=False,
            margin=dict(l=60, r=20, t=40, b=40),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(15,15,30,0.8)",
        )
        fig.update_xaxes(gridcolor="rgba(255,255,255,0.05)")
        fig.update_yaxes(gridcolor="rgba(255,255,255,0.05)")

        st.plotly_chart(fig, use_container_width=True)

        # MACD Chart
        if "MACD" in stock_df.columns:
            st.markdown('<div class="section-title">MACD Indicator</div>', unsafe_allow_html=True)

            fig_macd = go.Figure()
            fig_macd.add_trace(go.Scatter(
                x=stock_df["Date"], y=stock_df["MACD"],
                mode="lines", name="MACD", line=dict(color="#2196F3", width=1.5),
            ))
            if "MACD_Signal" in stock_df.columns:
                fig_macd.add_trace(go.Scatter(
                    x=stock_df["Date"], y=stock_df["MACD_Signal"],
                    mode="lines", name="Signal", line=dict(color="#FF9800", width=1.5),
                ))
            if "MACD_Histogram" in stock_df.columns:
                colors_macd = ["#4CAF50" if v >= 0 else "#F44336" for v in stock_df["MACD_Histogram"]]
                fig_macd.add_trace(go.Bar(
                    x=stock_df["Date"], y=stock_df["MACD_Histogram"],
                    name="Histogram", marker_color=colors_macd, opacity=0.6,
                ))

            fig_macd.update_layout(
                template="plotly_dark", height=300,
                margin=dict(l=60, r=20, t=20, b=40),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(15,15,30,0.8)",
                legend=dict(orientation="h", yanchor="bottom", y=1.02),
            )
            st.plotly_chart(fig_macd, use_container_width=True)
    else:
        st.warning("No stock data available. Run the pipeline first.")


# ── TAB 2: Sentiment Analysis ──
with tab2:
    if daily_sentiment_filtered is not None and len(daily_sentiment_filtered) > 0:
        st.markdown('<div class="section-title">News Sentiment Overview</div>', unsafe_allow_html=True)

        # Sentiment metrics
        col1, col2, col3, col4 = st.columns(4)

        avg_sentiment = daily_sentiment_filtered["Avg_Compound"].mean() if "Avg_Compound" in daily_sentiment_filtered.columns else 0
        sentiment_color = "#4CAF50" if avg_sentiment > 0 else "#F44336"

        with col1:
            st.markdown(f"""
            <div class="metric-card">
                <div class="label">Avg Sentiment</div>
                <div class="value" style="color: {sentiment_color}">{avg_sentiment:.3f}</div>
                <div class="sublabel" style="color: rgba(255,255,255,0.4)">Compound score</div>
            </div>
            """, unsafe_allow_html=True)

        with col2:
            total_news = int(daily_sentiment_filtered["News_Volume"].sum()) if "News_Volume" in daily_sentiment_filtered.columns else 0
            st.markdown(f"""
            <div class="metric-card">
                <div class="label">Total Headlines</div>
                <div class="value" style="color: #2196F3">{total_news:,}</div>
                <div class="sublabel" style="color: rgba(255,255,255,0.4)">In period</div>
            </div>
            """, unsafe_allow_html=True)

        with col3:
            pos_count = int(daily_sentiment_filtered.get("VADER_Positive_Count", pd.Series([0])).sum())
            st.markdown(f"""
            <div class="metric-card">
                <div class="label">Positive News</div>
                <div class="value" style="color: #4CAF50">{pos_count:,}</div>
                <div class="sublabel" style="color: rgba(255,255,255,0.4)">Headlines</div>
            </div>
            """, unsafe_allow_html=True)

        with col4:
            neg_count = int(daily_sentiment_filtered.get("VADER_Negative_Count", pd.Series([0])).sum())
            st.markdown(f"""
            <div class="metric-card">
                <div class="label">Negative News</div>
                <div class="value" style="color: #F44336">{neg_count:,}</div>
                <div class="sublabel" style="color: rgba(255,255,255,0.4)">Headlines</div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # Sentiment trend chart
        st.markdown('<div class="section-title">Sentiment Trends</div>', unsafe_allow_html=True)

        fig_sent = make_subplots(
            rows=2, cols=1, shared_xaxes=True,
            vertical_spacing=0.08,
            row_heights=[0.6, 0.4],
            subplot_titles=("Daily Compound Sentiment", "News Volume"),
        )

        if "Avg_Compound" in daily_sentiment_filtered.columns:
            fig_sent.add_trace(go.Scatter(
                x=daily_sentiment_filtered["Date"],
                y=daily_sentiment_filtered["Avg_Compound"],
                mode="lines", name="Daily Sentiment",
                line=dict(color="rgba(33,150,243,0.5)", width=1),
            ), row=1, col=1)

            if "Sentiment_MA_7" in daily_sentiment_filtered.columns:
                fig_sent.add_trace(go.Scatter(
                    x=daily_sentiment_filtered["Date"],
                    y=daily_sentiment_filtered["Sentiment_MA_7"],
                    mode="lines", name="7-day MA",
                    line=dict(color="#FF5722", width=2.5),
                ), row=1, col=1)

            fig_sent.add_hline(y=0, line_dash="dash", line_color="white", opacity=0.3, row=1, col=1)

        if "News_Volume" in daily_sentiment_filtered.columns:
            fig_sent.add_trace(go.Bar(
                x=daily_sentiment_filtered["Date"],
                y=daily_sentiment_filtered["News_Volume"],
                name="News Volume",
                marker_color="#9C27B0", opacity=0.6,
            ), row=2, col=1)

        fig_sent.update_layout(
            template="plotly_dark", height=500,
            margin=dict(l=60, r=20, t=40, b=40),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(15,15,30,0.8)",
            legend=dict(orientation="h", yanchor="bottom", y=1.02),
        )
        st.plotly_chart(fig_sent, use_container_width=True)

        # Sentiment distribution
        if news_df is not None:
            st.markdown('<div class="section-title">Sentiment Distribution</div>', unsafe_allow_html=True)
            col1, col2 = st.columns(2)

            with col1:
                sentiment_col = "VADER_Sentiment" if "VADER_Sentiment" in news_df.columns else "Sentiment"
                if sentiment_col in news_df.columns:
                    counts = news_df[sentiment_col].value_counts()
                    fig_pie = go.Figure(data=[go.Pie(
                        labels=counts.index,
                        values=counts.values,
                        hole=0.45,
                        marker=dict(colors=["#4CAF50", "#F44336", "#FFC107"]),
                        textinfo="label+percent",
                        textfont=dict(size=13),
                    )])
                    fig_pie.update_layout(
                        template="plotly_dark", height=350,
                        title="Sentiment Classification",
                        paper_bgcolor="rgba(0,0,0,0)",
                        margin=dict(l=20, r=20, t=50, b=20),
                    )
                    st.plotly_chart(fig_pie, use_container_width=True)

            with col2:
                if "Compound_Score" in news_df.columns:
                    fig_hist = go.Figure(data=[go.Histogram(
                        x=news_df["Compound_Score"],
                        nbinsx=50,
                        marker_color="#2196F3",
                        opacity=0.7,
                    )])
                    fig_hist.add_vline(x=0.05, line_dash="dash", line_color="#4CAF50", annotation_text="Positive")
                    fig_hist.add_vline(x=-0.05, line_dash="dash", line_color="#F44336", annotation_text="Negative")
                    fig_hist.update_layout(
                        template="plotly_dark", height=350,
                        title="Compound Score Distribution",
                        xaxis_title="Compound Score",
                        yaxis_title="Frequency",
                        paper_bgcolor="rgba(0,0,0,0)",
                        plot_bgcolor="rgba(15,15,30,0.8)",
                        margin=dict(l=60, r=20, t=50, b=40),
                    )
                    st.plotly_chart(fig_hist, use_container_width=True)

        # Recent headlines
        if news_df is not None and "Headline" in news_df.columns:
            st.markdown('<div class="section-title">Recent Headlines Sample</div>', unsafe_allow_html=True)
            recent = news_df.sort_values("Date", ascending=False).head(15)
            display_cols = ["Date", "Headline"]
            if "VADER_Sentiment" in recent.columns:
                display_cols.append("VADER_Sentiment")
            if "Compound_Score" in recent.columns:
                display_cols.append("Compound_Score")
            st.dataframe(recent[display_cols], use_container_width=True, hide_index=True)
    else:
        st.warning("No sentiment data available. Run the pipeline first.")


# ── TAB 3: Prediction Engine ──
with tab3:
    if model is not None and stock_df is not None and len(stock_df) > 0:
        st.markdown('<div class="section-title">Next-Day Price Movement Prediction</div>', unsafe_allow_html=True)

        # Get prediction for the latest data point
        if feature_names:
            available_features = [f for f in feature_names if f in stock_df.columns]

            if available_features:
                latest_features = stock_df[available_features].iloc[-1:].values

                # Handle NaN
                latest_features = np.nan_to_num(latest_features, 0)

                prediction = model.predict(latest_features)[0]
                proba = model.predict_proba(latest_features)[0]

                confidence = max(proba) * 100
                signal = "BULLISH 📈" if prediction == 1 else "BEARISH 📉"
                signal_color = "#4CAF50" if prediction == 1 else "#F44336"
                card_class = "bullish" if prediction == 1 else "bearish"

                col1, col2, col3 = st.columns([1, 2, 1])
                with col2:
                    st.markdown(f"""
                    <div class="prediction-card {card_class}">
                        <div class="label" style="color: rgba(255,255,255,0.5); font-size: 0.9rem; text-transform: uppercase; letter-spacing: 0.1em;">
                            Next Trading Day Signal
                        </div>
                        <div class="signal" style="color: {signal_color}">{signal}</div>
                        <div class="confidence" style="color: rgba(255,255,255,0.7)">
                            Confidence: <span style="color: {signal_color}; font-weight: 700;">{confidence:.1f}%</span>
                        </div>
                        <div style="margin-top: 1rem; color: rgba(255,255,255,0.4); font-size: 0.8rem;">
                            Model: {model_metadata.get('best_model', 'N/A')} | Features: {len(available_features)}
                        </div>
                    </div>
                    """, unsafe_allow_html=True)

                st.markdown("<br>", unsafe_allow_html=True)

                # Probability breakdown
                col1, col2 = st.columns(2)
                with col1:
                    st.markdown(f"""
                    <div class="metric-card">
                        <div class="label">Probability: Price Up</div>
                        <div class="value" style="color: #4CAF50">{proba[1]:.1%}</div>
                    </div>
                    """, unsafe_allow_html=True)
                with col2:
                    st.markdown(f"""
                    <div class="metric-card">
                        <div class="label">Probability: Price Down</div>
                        <div class="value" style="color: #F44336">{proba[0]:.1%}</div>
                    </div>
                    """, unsafe_allow_html=True)

                st.markdown("<br>", unsafe_allow_html=True)

                # Historical predictions accuracy
                st.markdown('<div class="section-title">Historical Prediction Signals</div>', unsafe_allow_html=True)

                if len(stock_df) > 20 and "Target" in stock_df.columns:
                    # Generate predictions for visible period
                    pred_df = stock_df.copy()
                    X_pred = pred_df[available_features].values
                    X_pred = np.nan_to_num(X_pred, 0)
                    pred_df["Prediction"] = model.predict(X_pred)
                    pred_df["Pred_Proba"] = model.predict_proba(X_pred)[:, 1]

                    # Show last 60 days
                    recent_pred = pred_df.tail(60)

                    fig_pred = make_subplots(
                        rows=2, cols=1, shared_xaxes=True,
                        vertical_spacing=0.08,
                        row_heights=[0.65, 0.35],
                        subplot_titles=("Price with Prediction Signals", "Prediction Probability"),
                    )

                    # Price line
                    fig_pred.add_trace(go.Scatter(
                        x=recent_pred["Date"], y=recent_pred["Close"],
                        mode="lines", name="Close Price",
                        line=dict(color="#2196F3", width=2),
                    ), row=1, col=1)

                    # Buy signals
                    buy_signals = recent_pred[recent_pred["Prediction"] == 1]
                    fig_pred.add_trace(go.Scatter(
                        x=buy_signals["Date"], y=buy_signals["Close"],
                        mode="markers", name="Buy Signal",
                        marker=dict(color="#4CAF50", size=8, symbol="triangle-up"),
                    ), row=1, col=1)

                    # Sell signals
                    sell_signals = recent_pred[recent_pred["Prediction"] == 0]
                    fig_pred.add_trace(go.Scatter(
                        x=sell_signals["Date"], y=sell_signals["Close"],
                        mode="markers", name="Sell Signal",
                        marker=dict(color="#F44336", size=8, symbol="triangle-down"),
                    ), row=1, col=1)

                    # Probability
                    fig_pred.add_trace(go.Scatter(
                        x=recent_pred["Date"], y=recent_pred["Pred_Proba"],
                        mode="lines", name="Up Probability",
                        line=dict(color="#FF9800", width=2),
                        fill="tozeroy", fillcolor="rgba(255,152,0,0.1)",
                    ), row=2, col=1)
                    fig_pred.add_hline(y=0.5, line_dash="dash", line_color="white", opacity=0.3, row=2, col=1)

                    fig_pred.update_layout(
                        template="plotly_dark", height=550,
                        margin=dict(l=60, r=20, t=40, b=40),
                        paper_bgcolor="rgba(0,0,0,0)",
                        plot_bgcolor="rgba(15,15,30,0.8)",
                        legend=dict(orientation="h", yanchor="bottom", y=1.02),
                    )
                    st.plotly_chart(fig_pred, use_container_width=True)

                    # Accuracy on visible data
                    if "Target" in recent_pred.columns:
                        valid = recent_pred.dropna(subset=["Target"])
                        if len(valid) > 0:
                            acc = (valid["Prediction"] == valid["Target"]).mean()
                            st.info(f"📊 Historical accuracy on displayed period: **{acc:.1%}** ({len(valid)} trading days)")
            else:
                st.warning("Feature columns not found in data. Ensure the pipeline has been run completely.")
    else:
        st.warning("Model not loaded or no data available. Run the pipeline first.")


# ── TAB 4: Model Explainability ──
with tab4:
    st.markdown('<div class="section-title">SHAP Feature Importance Analysis</div>', unsafe_allow_html=True)

    shap_dir = "reports/shap_plots"

    if os.path.exists(shap_dir):
        # Show SHAP plots
        col1, col2 = st.columns(2)

        summary_path = os.path.join(shap_dir, "shap_summary.png")
        bar_path = os.path.join(shap_dir, "shap_bar_importance.png")

        with col1:
            if os.path.exists(summary_path):
                st.image(summary_path, caption="SHAP Summary Plot (Beeswarm)", use_container_width=True)
            else:
                st.info("SHAP summary plot not generated yet.")

        with col2:
            if os.path.exists(bar_path):
                st.image(bar_path, caption="Mean |SHAP Value| - Feature Importance", use_container_width=True)
            else:
                st.info("SHAP bar importance plot not generated yet.")

        # Force plot
        force_path = os.path.join(shap_dir, "shap_force_sample_0.png")
        if os.path.exists(force_path):
            st.markdown('<div class="section-title">Individual Prediction Explanation</div>', unsafe_allow_html=True)
            st.image(force_path, caption="SHAP Force Plot - Single Prediction", use_container_width=True)

        # Dependence plots
        dep_plots = [f for f in os.listdir(shap_dir) if f.startswith("shap_dependence_")]
        if dep_plots:
            st.markdown('<div class="section-title">Feature Dependence Plots</div>', unsafe_allow_html=True)
            dep_cols = st.columns(min(3, len(dep_plots)))
            for i, plot_file in enumerate(dep_plots[:3]):
                with dep_cols[i]:
                    feature_name = plot_file.replace("shap_dependence_", "").replace(".png", "")
                    st.image(
                        os.path.join(shap_dir, plot_file),
                        caption=f"Dependence: {feature_name}",
                        use_container_width=True,
                    )

        # Feature importance table
        shap_csv = "reports/shap_feature_importance.csv"
        if os.path.exists(shap_csv):
            st.markdown('<div class="section-title">Feature Importance Ranking</div>', unsafe_allow_html=True)
            shap_df = pd.read_csv(shap_csv)

            # Top features chart
            top_20 = shap_df.head(20)
            fig_imp = go.Figure()
            colors_map = {
                "Technical": "#2196F3",
                "Sentiment": "#4CAF50",
                "Temporal": "#FF9800",
                "Other": "#9C27B0",
            }
            fig_imp.add_trace(go.Bar(
                y=top_20["Feature"][::-1],
                x=top_20["Abs_SHAP"][::-1],
                orientation="h",
                marker_color=[colors_map.get(c, "#999") for c in top_20["Category"][::-1]],
            ))
            fig_imp.update_layout(
                template="plotly_dark", height=500,
                title="Top 20 Features by SHAP Importance",
                xaxis_title="Mean |SHAP Value|",
                margin=dict(l=200, r=20, t=50, b=40),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(15,15,30,0.8)",
            )
            st.plotly_chart(fig_imp, use_container_width=True)

            # Category summary
            cat_csv = "reports/shap_category_importance.csv"
            if os.path.exists(cat_csv):
                cat_df = pd.read_csv(cat_csv)
                st.markdown("#### Feature Category Contributions")
                st.dataframe(cat_df, use_container_width=True, hide_index=True)
    else:
        st.warning("SHAP analysis not available. Run the model training pipeline first.")


# ── TAB 5: Model Comparison ──
with tab5:
    if model_results:
        st.markdown('<div class="section-title">Model Performance Comparison</div>', unsafe_allow_html=True)

        # Metrics table
        results_df = pd.DataFrame(model_results).T
        results_df.index.name = "Model"
        results_df = results_df.reset_index()

        # Format
        for col in ["accuracy", "precision", "recall", "f1", "roc_auc"]:
            if col in results_df.columns:
                results_df[col] = results_df[col].apply(lambda x: f"{x:.4f}")

        st.dataframe(results_df, use_container_width=True, hide_index=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # Comparison chart
        fig_comp = go.Figure()
        models = list(model_results.keys())
        metrics = ["accuracy", "precision", "recall", "f1", "roc_auc"]
        colors_bar = ["#2196F3", "#4CAF50", "#FF9800", "#F44336", "#9C27B0"]

        for i, metric in enumerate(metrics):
            values = [model_results[m].get(metric, 0) for m in models]
            fig_comp.add_trace(go.Bar(
                name=metric.upper(),
                x=models,
                y=values,
                marker_color=colors_bar[i],
                text=[f"{v:.3f}" for v in values],
                textposition="auto",
            ))

        fig_comp.update_layout(
            template="plotly_dark",
            height=450,
            barmode="group",
            title="Model Metrics Comparison",
            yaxis_title="Score",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(15,15,30,0.8)",
            legend=dict(orientation="h", yanchor="bottom", y=1.02),
        )
        st.plotly_chart(fig_comp, use_container_width=True)

        # Show saved plots
        plots_dir = "reports/model_plots"

        col1, col2 = st.columns(2)
        roc_path = os.path.join(plots_dir, "roc_curves.png")
        cm_path = os.path.join(plots_dir, "confusion_matrices.png")

        with col1:
            if os.path.exists(roc_path):
                st.markdown('<div class="section-title">ROC Curves</div>', unsafe_allow_html=True)
                st.image(roc_path, use_container_width=True)

        with col2:
            if os.path.exists(cm_path):
                st.markdown('<div class="section-title">Confusion Matrices</div>', unsafe_allow_html=True)
                st.image(cm_path, use_container_width=True)

        fi_path = os.path.join(plots_dir, "feature_importance.png")
        if os.path.exists(fi_path):
            st.markdown('<div class="section-title">Feature Importance (Best Model)</div>', unsafe_allow_html=True)
            st.image(fi_path, use_container_width=True)

        # Cross-validation results
        cv_path = "reports/cv_results.json"
        if os.path.exists(cv_path):
            st.markdown('<div class="section-title">Cross-Validation Results (5-fold TimeSeries Split)</div>', unsafe_allow_html=True)
            with open(cv_path) as f:
                cv_results = json.load(f)

            cv_rows = []
            for model_name, metrics_dict in cv_results.items():
                row = {"Model": model_name}
                for metric, vals in metrics_dict.items():
                    row[f"{metric} (mean±std)"] = f"{vals['mean']:.4f} ± {vals['std']:.4f}"
                cv_rows.append(row)

            cv_df = pd.DataFrame(cv_rows)
            st.dataframe(cv_df, use_container_width=True, hide_index=True)
    else:
        st.warning("Model results not available. Run the pipeline first.")


# ══════════════════════════════════════════════════════════════════════════
# FOOTER
# ══════════════════════════════════════════════════════════════════════════

st.markdown("---")
st.markdown(
    "<div style='text-align: center; color: rgba(255,255,255,0.3); font-size: 0.8rem; padding: 1rem;'>"
    "Financial Market Movement Prediction System | Powered by ML & NLP | "
    f"Data as of {datetime.now().strftime('%Y-%m-%d')}"
    "</div>",
    unsafe_allow_html=True,
)

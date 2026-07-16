"""
=============================================================================
01 - Data Preprocessing Pipeline
=============================================================================
This script handles:
1. Fetching historical stock data from Yahoo Finance
2. Loading/generating financial news data
3. Cleaning and preprocessing both datasets
4. Merging stock and sentiment data
5. Saving the processed dataset

Usage:
    python notebooks/01_data_preprocessing.py
=============================================================================
"""

import os
import sys
import io

# Force UTF-8 output on Windows
if sys.platform == "win32":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

# Add project root to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from src.data_collector import StockDataCollector, NewsDataCollector
from src.preprocessor import StockPreprocessor, NewsPreprocessor, merge_stock_and_sentiment


def main():
    """Run the data preprocessing pipeline."""
    print("=" * 70)
    print("   📊 STEP 1: DATA PREPROCESSING PIPELINE")
    print("=" * 70)

    # ── Configuration ──
    TICKERS = ["AAPL", "MSFT", "NVDA", "TSLA"]
    PRIMARY_TICKER = "AAPL"
    PERIOD = "2y"
    RAW_DIR = "data/raw"
    PROCESSED_DIR = "data/processed"
    PLOTS_DIR = "reports/eda_plots"

    os.makedirs(RAW_DIR, exist_ok=True)
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    os.makedirs(PLOTS_DIR, exist_ok=True)

    # ══════════════════════════════════════════════════════════════════════
    # SECTION 1: Fetch Stock Data
    # ══════════════════════════════════════════════════════════════════════
    print("\n" + "─" * 50)
    print("  SECTION 1: Fetching Stock Data")
    print("─" * 50)

    stock_collector = StockDataCollector(RAW_DIR)
    all_stock_data = {}

    for ticker in TICKERS:
        try:
            df = stock_collector.fetch_stock_data(ticker, period=PERIOD)
            stock_collector.save_stock_data(df, ticker)
            all_stock_data[ticker] = df
        except Exception as e:
            print(f"  ⚠️ Failed to fetch {ticker}: {e}")

    if not all_stock_data:
        print("❌ No stock data collected. Exiting.")
        return

    # ══════════════════════════════════════════════════════════════════════
    # SECTION 2: Generate/Load News Data
    # ══════════════════════════════════════════════════════════════════════
    print("\n" + "─" * 50)
    print("  SECTION 2: Loading Financial News Data")
    print("─" * 50)

    news_collector = NewsDataCollector(RAW_DIR)

    # Check for Kaggle dataset
    kaggle_path = os.path.join(RAW_DIR, "all-data.csv")
    if os.path.exists(kaggle_path):
        print("  Found Kaggle dataset, loading...")
        news_df = news_collector.load_kaggle_dataset(kaggle_path)
    else:
        print("  Kaggle dataset not found, generating sample data...")
        news_df = news_collector.generate_sample_news_dataset(n_samples=5000)

    news_collector.save_news_data(news_df)

    # ══════════════════════════════════════════════════════════════════════
    # SECTION 3: Preprocess Stock Data
    # ══════════════════════════════════════════════════════════════════════
    print("\n" + "─" * 50)
    print("  SECTION 3: Preprocessing Stock Data")
    print("─" * 50)

    stock_preprocessor = StockPreprocessor()
    processed_stocks = {}

    for ticker, df in all_stock_data.items():
        print(f"\n  Processing {ticker}:")
        processed_df = stock_preprocessor.preprocess_pipeline(df)
        processed_stocks[ticker] = processed_df

        # Save individual processed stock data
        filepath = os.path.join(PROCESSED_DIR, f"{ticker}_processed.csv")
        processed_df.to_csv(filepath, index=False)
        print(f"  💾 Saved to {filepath}")

    # ══════════════════════════════════════════════════════════════════════
    # SECTION 4: Preprocess News Data
    # ══════════════════════════════════════════════════════════════════════
    print("\n" + "─" * 50)
    print("  SECTION 4: Preprocessing News Data")
    print("─" * 50)

    news_preprocessor = NewsPreprocessor()
    news_clean = news_preprocessor.clean_news_data(news_df)
    daily_sentiment = news_preprocessor.aggregate_daily_sentiment(news_clean)

    # Save processed news
    news_clean.to_csv(os.path.join(PROCESSED_DIR, "news_cleaned.csv"), index=False)
    daily_sentiment.to_csv(os.path.join(PROCESSED_DIR, "daily_sentiment.csv"), index=False)
    print(f"  💾 Saved cleaned news and daily sentiment")

    # ══════════════════════════════════════════════════════════════════════
    # SECTION 5: Merge Stock and Sentiment Data
    # ══════════════════════════════════════════════════════════════════════
    print("\n" + "─" * 50)
    print("  SECTION 5: Merging Datasets")
    print("─" * 50)

    for ticker, stock_df in processed_stocks.items():
        merged = merge_stock_and_sentiment(stock_df, daily_sentiment)

        # Save merged dataset
        filepath = os.path.join(PROCESSED_DIR, f"{ticker}_merged.csv")
        merged.to_csv(filepath, index=False)
        print(f"  💾 Saved merged dataset for {ticker}: {merged.shape}")

    # ══════════════════════════════════════════════════════════════════════
    # SECTION 6: Exploratory Data Analysis (EDA)
    # ══════════════════════════════════════════════════════════════════════
    print("\n" + "─" * 50)
    print("  SECTION 6: Exploratory Data Analysis")
    print("─" * 50)

    primary_df = processed_stocks[PRIMARY_TICKER]

    # Plot 1: Stock Price History
    fig, axes = plt.subplots(2, 1, figsize=(14, 10), gridspec_kw={"height_ratios": [3, 1]})

    axes[0].plot(primary_df["Date"], primary_df["Close"], color="#2196F3", linewidth=1.5)
    axes[0].set_title(f"{PRIMARY_TICKER} - Closing Price History", fontsize=14, fontweight="bold")
    axes[0].set_ylabel("Price ($)", fontsize=12)
    axes[0].grid(True, alpha=0.3)

    axes[1].bar(primary_df["Date"], primary_df["Volume"], color="#FF9800", alpha=0.7, width=1.5)
    axes[1].set_title("Trading Volume", fontsize=12)
    axes[1].set_ylabel("Volume", fontsize=12)
    axes[1].set_xlabel("Date", fontsize=12)
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "price_volume_history.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print("  ✅ Generated price & volume history plot")

    # Plot 2: Daily Returns Distribution
    fig, ax = plt.subplots(figsize=(10, 6))
    primary_df["Close_Return"].dropna().hist(bins=50, color="#4CAF50", alpha=0.7, edgecolor="black", ax=ax)
    ax.axvline(x=0, color="red", linestyle="--", linewidth=1.5)
    ax.set_title(f"{PRIMARY_TICKER} - Daily Returns Distribution", fontsize=14, fontweight="bold")
    ax.set_xlabel("Daily Return", fontsize=12)
    ax.set_ylabel("Frequency", fontsize=12)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "returns_distribution.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print("  ✅ Generated returns distribution plot")

    # Plot 3: News Sentiment Distribution
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    sentiment_counts = news_clean["Sentiment"].value_counts()
    colors = {"positive": "#4CAF50", "negative": "#F44336", "neutral": "#FFC107"}
    sentiment_counts.plot(
        kind="bar",
        color=[colors.get(x, "#999") for x in sentiment_counts.index],
        ax=axes[0],
        edgecolor="black",
    )
    axes[0].set_title("News Sentiment Distribution", fontsize=14, fontweight="bold")
    axes[0].set_ylabel("Count", fontsize=12)
    axes[0].tick_params(axis="x", rotation=0)

    daily_sentiment.plot(
        x="Date", y="Net_Sentiment",
        ax=axes[1], color="#2196F3", linewidth=1,
        legend=False,
    )
    axes[1].axhline(y=0, color="red", linestyle="--", alpha=0.5)
    axes[1].set_title("Daily Net Sentiment Over Time", fontsize=14, fontweight="bold")
    axes[1].set_ylabel("Net Sentiment", fontsize=12)
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "sentiment_analysis.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print("  ✅ Generated sentiment analysis plots")

    # Plot 4: Target Variable Distribution
    fig, ax = plt.subplots(figsize=(8, 6))
    target_counts = primary_df["Target"].value_counts()
    target_counts.index = ["Down (0)", "Up (1)"]
    target_counts.plot(
        kind="bar",
        color=["#F44336", "#4CAF50"],
        ax=ax,
        edgecolor="black",
    )
    ax.set_title(f"{PRIMARY_TICKER} - Target Variable Distribution", fontsize=14, fontweight="bold")
    ax.set_ylabel("Count", fontsize=12)
    ax.tick_params(axis="x", rotation=0)
    for i, v in enumerate(target_counts.values):
        ax.text(i, v + 2, str(v), ha="center", fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "target_distribution.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print("  ✅ Generated target distribution plot")

    # ── Summary Statistics ──
    print("\n" + "─" * 50)
    print("  SUMMARY")
    print("─" * 50)
    for ticker, df in processed_stocks.items():
        print(f"\n  {ticker}:")
        print(f"    Records:     {len(df)}")
        print(f"    Date range:  {df['Date'].min().date()} to {df['Date'].max().date()}")
        print(f"    Avg Close:   ${df['Close'].mean():.2f}")
        print(f"    Target (Up): {(df['Target'] == 1).mean():.1%}")

    print(f"\n  News Data:")
    print(f"    Total headlines: {len(news_clean)}")
    print(f"    Daily records:   {len(daily_sentiment)}")

    print("\n" + "=" * 70)
    print("   ✅ DATA PREPROCESSING COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()

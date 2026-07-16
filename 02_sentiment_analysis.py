"""
=============================================================================
02 - Sentiment Analysis Pipeline
=============================================================================
This script handles:
1. Loading cleaned news data
2. Running VADER sentiment analysis
3. Aggregating daily sentiment scores
4. Merging VADER scores with stock data
5. Visualizing sentiment analysis results

Usage:
    python notebooks/02_sentiment_analysis.py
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

from src.sentiment_analyzer import FinancialSentimentAnalyzer, run_sentiment_pipeline


def main():
    """Run the sentiment analysis pipeline."""
    print("=" * 70)
    print("   🧠 STEP 2: SENTIMENT ANALYSIS PIPELINE")
    print("=" * 70)

    # ── Configuration ──
    PROCESSED_DIR = "data/processed"
    PLOTS_DIR = "reports/sentiment_plots"
    PRIMARY_TICKER = "AAPL"

    os.makedirs(PLOTS_DIR, exist_ok=True)

    # ══════════════════════════════════════════════════════════════════════
    # SECTION 1: Load Cleaned News Data
    # ══════════════════════════════════════════════════════════════════════
    print("\n" + "─" * 50)
    print("  SECTION 1: Loading Cleaned News Data")
    print("─" * 50)

    news_path = os.path.join(PROCESSED_DIR, "news_cleaned.csv")
    if not os.path.exists(news_path):
        print("  ⚠️ Cleaned news not found. Run 01_data_preprocessing.py first.")
        print("  Generating fresh news data...")

        from src.data_collector import NewsDataCollector
        from src.preprocessor import NewsPreprocessor

        collector = NewsDataCollector("data/raw")
        news_raw = collector.generate_sample_news_dataset()
        preprocessor = NewsPreprocessor()
        news_df = preprocessor.clean_news_data(news_raw)
    else:
        news_df = pd.read_csv(news_path)

    news_df["Date"] = pd.to_datetime(news_df["Date"])
    print(f"  ✅ Loaded {len(news_df)} headlines")

    # ══════════════════════════════════════════════════════════════════════
    # SECTION 2: Run VADER Sentiment Analysis
    # ══════════════════════════════════════════════════════════════════════
    print("\n" + "─" * 50)
    print("  SECTION 2: VADER Sentiment Analysis")
    print("─" * 50)

    analyzed_df, daily_sentiment = run_sentiment_pipeline(news_df)

    # Save analyzed headlines
    analyzed_df.to_csv(os.path.join(PROCESSED_DIR, "news_vader_analyzed.csv"), index=False)
    daily_sentiment.to_csv(os.path.join(PROCESSED_DIR, "daily_vader_sentiment.csv"), index=False)
    print(f"  💾 Saved VADER-analyzed data")

    # ══════════════════════════════════════════════════════════════════════
    # SECTION 3: Sentiment Analysis Visualizations
    # ══════════════════════════════════════════════════════════════════════
    print("\n" + "─" * 50)
    print("  SECTION 3: Sentiment Visualizations")
    print("─" * 50)

    # Plot 1: VADER vs Original Sentiment Comparison
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    if "Sentiment" in analyzed_df.columns:
        orig_counts = analyzed_df["Sentiment"].value_counts()
        vader_counts = analyzed_df["VADER_Sentiment"].value_counts()

        colors = {"positive": "#4CAF50", "negative": "#F44336", "neutral": "#FFC107"}

        orig_counts.plot(
            kind="bar",
            color=[colors.get(x, "#999") for x in orig_counts.index],
            ax=axes[0], edgecolor="black",
        )
        axes[0].set_title("Original Sentiment Labels", fontsize=13, fontweight="bold")
        axes[0].tick_params(axis="x", rotation=0)

        vader_counts.plot(
            kind="bar",
            color=[colors.get(x, "#999") for x in vader_counts.index],
            ax=axes[1], edgecolor="black",
        )
        axes[1].set_title("VADER Sentiment Classification", fontsize=13, fontweight="bold")
        axes[1].tick_params(axis="x", rotation=0)

    plt.suptitle("Sentiment Classification Comparison", fontsize=15, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "sentiment_comparison.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print("  ✅ Generated sentiment comparison plot")

    # Plot 2: Compound Score Distribution
    fig, ax = plt.subplots(figsize=(10, 6))
    analyzed_df["Compound_Score"].hist(bins=50, color="#2196F3", alpha=0.7, edgecolor="black", ax=ax)
    ax.axvline(x=0.05, color="green", linestyle="--", linewidth=1.5, label="Positive threshold")
    ax.axvline(x=-0.05, color="red", linestyle="--", linewidth=1.5, label="Negative threshold")
    ax.set_title("VADER Compound Score Distribution", fontsize=14, fontweight="bold")
    ax.set_xlabel("Compound Score", fontsize=12)
    ax.set_ylabel("Frequency", fontsize=12)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "compound_score_dist.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print("  ✅ Generated compound score distribution plot")

    # Plot 3: Daily Sentiment Trends
    fig, axes = plt.subplots(3, 1, figsize=(14, 12), sharex=True)

    # Average compound score
    axes[0].plot(daily_sentiment["Date"], daily_sentiment["Avg_Compound"],
                 color="#2196F3", linewidth=1, alpha=0.7)
    if "Sentiment_MA_7" in daily_sentiment.columns:
        axes[0].plot(daily_sentiment["Date"], daily_sentiment["Sentiment_MA_7"],
                     color="#FF5722", linewidth=2, label="7-day MA")
    axes[0].axhline(y=0, color="gray", linestyle="--", alpha=0.5)
    axes[0].set_title("Daily Average Compound Sentiment", fontsize=13, fontweight="bold")
    axes[0].set_ylabel("Compound Score")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # News volume
    axes[1].bar(daily_sentiment["Date"], daily_sentiment["News_Volume"],
                color="#9C27B0", alpha=0.6, width=1.5)
    axes[1].set_title("Daily News Volume", fontsize=13, fontweight="bold")
    axes[1].set_ylabel("Number of Headlines")
    axes[1].grid(True, alpha=0.3)

    # Sentiment volatility
    if "Sentiment_Volatility_5" in daily_sentiment.columns:
        axes[2].plot(daily_sentiment["Date"], daily_sentiment["Sentiment_Volatility_5"],
                     color="#FF9800", linewidth=1.5)
        axes[2].set_title("Sentiment Volatility (5-day Rolling Std)", fontsize=13, fontweight="bold")
        axes[2].set_ylabel("Volatility")
        axes[2].grid(True, alpha=0.3)

    axes[2].set_xlabel("Date", fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "daily_sentiment_trends.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print("  ✅ Generated daily sentiment trends plot")

    # Plot 4: Score Component Heatmap (sample)
    fig, ax = plt.subplots(figsize=(10, 6))
    sample = analyzed_df.sample(min(200, len(analyzed_df)), random_state=42)
    score_cols = ["Pos_Score", "Neg_Score", "Neu_Score", "Compound_Score"]
    score_corr = analyzed_df[score_cols].corr()

    import seaborn as sns
    sns.heatmap(score_corr, annot=True, fmt=".2f", cmap="RdYlGn", center=0,
                ax=ax, square=True, linewidths=0.5)
    ax.set_title("Sentiment Score Correlations", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "sentiment_correlations.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print("  ✅ Generated sentiment correlation heatmap")

    # ══════════════════════════════════════════════════════════════════════
    # SECTION 4: Merge with Stock Data
    # ══════════════════════════════════════════════════════════════════════
    print("\n" + "─" * 50)
    print("  SECTION 4: Merging VADER Sentiment with Stock Data")
    print("─" * 50)

    from src.preprocessor import merge_stock_and_sentiment

    for ticker in ["AAPL", "MSFT", "NVDA", "TSLA"]:
        stock_path = os.path.join(PROCESSED_DIR, f"{ticker}_processed.csv")
        if os.path.exists(stock_path):
            stock_df = pd.read_csv(stock_path)
            stock_df["Date"] = pd.to_datetime(stock_df["Date"])

            merged = merge_stock_and_sentiment(stock_df, daily_sentiment)
            merged_path = os.path.join(PROCESSED_DIR, f"{ticker}_with_sentiment.csv")
            merged.to_csv(merged_path, index=False)
            print(f"  💾 Saved {ticker} with VADER sentiment: {merged.shape}")

    # ── Summary ──
    print("\n" + "─" * 50)
    print("  SENTIMENT ANALYSIS SUMMARY")
    print("─" * 50)
    print(f"  Headlines analyzed: {len(analyzed_df)}")
    print(f"  Daily aggregations: {len(daily_sentiment)}")
    print(f"  Avg compound score: {analyzed_df['Compound_Score'].mean():.4f}")
    print(f"  Score std dev:      {analyzed_df['Compound_Score'].std():.4f}")

    if "Sentiment" in analyzed_df.columns:
        agreement = (analyzed_df["VADER_Sentiment"] == analyzed_df["Sentiment"]).mean()
        print(f"  Label agreement:    {agreement:.1%}")

    print(f"  VADER features:     {len(daily_sentiment.columns) - 1}")

    print("\n" + "=" * 70)
    print("   ✅ SENTIMENT ANALYSIS COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()

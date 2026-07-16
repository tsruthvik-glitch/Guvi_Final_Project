"""
Data Preprocessor Module
=========================
Handles cleaning, transformation, and preparation of both stock market
data and financial news data for the prediction pipeline.
"""

import pandas as pd
import numpy as np
import re
import warnings

warnings.filterwarnings("ignore")


class StockPreprocessor:
    """Preprocesses historical stock market data."""

    def __init__(self):
        self.stats = {}

    def clean_stock_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Clean and preprocess stock market data.

        Steps:
        1. Handle missing values (forward-fill then backward-fill)
        2. Remove rows with zero/negative prices
        3. Ensure proper data types
        4. Sort by date
        """
        print("🔧 Cleaning stock data...")
        df = df.copy()

        # Ensure Date column is datetime
        df["Date"] = pd.to_datetime(df["Date"])
        df = df.sort_values("Date").reset_index(drop=True)

        # Record initial stats
        initial_rows = len(df)
        initial_nulls = df.isnull().sum().sum()

        # Handle missing values
        numeric_cols = ["Open", "High", "Low", "Close", "Volume"]
        for col in numeric_cols:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")

        # Forward-fill then backward-fill for missing values
        df[numeric_cols] = df[numeric_cols].ffill().bfill()

        # Remove rows with zero or negative prices
        price_cols = ["Open", "High", "Low", "Close"]
        for col in price_cols:
            if col in df.columns:
                df = df[df[col] > 0]

        # Remove rows with zero volume
        if "Volume" in df.columns:
            df = df[df["Volume"] > 0]

        df = df.reset_index(drop=True)

        self.stats["initial_rows"] = initial_rows
        self.stats["cleaned_rows"] = len(df)
        self.stats["rows_removed"] = initial_rows - len(df)
        self.stats["nulls_filled"] = initial_nulls

        print(f"  ✅ Cleaned: {initial_rows} → {len(df)} rows")
        print(f"  🔄 Filled {initial_nulls} missing values")
        print(f"  🗑️ Removed {initial_rows - len(df)} invalid rows")

        return df

    def calculate_returns(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate various return metrics.

        Adds:
        - Daily_Return: (Close - Open) / Open
        - Close_Return: (Close_t - Close_{t-1}) / Close_{t-1}
        - Log_Return: log(Close_t / Close_{t-1})
        """
        print("📊 Calculating returns...")
        df = df.copy()

        # Intraday return
        df["Daily_Return"] = (df["Close"] - df["Open"]) / df["Open"]

        # Close-to-close return
        df["Close_Return"] = df["Close"].pct_change()

        # Log return (better for statistical analysis)
        df["Log_Return"] = np.log(df["Close"] / df["Close"].shift(1))

        # Price change (absolute)
        df["Price_Change"] = df["Close"] - df["Close"].shift(1)

        print(f"  ✅ Added return columns: Daily_Return, Close_Return, Log_Return, Price_Change")

        return df

    def generate_lag_features(
        self, df: pd.DataFrame, lags: list = None
    ) -> pd.DataFrame:
        """
        Generate lag features for time series prediction.

        Args:
            df: DataFrame with stock data
            lags: List of lag periods (default: [1, 2, 3, 5, 10])
        """
        print("⏪ Generating lag features...")
        df = df.copy()

        if lags is None:
            lags = [1, 2, 3, 5, 10]

        for lag in lags:
            df[f"Close_Lag_{lag}"] = df["Close"].shift(lag)
            df[f"Return_Lag_{lag}"] = df["Close_Return"].shift(lag)
            df[f"Volume_Lag_{lag}"] = df["Volume"].shift(lag)

        print(f"  ✅ Added lag features for periods: {lags}")

        return df

    def create_target_variable(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create the binary target variable for classification.

        Target = 1 if next day's close > current day's close
        Target = 0 if next day's close <= current day's close
        """
        print("🎯 Creating target variable...")
        df = df.copy()

        # Next day's close price
        df["Next_Close"] = df["Close"].shift(-1)

        # Binary target: 1 = price goes up, 0 = price goes down
        df["Target"] = (df["Next_Close"] > df["Close"]).astype(int)

        # Also store the actual next-day return for reference
        df["Next_Day_Return"] = (df["Next_Close"] - df["Close"]) / df["Close"]

        # Drop the last row (no next day data)
        df = df.iloc[:-1]

        up_count = (df["Target"] == 1).sum()
        down_count = (df["Target"] == 0).sum()
        print(f"  ✅ Target distribution:")
        print(f"     Up (1): {up_count} ({up_count / len(df):.1%})")
        print(f"     Down (0): {down_count} ({down_count / len(df):.1%})")

        return df

    def preprocess_pipeline(self, df: pd.DataFrame) -> pd.DataFrame:
        """Run the full stock preprocessing pipeline."""
        df = self.clean_stock_data(df)
        df = self.calculate_returns(df)
        df = self.generate_lag_features(df)
        df = self.create_target_variable(df)
        return df


class NewsPreprocessor:
    """Preprocesses financial news text data."""

    def __init__(self):
        self.stats = {}

    def clean_text(self, text: str) -> str:
        """Clean a single text string."""
        if not isinstance(text, str):
            return ""

        # Convert to lowercase
        text = text.lower()

        # Remove URLs
        text = re.sub(r"http\S+|www\.\S+", "", text)

        # Remove HTML tags
        text = re.sub(r"<.*?>", "", text)

        # Remove special characters but keep essential punctuation
        text = re.sub(r"[^a-zA-Z0-9\s.,!?'\-$%]", "", text)

        # Remove extra whitespace
        text = re.sub(r"\s+", " ", text).strip()

        return text

    def clean_news_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Clean and preprocess news data.

        Steps:
        1. Remove duplicates
        2. Clean text
        3. Remove empty headlines
        4. Standardize dates
        5. Standardize sentiment labels
        """
        print("🔧 Cleaning news data...")
        df = df.copy()

        initial_rows = len(df)

        # Remove duplicates
        df = df.drop_duplicates(subset=["Headline"], keep="first")

        # Clean headlines
        df["Headline_Clean"] = df["Headline"].apply(self.clean_text)

        # Remove empty headlines
        df = df[df["Headline_Clean"].str.len() > 10]

        # Standardize dates
        df["Date"] = pd.to_datetime(df["Date"])
        df["Date"] = df["Date"].dt.normalize()  # Remove time component

        # Standardize sentiment labels
        sentiment_map = {
            "positive": "positive",
            "negative": "negative",
            "neutral": "neutral",
            "pos": "positive",
            "neg": "negative",
            "neu": "neutral",
        }
        df["Sentiment"] = df["Sentiment"].str.strip().str.lower().map(sentiment_map)
        df = df.dropna(subset=["Sentiment"])

        # Sort by date
        df = df.sort_values("Date").reset_index(drop=True)

        self.stats["initial_rows"] = initial_rows
        self.stats["cleaned_rows"] = len(df)
        self.stats["duplicates_removed"] = initial_rows - len(df)

        print(f"  ✅ Cleaned: {initial_rows} → {len(df)} headlines")
        print(f"  🗑️ Removed {initial_rows - len(df)} duplicates/invalid entries")

        return df

    def aggregate_daily_sentiment(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Aggregate sentiment scores on a daily basis.

        Creates:
        - Daily counts of positive, negative, neutral headlines
        - Total headline count
        - Sentiment ratios
        """
        print("📊 Aggregating daily sentiment...")
        df = df.copy()

        # Create dummy variables for sentiment
        df["is_positive"] = (df["Sentiment"] == "positive").astype(int)
        df["is_negative"] = (df["Sentiment"] == "negative").astype(int)
        df["is_neutral"] = (df["Sentiment"] == "neutral").astype(int)

        # Aggregate by date
        daily = df.groupby("Date").agg(
            Positive_Count=("is_positive", "sum"),
            Negative_Count=("is_negative", "sum"),
            Neutral_Count=("is_neutral", "sum"),
            Total_News_Count=("Headline", "count"),
        ).reset_index()

        # Calculate ratios
        daily["Positive_Ratio"] = daily["Positive_Count"] / daily["Total_News_Count"]
        daily["Negative_Ratio"] = daily["Negative_Count"] / daily["Total_News_Count"]
        daily["Neutral_Ratio"] = daily["Neutral_Count"] / daily["Total_News_Count"]

        # Net sentiment (positive - negative) / total
        daily["Net_Sentiment"] = (
            (daily["Positive_Count"] - daily["Negative_Count"]) / daily["Total_News_Count"]
        )

        print(f"  ✅ Aggregated to {len(daily)} trading days")

        return daily


def merge_stock_and_sentiment(
    stock_df: pd.DataFrame,
    sentiment_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Merge stock market data with daily sentiment data.

    Performs a left join on Date to preserve all trading days.
    Missing sentiment data (weekends/holidays) is forward-filled.
    """
    print("🔗 Merging stock and sentiment data...")

    stock_df = stock_df.copy()
    sentiment_df = sentiment_df.copy()

    # Normalize dates
    stock_df["Date"] = pd.to_datetime(stock_df["Date"]).dt.normalize()
    sentiment_df["Date"] = pd.to_datetime(sentiment_df["Date"]).dt.normalize()

    # Merge on date
    merged = pd.merge(stock_df, sentiment_df, on="Date", how="left")

    # Fill missing sentiment data (non-trading days)
    sentiment_cols = [
        "Positive_Count", "Negative_Count", "Neutral_Count",
        "Total_News_Count", "Positive_Ratio", "Negative_Ratio",
        "Neutral_Ratio", "Net_Sentiment",
    ]

    for col in sentiment_cols:
        if col in merged.columns:
            merged[col] = merged[col].ffill().fillna(0)

    print(f"  ✅ Merged dataset: {len(merged)} rows x {len(merged.columns)} columns")

    return merged


if __name__ == "__main__":
    # Example usage
    print("Run this module through the pipeline scripts.")

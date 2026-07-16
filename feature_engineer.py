"""
Feature Engineer Module
========================
Creates technical indicators, sentiment features, and temporal features
for the financial market prediction pipeline.
"""

import pandas as pd
import numpy as np
import ta
import warnings

warnings.filterwarnings("ignore")


class FeatureEngineer:
    """Creates features for market prediction from stock and sentiment data."""

    def __init__(self):
        self.feature_names = {
            "technical": [],
            "sentiment": [],
            "temporal": [],
            "all": [],
        }

    def add_technical_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add technical analysis indicators to the stock data.

        Indicators:
        - SMA (5, 10, 20)
        - EMA (12, 26)
        - RSI (14)
        - MACD (12, 26, 9)
        - Bollinger Bands (20, 2σ)
        - ATR (14)
        - Volume indicators
        """
        print("📐 Adding technical indicators...")
        df = df.copy()

        close = df["Close"]
        high = df["High"]
        low = df["Low"]
        volume = df["Volume"]

        # ── Simple Moving Averages ──
        for period in [5, 10, 20]:
            col_name = f"SMA_{period}"
            df[col_name] = close.rolling(window=period, min_periods=1).mean()
            self.feature_names["technical"].append(col_name)

        # SMA ratio (price relative to SMA)
        df["Price_SMA_5_Ratio"] = close / df["SMA_5"]
        df["Price_SMA_20_Ratio"] = close / df["SMA_20"]
        self.feature_names["technical"].extend(["Price_SMA_5_Ratio", "Price_SMA_20_Ratio"])

        # SMA crossover signals
        df["SMA_5_20_Cross"] = (df["SMA_5"] > df["SMA_20"]).astype(int)
        self.feature_names["technical"].append("SMA_5_20_Cross")

        # ── Exponential Moving Averages ──
        for period in [12, 26]:
            col_name = f"EMA_{period}"
            df[col_name] = close.ewm(span=period, adjust=False).mean()
            self.feature_names["technical"].append(col_name)

        df["EMA_12_26_Cross"] = (df["EMA_12"] > df["EMA_26"]).astype(int)
        self.feature_names["technical"].append("EMA_12_26_Cross")

        # ── Relative Strength Index (RSI-14) ──
        df["RSI_14"] = ta.momentum.RSIIndicator(close, window=14).rsi()
        df["RSI_14"] = df["RSI_14"].fillna(50)  # Neutral RSI for initial NaN values
        self.feature_names["technical"].append("RSI_14")

        # RSI zones
        df["RSI_Overbought"] = (df["RSI_14"] > 70).astype(int)
        df["RSI_Oversold"] = (df["RSI_14"] < 30).astype(int)
        self.feature_names["technical"].extend(["RSI_Overbought", "RSI_Oversold"])

        # ── MACD (12, 26, 9) ──
        macd_indicator = ta.trend.MACD(close, window_slow=26, window_fast=12, window_sign=9)
        df["MACD"] = macd_indicator.macd()
        df["MACD_Signal"] = macd_indicator.macd_signal()
        df["MACD_Histogram"] = macd_indicator.macd_diff()
        df["MACD_Cross"] = (df["MACD"] > df["MACD_Signal"]).astype(int)
        self.feature_names["technical"].extend([
            "MACD", "MACD_Signal", "MACD_Histogram", "MACD_Cross"
        ])

        # ── Bollinger Bands (20, 2σ) ──
        bb_indicator = ta.volatility.BollingerBands(close, window=20, window_dev=2)
        df["BB_Upper"] = bb_indicator.bollinger_hband()
        df["BB_Middle"] = bb_indicator.bollinger_mavg()
        df["BB_Lower"] = bb_indicator.bollinger_lband()
        df["BB_Width"] = (df["BB_Upper"] - df["BB_Lower"]) / df["BB_Middle"]
        df["BB_Pct"] = (close - df["BB_Lower"]) / (df["BB_Upper"] - df["BB_Lower"])
        self.feature_names["technical"].extend([
            "BB_Upper", "BB_Middle", "BB_Lower", "BB_Width", "BB_Pct"
        ])

        # ── Average True Range (ATR-14) ──
        df["ATR_14"] = ta.volatility.AverageTrueRange(
            high, low, close, window=14
        ).average_true_range()
        df["ATR_14"] = df["ATR_14"].fillna(0)
        self.feature_names["technical"].append("ATR_14")

        # ── Volume Indicators ──
        df["Volume_SMA_10"] = volume.rolling(window=10, min_periods=1).mean()
        df["Volume_Ratio"] = volume / df["Volume_SMA_10"]
        df["Volume_Change"] = volume.pct_change().fillna(0)
        self.feature_names["technical"].extend([
            "Volume_SMA_10", "Volume_Ratio", "Volume_Change"
        ])

        # ── On-Balance Volume (OBV) ──
        df["OBV"] = ta.volume.OnBalanceVolumeIndicator(close, volume).on_balance_volume()
        self.feature_names["technical"].append("OBV")

        # ── Price Position ──
        df["High_Low_Range"] = (high - low) / close
        df["Close_Position"] = (close - low) / (high - low)
        df["Close_Position"] = df["Close_Position"].fillna(0.5)
        self.feature_names["technical"].extend(["High_Low_Range", "Close_Position"])

        # Fill remaining NaN values
        for col in self.feature_names["technical"]:
            if col in df.columns:
                df[col] = df[col].ffill().bfill().fillna(0)

        print(f"  ✅ Added {len(self.feature_names['technical'])} technical indicators")

        return df

    def add_sentiment_features(
        self,
        df: pd.DataFrame,
        daily_sentiment: pd.DataFrame = None,
    ) -> pd.DataFrame:
        """
        Add sentiment-based features to the dataset.

        If daily_sentiment is provided, merge it; otherwise use existing
        sentiment columns in df.
        """
        print("💬 Adding sentiment features...")
        df = df.copy()

        if daily_sentiment is not None:
            # Merge sentiment data
            daily_sentiment["Date"] = pd.to_datetime(daily_sentiment["Date"]).dt.normalize()
            df["Date"] = pd.to_datetime(df["Date"]).dt.normalize()

            sentiment_cols = [c for c in daily_sentiment.columns if c != "Date"]
            df = pd.merge(df, daily_sentiment, on="Date", how="left")

            # Forward-fill missing sentiment data
            for col in sentiment_cols:
                if col in df.columns:
                    df[col] = df[col].ffill().fillna(0)

        # Define sentiment feature names
        sentiment_features = [
            "Avg_Compound", "Avg_Pos_Score", "Avg_Neg_Score", "Avg_Neu_Score",
            "Compound_Std", "Compound_Min", "Compound_Max", "Compound_Median",
            "VADER_Positive_Count", "VADER_Negative_Count", "VADER_Neutral_Count",
            "News_Volume", "Sentiment_Spread", "Sentiment_Momentum",
            "Sentiment_MA_3", "Sentiment_MA_7", "Sentiment_Volatility_5",
            "Pos_Neg_Ratio",
        ]

        # Also check for preprocessor sentiment features
        preprocessor_features = [
            "Positive_Count", "Negative_Count", "Neutral_Count",
            "Total_News_Count", "Positive_Ratio", "Negative_Ratio",
            "Neutral_Ratio", "Net_Sentiment",
        ]

        available_sentiment = [
            f for f in sentiment_features + preprocessor_features
            if f in df.columns
        ]

        self.feature_names["sentiment"] = available_sentiment

        # Fill any remaining NaN
        for col in available_sentiment:
            df[col] = df[col].fillna(0)

        print(f"  ✅ Added {len(available_sentiment)} sentiment features")

        return df

    def add_temporal_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add time-based features.

        Features:
        - Day of week (0=Monday, 4=Friday)
        - Month
        - Is Monday / Is Friday flags
        - Rolling volatility (5, 10 day)
        """
        print("📅 Adding temporal features...")
        df = df.copy()

        df["Date"] = pd.to_datetime(df["Date"])

        # Day of week
        df["Day_of_Week"] = df["Date"].dt.dayofweek
        df["Is_Monday"] = (df["Day_of_Week"] == 0).astype(int)
        df["Is_Friday"] = (df["Day_of_Week"] == 4).astype(int)

        # Month
        df["Month"] = df["Date"].dt.month

        # Quarter
        df["Quarter"] = df["Date"].dt.quarter

        # Rolling volatility
        if "Close_Return" in df.columns:
            df["Rolling_Volatility_5"] = (
                df["Close_Return"].rolling(window=5, min_periods=1).std()
            )
            df["Rolling_Volatility_10"] = (
                df["Close_Return"].rolling(window=10, min_periods=1).std()
            )
            df["Rolling_Volatility_20"] = (
                df["Close_Return"].rolling(window=20, min_periods=1).std()
            )
        else:
            df["Rolling_Volatility_5"] = 0
            df["Rolling_Volatility_10"] = 0
            df["Rolling_Volatility_20"] = 0

        # Previous day return
        if "Close_Return" in df.columns:
            df["Prev_Day_Return"] = df["Close_Return"].shift(1).fillna(0)
        else:
            df["Prev_Day_Return"] = 0

        # Cumulative return (5 day)
        if "Close_Return" in df.columns:
            df["Cumulative_Return_5"] = df["Close_Return"].rolling(5, min_periods=1).sum()
        else:
            df["Cumulative_Return_5"] = 0

        temporal_features = [
            "Day_of_Week", "Is_Monday", "Is_Friday", "Month", "Quarter",
            "Rolling_Volatility_5", "Rolling_Volatility_10", "Rolling_Volatility_20",
            "Prev_Day_Return", "Cumulative_Return_5",
        ]

        self.feature_names["temporal"] = temporal_features

        # Fill NaN
        for col in temporal_features:
            if col in df.columns:
                df[col] = df[col].fillna(0)

        print(f"  ✅ Added {len(temporal_features)} temporal features")

        return df

    def engineer_all_features(
        self,
        df: pd.DataFrame,
        daily_sentiment: pd.DataFrame = None,
    ) -> pd.DataFrame:
        """
        Run the complete feature engineering pipeline.

        Args:
            df: Preprocessed stock DataFrame
            daily_sentiment: Aggregated daily sentiment DataFrame

        Returns:
            Feature-enriched DataFrame
        """
        print("=" * 60)
        print("⚙️ FEATURE ENGINEERING PIPELINE")
        print("=" * 60)

        df = self.add_technical_indicators(df)
        df = self.add_sentiment_features(df, daily_sentiment)
        df = self.add_temporal_features(df)

        # Compile all feature names
        self.feature_names["all"] = (
            self.feature_names["technical"]
            + self.feature_names["sentiment"]
            + self.feature_names["temporal"]
        )

        # Add lag features if they exist
        lag_features = [c for c in df.columns if c.startswith(("Close_Lag_", "Return_Lag_", "Volume_Lag_"))]
        self.feature_names["all"].extend(lag_features)

        # Remove any features not in the dataframe
        self.feature_names["all"] = [
            f for f in self.feature_names["all"] if f in df.columns
        ]

        # Drop rows with NaN in essential features (from rolling calculations)
        initial_len = len(df)
        df = df.dropna(subset=["Target"] if "Target" in df.columns else [])

        # Fill remaining NaN
        for col in self.feature_names["all"]:
            if col in df.columns:
                df[col] = df[col].fillna(0)

        # Replace infinities
        df = df.replace([np.inf, -np.inf], 0)

        print(f"\n{'=' * 60}")
        print(f"✅ FEATURE ENGINEERING COMPLETE")
        print(f"   Total features: {len(self.feature_names['all'])}")
        print(f"   - Technical: {len(self.feature_names['technical'])}")
        print(f"   - Sentiment: {len(self.feature_names['sentiment'])}")
        print(f"   - Temporal: {len(self.feature_names['temporal'])}")
        print(f"   - Lag: {len(lag_features)}")
        print(f"   Dataset shape: {df.shape}")
        print(f"{'=' * 60}")

        return df

    def get_feature_names(self, category: str = "all") -> list:
        """Get feature names by category."""
        return self.feature_names.get(category, self.feature_names["all"])


if __name__ == "__main__":
    print("Run this module through the pipeline scripts.")

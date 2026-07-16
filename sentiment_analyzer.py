"""
Sentiment Analyzer Module
==========================
Performs sentiment analysis on financial news headlines using VADER
(Valence Aware Dictionary and sEntiment Reasoner) and generates
aggregated sentiment features for the prediction pipeline.
"""

import pandas as pd
import numpy as np
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
import warnings

warnings.filterwarnings("ignore")


class FinancialSentimentAnalyzer:
    """
    Analyzes sentiment of financial news using VADER.

    VADER is specifically tuned for social media and news text,
    making it effective for financial headline sentiment analysis.
    """

    def __init__(self):
        self.analyzer = SentimentIntensityAnalyzer()

        # Add financial-specific lexicon enhancements
        financial_lexicon = {
            "bullish": 2.5,
            "bearish": -2.5,
            "rally": 2.0,
            "surge": 2.5,
            "plunge": -3.0,
            "crash": -3.5,
            "soar": 2.5,
            "tumble": -2.5,
            "boom": 2.0,
            "bust": -2.5,
            "upgrade": 1.5,
            "downgrade": -1.5,
            "outperform": 1.5,
            "underperform": -1.5,
            "overweight": 1.0,
            "underweight": -1.0,
            "beat": 1.5,
            "miss": -1.5,
            "exceeded": 1.5,
            "disappointed": -2.0,
            "optimistic": 1.5,
            "pessimistic": -1.5,
            "growth": 1.0,
            "decline": -1.0,
            "profit": 1.5,
            "loss": -1.5,
            "revenue": 0.5,
            "debt": -0.5,
            "bankruptcy": -3.5,
            "acquisition": 0.5,
            "merger": 0.3,
            "layoff": -2.0,
            "layoffs": -2.0,
            "dividend": 1.0,
            "buyback": 1.0,
            "innovation": 1.0,
            "disruption": -0.5,
            "lawsuit": -1.5,
            "investigation": -1.0,
            "fraud": -3.0,
            "scandal": -2.5,
            "record": 1.0,
            "breakthrough": 2.0,
            "volatile": -0.5,
            "volatility": -0.5,
            "recession": -2.5,
            "inflation": -1.0,
            "deflation": -0.5,
            "stimulus": 1.0,
            "regulatory": -0.3,
            "approval": 1.5,
            "rejection": -1.5,
        }

        self.analyzer.lexicon.update(financial_lexicon)

    def analyze_headline(self, headline: str) -> dict:
        """
        Analyze sentiment of a single headline.

        Returns:
            Dictionary with positive, negative, neutral, and compound scores.
        """
        if not isinstance(headline, str) or len(headline.strip()) == 0:
            return {
                "pos_score": 0.0,
                "neg_score": 0.0,
                "neu_score": 0.0,
                "compound_score": 0.0,
            }

        scores = self.analyzer.polarity_scores(headline)

        return {
            "pos_score": scores["pos"],
            "neg_score": scores["neg"],
            "neu_score": scores["neu"],
            "compound_score": scores["compound"],
        }

    def analyze_dataframe(self, df: pd.DataFrame, text_column: str = "Headline") -> pd.DataFrame:
        """
        Analyze sentiment for all headlines in a DataFrame.

        Args:
            df: DataFrame with news headlines
            text_column: Name of the column containing text

        Returns:
            DataFrame with added sentiment score columns
        """
        print("🧠 Running VADER sentiment analysis on headlines...")
        df = df.copy()

        # Use clean text if available, otherwise use original
        if "Headline_Clean" in df.columns:
            text_col = "Headline_Clean"
        else:
            text_col = text_column

        # Analyze each headline
        sentiment_scores = df[text_col].apply(
            lambda x: pd.Series(self.analyze_headline(x))
        )

        df["Pos_Score"] = sentiment_scores["pos_score"]
        df["Neg_Score"] = sentiment_scores["neg_score"]
        df["Neu_Score"] = sentiment_scores["neu_score"]
        df["Compound_Score"] = sentiment_scores["compound_score"]

        # Classify based on compound score
        df["VADER_Sentiment"] = df["Compound_Score"].apply(self._classify_compound)

        print(f"  ✅ Analyzed {len(df)} headlines")
        print(f"  📊 VADER Sentiment Distribution:")
        print(f"     Positive: {(df['VADER_Sentiment'] == 'positive').sum()}")
        print(f"     Negative: {(df['VADER_Sentiment'] == 'negative').sum()}")
        print(f"     Neutral:  {(df['VADER_Sentiment'] == 'neutral').sum()}")

        # Compare with original labels if available
        if "Sentiment" in df.columns:
            agreement = (df["VADER_Sentiment"] == df["Sentiment"]).mean()
            print(f"  🎯 Agreement with original labels: {agreement:.1%}")

        return df

    def _classify_compound(self, compound_score: float) -> str:
        """Classify compound score into sentiment category."""
        if compound_score >= 0.05:
            return "positive"
        elif compound_score <= -0.05:
            return "negative"
        else:
            return "neutral"

    def aggregate_daily_scores(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Aggregate VADER sentiment scores on a daily basis.

        Creates comprehensive daily sentiment features.
        """
        print("📊 Aggregating daily VADER sentiment scores...")
        df = df.copy()

        df["Date"] = pd.to_datetime(df["Date"]).dt.normalize()

        # Aggregate
        daily = df.groupby("Date").agg(
            # Average scores
            Avg_Compound=("Compound_Score", "mean"),
            Avg_Pos_Score=("Pos_Score", "mean"),
            Avg_Neg_Score=("Neg_Score", "mean"),
            Avg_Neu_Score=("Neu_Score", "mean"),

            # Score statistics
            Compound_Std=("Compound_Score", "std"),
            Compound_Min=("Compound_Score", "min"),
            Compound_Max=("Compound_Score", "max"),
            Compound_Median=("Compound_Score", "median"),

            # Counts by VADER classification
            VADER_Positive_Count=("VADER_Sentiment", lambda x: (x == "positive").sum()),
            VADER_Negative_Count=("VADER_Sentiment", lambda x: (x == "negative").sum()),
            VADER_Neutral_Count=("VADER_Sentiment", lambda x: (x == "neutral").sum()),

            # Total news volume
            News_Volume=("Compound_Score", "count"),
        ).reset_index()

        # Fill NaN std (when only 1 headline per day)
        daily["Compound_Std"] = daily["Compound_Std"].fillna(0)

        # Sentiment spread (range)
        daily["Sentiment_Spread"] = daily["Compound_Max"] - daily["Compound_Min"]

        # Sentiment momentum (day-over-day change)
        daily["Sentiment_Momentum"] = daily["Avg_Compound"].diff()
        daily["Sentiment_Momentum"] = daily["Sentiment_Momentum"].fillna(0)

        # Rolling sentiment features
        daily["Sentiment_MA_3"] = daily["Avg_Compound"].rolling(3, min_periods=1).mean()
        daily["Sentiment_MA_7"] = daily["Avg_Compound"].rolling(7, min_periods=1).mean()
        daily["Sentiment_Volatility_5"] = daily["Avg_Compound"].rolling(5, min_periods=1).std().fillna(0)

        # Positive-to-negative ratio (avoid division by zero)
        daily["Pos_Neg_Ratio"] = daily["VADER_Positive_Count"] / (
            daily["VADER_Negative_Count"] + 1
        )

        print(f"  ✅ Aggregated to {len(daily)} days with {len(daily.columns)} features")

        return daily


def run_sentiment_pipeline(
    news_df: pd.DataFrame,
    text_column: str = "Headline",
) -> tuple:
    """
    Run the complete sentiment analysis pipeline.

    Args:
        news_df: DataFrame with news headlines
        text_column: Column containing headline text

    Returns:
        Tuple of (analyzed_df, daily_sentiment_df)
    """
    print("=" * 60)
    print("🧠 SENTIMENT ANALYSIS PIPELINE")
    print("=" * 60)

    analyzer = FinancialSentimentAnalyzer()

    # Analyze individual headlines
    analyzed_df = analyzer.analyze_dataframe(news_df, text_column)

    # Aggregate daily
    daily_sentiment = analyzer.aggregate_daily_scores(analyzed_df)

    print("\n" + "=" * 60)
    print("✅ SENTIMENT ANALYSIS COMPLETE")
    print(f"   Headlines analyzed: {len(analyzed_df)}")
    print(f"   Daily aggregations: {len(daily_sentiment)}")
    print("=" * 60)

    return analyzed_df, daily_sentiment


if __name__ == "__main__":
    print("Run this module through the pipeline scripts.")

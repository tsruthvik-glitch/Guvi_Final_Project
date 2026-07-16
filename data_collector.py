"""
Data Collector Module
=====================
Fetches historical stock market data from Yahoo Finance and loads/generates
financial news sentiment data for the prediction pipeline.
"""

import os
import pandas as pd
import numpy as np
import yfinance as yf
from datetime import datetime, timedelta
from tqdm import tqdm


class StockDataCollector:
    """Collects historical stock market data from Yahoo Finance."""

    SUPPORTED_TICKERS = {
        "AAPL": "Apple Inc.",
        "MSFT": "Microsoft Corporation",
        "NVDA": "NVIDIA Corporation",
        "TSLA": "Tesla Inc.",
    }

    def __init__(self, data_dir: str = "data/raw"):
        self.data_dir = data_dir
        os.makedirs(data_dir, exist_ok=True)

    def fetch_stock_data(
        self,
        ticker: str,
        start_date: str = None,
        end_date: str = None,
        period: str = "2y",
    ) -> pd.DataFrame:
        """
        Fetch historical stock data from Yahoo Finance.

        Args:
            ticker: Stock ticker symbol (e.g., 'AAPL')
            start_date: Start date (YYYY-MM-DD). If None, uses period.
            end_date: End date (YYYY-MM-DD). If None, uses today.
            period: Time period to fetch if start_date is None (default: '2y')

        Returns:
            DataFrame with OHLCV data
        """
        print(f"📈 Fetching stock data for {ticker}...")

        stock = yf.Ticker(ticker)

        if start_date and end_date:
            df = stock.history(start=start_date, end=end_date)
        else:
            df = stock.history(period=period)

        if df.empty:
            raise ValueError(f"No data found for ticker: {ticker}")

        # Clean up the dataframe
        df = df.reset_index()
        df.columns = [col if isinstance(col, str) else col[0] for col in df.columns]

        # Ensure we have standard column names
        rename_map = {}
        for col in df.columns:
            col_lower = col.lower()
            if col_lower == "date":
                rename_map[col] = "Date"
            elif col_lower == "open":
                rename_map[col] = "Open"
            elif col_lower == "high":
                rename_map[col] = "High"
            elif col_lower == "low":
                rename_map[col] = "Low"
            elif col_lower == "close":
                rename_map[col] = "Close"
            elif col_lower == "volume":
                rename_map[col] = "Volume"

        df = df.rename(columns=rename_map)

        # Keep only essential columns
        essential_cols = ["Date", "Open", "High", "Low", "Close", "Volume"]
        available_cols = [c for c in essential_cols if c in df.columns]
        df = df[available_cols]

        # Ensure Date is datetime
        df["Date"] = pd.to_datetime(df["Date"])
        df["Date"] = df["Date"].dt.tz_localize(None)
        df = df.sort_values("Date").reset_index(drop=True)

        # Add ticker column
        df["Ticker"] = ticker

        print(f"  ✅ Fetched {len(df)} trading days for {ticker}")
        print(f"  📅 Date range: {df['Date'].min().date()} to {df['Date'].max().date()}")

        return df

    def fetch_multiple_stocks(
        self, tickers: list = None, **kwargs
    ) -> dict:
        """Fetch data for multiple stocks."""
        if tickers is None:
            tickers = list(self.SUPPORTED_TICKERS.keys())

        stock_data = {}
        for ticker in tqdm(tickers, desc="Fetching stocks"):
            try:
                stock_data[ticker] = self.fetch_stock_data(ticker, **kwargs)
            except Exception as e:
                print(f"  ⚠️ Error fetching {ticker}: {e}")

        return stock_data

    def save_stock_data(self, df: pd.DataFrame, ticker: str):
        """Save stock data to CSV."""
        filepath = os.path.join(self.data_dir, f"{ticker}_stock_data.csv")
        df.to_csv(filepath, index=False)
        print(f"  💾 Saved to {filepath}")
        return filepath


class NewsDataCollector:
    """
    Loads and manages financial news sentiment data.

    Uses a bundled sample dataset based on the structure of the
    Kaggle 'Sentiment Analysis for Financial News' dataset.
    """

    def __init__(self, data_dir: str = "data/raw"):
        self.data_dir = data_dir
        os.makedirs(data_dir, exist_ok=True)

    def generate_sample_news_dataset(self, n_samples: int = 5000) -> pd.DataFrame:
        """
        Generate a realistic sample financial news dataset with headlines
        and sentiment labels, similar to the Kaggle financial news dataset.

        This serves as a working demonstration dataset. For production use,
        replace with the actual Kaggle dataset or a live news API.
        """
        print("📰 Generating sample financial news dataset...")

        np.random.seed(42)

        # Realistic financial news headline templates
        positive_headlines = [
            "{company} reports record quarterly earnings, beating analyst expectations",
            "{company} stock surges on strong revenue growth and optimistic guidance",
            "{company} announces major partnership deal worth billions",
            "Analysts upgrade {company} to buy rating amid strong market fundamentals",
            "{company} launches innovative product line, shares rally",
            "{company} exceeds profit forecasts, dividend increase announced",
            "Market rally lifts {company} to all-time high on positive economic data",
            "{company} expands into new markets, investors optimistic",
            "Strong consumer demand drives {company} sales to new record",
            "{company} reports 20% revenue increase in latest quarter",
            "Tech sector boom pushes {company} shares higher",
            "{company} acquires competitor in strategic growth move",
            "Institutional investors increase stake in {company} amid bullish outlook",
            "{company} receives regulatory approval for new product launch",
            "Wall Street raises price target for {company} stock",
            "{company} posts double-digit growth in cloud services revenue",
            "Strong job market data boosts {company} and broader market",
            "{company} shares jump after positive clinical trial results",
            "Federal Reserve signals rate cuts, boosting {company} valuation",
            "{company} named top pick by major investment bank",
            "{company} reports surge in subscription growth exceeding expectations",
            "New government contract awarded to {company}, shares rise",
            "{company} AI division shows breakthrough performance metrics",
            "Consumer confidence rises, lifting {company} retail prospects",
            "{company} beats revenue and earnings estimates for fifth straight quarter",
        ]

        negative_headlines = [
            "{company} misses earnings estimates, shares plunge in after-hours trading",
            "{company} announces layoffs amid slowing growth concerns",
            "Market downturn drags {company} stock to six-month low",
            "Regulatory probe into {company} practices sends shares tumbling",
            "{company} warns of supply chain disruptions affecting quarterly results",
            "Analysts downgrade {company} citing competitive pressures and margin squeeze",
            "{company} revenue falls short of expectations as demand weakens",
            "Trade tensions escalate, weighing on {company} international sales",
            "{company} faces class-action lawsuit over misleading financial statements",
            "Rising inflation concerns impact {company} profit margins significantly",
            "{company} CEO resigns amid governance controversy",
            "Cybersecurity breach at {company} exposes millions of customer records",
            "{company} recalls major product line due to safety defects",
            "Credit rating agency downgrades {company} debt to junk status",
            "{company} suspends dividend payment amid cash flow concerns",
            "Tech selloff accelerates, {company} drops 8% in single session",
            "{company} loses major government contract to competitor",
            "Global recession fears mount as {company} issues profit warning",
            "{company} faces antitrust investigation in multiple jurisdictions",
            "Interest rate hikes pressure {company} growth stock valuation",
            "{company} reports unexpected loss in core business segment",
            "Supply chain crisis forces {company} to halt production temporarily",
            "{company} market share declines amid increased competition",
            "Insider selling at {company} raises red flags among investors",
            "{company} cuts full-year guidance citing macroeconomic headwinds",
        ]

        neutral_headlines = [
            "{company} shares trade flat ahead of quarterly earnings report",
            "{company} announces organizational restructuring with neutral market impact",
            "Industry analysts maintain hold rating on {company} stock",
            "{company} appoints new board member from technology sector",
            "Mixed economic signals leave {company} investors uncertain about direction",
            "{company} releases annual sustainability report highlighting ESG progress",
            "Trading volume for {company} remains below average this week",
            "{company} files regulatory documents for routine compliance update",
            "Market opens mixed as {company} consolidates recent gains",
            "{company} holds annual shareholder meeting with no major announcements",
            "{company} maintains current dividend level at board meeting",
            "Sector rotation continues with {company} moving sideways",
            "{company} completes previously announced debt refinancing",
            "Analysts split on {company} outlook with mixed signals from data",
            "{company} reports results in line with market expectations",
            "No change in {company} strategy following management review",
            "{company} opens new regional office as part of expansion plan",
            "Industry conference features {company} presentation on market trends",
            "{company} patent filing reveals ongoing R&D investments",
            "Market watchers note {company} trading within established range",
        ]

        companies = ["Apple", "Microsoft", "NVIDIA", "Tesla", "Amazon",
                      "Google", "Meta", "Netflix", "AMD", "Intel",
                      "Salesforce", "Adobe", "Uber", "Airbnb", "Snap"]

        headlines = []
        sentiments = []

        # Generate headlines with realistic distribution: 30% positive, 25% negative, 45% neutral
        for _ in range(n_samples):
            company = np.random.choice(companies)
            rand = np.random.random()

            if rand < 0.30:
                template = np.random.choice(positive_headlines)
                sentiment = "positive"
            elif rand < 0.55:
                template = np.random.choice(negative_headlines)
                sentiment = "negative"
            else:
                template = np.random.choice(neutral_headlines)
                sentiment = "neutral"

            headline = template.format(company=company)
            headlines.append(headline)
            sentiments.append(sentiment)

        # Generate dates spanning the last 2 years
        end_date = datetime.now()
        start_date = end_date - timedelta(days=730)
        dates = pd.date_range(start=start_date, end=end_date, periods=n_samples)
        dates = dates + pd.to_timedelta(np.random.randint(0, 86400, n_samples), unit="s")

        df = pd.DataFrame({
            "Date": dates,
            "Headline": headlines,
            "Sentiment": sentiments,
        })

        df = df.sort_values("Date").reset_index(drop=True)

        print(f"  ✅ Generated {len(df)} news headlines")
        print(f"  📊 Sentiment distribution:")
        print(f"     Positive: {(df['Sentiment'] == 'positive').sum()} ({(df['Sentiment'] == 'positive').mean():.1%})")
        print(f"     Negative: {(df['Sentiment'] == 'negative').sum()} ({(df['Sentiment'] == 'negative').mean():.1%})")
        print(f"     Neutral:  {(df['Sentiment'] == 'neutral').sum()} ({(df['Sentiment'] == 'neutral').mean():.1%})")

        return df

    def load_kaggle_dataset(self, filepath: str) -> pd.DataFrame:
        """
        Load the Kaggle financial news sentiment dataset.

        Expected format: CSV with columns 'Sentiment' and 'News Headline'
        (or 'text' and 'label').
        """
        print(f"📰 Loading Kaggle dataset from {filepath}...")

        df = pd.read_csv(filepath, encoding="latin-1", header=None)

        # Handle different column formats
        if df.shape[1] == 2:
            df.columns = ["Sentiment", "Headline"]
        elif df.shape[1] >= 2:
            df.columns = ["Sentiment", "Headline"] + [f"col_{i}" for i in range(2, df.shape[1])]
            # Sometimes the headline is split across columns
            text_cols = [c for c in df.columns if c != "Sentiment"]
            df["Headline"] = df[text_cols].astype(str).agg(" ".join, axis=1)
            df = df[["Sentiment", "Headline"]]

        # Standardize sentiment labels
        sentiment_map = {
            "positive": "positive",
            "negative": "negative",
            "neutral": "neutral",
        }
        df["Sentiment"] = df["Sentiment"].str.strip().str.lower().map(sentiment_map)
        df = df.dropna(subset=["Sentiment"])

        # Add a synthetic date range for alignment
        end_date = datetime.now()
        start_date = end_date - timedelta(days=730)
        df["Date"] = pd.date_range(start=start_date, end=end_date, periods=len(df))

        print(f"  ✅ Loaded {len(df)} headlines")
        return df

    def save_news_data(self, df: pd.DataFrame, filename: str = "financial_news.csv"):
        """Save news data to CSV."""
        filepath = os.path.join(self.data_dir, filename)
        df.to_csv(filepath, index=False)
        print(f"  💾 Saved to {filepath}")
        return filepath


def collect_all_data(
    tickers: list = None,
    period: str = "2y",
    data_dir: str = "data/raw",
    use_sample_news: bool = True,
    kaggle_path: str = None,
):
    """
    Main function to collect all required data.

    Args:
        tickers: List of stock tickers (default: AAPL, MSFT, NVDA, TSLA)
        period: Historical data period
        data_dir: Directory to save raw data
        use_sample_news: Whether to generate sample news data
        kaggle_path: Path to Kaggle dataset (if available)

    Returns:
        Tuple of (stock_data_dict, news_df)
    """
    print("=" * 60)
    print("📊 FINANCIAL DATA COLLECTION PIPELINE")
    print("=" * 60)

    if tickers is None:
        tickers = ["AAPL", "MSFT", "NVDA", "TSLA"]

    # Collect stock data
    stock_collector = StockDataCollector(data_dir)
    stock_data = {}

    for ticker in tickers:
        try:
            df = stock_collector.fetch_stock_data(ticker, period=period)
            stock_collector.save_stock_data(df, ticker)
            stock_data[ticker] = df
        except Exception as e:
            print(f"  ⚠️ Failed to fetch {ticker}: {e}")

    # Collect news data
    news_collector = NewsDataCollector(data_dir)

    if kaggle_path and os.path.exists(kaggle_path):
        news_df = news_collector.load_kaggle_dataset(kaggle_path)
    elif use_sample_news:
        news_df = news_collector.generate_sample_news_dataset()
    else:
        news_df = pd.DataFrame(columns=["Date", "Headline", "Sentiment"])

    news_collector.save_news_data(news_df)

    print("\n" + "=" * 60)
    print("✅ DATA COLLECTION COMPLETE")
    print(f"   Stocks collected: {list(stock_data.keys())}")
    print(f"   News headlines: {len(news_df)}")
    print("=" * 60)

    return stock_data, news_df


if __name__ == "__main__":
    stock_data, news_df = collect_all_data()

# Financial Market Movement Prediction
## Project Presentation Deck

---

## Slide 1: Title

### Financial Market Movement Prediction Using News Sentiment and Market Data

**An AI-Powered Financial Analytics System**

*Combining Technical Analysis with Natural Language Processing*

---

## Slide 2: Problem Statement

### The Challenge

- Financial markets are influenced by **historical price movements**, **trading activity**, and **external information** (news, events)
- Traditional forecasting relies solely on historical market data
- **Market sentiment** from news significantly impacts stock prices but is often ignored
- Investors need **interpretable predictions** — not just buy/sell signals

### Our Solution

An integrated AI system that:
- Combines **technical indicators** with **news sentiment**
- Predicts next-day stock price movement (up/down)
- Provides **SHAP-based explanations** for every prediction

---

## Slide 3: Data Sources

### Dataset 1: Historical Market Data
- **Source**: Yahoo Finance API
- **Stocks**: AAPL, MSFT, NVDA, TSLA
- **Period**: 2 years of daily OHLCV data
- **Variables**: Open, High, Low, Close, Volume

### Dataset 2: Financial News Sentiment
- **Source**: Kaggle Financial News Dataset / Generated Sample
- **Size**: 5,000+ labeled financial headlines
- **Labels**: Positive, Negative, Neutral

---

## Slide 4: Technical Approach

### End-to-End Pipeline

```
Data Collection → Preprocessing → Sentiment Analysis → Feature Engineering → Model Training → SHAP Analysis → Dashboard
```

### Phase Breakdown
1. **Data Collection**: Yahoo Finance API + News headlines
2. **Preprocessing**: Cleaning, returns, lag features, text normalization
3. **Sentiment Analysis**: VADER with custom financial lexicon
4. **Feature Engineering**: 50+ features (technical + sentiment + temporal)
5. **Model Development**: 4 ML models with time-series CV
6. **Explainability**: SHAP global & local explanations
7. **Dashboard**: Interactive Streamlit application

---

## Slide 5: Feature Engineering

### Technical Indicators (25+ features)
- Moving Averages: SMA (5, 10, 20), EMA (12, 26)
- Momentum: RSI (14), MACD (12, 26, 9)
- Volatility: Bollinger Bands (20, 2σ), ATR (14)
- Volume: OBV, Volume Ratio, Volume Change

### Sentiment Features (15+ features)
- VADER compound, positive, negative, neutral scores
- Daily aggregated sentiment statistics
- Sentiment momentum and moving averages
- Positive-to-negative ratio, news volume

### Temporal Features (10+ features)
- Day of week, month, quarter
- Rolling volatility (5, 10, 20-day)
- Previous day return, cumulative returns

---

## Slide 6: Model Development

### Models Trained
| Model | Type | Key Strengths |
|-------|------|---------------|
| Logistic Regression | Linear | Baseline, interpretable |
| Random Forest | Ensemble | Handles non-linearity |
| XGBoost | Gradient Boosting | State-of-art accuracy |
| LightGBM | Gradient Boosting | Fast training, efficient |

### Methodology
- **Time-Series Aware Split**: 80/20 chronological (no data leakage)
- **Cross-Validation**: 5-fold TimeSeriesSplit
- **Target**: Binary (1 = price up, 0 = price down)

---

## Slide 7: Results

### Model Performance
*(Actual metrics generated after pipeline execution)*

| Metric | Evaluation |
|--------|------------|
| Accuracy | Classification correctness |
| Precision | Positive prediction reliability |
| Recall | Capture rate of upward movements |
| F1 Score | Harmonic mean of precision & recall |
| ROC-AUC | Discrimination ability |

### Key Findings
- Best model selected based on F1 score
- SHAP analysis reveals feature importance rankings
- Sentiment features provide complementary signal to technical indicators

---

## Slide 8: Explainability (SHAP)

### Global Feature Importance
- SHAP summary plots showing top influential features
- Feature category contribution analysis (Technical vs. Sentiment vs. Temporal)

### Individual Prediction Explanations
- Force plots showing how each feature pushes prediction up or down
- Dependence plots revealing feature-prediction relationships

### Business Value
- Transparency in model decisions builds trust
- Identifies which market signals matter most
- Supports regulatory compliance requirements

---

## Slide 9: Interactive Dashboard

### Five-Tab Dashboard
1. **Stock Overview**: Candlestick charts with technical overlays
2. **Sentiment Analysis**: Sentiment trends and news distribution
3. **Prediction Engine**: Next-day signals with confidence scores
4. **Model Explainability**: SHAP visualizations and rankings
5. **Model Comparison**: Side-by-side performance metrics

### Technology
- **Framework**: Streamlit
- **Charts**: Plotly (interactive)
- **Theme**: Professional dark mode

---

## Slide 10: Business Use Cases

| Sector | Application |
|--------|-------------|
| **Investment Firms** | Data-driven market opportunity identification |
| **Hedge Funds** | Sentiment-enhanced trading strategies |
| **Retail Investors** | AI-generated market signals for decision support |
| **FinTech Platforms** | Intelligent investment recommendation engines |
| **Research Orgs** | Sentiment-market performance relationship analysis |

---

## Slide 11: Skills Demonstrated

### Technical Skills
- ✅ Natural Language Processing (NLP)
- ✅ Sentiment Analysis (VADER)
- ✅ Time Series Feature Engineering
- ✅ Machine Learning Classification
- ✅ Explainable AI (SHAP)
- ✅ Financial Analytics
- ✅ Data Integration (structured + unstructured)
- ✅ Dashboard Development (Streamlit)

### Tools & Libraries
Python, pandas, scikit-learn, XGBoost, LightGBM, SHAP, VADER, Plotly, Streamlit

---

## Slide 12: Future Roadmap

### Short-term
- Real-time news API integration
- FinBERT for advanced sentiment analysis
- Automated hyperparameter tuning

### Medium-term
- Deep learning models (LSTM, Transformer)
- Multi-stock portfolio prediction
- Backtesting with simulated trading

### Long-term
- Production API deployment
- Real-time streaming predictions
- Alternative data sources (social media, SEC filings)

---

## Slide 13: Thank You

### Questions?

**GitHub Repository**: [Link to repository]

**Dashboard**: `streamlit run app/streamlit_app.py`

**Contact**: Financial Analytics Team

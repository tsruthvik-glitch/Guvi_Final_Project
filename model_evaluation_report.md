# Model Evaluation Report

**Generated:** 2026-07-15 13:06:39
**Stock:** AAPL
**Features:** 53
**Training samples:** 400
**Test samples:** 100

## Best Model: Random Forest

F1 Score: 0.5636

## Model Comparison

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|-------|----------|-----------|--------|-----|---------|
| Logistic Regression | 0.5400 | 0.6818 | 0.2778 | 0.3947 | 0.5435 |
| Random Forest [BEST] | 0.5200 | 0.5536 | 0.5741 | 0.5636 | 0.4863 |
| XGBoost | 0.4800 | 0.5227 | 0.4259 | 0.4694 | 0.4952 |
| LightGBM | 0.4300 | 0.4634 | 0.3519 | 0.4000 | 0.4658 |

## Cross-Validation Results (5-fold TimeSeriesSplit)

| Model | Accuracy (mean±std) | F1 (mean±std) | ROC-AUC (mean±std) |
|-------|---------------------|---------------|---------------------|
| Logistic Regression | 0.4602±0.0577 | 0.3670±0.2418 | 0.5214±0.0965 |
| Random Forest | 0.4747±0.0667 | 0.4228±0.2228 | 0.4858±0.0540 |
| XGBoost | 0.5012±0.0631 | 0.4802±0.1799 | 0.4629±0.0488 |
| LightGBM | 0.4819±0.0488 | 0.4715±0.1660 | 0.4963±0.0338 |

## Top 15 Important Features (Random Forest)

| Rank | Feature | Importance |
|------|---------|------------|
| 46 | Return_Lag_3 | 0.033637 |
| 50 | Volume_Lag_5 | 0.031427 |
| 47 | Volume_Lag_3 | 0.031267 |
| 34 | Rolling_Volatility_5 | 0.030236 |
| 26 | OBV | 0.029273 |
| 41 | Volume_Lag_1 | 0.029069 |
| 24 | Volume_Ratio | 0.028550 |
| 53 | Volume_Lag_10 | 0.027399 |
| 13 | MACD | 0.027132 |
| 49 | Return_Lag_5 | 0.026795 |
| 37 | Prev_Day_Return | 0.026522 |
| 28 | Close_Position | 0.026045 |
| 35 | Rolling_Volatility_10 | 0.025963 |
| 44 | Volume_Lag_2 | 0.025546 |
| 27 | High_Low_Range | 0.024823 |
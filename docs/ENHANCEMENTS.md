# Future Enhancements Plan

This document lists planned features for future versions. These are not yet implemented — they are here to track what could be added after the core paper trading system is stable.

## MLOps / MLFlow Integration

### Experiment Tracking
- Integrate MLFlow Tracking to log every training run
  - Parameters: model hyperparameters, feature config, target config
  - Metrics: Sharpe, win rate, profit factor, ROC AUC, F1
  - Artifacts: model files, feature importance plots, confusion matrix
  - Auto-log with `mlflow.lightgbm.autolog()`

### Model Registry
- Register models in MLFlow Model Registry
- Version every weekly retrain (v1, v2, v3, ...)
- Track model lifecycle: None → Staging → Production → Archived
- Rollback capability: compare current vs previous by Sharpe
- Stage transitions stored in `models/model_registry.json`

### Local MLFlow Server
```bash
mlflow server --host 0.0.0.0 --port 5000
```
- UI at http://localhost:5000
- Tracking URI stored in config: `mlflow.tracking_uri`

### Example Integration Point
In `auto_trainer.py`, a future version would wrap the retrain call:
```python
with mlflow.start_run(run_name=f"weekly_retrain_{date}"):
    mlflow.log_params(cfg.model_params())
    mlflow.log_metrics(retrain_metrics)
    mlflow.lightgbm.log_model(model, "model")
    mlflow.register_model("runs:/.../model", "TradingModel")
```

---

## Multi-Source Data Feeds

### News Sentiment (FinBERT)
- **Source**: News API (free tier 100 requests/day) or RSS feeds (Yahoo Finance, Google News)
- **Model**: FinBERT (Hugging Face `ProsusAI/finbert`) — runs locally, no API cost
- **Pipeline**:
  1. Fetch news articles mentioning the tracked symbol
  2. Run FinBERT inference → positive/negative/neutral score + confidence
  3. Aggregate into hourly sentiment features:
     - `news_sentiment_score` (avg sentiment)
     - `news_volume` (article count)
     - `news_positive_ratio`
     - `news_negative_ratio`
- **Storage**: Parquet file at `data/external/news_sentiment.parquet`
- **Cost**: Free (local model) + optional News API key

### Social Media / Hype (Reddit, X/Twitter)
- **Source**: Adanos API (`adanos-python-sdk`) — free tier 250 requests/month
  - Reddit sentiment per ticker
  - Buzz score, mention count, bullish/bearish ratio
  - Daily trend data
- **Alternative (free)**: PRAW (Reddit API wrapper) + VADER sentiment
  - Scrape r/wallstreetbets, r/stocks, r/investing
  - Extract ticker mentions with regex
  - Score with VADER (no ML model needed)
- **Features**:
  - `social_buzz_score`
  - `social_mention_count`
  - `social_sentiment_score`
  - `social_bullish_ratio`
  - `social_volume_change` (vs 7-day average)

### Analyst Expectations (High/Low vs Actual)
- **Source**: 
  - `yfinance` — analyst price targets, EPS estimates
  - Financial Modeling Prep API
  - Earnings Whisper data
- **Features**:
  - `analyst_consensus` (Buy/Hold/Sell numeric)
  - `price_target_upside` (target vs current)
  - `eps_surprise` (actual vs expected)
  - `revenue_surprise`

### Previous Trade Outcomes
- **Already partially implemented**: `data/prediction_tracker.py`
- **Future additions**:
  - Feature: `prev_trade_win_rate_10` (win rate of last 10 trades)
  - Feature: `prev_trade_avg_return_10`
  - Feature: `days_since_last_trade`
  - Feature: `current_streak` (consecutive wins/losses)
- These features help the model learn from its own history

### Feature Registry (Future)
- Every feature source tracked in a registry table
- Columns: `feature_name`, `source`, `compute_version`, `last_updated`, `dependencies`
- Enables feature-level backtesting ("what if we remove social sentiment?")

---

## Council Architecture (Ensemble)

Instead of a single LightGBM, use multiple specialized models:

| Model | Input | Output | When to add |
|-------|-------|--------|-------------|
| LightGBM-Tabular | Technical indicators | Probability | ✅ Done |
| LSTM-Sequence | Last 100 candles | Probability | After paper trading stable |
| FinBERT-Sentiment | News headlines | Sentiment score | After news data added |
| Microstructure | Order book data | Probability | Later stage |

A meta-learner (logistic regression) combines all council outputs.

---

## Regime Detection

- Detect market regime: Bull, Bear, Sideways, High Volatility
- Models used per regime OR confidence threshold adjusted
- Indicators: ADX, trend strength, volatility ratio, volume trend

---

## Calibration & Confidence

- Platt scaling or isotonic regression on raw LightGBM probabilities
- Trade only when confidence > dynamic threshold
- Threshold optimized during walk-forward validation

---

## Implementation Priority

1. ✅ Paper trading with basic model (current sprint)
2. ⏳ News sentiment (FinBERT) — next sprint
3. ⏳ Social sentiment (Reddit/X) — next sprint
4. ⏳ MLFlow integration — after data sources stable
5. ⏳ Council architecture — after individual models proven
6. ⏳ Regime detection — after council
7. ⏳ Advanced models (LSTM, etc.) — last

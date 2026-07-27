# Trading AI

A quantitative trading platform with backtesting, paper trading, and automated retraining. Uses a LightGBM binary classifier to predict whether an asset will appreciate more than 0.5% in the next 24 hours.

Supports **crypto** (Binance, no API key needed) and **US stocks** (Alpaca Markets, free API key required).

---

## Quick Start

```bash
pip install -e ".[dev]"

# Backtest with synthetic data (offline, no API needed)
python main.py

# Backtest with real crypto data
python main.py --source binance --symbol BTCUSDT --interval 1h
```

---

## Usage

### Modes

| Mode | Command | Description |
|------|---------|-------------|
| **Backtest** | `python main.py` | Single historical backtest run |
| **Paper Trade** | `python main.py --paper` | Continuous paper trading with auto-retraining |
| **Retrain** | `python main.py --retrain` | Force model retraining, then exit |
| **Stats** | `python main.py --stats` | Show prediction history and accuracy |

### Backtesting

```bash
# Synthetic data (default, no network required)
python main.py

# Crypto (Binance, free, no API key)
python main.py --source binance --symbol BTCUSDT --interval 1h

# Custom config
python main.py --config configs/default.toml --source binance --symbol ETHUSDT
```

### Paper Trading

```bash
# Crypto (no API key needed)
python main.py --paper --source binance --symbol BTCUSDT --interval 1h

# US stocks (EASIEST — no account needed)
python main.py --paper --source yahoo --symbol AAPL

# US stocks (with Alpaca dashboard)
export ALPACA_API_KEY="your_key_here"
export ALPACA_SECRET_KEY="your_secret_here"
python main.py --paper --symbol AAPL
```

The paper trader runs continuously, checking every 300 seconds during market hours:
- Fetches new data
- Generates features
- Runs model prediction
- Enters/exits paper positions based on signals
- Logs every trade with detailed reasoning
- Auto-retrains every Sunday at 2 AM

### Retrain & Stats

```bash
# Force manual retrain
python main.py --retrain

# View prediction statistics
python main.py --stats
```

### All CLI Flags

| Flag | Description |
|------|-------------|
| `--config PATH` | TOML config file path |
| `--source STR` | Data source: `synthetic`, `binance`, `alpaca`, `yahoo` |
| `--symbol STR` | Trading symbol (e.g. `BTCUSDT`, `AAPL`) |
| `--interval STR` | Candle interval: `1m`, `5m`, `15m`, `1h`, `1d` |
| `--paper` | Run paper trading mode (continuous) |
| `--retrain` | Force model retrain and exit |
| `--stats` | Show prediction statistics and exit |
| `--initial-capital FLOAT` | Override paper trading initial capital |

---

## Environment Variables

| Variable | Required For | Description |
|----------|-------------|-------------|
| `ALPACA_API_KEY` | Alpaca (stocks) | Your Alpaca API key (free from https://alpaca.markets) |
| `ALPACA_SECRET_KEY` | Alpaca (stocks) | Your Alpaca API secret key |

Binance and Yahoo need no API keys.

### Using a `.env` File (Recommended)

Copy `.env.example` to `.env` and fill in your keys:

```bash
cp .env.example .env
# Then edit .env and paste your Alpaca keys
```

The robot loads `.env` automatically. The file is in `.gitignore` so your
keys stay safe.

### Getting an Alpaca Key (Optional)

For US stocks, the easiest option is `--source yahoo` — no account needed.
Only use Alpaca if you want a web dashboard to view your paper portfolio.

Do **NOT** sign up for "Connect Your App" or OAuth. You want a regular account:

1. Go to https://app.alpaca.markets/signup — standard brokerage sign-up
2. Verify your email, log in at https://app.alpaca.markets
3. In the sidebar, go to **API Keys** → **Generate New Key**
4. Copy both the **API Key ID** and **Secret Key** (shown once only)
5. Add them to your `.env` file

> If the brokerage sign-up asks for too much personal info, just use
> `--source yahoo` instead — it's simpler and works immediately.

---

## How It Works

### Pipeline

```
Data Source → Validate → Feature Engineering → Model → Prediction → Trade
     ↓                                                              ↓
  DuckDB/Parquet                                              Log + Track
```

### Data Flow

1. **Data Ingestion** — Fetches OHLCV candles from Binance (crypto) or Alpaca (stocks)
2. **Validation** — Checks for missing timestamps, duplicates, non-positive prices, OHLC consistency
3. **Feature Engineering** — Computes technical indicators: SMA, EMA, RSI, MACD, ATR, returns
4. **Model Training** — LightGBM binary classifier with leakage-safe chronological train/test split
5. **Prediction** — Outputs probability the asset will rise >0.5% in the next 24 candles
6. **Execution** — Long-only, at most one open position, with commission and spread costs

### Target Definition

```
y_t = 1  if  C_{t+24} / C_t - 1 > 0.005
y_t = 0  otherwise
```

- H = 24 candles (configurable)
- X = 0.5% return threshold (configurable)
- Strictly greater than (exactly 0.5% is class 0)

### Paper Trading Loop

The paper runner is the core component for continuous trading:

```
while running:
    if market is open:
        fetch latest candles
        generate features
        run model prediction
        if probability > threshold AND no open position:
            ENTRY: log reason, calculate stop/take profit, execute paper buy
        if open position:
            check exit conditions (stop loss, take profit, emergency)
            if triggered: EXIT with reason, log PnL, resolve prediction
    if Sunday 2 AM:
        retrain model on last 90 days
    sleep(check_interval)
```

### Model Retraining

Every Sunday at 2 AM (or via `--retrain`):
1. Loads last 90 days of data from database
2. Trains a new LightGBM model with the same pipeline
3. Compares against the current model (Sharpe, win rate, drawdown)
4. Only deploys if the new model is strictly better
5. Saves metrics and model history to `models/model_history.json`

### Risk Management

| Rule | Default | Description |
|------|---------|-------------|
| Max Drawdown | 10% | Stops trading if equity drops 10% from peak |
| Stop Loss | 3% | Exits position if price drops 3% below entry |
| Take Profit | 6% | Exits position if price rises 6% above entry (2:1 ratio) |
| Max Consecutive Losses | 5 | Pauses trading for 60 minutes |
| Emergency Stop | 15% | Emergency exit at 15% drawdown |
| Position Sizing | 2% risk | Risk per trade capped at 2% of equity |

### Prediction Tracking

Every prediction is saved to DuckDB with:
- Timestamp, symbol, entry price
- Predicted probability and class
- All feature values (for later analysis)
- When the trade exits: actual return and outcome resolved

This data accumulates over time and can be queried with `--stats` or used for future training.

---

## Configuration

### `configs/default.toml` (Backtesting)

```toml
[data]
source = "synthetic"
symbol = "BTCUSDT"
interval = "1h"
rows = 5000

[features]
sma_windows = [10, 20, 50]
ema_windows = [12, 26]
rsi_window = 14
atr_window = 14
macd_fast = 12
macd_slow = 26
macd_signal = 9

[target]
horizon_candles = 24
return_threshold = 0.005

[split]
train_fraction = 0.80

[model]
n_estimators = 300
learning_rate = 0.05
num_leaves = 31

[backtest]
initial_cash = 10000.0
probability_threshold = 0.50
commission_bps = 5.0
spread_bps = 2.0
position_fraction = 1.0
```

### `configs/paper_trading.toml` (Paper Trading)

Same as above plus:

```toml
[paper_trading]
initial_capital = 100000.0
check_interval_seconds = 300
probability_threshold = 0.55

[risk_management]
max_drawdown_pct = 10.0
max_loss_per_trade_pct = 2.0
stop_loss_pct = 3.0
take_profit_pct = 6.0
max_consecutive_losses = 5
cooldown_minutes = 60
emergency_stop_pct = 15.0

[scheduler]
retrain_day = "sunday"
retrain_hour = 2
retrain_lookback_days = 90
```

---

## Output Artifacts

### Backtest Runs (`experiments/<run_id>/`)

| File | Description |
|------|-------------|
| `config.json` | Effective configuration |
| `model.txt` / `model.features.json` | Trained model + features |
| `test_predictions.csv` | Test-set probabilities and labels |
| `classification_metrics.json` | Accuracy, precision, recall, F1, ROC AUC |
| `backtest_metrics.json` | Returns, Sharpe, drawdown, trade count, B&H comparison |
| `trade_ledger.json` | Detailed per-trade log |
| `equity_curve.json` | Equity over time |
| `split_summary.json` | Train/test periods, purge stats |
| `run.log` | Full execution log |

### Paper Trading (`logs/`)

| File | Description |
|------|-------------|
| `paper_trading.log` | All trading activity |
| `trade_history.json` | All completed trades |
| `equity_curve.json` | Equity over time |

### Database (`data/processed/trading.duckdb`)

| Table | Description |
|-------|-------------|
| `ohlcv_raw` | Raw OHLCV data |
| `ohlcv_clean` | Validated/processed data |
| `features` | Engineered features |
| `targets` | Labels |
| `predictions` | All predictions with actual outcomes |

---

## Tests

```bash
pytest -q
```

---

## Project Structure

```
AlgoTrading/
├── main.py                      # Entry point
├── configs/
│   ├── default.toml             # Backtesting config
│   └── paper_trading.toml       # Paper trading config
├── data/
│   ├── download.py              # OHLCV provider interface + Binance
│   ├── providers/
│   │   └── alpaca_provider.py   # Alpaca Markets (stocks)
│   ├── scheduler.py             # Market-hours-aware data fetcher
│   ├── prediction_tracker.py    # Prediction vs actual tracking
│   ├── storage.py               # DuckDB + Parquet persistence
│   ├── synthetic.py             # Synthetic data generator
│   └── validation.py            # Data quality checks
├── feature_engineering/
│   ├── pipeline.py              # Orchestrates indicator computation
│   ├── indicators.py            # SMA, EMA, RSI, MACD, ATR
│   └── targets.py              # Binary target formulation
├── models/
│   └── council_tabular/
│       └── lightgbm_baseline.py # Model + purged split + metrics
├── pipelines/
│   ├── baseline_pipeline.py     # Full backtest pipeline
│   └── auto_trainer.py         # Weekly auto-retraining
├── execution/
│   ├── paper_trader.py          # Paper trading engine
│   ├── paper_runner.py          # Main continuous loop
│   └── risk_manager.py          # Stop loss, drawdown, sizing
├── backtesting/
│   ├── engine.py                # Event-driven backtest
│   └── metrics.py              # Performance metrics + B&H comparison
├── monitoring/
│   └── logging_config.py        # Console + file logging
├── docs/
│   └── ENHANCEMENTS.md          # Future feature plans
├── models/                      # Saved models (auto-created)
├── logs/                        # Trade logs (auto-created)
├── data/processed/              # DuckDB database
└── experiments/                 # Backtest results
```

---

## Requirements

- Python 3.11+
- Binance: no API key needed
- Alpaca (stocks): free API key from https://alpaca.markets
- Optional: `pytz` for US market hours

### Install Options

```bash
# Core only (backtesting)
pip install -e .

# With paper trading support
pip install -e ".[alpaca]"

# Full install (recommended)
pip install -e ".[dev]"
```

---

## Limitations

- Single LightGBM model — no ensemble or advanced models
- No hyperparameter optimization
- No probability calibration
- No feature selection
- No regime detection
- Long-only, single asset
- Fixed holding period (no dynamic exit)
- Synthetic data by default (real data requires evaluation)

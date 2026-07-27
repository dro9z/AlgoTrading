from __future__ import annotations

import logging
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _load_env_file(path: str = ".env") -> None:
    """Load a .env file into environment variables if it exists."""
    env_path = Path(path)
    if not env_path.exists():
        return
    with open(env_path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            key = key.strip()
            value = value.strip().strip("\"'")
            if key and not os.environ.get(key):
                os.environ[key] = value


_load_env_file()

import pandas as pd

from data.download import get_provider
from data.prediction_tracker import PredictionTracker
from data.scheduler import DataScheduler
from data.storage import StorageManager
from data.validation import validate_and_clean
from execution.paper_trader import PaperTrader, PaperTrade
from execution.risk_manager import RiskLimits
from feature_engineering.pipeline import build_features
from models.model_registry import ModelRegistry
from monitoring.logging_config import setup_logging
from pipelines.auto_trainer import AutoTrainer

logger = logging.getLogger(__name__)

MODEL_DIR = Path("models")
LOG_DIR = Path("logs")


class PaperRunner:
    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config
        self._setup_directories()
        self._setup_components()
        self._running = False

    def _setup_directories(self) -> None:
        LOG_DIR.mkdir(exist_ok=True)
        MODEL_DIR.mkdir(exist_ok=True)
        Path("data/raw").mkdir(parents=True, exist_ok=True)
        Path("data/processed").mkdir(parents=True, exist_ok=True)

    def _setup_components(self) -> None:
        data_cfg = self.config.get("data", {})
        paper_cfg = self.config.get("paper_trading", {})
        risk_cfg = self.config.get("risk_management", {})

        source = data_cfg.get("source", "alpaca")
        if source == "synthetic":
            logger.warning("Paper trading does not support synthetic data. Defaulting to 'binance' for crypto.")
            source = "binance"

        api_key = os.environ.get("ALPACA_API_KEY", "")
        secret_key = os.environ.get("ALPACA_SECRET_KEY", "")
        if source == "alpaca" and not api_key:
            logger.warning(
                "Alpaca selected but ALPACA_API_KEY not set. "
                "Falling back to Yahoo Finance."
            )
            source = "yahoo"

        self.provider = get_provider(
            source=source,
            api_key=api_key,
            secret_key=secret_key,
        )

        if source == "alpaca":
            try:
                test = self.provider.fetch(symbol="AAPL", interval="1h", limit=2)
                if test.empty:
                    raise RuntimeError("empty response")
            except Exception as e:
                logger.warning(
                    "Alpaca data access failed: %s. "
                    "Falling back to Yahoo Finance (free, no account needed). "
                    "To use Alpaca for data, you need a market data subscription.",
                    e,
                )
                self.provider = get_provider(source="yahoo")

        self.storage = StorageManager(
            Path(self.config.get("paths", {}).get("duckdb", "data/processed/trading.duckdb"))
        )

        self.tracker = PredictionTracker(
            self.config.get("paths", {}).get("duckdb", "data/processed/trading.duckdb")
        )

        self.trader = PaperTrader(
            initial_capital=paper_cfg.get("initial_capital", 100_000.0),
            risk_limits=RiskLimits(
                max_drawdown_pct=risk_cfg.get("max_drawdown_pct", 10.0),
                max_loss_per_trade_pct=risk_cfg.get("max_loss_per_trade_pct", 2.0),
                stop_loss_pct=risk_cfg.get("stop_loss_pct", 3.0),
                take_profit_pct=risk_cfg.get("take_profit_pct", 6.0),
                max_consecutive_losses=risk_cfg.get("max_consecutive_losses", 5),
                cooldown_minutes=risk_cfg.get("cooldown_minutes", 60),
                emergency_stop_pct=risk_cfg.get("emergency_stop_pct", 15.0),
            ),
            log_dir=str(LOG_DIR),
        )

        self.scheduler = DataScheduler(
            provider=self.provider,
            storage=self.storage,
            symbol=data_cfg.get("symbol", "AAPL"),
            interval=data_cfg.get("interval", "1h"),
            market_open_hour=data_cfg.get("market_open_hour", 9),
            market_open_minute=data_cfg.get("market_open_minute", 30),
            market_close_hour=data_cfg.get("market_close_hour", 16),
            market_close_minute=data_cfg.get("market_close_minute", 0),
        )

        self.trainer = AutoTrainer(
            db_path=self.config.get("paths", {}).get("duckdb", "data/processed/trading.duckdb"),
            config=self.config,
        )

        self.model = AutoTrainer.load_current_model()
        self.model_version = ModelRegistry.get_current_version() or "unknown"
        self.symbol = data_cfg.get("symbol", "AAPL")
        self.probability_threshold = paper_cfg.get("probability_threshold", 0.55)
        interval_seconds = self._interval_to_seconds(data_cfg.get("interval", "1h"))
        configured = paper_cfg.get("check_interval_seconds", None)
        if configured:
            self.check_interval = configured
        else:
            self.check_interval = min(interval_seconds, 3600)

    def run(self) -> None:
        self._running = True
        logger.info("=" * 60)
        logger.info("PAPER TRADING RUNNER STARTED")
        logger.info("Symbol: %s", self.symbol)
        logger.info("Initial Capital: $%.2f", self.trader.initial_capital)
        logger.info("Check Interval: %ds", self.check_interval)
        logger.info("Model: %s", "Loaded" if self.model else "NONE")
        logger.info("=" * 60)

        last_retrain_check = datetime.now(timezone.utc).day

        try:
            while self._running:
                now = datetime.now(timezone.utc)

                if not self.scheduler.is_market_open(now):
                    if self.trader.has_position and self._market_just_closed():
                        self._check_and_exit(now)
                    time.sleep(60)
                    continue

                new_data = self.scheduler.fetch_latest()

                if new_data is not None and not new_data.empty:
                    self._process_new_data(new_data, now)
                elif new_data is not None and new_data.empty:
                    logger.info("No new data — checking again in %ds", self.check_interval)

                if self.trader.has_position:
                    latest_price = self._get_latest_price()
                    if latest_price is not None:
                        exit_reason = self.trader.check_exit_conditions(latest_price, now)
                        if exit_reason:
                            trade = self.trader.exit(latest_price, exit_reason, now)
                            if trade:
                                self._resolve_prediction(trade, now)

                if now.day != last_retrain_check:
                    last_retrain_check = now.day
                    if AutoTrainer.should_retrain():
                        logger.info("Sunday retrain trigger — starting retraining")
                        result = self.trainer.retrain()
                        if result.get("success"):
                            self.model = AutoTrainer.load_current_model()
                            logger.info("Retrain complete: %s", result)

                time.sleep(self.check_interval)

        except KeyboardInterrupt:
            logger.info("Shutdown requested — closing positions")
            self._shutdown()
        except Exception as e:
            logger.exception("Fatal error: %s", e)
            self._shutdown()

    def _process_new_data(self, df: pd.DataFrame, now: datetime) -> None:
        clean_df, _ = validate_and_clean(df, strict=False)

        if self.model is None:
            logger.warning("No model loaded — skipping prediction")
            return

        features_df = build_features(clean_df, self.config.get("features", {}))
        if features_df.empty:
            return

        latest = features_df.iloc[[-1]].copy()
        latest_row = latest.iloc[-1]
        feature_cols = [c for c in latest.columns if c not in ("timestamp", "symbol")]

        if latest_row[feature_cols].isna().any():
            logger.debug("Skipping prediction — NaN features in latest row")
            return

        X = latest[feature_cols].to_numpy().reshape(1, -1)
        proba = self.model.predict_proba(pd.DataFrame(X, columns=feature_cols))
        buy_prob = float(proba[0, 1])

        latest_candle = clean_df.iloc[-1]
        logger.info(
            "Prediction — %s @ %s: %.2f%% (threshold: %.0f%%)",
            self.symbol,
            latest_candle["timestamp"],
            buy_prob * 100,
            self.probability_threshold * 100,
        )

        features_dict = {
            col: float(latest_row[col])
            for col in feature_cols
            if col in latest_row and pd.notna(latest_row[col])
        }

        pred_id = self.tracker.log_prediction(
            timestamp=pd.Timestamp(latest_candle["timestamp"]).to_pydatetime(),
            symbol=self.symbol,
            predicted_probability=buy_prob,
            entry_price=float(latest_candle["close"]),
            features=features_dict,
            model_version=self.model_version,
        )

        if buy_prob >= self.probability_threshold:
            if not self.trader.has_position:
                latest_price = float(latest_candle["close"])
                price_change_pct = float(features_dict.get("return_1", 0)) * 100
                rsi = features_dict.get("rsi_14", 50)
                macd = features_dict.get("macd_histogram", 0)

                reasons = self._build_reason_string(features_dict)
                self.trader.entry(
                    symbol=self.symbol,
                    price=latest_price,
                    probability=buy_prob,
                    reason=reasons,
                    features=features_dict,
                    timestamp=pd.Timestamp(latest_candle["timestamp"]).to_pydatetime(),
                )
        else:
            logger.info(
                "Signal too low for %s @ %s: %.2f%% (threshold: %.0f%%) — no action taken",
                self.symbol,
                latest_candle["timestamp"],
                buy_prob * 100,
                self.probability_threshold * 100,
            )

    def _check_and_exit(self, now: datetime) -> None:
        latest_price = self._get_latest_price()
        if latest_price is not None:
            trade = self.trader.exit(latest_price, "market_close", now)
            if trade:
                self._resolve_prediction(trade, now)

    def _market_just_closed(self) -> bool:
        if not self.trader.has_position:
            return False
        return True

    def _resolve_prediction(self, trade: PaperTrade, now: datetime) -> None:
        try:
            unresolved = self.tracker.get_unresolved_predictions()
            if not unresolved.empty:
                latest_pred = unresolved.iloc[-1]
                self.tracker.resolve_prediction(
                    prediction_id=int(latest_pred["id"]),
                    actual_return=trade.pnl_pct / 100,
                    resolved_at=now,
                )
                logger.info("Prediction #%d resolved: actual_return=%.2f%%",
                            int(latest_pred["id"]), trade.pnl_pct)

                stats = self.tracker.get_prediction_stats()
                ModelRegistry.save_live_metrics(self.model_version, stats)
        except Exception as e:
            logger.warning("Could not resolve prediction: %s", e)

    def _get_latest_price(self) -> float | None:
        try:
            df = self.provider.fetch(
                symbol=self.symbol,
                interval=self.config.get("data", {}).get("interval", "1h"),
                limit=2,
            )
            if not df.empty:
                return float(df["close"].iloc[-1])
        except Exception as e:
            logger.debug("Could not fetch latest price: %s", e)
        return None

    def _build_reason_string(self, features: dict[str, float]) -> str:
        parts = []
        if "rsi_14" in features:
            rsi = features["rsi_14"]
            if rsi < 30:
                parts.append(f"RSI oversold ({rsi:.1f})")
            elif rsi > 70:
                parts.append(f"RSI overbought ({rsi:.1f})")
        if "macd_histogram" in features:
            macd = features["macd_histogram"]
            if macd > 0:
                parts.append(f"MACD bullish ({macd:.4f})")
            else:
                parts.append(f"MACD bearish ({macd:.4f})")
        if "return_1" in features:
            ret = features["return_1"] * 100
            if abs(ret) > 0.5:
                parts.append(f"Price change {ret:+.2f}%")
        if "sma_20" in features and "close" in features:
            pass
        return ", ".join(parts) if parts else "Signal detected"

    @staticmethod
    def _interval_to_seconds(interval: str) -> int:
        unit = interval[-1]
        value = int(interval[:-1]) if len(interval) > 1 else 1
        multipliers = {"m": 60, "h": 3600, "d": 86400, "w": 604800}
        return value * multipliers.get(unit, 3600)

    def _shutdown(self) -> None:
        self._running = False
        try:
            if self.trader.has_position:
                price = self._get_latest_price()
                if price:
                    self.trader.exit(price, "shutdown")
        except Exception as e:
            logger.warning("Shutdown exit error: %s", e)

        summary = self.trader.summary()
        self.trader.save_equity_curve()
        self.storage.close()
        self.tracker.close()

        logger.info("=" * 60)
        logger.info("PAPER TRADING STOPPED")
        logger.info("Trades: %d (W: %d / L: %d)", summary["total_trades"], summary["wins"], summary["losses"])
        logger.info("Win Rate: %.1f%%", summary["win_rate"])
        logger.info("Total PnL: %+.2f (%+.2f%%)", summary["total_pnl"], summary["total_pnl_pct"])
        logger.info("Final Equity: $%.2f", summary["current_equity"])
        logger.info("=" * 60)

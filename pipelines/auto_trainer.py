from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from backtesting.engine import run_backtest
from backtesting.metrics import compute_backtest_metrics
from data.download import get_provider
from data.storage import StorageManager
from data.validation import validate_and_clean
from feature_engineering.pipeline import build_features
from feature_engineering.targets import compute_targets
from models.council_tabular.lightgbm_baseline import (
    LightGBMBaseline,
    compute_classification_metrics,
    create_purged_split,
)
from models.model_registry import ModelRegistry

logger = logging.getLogger(__name__)

MODEL_DIR = Path("models")
MODEL_DIR.mkdir(exist_ok=True)
CURRENT_MODEL_PATH = MODEL_DIR / "current_model.txt"
CURRENT_METRICS_PATH = MODEL_DIR / "current_metrics.json"
MODEL_HISTORY_PATH = MODEL_DIR / "model_history.json"


class AutoTrainer:
    def __init__(
        self,
        db_path: str = "data/processed/trading.duckdb",
        config: dict[str, Any] | None = None,
    ) -> None:
        self.db_path = Path(db_path)
        self.config = config or {}
        self.storage = StorageManager(self.db_path)

    def retrain(self, force: bool = False) -> dict[str, Any]:
        logger.info("=" * 60)
        logger.info("Starting model retraining...")
        logger.info("=" * 60)

        if not self.storage.table_exists(self.storage.TABLE_RAW):
            logger.warning("No data found in database — cannot retrain")
            return {"success": False, "reason": "no_data"}

        df = self.storage.load_dataframe(self.storage.TABLE_RAW)
        logger.info("Loaded %d rows from database", len(df))

        if len(df) < 500:
            logger.warning("Not enough data to retrain: %d rows < 500", len(df))
            return {"success": False, "reason": "insufficient_data"}

        clean_df, report = validate_and_clean(df, strict=False)

        feats_cfg = self.config.get("features", {})
        features_df = build_features(clean_df, feats_cfg)

        target_cfg = self.config.get("target", {})
        targets_df = compute_targets(
            clean_df,
            horizon=target_cfg.get("horizon_candles", 24),
            threshold=target_cfg.get("return_threshold", 0.005),
        )

        split = create_purged_split(features_df, targets_df, train_fraction=0.80)

        model_cfg = self.config.get("model", {})
        model = LightGBMBaseline(
            n_estimators=model_cfg.get("n_estimators", 300),
            learning_rate=model_cfg.get("learning_rate", 0.05),
            num_leaves=model_cfg.get("num_leaves", 31),
            random_state=model_cfg.get("random_state", 42),
        )
        model.fit(split.X_train, split.y_train)

        y_pred_proba = model.predict_proba(split.X_test)
        class_metrics = compute_classification_metrics(
            split.y_test, y_pred_proba, threshold=0.5
        )

        bt_predictions = pd.DataFrame({
            "timestamp": split.test_timestamps.values,
            "probability": y_pred_proba[:, 1],
        })
        bt_cfg = self.config.get("backtest", {})
        bt_result = run_backtest(
            ohlcv_df=clean_df,
            predictions_df=bt_predictions,
            horizon=target_cfg.get("horizon_candles", 24),
            initial_cash=bt_cfg.get("initial_cash", 100_000.0),
            probability_threshold=bt_cfg.get("probability_threshold", 0.50),
            commission_bps=bt_cfg.get("commission_bps", 5.0),
            spread_bps=bt_cfg.get("spread_bps", 2.0),
            position_fraction=bt_cfg.get("position_fraction", 1.0),
        )
        bt_metrics = compute_backtest_metrics(
            bt_result,
            ohlcv_df=clean_df,
            test_start=split.test_start,
            test_end=split.test_end,
        )

        new_metrics = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "classification": class_metrics,
            "backtest": bt_metrics,
            "train_size": int(split.train_size),
            "test_size": int(split.test_size),
            "features": split.feature_names,
        }

        is_better = self._compare_with_current(new_metrics)
        version_id = ModelRegistry.generate_version_id()

        if is_better or force:
            result_metrics = {
                "sharpe": bt_metrics.get("annualized_sharpe", 0),
                "win_rate": bt_metrics.get("win_rate", 0),
                "trade_count": bt_metrics.get("trade_count", 0),
                "max_drawdown": bt_metrics.get("max_drawdown", 0),
                "accuracy": class_metrics.get("accuracy", 0),
            }
            source = "auto" if not force else "manual"

            ModelRegistry.archive_model(version_id, model, result_metrics, source=source)
            self._save_history(new_metrics)
            logger.info("New model saved (version=%s, better=%s)", version_id, is_better)
        else:
            result_metrics = {}
            logger.info("New model NOT better (version=%s) — keeping current", version_id)

        self.storage.close()
        return {
            "success": True,
            "deployed": bool(is_better) or force,
            "version_id": version_id,
            **result_metrics,
        }

    def _compare_with_current(self, new_metrics: dict) -> bool:
        if not CURRENT_METRICS_PATH.exists():
            return True
        try:
            with open(CURRENT_METRICS_PATH) as f:
                current = json.load(f)
            current_sharpe = current.get("backtest", {}).get("annualized_sharpe", 0)
            new_sharpe = new_metrics.get("backtest", {}).get("annualized_sharpe", 0)
            current_win = current.get("backtest", {}).get("win_rate", 0)
            new_win = new_metrics.get("backtest", {}).get("win_rate", 0)
            current_dd = current.get("backtest", {}).get("max_drawdown", 1)
            new_dd = new_metrics.get("backtest", {}).get("max_drawdown", 1)

            score_improvement = new_sharpe > current_sharpe
            win_improvement = new_win > current_win or new_win > 0.50
            dd_acceptable = new_dd < 0.15

            logger.info(
                "Model comparison: new_sharpe=%.2f vs current_sharpe=%.2f, "
                "new_win=%.2f vs current_win=%.2f, new_dd=%.2f",
                new_sharpe, current_sharpe, new_win, current_win, new_dd,
            )
            return score_improvement and win_improvement and dd_acceptable
        except Exception as e:
            logger.warning("Could not compare models: %s", e)
            return True

    def _save_history(self, entry: dict) -> None:
        history = []
        if MODEL_HISTORY_PATH.exists():
            try:
                with open(MODEL_HISTORY_PATH) as f:
                    history = json.load(f)
            except Exception:
                history = []
        history.append(entry)
        with open(MODEL_HISTORY_PATH, "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)
        logger.info("Model history saved (%d entries)", len(history))

    @staticmethod
    def should_retrain() -> bool:
        now = datetime.now(timezone.utc)
        return now.weekday() == 6 and now.hour == 2

    @staticmethod
    def load_current_model() -> LightGBMBaseline | None:
        if not CURRENT_MODEL_PATH.exists():
            logger.warning("No current model found at %s", CURRENT_MODEL_PATH)
            return None
        model = LightGBMBaseline()
        model.load(CURRENT_MODEL_PATH)
        return model

    @staticmethod
    def load_current_metrics() -> dict[str, Any]:
        if not CURRENT_METRICS_PATH.exists():
            return {}
        try:
            with open(CURRENT_METRICS_PATH) as f:
                return json.load(f)
        except Exception:
            return {}

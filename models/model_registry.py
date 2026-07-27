from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from models.council_tabular.lightgbm_baseline import LightGBMBaseline

logger = logging.getLogger(__name__)

MODEL_DIR = Path("models")
ARCHIVE_DIR = MODEL_DIR / "archive"
REGISTRY_PATH = MODEL_DIR / "registry.json"
CURRENT_POINTER_PATH = MODEL_DIR / "current.txt"
CURRENT_MODEL_PATH = MODEL_DIR / "current_model.txt"
CURRENT_METRICS_PATH = MODEL_DIR / "current_metrics.json"


class ModelRegistry:

    @staticmethod
    def generate_version_id() -> str:
        return datetime.now().strftime("model_%Y%m%d_%H%M%S")

    @staticmethod
    def load_registry() -> dict[str, Any]:
        if REGISTRY_PATH.exists():
            with open(REGISTRY_PATH, encoding="utf-8") as f:
                return json.load(f)
        return {}

    @staticmethod
    def save_registry(registry: dict[str, Any]) -> None:
        REGISTRY_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(REGISTRY_PATH, "w", encoding="utf-8") as f:
            json.dump(registry, f, indent=2)

    @staticmethod
    def get_current_version() -> str | None:
        if CURRENT_POINTER_PATH.exists():
            return CURRENT_POINTER_PATH.read_text().strip()
        return None

    @staticmethod
    def set_current_version(version_id: str) -> None:
        CURRENT_POINTER_PATH.write_text(version_id)

    @staticmethod
    def list_versions() -> list[dict[str, Any]]:
        registry = ModelRegistry.load_registry()
        current = ModelRegistry.get_current_version()
        versions = []
        for vid, info in registry.items():
            versions.append({
                "version_id": vid,
                "created_at": info.get("created_at", "unknown"),
                "source": info.get("source", "manual"),
                "is_current": vid == current,
                "backtest_sharpe": info.get("backtest", {}).get("sharpe"),
                "backtest_win_rate": info.get("backtest", {}).get("win_rate"),
                "backtest_trades": info.get("backtest", {}).get("trade_count"),
                "backtest_max_dd": info.get("backtest", {}).get("max_drawdown"),
                "backtest_accuracy": info.get("backtest", {}).get("accuracy"),
            })
        return sorted(versions, key=lambda v: v["created_at"], reverse=True)

    @staticmethod
    def archive_model(
        version_id: str,
        model: LightGBMBaseline,
        metrics: dict[str, Any],
        source: str = "manual",
    ) -> None:
        version_dir = ARCHIVE_DIR / version_id
        version_dir.mkdir(parents=True, exist_ok=True)

        model_path = version_dir / "model.txt"
        model.save(model_path)

        metrics_path = version_dir / "metrics.json"
        with open(metrics_path, "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2, default=str)

        registry = ModelRegistry.load_registry()
        registry[version_id] = {
            "created_at": datetime.now(timezone.utc).isoformat(),
            "source": source,
            "backtest": {
                "sharpe": metrics.get("sharpe", 0),
                "win_rate": metrics.get("win_rate", 0),
                "trade_count": metrics.get("trade_count", 0),
                "max_drawdown": metrics.get("max_drawdown", 0),
                "accuracy": metrics.get("accuracy", 0),
            },
        }
        ModelRegistry.save_registry(registry)
        ModelRegistry.set_current_version(version_id)

        model.save(CURRENT_MODEL_PATH)
        with open(CURRENT_METRICS_PATH, "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2, default=str)

        logger.info(
            "Model %s archived: sharpe=%.2f, win_rate=%.2f, trades=%d",
            version_id,
            metrics.get("sharpe", 0),
            metrics.get("win_rate", 0),
            metrics.get("trade_count", 0),
        )

    @staticmethod
    def load_archive_model(version_id: str) -> LightGBMBaseline | None:
        model_path = ARCHIVE_DIR / version_id / "model.txt"
        if not model_path.exists():
            logger.warning("Archive model not found: %s", model_path)
            return None
        model = LightGBMBaseline()
        model.load(model_path)
        return model

    @staticmethod
    def save_live_metrics(version_id: str, live_stats: dict[str, Any]) -> None:
        live_path = ARCHIVE_DIR / version_id / "live_metrics.json"
        live_path.parent.mkdir(parents=True, exist_ok=True)
        with open(live_path, "w", encoding="utf-8") as f:
            json.dump(live_stats, f, indent=2, default=str)

    @staticmethod
    def load_live_metrics(version_id: str) -> dict[str, Any]:
        live_path = ARCHIVE_DIR / version_id / "live_metrics.json"
        if live_path.exists():
            with open(live_path, encoding="utf-8") as f:
                return json.load(f)
        return {}

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

logger = logging.getLogger(__name__)


class PredictionTracker:
    def __init__(self, db_path: str = "data/processed/trading.duckdb") -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = duckdb.connect(str(self.db_path))
        self._init_table()

    def _init_table(self) -> None:
        self._conn.execute("""
            CREATE TABLE IF NOT EXISTS predictions (
                id BIGINT PRIMARY KEY,
                timestamp TIMESTAMP WITH TIME ZONE,
                symbol VARCHAR,
                entry_price FLOAT,
                predicted_probability FLOAT,
                predicted_class INTEGER,
                model_version VARCHAR,
                features JSON,
                actual_outcome INTEGER,
                actual_return FLOAT,
                resolved_at TIMESTAMP WITH TIME ZONE,
                created_at TIMESTAMP WITH TIME ZONE DEFAULT NOW()
            )
        """)

        self._conn.execute("""
            CREATE SEQUENCE IF NOT EXISTS predictions_seq
        """)

    def log_prediction(
        self,
        timestamp: datetime,
        symbol: str,
        predicted_probability: float,
        entry_price: float,
        features: dict[str, float] | None = None,
        model_version: str = "unknown",
    ) -> int:
        predicted_class = 1 if predicted_probability >= 0.5 else 0

        result = self._conn.execute("""
            INSERT INTO predictions (
                id, timestamp, symbol, entry_price,
                predicted_probability, predicted_class, model_version, features
            ) VALUES (
                nextval('predictions_seq'),
                ?, ?, ?, ?, ?, ?, ?
            )
            RETURNING id
        """, [
            timestamp,
            symbol,
            entry_price,
            predicted_probability,
            predicted_class,
            model_version,
            json.dumps(features) if features else "{}",
        ])
        pred_id = result.fetchone()[0]
        logger.debug("Logged prediction #%d: %.4f for %s", pred_id, predicted_probability, symbol)
        return pred_id

    def resolve_prediction(
        self,
        prediction_id: int,
        actual_return: float,
        resolved_at: datetime | None = None,
    ) -> None:
        actual_outcome = 1 if actual_return > 0.005 else 0
        resolved_at = resolved_at or datetime.now(timezone.utc)
        self._conn.execute("""
            UPDATE predictions
            SET actual_outcome = ?,
                actual_return = ?,
                resolved_at = ?
            WHERE id = ?
        """, [actual_outcome, actual_return, resolved_at, prediction_id])

    def get_training_data(self, days: int = 90) -> pd.DataFrame:
        result = self._conn.execute("""
            SELECT
                p.timestamp,
                p.symbol,
                p.predicted_probability,
                p.predicted_class,
                p.entry_price,
                p.features,
                p.actual_outcome,
                p.actual_return,
                p.model_version
            FROM predictions p
            WHERE p.actual_outcome IS NOT NULL
              AND p.timestamp >= NOW() - INTERVAL ? DAY
            ORDER BY p.timestamp
        """, [days])
        return result.fetchdf()

    def get_unresolved_predictions(self) -> pd.DataFrame:
        result = self._conn.execute("""
            SELECT id, timestamp, symbol, entry_price, predicted_probability
            FROM predictions
            WHERE actual_outcome IS NULL
            ORDER BY timestamp
        """)
        return result.fetchdf()

    def get_prediction_stats(self) -> dict[str, Any]:
        result = self._conn.execute("""
            SELECT
                COUNT(*) as total,
                SUM(CASE WHEN actual_outcome = 1 THEN 1 ELSE 0 END) as actual_positives,
                SUM(CASE WHEN predicted_class = actual_outcome THEN 1 ELSE 0 END) as correct,
                AVG(CASE WHEN actual_outcome IS NOT NULL THEN actual_return ELSE NULL END) as avg_return
            FROM predictions
        """)
        row = result.fetchone()

        resolved = self._conn.execute("""
            SELECT COUNT(*) FROM predictions WHERE actual_outcome IS NOT NULL
        """).fetchone()[0]

        if row and resolved > 0:
            return {
                "total_predictions": int(row[0]),
                "resolved": int(resolved),
                "accuracy": round(int(row[2]) / resolved * 100, 1) if resolved > 0 else 0.0,
                "avg_actual_return": round(float(row[3]) * 100, 2) if row[3] else 0.0,
            }
        return {"total_predictions": 0, "resolved": 0, "accuracy": 0.0, "avg_actual_return": 0.0}

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> PredictionTracker:
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

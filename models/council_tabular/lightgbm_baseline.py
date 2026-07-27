"""LightGBM baseline classifier with leakage-safe chronological split.

This module provides:
- ``PurgedSplit``: Typed container for train/test split results.
- ``create_purged_split()``: Chronological split with purge gap.
- ``LightGBMBaseline``: Typed wrapper around ``LGBMClassifier``.
- ``compute_classification_metrics()``: Out-of-sample evaluation.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Purged chronological split
# ---------------------------------------------------------------------------

@dataclass
class PurgedSplit:
    """Container for a leakage-safe chronological train/test split."""

    X_train: pd.DataFrame
    y_train: np.ndarray
    X_test: pd.DataFrame
    y_test: np.ndarray
    train_timestamps: pd.Series
    test_timestamps: pd.Series
    feature_names: list[str]
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp
    total_rows: int = 0
    rows_dropped_warmup: int = 0
    rows_dropped_missing_target: int = 0
    rows_purged: int = 0
    train_size: int = 0
    test_size: int = 0

    def summary(self) -> dict[str, Any]:
        """Return a JSON-serializable summary."""
        return {
            "total_rows": self.total_rows,
            "rows_dropped_warmup": self.rows_dropped_warmup,
            "rows_dropped_missing_target": self.rows_dropped_missing_target,
            "rows_purged": self.rows_purged,
            "train_size": self.train_size,
            "test_size": self.test_size,
            "train_period": f"{self.train_start} to {self.train_end}",
            "test_period": f"{self.test_start} to {self.test_end}",
            "feature_count": len(self.feature_names),
            "feature_names": self.feature_names,
        }


def create_purged_split(
    features_df: pd.DataFrame,
    targets_df: pd.DataFrame,
    train_fraction: float = 0.80,
) -> PurgedSplit:
    """Create a leakage-safe chronological train/test split.

    Steps:
    1. Align features and targets on ``(symbol, timestamp)``.
    2. Remove rows with missing target or incomplete feature warm-up.
    3. Determine test start chronologically from ``train_fraction``.
    4. Train rows: ``target_end_timestamp < test_start_timestamp``.
    5. Test rows: ``timestamp >= test_start_timestamp``.
    6. Purge boundary rows whose label horizon crosses the train/test boundary.

    Parameters
    ----------
    features_df:
        Feature DataFrame with ``timestamp``, ``symbol``, and feature columns.
    targets_df:
        Target DataFrame with ``timestamp``, ``symbol``, ``target``,
        and ``target_end_timestamp``.
    train_fraction:
        Fraction of usable rows for training (chronologically).

    Returns
    -------
    PurgedSplit

    Raises
    ------
    ValueError
        If the split invariant is violated or data is insufficient.
    """
    if not 0.0 < train_fraction < 1.0:
        raise ValueError(f"train_fraction must be in (0, 1), got {train_fraction}")

    # 1. Align on (symbol, timestamp)
    merged = features_df.merge(
        targets_df[["timestamp", "symbol", "target", "target_end_timestamp"]],
        on=["timestamp", "symbol"],
        how="inner",
    )
    total_rows = len(merged)

    # 2a. Remove rows with missing target
    has_target = merged["target"].notna()
    rows_missing_target = int((~has_target).sum())
    merged = merged[has_target].copy()

    # 2b. Remove rows with any NaN features (warm-up)
    feature_cols = [
        c for c in features_df.columns if c not in ("timestamp", "symbol")
    ]
    has_all_features = merged[feature_cols].notna().all(axis=1)
    rows_dropped_warmup = int((~has_all_features).sum())
    merged = merged[has_all_features].copy()

    # Sort chronologically (never shuffle)
    merged = merged.sort_values("timestamp").reset_index(drop=True)

    # 3. Determine test start
    n = len(merged)
    split_idx = int(n * train_fraction)
    test_start_timestamp = merged["timestamp"].iloc[split_idx]

    # 4. Training rows: target_end_timestamp < test_start_timestamp
    train_mask = merged["target_end_timestamp"] < test_start_timestamp

    # 5. Test rows: timestamp >= test_start_timestamp
    test_mask = merged["timestamp"] >= test_start_timestamp

    # 6. Count purged rows (neither train nor test)
    in_neither = ~train_mask & ~test_mask
    rows_purged = int(in_neither.sum())

    train_df = merged[train_mask].copy()
    test_df = merged[test_mask].copy()

    if len(train_df) == 0 or len(test_df) == 0:
        raise ValueError(
            f"Split produced empty sets: train={len(train_df)}, test={len(test_df)}. "
            "Consider adjusting train_fraction or increasing data size."
        )

    # Verify purge invariant: max(train target_end) < min(test timestamp)
    max_train_target_end = train_df["target_end_timestamp"].max()
    min_test_timestamp = test_df["timestamp"].min()

    if max_train_target_end >= min_test_timestamp:
        raise ValueError(
            f"Purge invariant violated: max train target_end "
            f"({max_train_target_end}) >= min test timestamp ({min_test_timestamp})"
        )

    logger.info(
        "Purge invariant verified: max(train_target_end)=%s < min(test_timestamp)=%s",
        max_train_target_end,
        min_test_timestamp,
    )

    X_train = train_df[feature_cols]
    y_train = train_df["target"].to_numpy(dtype=np.int32)
    X_test = test_df[feature_cols]
    y_test = test_df["target"].to_numpy(dtype=np.int32)

    split = PurgedSplit(
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        train_timestamps=train_df["timestamp"].reset_index(drop=True),
        test_timestamps=test_df["timestamp"].reset_index(drop=True),
        feature_names=feature_cols,
        train_start=train_df["timestamp"].min(),
        train_end=train_df["timestamp"].max(),
        test_start=test_df["timestamp"].min(),
        test_end=test_df["timestamp"].max(),
        total_rows=total_rows,
        rows_dropped_warmup=rows_dropped_warmup,
        rows_dropped_missing_target=rows_missing_target,
        rows_purged=rows_purged,
        train_size=len(train_df),
        test_size=len(test_df),
    )

    logger.info(
        "Split: train=%d [%s -> %s], test=%d [%s -> %s], purged=%d, "
        "dropped_warmup=%d, dropped_no_target=%d",
        split.train_size,
        split.train_start,
        split.train_end,
        split.test_size,
        split.test_start,
        split.test_end,
        split.rows_purged,
        split.rows_dropped_warmup,
        split.rows_dropped_missing_target,
    )

    return split


# ---------------------------------------------------------------------------
# LightGBM wrapper
# ---------------------------------------------------------------------------

class LightGBMBaseline:
    """Typed wrapper around ``lightgbm.LGBMClassifier`` for binary classification.

    Uses ``objective="binary"`` with deterministic ``random_state``.
    No hyperparameter optimization or probability calibration.
    """

    def __init__(
        self,
        n_estimators: int = 300,
        learning_rate: float = 0.05,
        num_leaves: int = 31,
        random_state: int = 42,
    ) -> None:
        self._model = lgb.LGBMClassifier(
            objective="binary",
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            num_leaves=num_leaves,
            random_state=random_state,
            verbosity=-1,
        )
        self._feature_names: list[str] = []
        self._is_fitted: bool = False

    @property
    def feature_names(self) -> list[str]:
        """Return the list of feature names used during training."""
        return list(self._feature_names)

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> None:
        """Train the model.

        Parameters
        ----------
        X:
            Training feature matrix (no target, no timestamps).
        y:
            Binary labels (0 or 1).
        """
        self._feature_names = list(X.columns)
        self._model.fit(X, y)
        self._is_fitted = True
        logger.info(
            "LightGBM trained on %d samples with %d features.",
            len(X),
            len(self._feature_names),
        )

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Predict class probabilities.

        Parameters
        ----------
        X:
            Feature matrix with same columns as training.

        Returns
        -------
        np.ndarray
            Array of shape ``(n_samples, 2)`` with ``[P(0), P(1)]`` per row.
        """
        if not self._is_fitted:
            raise RuntimeError("Model has not been fitted yet.")
        return self._model.predict_proba(X)

    def save(self, path: Path) -> None:
        """Save the model to a text file.

        Parameters
        ----------
        path:
            Output file path.
        """
        path.parent.mkdir(parents=True, exist_ok=True)
        self._model.booster_.save_model(str(path))
        # Also save feature names alongside
        meta_path = path.with_suffix(".features.json")
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(self._feature_names, f)
        logger.info("Model saved to %s", path)

    def load(self, path: Path) -> None:
        """Load a saved model.

        Parameters
        ----------
        path:
            Path to saved model file.
        """
        booster = lgb.Booster(model_file=str(path))
        model = lgb.LGBMClassifier()
        model._Booster = booster
        model._n_classes = 2
        model.fitted_ = True
        model._fitted = True
        model._feature_name = booster.feature_name()
        self._model = model
        meta_path = path.with_suffix(".features.json")
        if meta_path.exists():
            with open(meta_path, encoding="utf-8") as f:
                self._feature_names = json.load(f)
        self._is_fitted = True
        logger.info("Model loaded from %s", path)


# ---------------------------------------------------------------------------
# Classification metrics
# ---------------------------------------------------------------------------

def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred_proba: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Compute out-of-sample classification metrics.

    Parameters
    ----------
    y_true:
        True binary labels.
    y_pred_proba:
        Predicted probabilities of shape ``(n, 2)`` — positive class at index 1.
    threshold:
        Classification threshold for the positive class.

    Returns
    -------
    dict[str, Any]
        Dictionary of metrics.
    """
    proba_pos = y_pred_proba[:, 1]
    y_pred = (proba_pos >= threshold).astype(int)

    metrics: dict[str, Any] = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
        "positive_class_prevalence": float(y_true.mean()),
        "threshold_used": threshold,
    }

    # ROC AUC — only if both classes present
    unique_classes = np.unique(y_true)
    if len(unique_classes) >= 2:
        metrics["roc_auc"] = float(roc_auc_score(y_true, proba_pos))
    else:
        metrics["roc_auc"] = "unavailable (single class in test set)"
        logger.warning("ROC AUC unavailable: only class %s in test set.", unique_classes)

    return metrics

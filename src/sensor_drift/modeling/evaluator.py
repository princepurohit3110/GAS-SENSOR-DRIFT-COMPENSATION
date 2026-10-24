"""Cross-batch training/evaluation protocol and classification metric helpers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from sensor_drift.compensation.strategies import (
    DriftStrategy,
    apply_batch_compensation,
    build_compensator,
)
from sensor_drift.config import DEFAULT_SPEC, ExperimentSpec
from sensor_drift.modeling.estimators import LabelEncodedClassifier

BatchPredictionMap = dict[int, tuple[np.ndarray, np.ndarray]]


@dataclass(frozen=True)
class CrossBatchExperiment:
    """Artifacts and batch-level predictions produced by one compensation run."""

    predictions: dict[str, BatchPredictionMap]
    classifiers: dict[str, LabelEncodedClassifier]
    compensator: DriftStrategy
    scaler: StandardScaler
    transformed_features: np.ndarray
    train_indices: np.ndarray
    holdout_indices: np.ndarray


def evaluate_cross_batch(
    features: np.ndarray,
    labels: np.ndarray,
    batches: np.ndarray,
    method: str = "none",
    model_names: Sequence[str] | None = None,
    seed: int = DEFAULT_SPEC.random_seed,
    enable_probabilities: bool = False,
    spec: ExperimentSpec = DEFAULT_SPEC,
) -> CrossBatchExperiment:
    """Train on 80% of Batch 1 and evaluate on Batch 1 hold-out plus Batches 2..10."""
    x = np.asarray(features, dtype=np.float64)
    y = np.asarray(labels)
    b_arr = np.asarray(batches)
    selected_models = tuple(model_names) if model_names is not None else spec.classifier_names

    compensator = build_compensator(
        method,
        reference_batch=spec.reference_batch,
        coral_regularization=spec.coral_regularization,
    ).fit(x, b_arr)
    aligned = apply_batch_compensation(x, b_arr, compensator)

    ref_indices = np.where(b_arr == spec.reference_batch)[0]
    train_idx, holdout_idx = train_test_split(
        ref_indices,
        test_size=spec.holdout_fraction,
        random_state=seed,
        stratify=y[ref_indices],
    )

    scaler = StandardScaler().fit(aligned[train_idx])
    x_train = scaler.transform(aligned[train_idx])

    predictions: dict[str, BatchPredictionMap] = {}
    classifiers: dict[str, LabelEncodedClassifier] = {}

    for name in selected_models:
        clf = LabelEncodedClassifier(
            model_name=name,
            seed=seed,
            enable_probabilities=enable_probabilities,
        ).fit(x_train, y[train_idx])

        batch_preds: BatchPredictionMap = {
            spec.reference_batch: (
                y[holdout_idx],
                clf.predict(scaler.transform(aligned[holdout_idx])),
            )
        }
        for batch_id in spec.target_batches:
            mask_idx = np.where(b_arr == batch_id)[0]
            batch_preds[batch_id] = (
                y[mask_idx],
                clf.predict(scaler.transform(aligned[mask_idx])),
            )

        predictions[name] = batch_preds
        classifiers[name] = clf

    return CrossBatchExperiment(
        predictions=predictions,
        classifiers=classifiers,
        compensator=compensator,
        scaler=scaler,
        transformed_features=aligned,
        train_indices=train_idx,
        holdout_indices=holdout_idx,
    )


def compute_classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute macro-averaged accuracy, precision, recall, and F1 score."""
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        average="macro",
        zero_division=0,
    )
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
    }


def build_batch_metrics_frame(
    predictions_by_batch: BatchPredictionMap,
    batch_ids: Sequence[int] = DEFAULT_SPEC.batch_ids,
) -> pd.DataFrame:
    """Aggregate per-batch classification metrics into a tidy DataFrame."""
    records = [
        {"Batch": bid, **compute_classification_metrics(*predictions_by_batch[bid])}
        for bid in batch_ids
    ]
    return pd.DataFrame(records)


def pool_batch_predictions(
    predictions_by_batch: BatchPredictionMap,
    batch_ids: Sequence[int] = DEFAULT_SPEC.target_batches,
) -> tuple[np.ndarray, np.ndarray]:
    """Concatenate ground-truth and predicted labels across multiple batches."""
    y_true = np.concatenate([predictions_by_batch[bid][0] for bid in batch_ids])
    y_pred = np.concatenate([predictions_by_batch[bid][1] for bid in batch_ids])
    return y_true, y_pred


def build_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    labels: Sequence[int] = DEFAULT_SPEC.gas_ids,
) -> list[list[int]]:
    """Compute a JSON-serializable confusion matrix ordered by gas label IDs."""
    return confusion_matrix(y_true, y_pred, labels=list(labels)).tolist()

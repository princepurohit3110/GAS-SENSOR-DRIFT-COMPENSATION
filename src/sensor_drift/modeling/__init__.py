"""Classification wrappers and cross-batch evaluation utilities."""

from sensor_drift.modeling.estimators import LabelEncodedClassifier
from sensor_drift.modeling.evaluator import (
    CrossBatchExperiment,
    build_batch_metrics_frame,
    build_confusion_matrix,
    compute_classification_metrics,
    evaluate_cross_batch,
    pool_batch_predictions,
)

__all__ = [
    "CrossBatchExperiment",
    "LabelEncodedClassifier",
    "build_batch_metrics_frame",
    "build_confusion_matrix",
    "compute_classification_metrics",
    "evaluate_cross_batch",
    "pool_batch_predictions",
]

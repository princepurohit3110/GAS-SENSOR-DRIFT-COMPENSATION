"""End-to-end inference pipeline: validation -> compensation -> scaling -> classification."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from sklearn.preprocessing import StandardScaler

from sensor_drift.compensation.strategies import DriftStrategy
from sensor_drift.config import DEFAULT_SPEC
from sensor_drift.modeling.estimators import LabelEncodedClassifier


@dataclass(frozen=True)
class InferenceResult:
    """Structured prediction output for one or more sensor readings."""

    labels: np.ndarray
    probabilities: np.ndarray | None
    compensated: bool


class DriftInferencePipeline:
    """Production prediction pipeline tying together alignment, scaling, and classification."""

    def __init__(
        self,
        compensator: DriftStrategy,
        scaler: StandardScaler,
        classifier: LabelEncodedClassifier,
        method_key: str,
        model_name: str,
        expected_features: int = DEFAULT_SPEC.sensor_count,
    ) -> None:
        self.compensator = compensator
        self.scaler = scaler
        self.classifier = classifier
        self.method_key = method_key
        self.model_name = model_name
        self.expected_features = expected_features

    def validate_readings(self, readings: Sequence[float] | np.ndarray) -> np.ndarray:
        """Coerce sensor readings into a finite 2D float64 array of expected width."""
        matrix = np.atleast_2d(np.asarray(readings, dtype=np.float64))
        if matrix.ndim != 2 or matrix.shape[1] != self.expected_features:
            raise ValueError(
                f"Exactly {self.expected_features} sensor values per sample are required"
            )
        if not np.isfinite(matrix).all():
            raise ValueError("Sensor values must be finite numbers")
        return matrix

    def predict(
        self,
        readings: Sequence[float] | np.ndarray,
        batch_id: int | None = None,
    ) -> InferenceResult:
        """Run full preprocessing, optional drift compensation, scaling, and inference."""
        matrix = self.validate_readings(readings)
        applied = batch_id is not None and self.method_key != "none"
        if applied:
            assert batch_id is not None
            matrix = self.compensator.transform_batch(matrix, batch_id)

        scaled = self.scaler.transform(matrix)
        labels = self.classifier.predict(scaled)
        probabilities = self.classifier.predict_proba(scaled)
        return InferenceResult(labels=labels, probabilities=probabilities, compensated=applied)

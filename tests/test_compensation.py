"""Unit tests for drift compensation strategies and the inference pipeline."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.preprocessing import StandardScaler

from sensor_drift.compensation import (
    BatchZScoreStrategy,
    DriftInferencePipeline,
    IdentityStrategy,
    ReferenceCoralStrategy,
    ReferenceMeanShiftStrategy,
    apply_batch_compensation,
    build_compensator,
)
from sensor_drift.modeling import LabelEncodedClassifier


def _synthetic_batches(seed: int = 7) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    x_b1 = rng.normal(loc=0.0, scale=1.0, size=(40, 6))
    x_b2 = rng.normal(loc=5.0, scale=2.5, size=(40, 6))
    x = np.vstack([x_b1, x_b2])
    y = np.tile([1, 2, 3, 4], 20)
    b = np.concatenate([np.ones(40, dtype=int), np.full(40, 2, dtype=int)])
    return x, y, b


def test_identity_strategy_preserves_values():
    x, _, b = _synthetic_batches()
    comp = IdentityStrategy(reference_batch=1).fit(x, b)
    transformed = apply_batch_compensation(x, b, comp)
    np.testing.assert_allclose(transformed, x)
    assert transformed is not x


def test_batch_zscore_standardizes_each_batch_independently():
    x, _, b = _synthetic_batches()
    comp = BatchZScoreStrategy(reference_batch=1).fit(x, b)
    transformed = apply_batch_compensation(x, b, comp)
    for bid in (1, 2):
        subset = transformed[b == bid]
        np.testing.assert_allclose(subset.mean(axis=0), 0.0, atol=1e-10)
        np.testing.assert_allclose(subset.std(axis=0, ddof=1), 1.0, atol=1e-10)


def test_reference_mean_shift_aligns_batch_means():
    x, _, b = _synthetic_batches()
    comp = ReferenceMeanShiftStrategy(reference_batch=1).fit(x, b)
    transformed = apply_batch_compensation(x, b, comp)
    np.testing.assert_allclose(
        transformed[b == 2].mean(axis=0),
        x[b == 1].mean(axis=0),
        atol=1e-10,
    )


def test_reference_coral_aligns_mean_and_reduces_covariance_gap():
    x, _, b = _synthetic_batches()
    comp = ReferenceCoralStrategy(reference_batch=1, regularization=0.5).fit(x, b)
    transformed = apply_batch_compensation(x, b, comp)

    np.testing.assert_allclose(
        transformed[b == 2].mean(axis=0),
        x[b == 1].mean(axis=0),
        atol=1e-10,
    )
    raw_cov_diff = np.linalg.norm(np.cov(x[b == 2], rowvar=False) - np.cov(x[b == 1], rowvar=False))
    aligned_cov_diff = np.linalg.norm(
        np.cov(transformed[b == 2], rowvar=False) - np.cov(x[b == 1], rowvar=False)
    )
    assert aligned_cov_diff < raw_cov_diff


def test_unknown_method_or_missing_batch_raises():
    with pytest.raises(ValueError, match="Unsupported compensation method"):
        build_compensator("unknown")

    x, _, b = _synthetic_batches()
    comp = build_compensator("batch_standardization", reference_batch=1).fit(x, b)
    with pytest.raises(KeyError, match="No calibration statistics"):
        comp.transform_batch(x[:2], batch_id=9)


def test_pipeline_validates_feature_width_and_finiteness():
    x, y, b = _synthetic_batches()
    comp = build_compensator("batch_standardization", reference_batch=1).fit(x, b)
    scaler = StandardScaler().fit(x)
    clf = LabelEncodedClassifier("Random Forest", seed=42).fit(scaler.transform(x), y)
    pipeline = DriftInferencePipeline(
        compensator=comp,
        scaler=scaler,
        classifier=clf,
        method_key="batch_standardization",
        model_name="Random Forest",
        expected_features=6,
    )

    with pytest.raises(ValueError, match="Exactly 6 sensor values"):
        pipeline.predict([1.0, 2.0, 3.0], batch_id=1)

    with pytest.raises(ValueError, match="finite"):
        pipeline.predict([1.0, 2.0, float("nan"), 4.0, 5.0, 6.0], batch_id=1)

    result = pipeline.predict(x[40], batch_id=2)
    assert result.compensated is True
    assert result.labels.shape == (1,)
    assert result.probabilities.shape == (1, 4)

"""Unsupervised batch-level drift compensation strategies."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from sensor_drift.config import DEFAULT_SPEC


@dataclass(frozen=True)
class BatchMoments:
    """First- and second-order moments for a single sensor batch."""

    mean: np.ndarray
    std: np.ndarray


class DriftStrategy(Protocol):
    """Protocol implemented by every batch alignment algorithm."""

    name: str

    def fit(self, features: np.ndarray, batches: np.ndarray) -> "DriftStrategy": ...

    def transform_batch(self, features: np.ndarray, batch_id: int) -> np.ndarray: ...


def _symmetric_matrix_power(matrix: np.ndarray, exponent: float, floor: float = 1e-8) -> np.ndarray:
    """Compute M^exponent for a symmetric PSD matrix using eigen-decomposition."""
    eigenvalues, eigenvectors = np.linalg.eigh(matrix)
    stabilized = np.clip(eigenvalues, floor, None) ** exponent
    return (eigenvectors * stabilized) @ eigenvectors.T


def _compute_moments(matrix: np.ndarray) -> BatchMoments:
    std = matrix.std(axis=0, ddof=1)
    safe_std = np.where(std < 1e-12, 1.0, std)
    return BatchMoments(mean=matrix.mean(axis=0), std=safe_std)


class _BaseBatchStrategy:
    """Shared state and batch-statistics estimation for alignment transforms."""

    name: str = "base"

    def __init__(self, reference_batch: int = DEFAULT_SPEC.reference_batch) -> None:
        self.reference_batch = reference_batch
        self._moments: dict[int, BatchMoments] = {}
        self._ref_moments: BatchMoments | None = None

    def fit(self, features: np.ndarray, batches: np.ndarray) -> "_BaseBatchStrategy":
        x = np.asarray(features, dtype=np.float64)
        b_arr = np.asarray(batches)
        self._moments = {
            int(bid): _compute_moments(x[b_arr == bid])
            for bid in np.unique(b_arr)
        }
        if self.reference_batch not in self._moments:
            raise KeyError(f"Reference batch {self.reference_batch} is missing from training data")
        self._ref_moments = self._moments[self.reference_batch]
        self._fit_extra(x, b_arr)
        return self

    def _fit_extra(self, features: np.ndarray, batches: np.ndarray) -> None:
        """Hook for subclasses requiring cross-feature statistics."""

    def _require_batch(self, batch_id: int) -> BatchMoments:
        bid = int(batch_id)
        if bid not in self._moments:
            raise KeyError(f"No calibration statistics recorded for batch {bid}")
        return self._moments[bid]


class IdentityStrategy(_BaseBatchStrategy):
    """Pass-through strategy used as the uncompensated baseline."""

    name = "none"

    def transform_batch(self, features: np.ndarray, batch_id: int) -> np.ndarray:
        return np.atleast_2d(np.asarray(features, dtype=np.float64)).copy()


class BatchZScoreStrategy(_BaseBatchStrategy):
    """Standardize each batch independently using its own empirical mean and std."""

    name = "batch_standardization"

    def transform_batch(self, features: np.ndarray, batch_id: int) -> np.ndarray:
        x = np.atleast_2d(np.asarray(features, dtype=np.float64))
        stats = self._require_batch(batch_id)
        return (x - stats.mean) / stats.std


class ReferenceMeanShiftStrategy(_BaseBatchStrategy):
    """Translate each batch mean onto the reference batch mean without rescaling."""

    name = "reference_mean"

    def transform_batch(self, features: np.ndarray, batch_id: int) -> np.ndarray:
        x = np.atleast_2d(np.asarray(features, dtype=np.float64))
        stats = self._require_batch(batch_id)
        assert self._ref_moments is not None
        return x - stats.mean + self._ref_moments.mean


class ReferenceCoralStrategy(_BaseBatchStrategy):
    """Align first- and second-order moments to the reference batch via CORAL."""

    name = "reference_coral"

    def __init__(
        self,
        reference_batch: int = DEFAULT_SPEC.reference_batch,
        regularization: float = DEFAULT_SPEC.coral_regularization,
    ) -> None:
        super().__init__(reference_batch=reference_batch)
        self.regularization = regularization
        self._transforms: dict[int, np.ndarray] = {}

    def _fit_extra(self, features: np.ndarray, batches: np.ndarray) -> None:
        assert self._ref_moments is not None
        dim = features.shape[1]
        reg_eye = self.regularization * np.eye(dim, dtype=np.float64)

        ref_centered = (features[batches == self.reference_batch] - self._ref_moments.mean) / self._ref_moments.std
        ref_cov_sqrt = _symmetric_matrix_power(np.cov(ref_centered, rowvar=False) + reg_eye, 0.5)

        self._transforms = {}
        for bid, stats in self._moments.items():
            batch_scaled = (features[batches == bid] - stats.mean) / self._ref_moments.std
            inv_cov_sqrt = _symmetric_matrix_power(np.cov(batch_scaled, rowvar=False) + reg_eye, -0.5)
            self._transforms[bid] = inv_cov_sqrt @ ref_cov_sqrt

    def transform_batch(self, features: np.ndarray, batch_id: int) -> np.ndarray:
        x = np.atleast_2d(np.asarray(features, dtype=np.float64))
        bid = int(batch_id)
        stats = self._require_batch(bid)
        assert self._ref_moments is not None
        aligned_norm = ((x - stats.mean) / self._ref_moments.std) @ self._transforms[bid]
        return aligned_norm * self._ref_moments.std + self._ref_moments.mean


def build_compensator(
    method: str,
    reference_batch: int = DEFAULT_SPEC.reference_batch,
    coral_regularization: float = DEFAULT_SPEC.coral_regularization,
) -> DriftStrategy:
    """Factory mapping a compensation key to its strategy instance."""
    if method == "none":
        return IdentityStrategy(reference_batch=reference_batch)
    if method == "batch_standardization":
        return BatchZScoreStrategy(reference_batch=reference_batch)
    if method == "reference_mean":
        return ReferenceMeanShiftStrategy(reference_batch=reference_batch)
    if method == "reference_coral":
        return ReferenceCoralStrategy(
            reference_batch=reference_batch,
            regularization=coral_regularization,
        )
    raise ValueError(f"Unsupported compensation method: {method!r}")


def apply_batch_compensation(
    features: np.ndarray,
    batches: np.ndarray,
    strategy: DriftStrategy,
) -> np.ndarray:
    """Transform an entire multi-batch feature matrix batch by batch."""
    x = np.asarray(features, dtype=np.float64)
    b_arr = np.asarray(batches)
    aligned = np.empty_like(x)
    for bid in np.unique(b_arr):
        mask = b_arr == bid
        aligned[mask] = strategy.transform_batch(x[mask], int(bid))
    return aligned

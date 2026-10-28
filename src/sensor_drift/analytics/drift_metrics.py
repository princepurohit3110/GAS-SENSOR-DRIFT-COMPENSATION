"""Sensor drift quantification, distribution comparison, and PCA projection."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from sensor_drift.config import DEFAULT_SPEC, ExperimentSpec
from sensor_drift.utils.formatting import round_scalar


def two_sample_ks(sample_a: np.ndarray, sample_b: np.ndarray) -> float:
    """Compute the two-sample Kolmogorov-Smirnov supremum statistic in [0, 1]."""
    sorted_a = np.sort(sample_a)
    sorted_b = np.sort(sample_b)
    support = np.concatenate([sorted_a, sorted_b])
    cdf_a = np.searchsorted(sorted_a, support, side="right") / len(sorted_a)
    cdf_b = np.searchsorted(sorted_b, support, side="right") / len(sorted_b)
    return float(np.max(np.abs(cdf_a - cdf_b)))


def mean_feature_ks(matrix_a: np.ndarray, matrix_b: np.ndarray) -> float:
    """Average the two-sample KS statistic across all sensor columns."""
    ks_values = [two_sample_ks(matrix_a[:, col], matrix_b[:, col]) for col in range(matrix_a.shape[1])]
    return float(np.mean(ks_values))


def compute_drift_summary(
    features: np.ndarray,
    labels: np.ndarray,
    batches: np.ndarray,
    spec: ExperimentSpec = DEFAULT_SPEC,
    min_class_samples: int = 5,
) -> pd.DataFrame:
    """Measure mean shift, variance shift, pooled KS, and class-stratified drift score."""
    x = np.asarray(features, dtype=np.float64)
    y = np.asarray(labels)
    b_arr = np.asarray(batches)

    ref_mask = b_arr == spec.reference_batch
    x_ref, y_ref = x[ref_mask], y[ref_mask]
    ref_mean = x_ref.mean(axis=0)
    ref_std = x_ref.std(axis=0, ddof=1) + 1e-12
    ref_var = x_ref.var(axis=0, ddof=1) + 1e-12

    records: list[dict[str, float | int]] = []
    for batch_id in spec.batch_ids:
        batch_mask = b_arr == batch_id
        x_batch, y_batch = x[batch_mask], y[batch_mask]

        per_gas_ks = [
            mean_feature_ks(x_ref[y_ref == gas_id], x_batch[y_batch == gas_id])
            for gas_id in spec.gas_ids
            if (y_ref == gas_id).sum() >= min_class_samples
            and (y_batch == gas_id).sum() >= min_class_samples
        ]

        mean_shift = float(np.mean(np.abs(x_batch.mean(axis=0) - ref_mean) / ref_std))
        var_shift = float(np.mean(np.abs(np.log((x_batch.var(axis=0, ddof=1) + 1e-12) / ref_var))))

        records.append(
            {
                "Batch": batch_id,
                "mean_shift": mean_shift,
                "var_shift": var_shift,
                "ks_pooled": mean_feature_ks(x_ref, x_batch),
                "drift_score": float(np.mean(per_gas_ks)) if per_gas_ks else float("nan"),
            }
        )

    return pd.DataFrame(records)


def compute_histogram_pair(
    ref_values: np.ndarray,
    target_values: np.ndarray,
    bins: int = DEFAULT_SPEC.histogram_bins,
) -> dict[str, list[float | None]]:
    """Build aligned percentage histograms for reference and target distributions."""
    combined = np.concatenate([ref_values, target_values])
    low, high = np.percentile(combined, [1, 99])
    if high <= low:
        high = low + 1e-6

    edges = np.linspace(low, high, bins + 1)
    hist_ref, _ = np.histogram(ref_values, bins=edges, density=False)
    hist_cur, _ = np.histogram(target_values, bins=edges, density=False)

    return {
        "edges": [round_scalar(edge, 4) for edge in edges],
        "ref": (hist_ref / max(len(ref_values), 1) * 100.0).round(2).tolist(),
        "cur": (hist_cur / max(len(target_values), 1) * 100.0).round(2).tolist(),
    }


def compute_pca_projection(
    features: np.ndarray,
    labels: np.ndarray,
    batches: np.ndarray,
    spec: ExperimentSpec = DEFAULT_SPEC,
) -> dict[str, object]:
    """Fit a 2D PCA on Batch 1 and project subsampled observations across selected batches."""
    ref_mask = batches == spec.reference_batch
    scaler = StandardScaler().fit(features[ref_mask])
    pca = PCA(n_components=2, random_state=spec.random_seed).fit(
        scaler.transform(features[ref_mask])
    )

    rng = np.random.default_rng(spec.random_seed)
    projected_points: list[dict[str, object]] = []

    for batch_id in spec.pca_preview_batches:
        indices = np.where(batches == batch_id)[0]
        sampled = rng.choice(
            indices,
            size=min(spec.pca_samples_per_batch, len(indices)),
            replace=False,
        )
        coords = pca.transform(scaler.transform(features[sampled]))
        for idx, pt in zip(sampled, coords):
            projected_points.append(
                {
                    "batch": int(batch_id),
                    "gas": int(labels[idx]),
                    "x": round_scalar(pt[0], 3),
                    "y": round_scalar(pt[1], 3),
                }
            )

    return {
        "explained": [round_scalar(var, 4) for var in pca.explained_variance_ratio_],
        "points": projected_points,
    }

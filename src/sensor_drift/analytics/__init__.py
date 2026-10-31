"""Drift quantification, statistical testing, and benchmark report assembly."""

from sensor_drift.analytics.drift_metrics import (
    compute_drift_summary,
    compute_histogram_pair,
    compute_pca_projection,
    mean_feature_ks,
    two_sample_ks,
)
from sensor_drift.analytics.report_builder import AnalysisService
from sensor_drift.analytics.statistics import (
    bootstrap_accuracy_gain,
    evaluate_seed_stability,
    exact_mcnemar,
    paired_comparison,
)

__all__ = [
    "AnalysisService",
    "bootstrap_accuracy_gain",
    "compute_drift_summary",
    "compute_histogram_pair",
    "compute_pca_projection",
    "evaluate_seed_stability",
    "exact_mcnemar",
    "mean_feature_ks",
    "paired_comparison",
    "two_sample_ks",
]

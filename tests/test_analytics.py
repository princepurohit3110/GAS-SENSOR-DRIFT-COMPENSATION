"""Unit tests for drift metrics and statistical validation helpers."""

from __future__ import annotations

import numpy as np
import pytest

from sensor_drift.analytics import (
    bootstrap_accuracy_gain,
    compute_drift_summary,
    compute_histogram_pair,
    exact_mcnemar,
    paired_comparison,
    two_sample_ks,
)
from sensor_drift.config import ExperimentSpec


def test_two_sample_ks_bounds():
    rng = np.random.default_rng(1)
    sample = rng.normal(0, 1, size=50)
    assert two_sample_ks(sample, sample) == pytest.approx(0.0)
    assert two_sample_ks(sample, sample + 100.0) == pytest.approx(1.0)


def test_drift_summary_zero_on_reference_batch():
    rng = np.random.default_rng(11)
    spec = ExperimentSpec(
        sensor_count=4,
        batch_ids=(1, 2),
        gas_catalog={1: "Ethanol", 2: "Ethylene"},
    )
    x_b1 = rng.normal(0.0, 1.0, size=(30, 4))
    x_b2 = rng.normal(4.0, 2.0, size=(30, 4))
    x = np.vstack([x_b1, x_b2])
    y = np.tile([1, 2], 30)
    b = np.concatenate([np.ones(30, dtype=int), np.full(30, 2, dtype=int)])

    df = compute_drift_summary(x, y, b, spec=spec, min_class_samples=5)
    assert list(df["Batch"]) == [1, 2]
    assert df.loc[0, "drift_score"] == pytest.approx(0.0)
    assert df.loc[0, "mean_shift"] == pytest.approx(0.0)
    assert df.loc[1, "drift_score"] > 0.7


def test_histogram_pair_handles_constant_inputs():
    const = np.ones(20)
    hist = compute_histogram_pair(const, const, bins=10)
    assert len(hist["edges"]) == 11
    assert sum(hist["ref"]) == pytest.approx(100.0, abs=0.2)


def test_paired_mcnemar_and_bootstrap_statistics():
    before = np.array([0.4, 0.5, 0.45, 0.55, 0.5])
    after = np.array([0.6, 0.7, 0.65, 0.75, 0.7])
    paired = paired_comparison(before, after)
    assert paired["mean_improvement"] == pytest.approx(0.2)
    assert paired["batches_improved"] == 5

    y = np.array([1, 2, 1, 2, 1, 2, 1, 2])
    pb = np.array([2, 1, 2, 1, 1, 2, 2, 1])
    pa = np.array([1, 2, 1, 2, 1, 2, 1, 2])
    mc = exact_mcnemar(y, pb, pa)
    assert mc["fixed_by_compensation"] == 6
    assert mc["broken_by_compensation"] == 0
    assert mc["p_value"] < 0.05

    boot = bootstrap_accuracy_gain(y, pb, pa, n_resamples=200, seed=42)
    assert boot["ci_low"] > 0.0
    assert boot["mean"] <= boot["ci_high"]

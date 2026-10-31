"""Statistical hypothesis tests, bootstrap intervals, and seed-stability checks."""

from __future__ import annotations

from typing import Sequence

import numpy as np
from scipy import stats
from sklearn.metrics import accuracy_score

from sensor_drift.config import DEFAULT_SPEC, ExperimentSpec
from sensor_drift.modeling.evaluator import evaluate_cross_batch


def paired_comparison(before: Sequence[float] | np.ndarray, after: Sequence[float] | np.ndarray) -> dict[str, float | int]:
    """Run paired t-test, Wilcoxon signed-rank test, 95% CI, and Cohen's dz."""
    arr_before = np.asarray(before, dtype=np.float64)
    arr_after = np.asarray(after, dtype=np.float64)
    diff = arr_after - arr_before
    count = len(diff)

    std_diff = float(diff.std(ddof=1)) if count > 1 else 0.0
    std_err = std_diff / float(np.sqrt(count)) if count > 1 else 0.0
    t_critical = float(stats.t.ppf(0.975, count - 1)) if count > 1 else 0.0

    if std_diff > 0:
        t_stat, p_ttest = stats.ttest_rel(arr_after, arr_before)
    else:
        t_stat, p_ttest = float("nan"), float("nan")

    try:
        w_stat, p_wilcoxon = stats.wilcoxon(arr_after, arr_before)
    except ValueError:
        w_stat, p_wilcoxon = float("nan"), float("nan")

    mean_diff = float(diff.mean())
    return {
        "n": count,
        "mean_before": float(arr_before.mean()),
        "std_before": float(arr_before.std(ddof=1)),
        "mean_after": float(arr_after.mean()),
        "std_after": float(arr_after.std(ddof=1)),
        "mean_improvement": mean_diff,
        "std_improvement": std_diff,
        "ci_low": mean_diff - t_critical * std_err,
        "ci_high": mean_diff + t_critical * std_err,
        "t_stat": float(t_stat),
        "p_ttest": float(p_ttest),
        "w_stat": float(w_stat),
        "p_wilcoxon": float(p_wilcoxon),
        "cohen_dz": (mean_diff / std_diff) if std_diff > 0 else float("nan"),
        "batches_improved": int((diff > 0).sum()),
    }


def exact_mcnemar(
    y_true: np.ndarray,
    pred_before: np.ndarray,
    pred_after: np.ndarray,
) -> dict[str, float | int]:
    """Perform an exact two-sided binomial McNemar test on paired predictions."""
    ok_before = y_true == pred_before
    ok_after = y_true == pred_after
    broken = int((ok_before & ~ok_after).sum())
    fixed = int((~ok_before & ok_after).sum())
    discordant = broken + fixed
    p_value = float(stats.binomtest(min(broken, fixed), discordant, 0.5).pvalue) if discordant > 0 else 1.0
    return {
        "fixed_by_compensation": fixed,
        "broken_by_compensation": broken,
        "p_value": p_value,
    }


def bootstrap_accuracy_gain(
    y_true: np.ndarray,
    pred_before: np.ndarray,
    pred_after: np.ndarray,
    n_resamples: int = DEFAULT_SPEC.bootstrap_iterations,
    seed: int = DEFAULT_SPEC.random_seed,
) -> dict[str, float]:
    """Estimate mean accuracy gain and 95% percentile CI via sample bootstrap."""
    rng = np.random.default_rng(seed)
    delta = (y_true == pred_after).astype(np.float64) - (y_true == pred_before).astype(np.float64)
    sample_indices = rng.integers(0, len(delta), size=(n_resamples, len(delta)), dtype=np.int32)
    resampled_means = delta[sample_indices].mean(axis=1)
    return {
        "mean": float(resampled_means.mean()),
        "ci_low": float(np.percentile(resampled_means, 2.5)),
        "ci_high": float(np.percentile(resampled_means, 97.5)),
    }


def evaluate_seed_stability(
    features: np.ndarray,
    labels: np.ndarray,
    batches: np.ndarray,
    method: str,
    model_name: str,
    seeds: Sequence[int] = DEFAULT_SPEC.stability_seeds,
    spec: ExperimentSpec = DEFAULT_SPEC,
) -> np.ndarray:
    """Repeat cross-batch evaluation across multiple seeds; returns shape [n_seeds, 9]."""
    accuracy_matrix = [
        [
            float(accuracy_score(*run.predictions[model_name][batch_id]))
            for batch_id in spec.target_batches
        ]
        for seed in seeds
        for run in (
            evaluate_cross_batch(
                features=features,
                labels=labels,
                batches=batches,
                method=method,
                model_names=(model_name,),
                seed=seed,
                spec=spec,
            ),
        )
    ]
    return np.asarray(accuracy_matrix, dtype=np.float64)

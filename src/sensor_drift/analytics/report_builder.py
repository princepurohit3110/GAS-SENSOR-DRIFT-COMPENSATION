"""Orchestrates full benchmark computation, EDA summaries, and disk caching."""

from __future__ import annotations

import json
import logging
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import precision_recall_fscore_support

from sensor_drift.analytics.drift_metrics import (
    compute_drift_summary,
    compute_histogram_pair,
    compute_pca_projection,
)
from sensor_drift.analytics.statistics import (
    bootstrap_accuracy_gain,
    evaluate_seed_stability,
    exact_mcnemar,
    paired_comparison,
)
from sensor_drift.config import DEFAULT_PATHS, DEFAULT_SPEC, ExperimentSpec, RuntimePaths
from sensor_drift.data.repository import BatchDataset, DatasetRepository
from sensor_drift.modeling.evaluator import (
    CrossBatchExperiment,
    build_batch_metrics_frame,
    build_confusion_matrix,
    compute_classification_metrics,
    evaluate_cross_batch,
    pool_batch_predictions,
)
from sensor_drift.utils.formatting import round_scalar, sanitize_record, to_percentage

logger = logging.getLogger(__name__)

_PERCENTAGE_STAT_FIELDS = frozenset(
    {
        "mean_before",
        "std_before",
        "mean_after",
        "std_after",
        "mean_improvement",
        "std_improvement",
        "ci_low",
        "ci_high",
    }
)


class AnalysisService:
    """Computes and caches the analytical report consumed by the dashboard API."""

    def __init__(
        self,
        repository: DatasetRepository,
        spec: ExperimentSpec = DEFAULT_SPEC,
        paths: RuntimePaths = DEFAULT_PATHS,
    ) -> None:
        self._repository = repository
        self._spec = spec
        self._paths = paths

    def load_or_compute(self, dataset: BatchDataset) -> dict[str, Any]:
        """Return cached analysis when data fingerprint matches; otherwise recompute."""
        fingerprint = self._repository.fingerprint()
        if self._paths.cache_file.exists():
            try:
                cached = json.loads(self._paths.cache_file.read_text(encoding="utf-8"))
                if cached.get("fingerprint") == fingerprint:
                    logger.info("Loaded cached analysis from %s", self._paths.cache_file)
                    return cached["analysis"]
            except (OSError, ValueError, KeyError) as exc:
                logger.warning("Ignoring invalid cache file %s: %s", self._paths.cache_file, exc)

        logger.info("Running full drift analysis (results will be cached to %s)", self._paths.cache_file)
        analysis = self.compute_full_report(dataset)
        self._paths.cache_file.parent.mkdir(parents=True, exist_ok=True)
        self._paths.cache_file.write_text(
            json.dumps({"fingerprint": fingerprint, "analysis": analysis}),
            encoding="utf-8",
        )
        return analysis

    def compute_full_report(self, dataset: BatchDataset) -> dict[str, Any]:
        """Execute every experimental stage and assemble a unified report dictionary."""
        x, y, b = dataset.features, dataset.labels, dataset.batches

        logger.info("[1/6] Training baseline and compensated cross-batch experiments")
        experiments = {
            method: evaluate_cross_batch(x, y, b, method=method, spec=self._spec)
            for method in self._spec.compensation_labels
        }
        baseline_exp = experiments["none"]

        logger.info("[2/6] Evaluating baseline models and selecting top cross-batch performer")
        baseline_summary, selected_model, cross_batch_rows, base_frames = self._summarize_baseline(baseline_exp)

        logger.info("[3/6] Comparing compensation techniques")
        comp_summary, best_method, per_method_acc, after_exp, after_frame, before_after_rows, pooled_before, pooled_after = (
            self._compare_compensation(experiments, base_frames, selected_model)
        )

        logger.info("[4/6] Computing batch-level drift metrics and PCA projections")
        drift_payload, raw_drift_scores, raw_cross_acc = self._analyze_drift(
            dataset=dataset,
            experiments=experiments,
            after_exp=after_exp,
            base_frame=base_frames[selected_model],
        )

        logger.info("[5/6] Running paired, seed-stability, McNemar, and bootstrap validation")
        statistics_payload = self._run_statistical_validation(
            dataset=dataset,
            selected_model=selected_model,
            best_method=best_method,
            raw_cross_acc=raw_cross_acc,
            after_frame=after_frame,
            per_method_acc=per_method_acc,
            raw_drift_scores=raw_drift_scores,
            pooled_before=pooled_before,
            pooled_after=pooled_after,
        )

        logger.info("[6/6] Assembling overview and final summary tables")
        drift_rows = drift_payload["rows"]
        final_table = [
            {
                **row,
                "drift_before": drift_rows[row["batch"] - 1]["drift_score"],
                "drift_after": drift_rows[row["batch"] - 1][f"drift_score_{best_method}"],
            }
            for row in before_after_rows
        ]

        return {
            "overview": self._assemble_overview(dataset),
            "selected_model": selected_model,
            "best_method": best_method,
            "best_method_label": self._spec.compensation_labels[best_method],
            "baseline": baseline_summary,
            "cross_batch": cross_batch_rows,
            "drift": drift_payload,
            "compensation": comp_summary,
            "statistics": statistics_payload,
            "final_table": final_table,
        }

    def _summarize_baseline(
        self,
        baseline_exp: CrossBatchExperiment,
    ) -> tuple[dict[str, Any], str, list[dict[str, Any]], dict[str, pd.DataFrame]]:
        base_frames = {
            name: build_batch_metrics_frame(baseline_exp.predictions[name], self._spec.batch_ids)
            for name in self._spec.classifier_names
        }
        metrics = {
            name: {
                metric: to_percentage(base_frames[name].loc[0, metric])
                for metric in ("accuracy", "precision", "recall", "f1")
            }
            for name in self._spec.classifier_names
        }
        confusion = {
            name: build_confusion_matrix(
                *baseline_exp.predictions[name][self._spec.reference_batch],
                labels=self._spec.gas_ids,
            )
            for name in self._spec.classifier_names
        }

        selection: list[dict[str, Any]] = []
        for name in self._spec.classifier_names:
            accs = base_frames[name]["accuracy"].to_numpy()
            cross_mean = float(accs[1:].mean())
            selection.append(
                {
                    "model": name,
                    "baseline": to_percentage(accs[0]),
                    "avg_cross": to_percentage(cross_mean),
                    "change": to_percentage(cross_mean - accs[0]),
                    "worst": to_percentage(accs[1:].min()),
                }
            )

        selected_model = max(selection, key=lambda row: row["avg_cross"])["model"]
        cross_batch_rows = [
            {
                "batch": batch_id,
                **{
                    name: to_percentage(base_frames[name].loc[batch_id - 1, "accuracy"])
                    for name in self._spec.classifier_names
                },
                **{
                    f"{name}_change": to_percentage(
                        base_frames[name].loc[batch_id - 1, "accuracy"]
                        - base_frames[name].loc[0, "accuracy"]
                    )
                    for name in self._spec.classifier_names
                },
            }
            for batch_id in self._spec.target_batches
        ]

        return (
            {"metrics": metrics, "confusion": confusion, "selection": selection},
            selected_model,
            cross_batch_rows,
            base_frames,
        )

    def _compare_compensation(
        self,
        experiments: dict[str, CrossBatchExperiment],
        base_frames: dict[str, pd.DataFrame],
        selected_model: str,
    ) -> tuple[
        dict[str, Any],
        str,
        dict[str, np.ndarray],
        CrossBatchExperiment,
        pd.DataFrame,
        list[dict[str, Any]],
        tuple[np.ndarray, np.ndarray],
        tuple[np.ndarray, np.ndarray],
    ]:
        method_rows: list[dict[str, Any]] = []
        per_method_acc: dict[str, np.ndarray] = {}

        for method_key, method_label in self._spec.compensation_labels.items():
            frames = {
                name: build_batch_metrics_frame(
                    experiments[method_key].predictions[name],
                    self._spec.batch_ids,
                )
                for name in self._spec.classifier_names
            }
            selected_accs = frames[selected_model]["accuracy"].to_numpy()
            per_method_acc[method_key] = selected_accs
            method_rows.append(
                {
                    "method": method_key,
                    "label": method_label,
                    "per_batch": [to_percentage(val) for val in selected_accs],
                    "avg_selected": to_percentage(selected_accs[1:].mean()),
                    "avg_all": {
                        name: to_percentage(frames[name]["accuracy"].to_numpy()[1:].mean())
                        for name in self._spec.classifier_names
                    },
                }
            )

        best_method = max(
            (key for key in self._spec.compensation_labels if key != "none"),
            key=lambda key: per_method_acc[key][1:].mean(),
        )
        after_exp = experiments[best_method]
        base_frame = base_frames[selected_model]
        after_frame = build_batch_metrics_frame(
            after_exp.predictions[selected_model],
            self._spec.batch_ids,
        )

        yb, pb = pool_batch_predictions(experiments["none"].predictions[selected_model], self._spec.target_batches)
        ya, pa = pool_batch_predictions(after_exp.predictions[selected_model], self._spec.target_batches)

        ps_before = precision_recall_fscore_support(yb, pb, labels=list(self._spec.gas_ids), zero_division=0)
        ps_after = precision_recall_fscore_support(ya, pa, labels=list(self._spec.gas_ids), zero_division=0)

        before_after_rows = [
            {
                "batch": batch_id,
                "acc_before": to_percentage(base_frame.loc[batch_id - 1, "accuracy"]),
                "acc_after": to_percentage(after_frame.loc[batch_id - 1, "accuracy"]),
                "improvement": to_percentage(
                    after_frame.loc[batch_id - 1, "accuracy"]
                    - base_frame.loc[batch_id - 1, "accuracy"]
                ),
                "f1_before": to_percentage(base_frame.loc[batch_id - 1, "f1"]),
                "f1_after": to_percentage(after_frame.loc[batch_id - 1, "f1"]),
            }
            for batch_id in self._spec.batch_ids
        ]

        prf_summary = {
            stage: {
                metric: to_percentage(val)
                for metric, val in compute_classification_metrics(yt, yp).items()
            }
            for stage, (yt, yp) in (("before", (yb, pb)), ("after", (ya, pa)))
        }

        per_gas = [
            {
                "gas": self._spec.gas_catalog[gas_id],
                "recall_before": to_percentage(ps_before[1][idx]),
                "recall_after": to_percentage(ps_after[1][idx]),
                "f1_before": to_percentage(ps_before[2][idx]),
                "f1_after": to_percentage(ps_after[2][idx]),
            }
            for idx, gas_id in enumerate(self._spec.gas_ids)
        ]

        all_models = {
            name: {
                "before": [to_percentage(val) for val in base_frames[name]["accuracy"]],
                "after": [
                    to_percentage(val)
                    for val in build_batch_metrics_frame(
                        after_exp.predictions[name],
                        self._spec.batch_ids,
                    )["accuracy"]
                ],
            }
            for name in self._spec.classifier_names
        }

        avg_before_prop = float(base_frame["accuracy"].to_numpy()[1:].mean())
        avg_after_prop = float(after_frame["accuracy"].to_numpy()[1:].mean())
        rel_err_red = 1.0 - (1.0 - avg_after_prop) / (1.0 - avg_before_prop)

        comp_summary = {
            "methods": method_rows,
            "before_after": before_after_rows,
            "prf": prf_summary,
            "per_gas": per_gas,
            "confusion_before": build_confusion_matrix(yb, pb, labels=self._spec.gas_ids),
            "confusion_after": build_confusion_matrix(ya, pa, labels=self._spec.gas_ids),
            "all_models": all_models,
            "avg_before": to_percentage(avg_before_prop),
            "avg_after": to_percentage(avg_after_prop),
            "improvement": to_percentage(avg_after_prop - avg_before_prop),
            "relative_error_reduction": to_percentage(rel_err_red),
        }

        return (
            comp_summary,
            best_method,
            per_method_acc,
            after_exp,
            after_frame,
            before_after_rows,
            (yb, pb),
            (ya, pa),
        )

    def _analyze_drift(
        self,
        dataset: BatchDataset,
        experiments: dict[str, CrossBatchExperiment],
        after_exp: CrossBatchExperiment,
        base_frame: pd.DataFrame,
    ) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
        x, y, b = dataset.features, dataset.labels, dataset.batches
        raw_drift = compute_drift_summary(x, y, b, spec=self._spec)
        comp_drift = {
            method_key: compute_drift_summary(
                experiments[method_key].transformed_features, y, b, spec=self._spec
            )
            for method_key in self._spec.compensation_labels
            if method_key != "none"
        }

        sensor_mean = np.array([x[b == bid].mean(axis=0) for bid in self._spec.batch_ids])
        sensor_std = np.array([x[b == bid].std(axis=0, ddof=1) for bid in self._spec.batch_ids])

        histograms: dict[str, dict[str, Any]] = {}
        for s_idx in range(self._spec.histogram_sensor_count):
            sensor_key = f"sensor_{s_idx + 1}"
            histograms[sensor_key] = {}
            for batch_id in self._spec.target_batches:
                ref_raw = x[b == self._spec.reference_batch, s_idx]
                cur_raw = x[b == batch_id, s_idx]
                ref_comp = after_exp.transformed_features[b == self._spec.reference_batch, s_idx]
                cur_comp = after_exp.transformed_features[b == batch_id, s_idx]
                histograms[sensor_key][str(batch_id)] = {
                    "raw": compute_histogram_pair(ref_raw, cur_raw, bins=self._spec.histogram_bins),
                    "comp": compute_histogram_pair(ref_comp, cur_comp, bins=self._spec.histogram_bins),
                }

        pca_payload = {
            "before": compute_pca_projection(x, y, b, spec=self._spec),
            "after": compute_pca_projection(after_exp.transformed_features, y, b, spec=self._spec),
        }

        drift_rows: list[dict[str, Any]] = []
        for idx, batch_id in enumerate(self._spec.batch_ids):
            row: dict[str, Any] = {
                "batch": batch_id,
                "mean_shift": round_scalar(raw_drift.loc[idx, "mean_shift"]),
                "var_shift": round_scalar(raw_drift.loc[idx, "var_shift"]),
                "ks_pooled": round_scalar(raw_drift.loc[idx, "ks_pooled"]),
                "drift_score": round_scalar(raw_drift.loc[idx, "drift_score"]),
            }
            for method_key, frame in comp_drift.items():
                row[f"drift_score_{method_key}"] = round_scalar(frame.loc[idx, "drift_score"])
            drift_rows.append(row)

        raw_scores = raw_drift["drift_score"].to_numpy()[1:]
        raw_cross_acc = base_frame["accuracy"].to_numpy()[1:]

        payload = {
            "rows": drift_rows,
            "sensor_mean": sensor_mean.round(4).tolist(),
            "sensor_std": sensor_std.round(4).tolist(),
            "hist": histograms,
            "pca": pca_payload,
            "vs_accuracy": [
                {
                    "batch": int(batch_id),
                    "drift": round_scalar(score),
                    "acc": to_percentage(acc),
                }
                for batch_id, score, acc in zip(self._spec.target_batches, raw_scores, raw_cross_acc)
            ],
        }
        return payload, raw_scores, raw_cross_acc

    def _run_statistical_validation(
        self,
        dataset: BatchDataset,
        selected_model: str,
        best_method: str,
        raw_cross_acc: np.ndarray,
        after_frame: pd.DataFrame,
        per_method_acc: dict[str, np.ndarray],
        raw_drift_scores: np.ndarray,
        pooled_before: tuple[np.ndarray, np.ndarray],
        pooled_after: tuple[np.ndarray, np.ndarray],
    ) -> dict[str, Any]:
        x, y, b = dataset.features, dataset.labels, dataset.batches
        after_cross_acc = after_frame["accuracy"].to_numpy()[1:]

        main_paired = paired_comparison(raw_cross_acc, after_cross_acc)
        method_tests = [
            {
                "method": label,
                **sanitize_record(
                    paired_comparison(raw_cross_acc, per_method_acc[method_key][1:]),
                    percentage_fields=_PERCENTAGE_STAT_FIELDS,
                ),
            }
            for method_key, label in self._spec.compensation_labels.items()
            if method_key != "none"
        ]

        seeds = self._spec.stability_seeds
        seed_acc_before = evaluate_seed_stability(x, y, b, "none", selected_model, seeds, spec=self._spec)
        seed_acc_after = evaluate_seed_stability(x, y, b, best_method, selected_model, seeds, spec=self._spec)
        seed_paired = paired_comparison(seed_acc_before.mean(axis=1), seed_acc_after.mean(axis=1))

        yb, pb = pooled_before
        _, pa = pooled_after
        mcnemar = exact_mcnemar(yb, pb, pa)
        bootstrap = bootstrap_accuracy_gain(
            yb,
            pb,
            pa,
            n_resamples=self._spec.bootstrap_iterations,
            seed=self._spec.random_seed,
        )

        pearson = stats.pearsonr(raw_drift_scores, raw_cross_acc)
        spearman = stats.spearmanr(raw_drift_scores, raw_cross_acc)

        return {
            "batch_level": sanitize_record(main_paired, percentage_fields=_PERCENTAGE_STAT_FIELDS),
            "methods": method_tests,
            "seeds": {
                "seeds": list(seeds),
                "before": [to_percentage(val) for val in seed_acc_before.mean(axis=1)],
                "after": [to_percentage(val) for val in seed_acc_after.mean(axis=1)],
                "before_mean": to_percentage(seed_acc_before.mean()),
                "before_std": to_percentage(seed_acc_before.mean(axis=1).std(ddof=1)),
                "after_mean": to_percentage(seed_acc_after.mean()),
                "after_std": to_percentage(seed_acc_after.mean(axis=1).std(ddof=1)),
                "per_batch_before_mean": [to_percentage(val) for val in seed_acc_before.mean(axis=0)],
                "per_batch_before_std": [to_percentage(val) for val in seed_acc_before.std(axis=0, ddof=1)],
                "per_batch_after_mean": [to_percentage(val) for val in seed_acc_after.mean(axis=0)],
                "per_batch_after_std": [to_percentage(val) for val in seed_acc_after.std(axis=0, ddof=1)],
                "test": sanitize_record(seed_paired, percentage_fields=_PERCENTAGE_STAT_FIELDS),
            },
            "mcnemar": {
                **mcnemar,
                "p_value": round_scalar(mcnemar["p_value"], 12),
                "samples": int(len(yb)),
            },
            "bootstrap": {
                "mean": to_percentage(bootstrap["mean"]),
                "ci_low": to_percentage(bootstrap["ci_low"]),
                "ci_high": to_percentage(bootstrap["ci_high"]),
            },
            "drift_vs_accuracy": {
                "pearson_r": round_scalar(pearson[0]),
                "pearson_p": round_scalar(pearson[1], 6),
                "spearman_rho": round_scalar(spearman[0]),
                "spearman_p": round_scalar(spearman[1], 6),
            },
        }

    def _assemble_overview(self, dataset: BatchDataset) -> dict[str, Any]:
        y, b = dataset.labels, dataset.batches
        gas_counts = pd.Series(y).value_counts().sort_index()
        return {
            "samples": dataset.sample_count,
            "sensors": dataset.feature_count,
            "batches": len(self._spec.batch_ids),
            "gas_classes": len(self._spec.gas_catalog),
            "gas_distribution": [
                {"gas": self._spec.gas_catalog[int(gas_id)], "count": int(cnt)}
                for gas_id, cnt in gas_counts.items()
            ],
            "batch_sizes": [int((b == bid).sum()) for bid in self._spec.batch_ids],
            "batch_gas": {
                self._spec.gas_catalog[gas_id]: [
                    int(((b == bid) & (y == gas_id)).sum())
                    for bid in self._spec.batch_ids
                ]
                for gas_id in self._spec.gas_ids
            },
        }

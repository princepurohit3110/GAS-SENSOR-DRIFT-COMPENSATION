"""Flask application factory and runtime bootstrap."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from flask import Flask

from sensor_drift.analytics.report_builder import AnalysisService
from sensor_drift.compensation.pipeline import DriftInferencePipeline
from sensor_drift.config import DEFAULT_PATHS, DEFAULT_SPEC, ExperimentSpec, RuntimePaths
from sensor_drift.data.repository import BatchDataset, DatasetRepository
from sensor_drift.modeling.evaluator import evaluate_cross_batch
from sensor_drift.utils.formatting import round_scalar
from sensor_drift.web.errors import register_error_handlers
from sensor_drift.web.routes import api_bp, views_bp

logger = logging.getLogger(__name__)


@dataclass
class AppRuntime:
    """Initialized ML pipelines, cached analytical report, and dataset references."""

    spec: ExperimentSpec
    dataset: BatchDataset
    analysis: dict[str, Any]
    eda_summary: dict[str, Any]
    raw_pipeline: DriftInferencePipeline
    compensated_pipeline: DriftInferencePipeline
    rng: np.random.Generator = field(default_factory=lambda: np.random.default_rng())


def build_eda_summary(
    dataset: BatchDataset,
    overview: dict[str, Any],
    spec: ExperimentSpec,
) -> dict[str, Any]:
    """Precompute EDA sensor stats, 128x128 correlation matrix, and initial histograms."""
    frame = pd.DataFrame(dataset.features, columns=list(spec.sensor_names))
    sensor_statistics = [
        {
            "sensor": col,
            "mean": round_scalar(frame[col].mean()),
            "std": round_scalar(frame[col].std()),
            "min": round_scalar(frame[col].min()),
            "max": round_scalar(frame[col].max()),
        }
        for col in spec.sensor_names
    ]
    correlation = frame.corr().fillna(0).round(3).values.tolist()

    histogram: dict[str, dict[str, list[Any]]] = {}
    for col in spec.sensor_names[: spec.histogram_sensor_count]:
        counts, bin_edges = np.histogram(frame[col], bins=spec.histogram_bins)
        histogram[col] = {
            "bins": [round_scalar(edge, 4) for edge in bin_edges],
            "counts": counts.tolist(),
        }

    return {
        "sensor_statistics": sensor_statistics,
        "correlation": correlation,
        "histogram": histogram,
        "batch_sizes": overview["batch_sizes"],
        "batch_gas": overview["batch_gas"],
    }


def build_runtime(
    paths: RuntimePaths = DEFAULT_PATHS,
    spec: ExperimentSpec = DEFAULT_SPEC,
) -> AppRuntime:
    """Load dataset, compute/load analysis cache, and train inference pipelines."""
    repository = DatasetRepository(paths=paths, spec=spec)
    logger.info("Loading dataset from %s", paths.raw_data_dir)
    dataset = repository.load()

    analysis_service = AnalysisService(repository=repository, spec=spec, paths=paths)
    analysis = analysis_service.load_or_compute(dataset)

    selected_model = analysis["selected_model"]
    best_method = analysis["best_method"]
    logger.info("Initializing inference pipelines (%s + %s)", selected_model, best_method)

    raw_exp = evaluate_cross_batch(
        dataset.features,
        dataset.labels,
        dataset.batches,
        method="none",
        model_names=(selected_model,),
        enable_probabilities=True,
        spec=spec,
    )
    comp_exp = evaluate_cross_batch(
        dataset.features,
        dataset.labels,
        dataset.batches,
        method=best_method,
        model_names=(selected_model,),
        enable_probabilities=True,
        spec=spec,
    )

    raw_pipeline = DriftInferencePipeline(
        compensator=raw_exp.compensator,
        scaler=raw_exp.scaler,
        classifier=raw_exp.classifiers[selected_model],
        method_key="none",
        model_name=selected_model,
        expected_features=spec.sensor_count,
    )
    comp_pipeline = DriftInferencePipeline(
        compensator=comp_exp.compensator,
        scaler=comp_exp.scaler,
        classifier=comp_exp.classifiers[selected_model],
        method_key=best_method,
        model_name=selected_model,
        expected_features=spec.sensor_count,
    )

    eda_summary = build_eda_summary(dataset, analysis["overview"], spec)
    return AppRuntime(
        spec=spec,
        dataset=dataset,
        analysis=analysis,
        eda_summary=eda_summary,
        raw_pipeline=raw_pipeline,
        compensated_pipeline=comp_pipeline,
    )


def create_app(
    runtime: AppRuntime | None = None,
    paths: RuntimePaths = DEFAULT_PATHS,
    spec: ExperimentSpec = DEFAULT_SPEC,
) -> Flask:
    """Create and configure the Flask application instance."""
    app = Flask(
        __name__,
        template_folder=str(paths.templates_dir),
        static_folder=str(paths.static_dir),
    )

    resolved_runtime = runtime if runtime is not None else build_runtime(paths=paths, spec=spec)
    app.extensions["sensor_drift_runtime"] = resolved_runtime

    register_error_handlers(app)
    app.register_blueprint(views_bp)
    app.register_blueprint(api_bp)
    return app

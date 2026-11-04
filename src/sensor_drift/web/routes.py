"""Flask Blueprints for UI rendering and JSON analytics/inference endpoints."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from flask import Blueprint, current_app, jsonify, render_template, request

from sensor_drift.compensation.pipeline import DriftInferencePipeline, InferenceResult
from sensor_drift.utils.formatting import to_percentage
from sensor_drift.web.errors import ApiError

if TYPE_CHECKING:
    from sensor_drift.web import AppRuntime

views_bp = Blueprint("views", __name__)
api_bp = Blueprint("api", __name__, url_prefix="/api")


def _runtime() -> "AppRuntime":
    return current_app.extensions["sensor_drift_runtime"]


def _format_prediction_block(
    result: InferenceResult,
    pipeline: DriftInferencePipeline,
    gas_catalog: dict[int, str],
) -> dict[str, Any]:
    label_id = int(result.labels[0])
    proba = result.probabilities
    if proba is None:
        confidence = None
        probabilities = None
    else:
        row = proba[0]
        confidence = to_percentage(float(np.max(row)))
        probabilities = {
            gas_catalog[int(cls_id)]: to_percentage(float(prob))
            for cls_id, prob in zip(pipeline.classifier.classes_, row)
        }
    return {
        "label": label_id,
        "gas": gas_catalog[label_id],
        "confidence": confidence,
        "probabilities": probabilities,
    }


def _parse_prediction_payload(
    payload: Any,
    sensor_count: int,
    valid_batches: tuple[int, ...],
) -> tuple[list[float], int | None]:
    if not isinstance(payload, dict) or not payload:
        raise ApiError("No input data received")

    raw_sensors = payload.get("sensors")
    if raw_sensors is None:
        raise ApiError("Sensor values are required")
    if not isinstance(raw_sensors, list) or len(raw_sensors) != sensor_count:
        raise ApiError(f"Exactly {sensor_count} sensor values are required")

    try:
        sensors = [float(val) for val in raw_sensors]
    except (TypeError, ValueError) as exc:
        raise ApiError("Sensor values must be numeric") from exc

    raw_batch = payload.get("batch")
    if raw_batch in (None, "", "none"):
        batch_id = None
    else:
        try:
            batch_id = int(raw_batch)
        except (TypeError, ValueError) as exc:
            raise ApiError("batch must be an integer between 1 and 10") from exc

    if batch_id is not None and batch_id not in valid_batches:
        raise ApiError("batch must be between 1 and 10")

    return sensors, batch_id


@views_bp.get("/")
def dashboard():
    return render_template("dashboard.html")


@api_bp.get("/overview")
def get_overview():
    rt = _runtime()
    comp = rt.analysis["compensation"]
    selected = rt.analysis["selected_model"]
    return jsonify(
        {
            **rt.analysis["overview"],
            "selected_model": selected,
            "best_method": rt.analysis["best_method"],
            "best_method_label": rt.analysis["best_method_label"],
            "avg_before": comp["avg_before"],
            "avg_after": comp["avg_after"],
            "improvement": comp["improvement"],
            "relative_error_reduction": comp["relative_error_reduction"],
            "baseline_accuracy": rt.analysis["baseline"]["metrics"][selected]["accuracy"],
        }
    )


@api_bp.get("/models")
def get_models():
    rt = _runtime()
    return jsonify(
        {
            "metrics": rt.analysis["baseline"]["metrics"],
            "selection": rt.analysis["baseline"]["selection"],
            "selected_model": rt.analysis["selected_model"],
        }
    )


@api_bp.get("/confusion/<model_name>")
def get_confusion(model_name: str):
    rt = _runtime()
    confusion_map = rt.analysis["baseline"]["confusion"]
    if model_name not in confusion_map:
        raise ApiError("Invalid model")
    return jsonify(
        {
            "labels": [rt.spec.gas_catalog[gid] for gid in rt.spec.gas_ids],
            "matrix": confusion_map[model_name],
        }
    )


@api_bp.get("/cross-batch")
def get_cross_batch():
    rt = _runtime()
    return jsonify(rt.analysis["cross_batch"])


@api_bp.get("/eda")
def get_eda():
    rt = _runtime()
    return jsonify(rt.eda_summary)


@api_bp.get("/drift")
def get_drift():
    rt = _runtime()
    drift = rt.analysis["drift"]
    return jsonify(
        {
            "rows": drift["rows"],
            "sensor_mean": drift["sensor_mean"],
            "sensor_std": drift["sensor_std"],
            "pca": drift["pca"],
            "vs_accuracy": drift["vs_accuracy"],
            "best_method": rt.analysis["best_method"],
            "correlation": rt.analysis["statistics"]["drift_vs_accuracy"],
        }
    )


@api_bp.get("/drift/distribution")
def get_drift_distribution():
    rt = _runtime()
    sensor = request.args.get("sensor", "sensor_1")
    batch_no = request.args.get("batch", "10")
    try:
        return jsonify(rt.analysis["drift"]["hist"][sensor][batch_no])
    except KeyError as exc:
        raise ApiError("Distribution available for sensor_1..sensor_4 and batches 2..10") from exc


@api_bp.get("/compensation")
def get_compensation():
    rt = _runtime()
    return jsonify(
        {
            **rt.analysis["compensation"],
            "selected_model": rt.analysis["selected_model"],
            "best_method": rt.analysis["best_method"],
            "best_method_label": rt.analysis["best_method_label"],
            "labels": [rt.spec.gas_catalog[gid] for gid in rt.spec.gas_ids],
        }
    )


@api_bp.get("/statistics")
def get_statistics():
    rt = _runtime()
    return jsonify(
        {
            **rt.analysis["statistics"],
            "selected_model": rt.analysis["selected_model"],
            "best_method_label": rt.analysis["best_method_label"],
        }
    )


@api_bp.get("/pipeline")
def get_pipeline():
    rt = _runtime()
    comp = rt.analysis["compensation"]
    return jsonify(
        {
            "selected_model": rt.analysis["selected_model"],
            "method": rt.analysis["best_method"],
            "method_label": rt.analysis["best_method_label"],
            "final_table": rt.analysis["final_table"],
            "compensation": {
                "avg_before": comp["avg_before"],
                "avg_after": comp["avg_after"],
                "improvement": comp["improvement"],
            },
        }
    )


@api_bp.get("/sample")
def get_sample():
    rt = _runtime()
    raw_batch = request.args.get("batch", "1")
    try:
        batch_id = int(raw_batch)
    except ValueError as exc:
        raise ApiError("batch must be an integer 1-10") from exc

    if batch_id not in rt.spec.batch_ids:
        raise ApiError("batch must be between 1 and 10")

    indices = np.where(rt.dataset.batches == batch_id)[0]
    chosen = int(rt.rng.choice(indices))
    true_label = int(rt.dataset.labels[chosen])
    return jsonify(
        {
            "sensors": [float(val) for val in rt.dataset.features[chosen]],
            "batch": batch_id,
            "true_label": true_label,
            "true_gas": rt.spec.gas_catalog[true_label],
        }
    )


@api_bp.post("/predict")
def post_predict():
    rt = _runtime()
    payload = request.get_json(silent=True)
    sensors, batch_id = _parse_prediction_payload(
        payload=payload,
        sensor_count=rt.spec.sensor_count,
        valid_batches=rt.spec.batch_ids,
    )

    try:
        raw_result = rt.raw_pipeline.predict(sensors)
        if batch_id is None:
            comp_result = InferenceResult(
                labels=raw_result.labels,
                probabilities=raw_result.probabilities,
                compensated=False,
            )
        else:
            comp_result = rt.compensated_pipeline.predict(sensors, batch_id=batch_id)
    except ValueError as exc:
        raise ApiError(str(exc)) from exc

    final_block = _format_prediction_block(comp_result, rt.raw_pipeline, rt.spec.gas_catalog)
    raw_block = _format_prediction_block(raw_result, rt.raw_pipeline, rt.spec.gas_catalog)

    return jsonify(
        {
            "model": rt.analysis["selected_model"],
            "compensation": (
                rt.analysis["best_method_label"]
                if comp_result.compensated
                else "Not applied (no batch selected)"
            ),
            "compensated": comp_result.compensated,
            "batch": batch_id,
            "prediction": final_block["gas"],
            "gas_label": final_block["label"],
            "confidence": final_block["confidence"],
            "probabilities": final_block["probabilities"],
            "uncompensated": raw_block,
        }
    )

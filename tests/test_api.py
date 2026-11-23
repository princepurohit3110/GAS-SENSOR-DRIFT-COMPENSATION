"""Integration tests for Flask routes, API contracts, and validation errors."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.preprocessing import StandardScaler

from sensor_drift.compensation import DriftInferencePipeline, build_compensator
from sensor_drift.config import ExperimentSpec
from sensor_drift.data import BatchDataset
from sensor_drift.modeling import LabelEncodedClassifier
from sensor_drift.web import AppRuntime, build_eda_summary, create_app


@pytest.fixture()
def test_client():
    rng = np.random.default_rng(123)
    spec = ExperimentSpec(
        sensor_count=4,
        batch_ids=(1, 2),
        gas_catalog={1: "Ethanol", 2: "Ethylene"},
        classifier_names=("Random Forest",),
    )
    x = rng.normal(0.0, 1.0, size=(20, 4))
    y = np.tile([1, 2], 10)
    b = np.concatenate([np.ones(10, dtype=int), np.full(10, 2, dtype=int)])
    dataset = BatchDataset(features=x, labels=y, batches=b)

    comp_raw = build_compensator("none", reference_batch=1).fit(x, b)
    comp_std = build_compensator("batch_standardization", reference_batch=1).fit(x, b)
    scaler = StandardScaler().fit(x)
    clf = LabelEncodedClassifier("Random Forest", seed=42, enable_probabilities=True).fit(
        scaler.transform(x), y
    )

    raw_pipe = DriftInferencePipeline(comp_raw, scaler, clf, "none", "Random Forest", expected_features=4)
    comp_pipe = DriftInferencePipeline(
        comp_std, scaler, clf, "batch_standardization", "Random Forest", expected_features=4
    )

    overview = {
        "samples": 20,
        "sensors": 4,
        "batches": 2,
        "gas_classes": 2,
        "gas_distribution": [{"gas": "Ethanol", "count": 10}, {"gas": "Ethylene", "count": 10}],
        "batch_sizes": [10, 10],
        "batch_gas": {"Ethanol": [5, 5], "Ethylene": [5, 5]},
    }
    analysis = {
        "overview": overview,
        "selected_model": "Random Forest",
        "best_method": "batch_standardization",
        "best_method_label": "Batch-wise Standardization",
        "baseline": {
            "metrics": {"Random Forest": {"accuracy": 95.0, "precision": 95.0, "recall": 95.0, "f1": 95.0}},
            "confusion": {"Random Forest": [[5, 0], [0, 5]]},
            "selection": [{"model": "Random Forest", "baseline": 95.0, "avg_cross": 70.0, "change": -25.0, "worst": 70.0}],
        },
        "cross_batch": [{"batch": 2, "Random Forest": 70.0, "Random Forest_change": -25.0}],
        "drift": {
            "rows": [{"batch": 1, "mean_shift": 0.0, "var_shift": 0.0, "ks_pooled": 0.0, "drift_score": 0.0, "drift_score_batch_standardization": 0.0}],
            "sensor_mean": [[0.0, 0.0, 0.0, 0.0]],
            "sensor_std": [[1.0, 1.0, 1.0, 1.0]],
            "hist": {"sensor_1": {"2": {"edges": [0.0, 1.0], "ref": [100.0], "cur": [100.0]}}},
            "pca": {"before": {"explained": [0.5, 0.3], "points": []}, "after": {"explained": [0.5, 0.3], "points": []}},
            "vs_accuracy": [{"batch": 2, "drift": 0.4, "acc": 70.0}],
        },
        "compensation": {
            "methods": [],
            "before_after": [{"batch": 1, "acc_before": 95.0, "acc_after": 95.0, "improvement": 0.0, "f1_before": 95.0, "f1_after": 95.0}],
            "prf": {"before": {}, "after": {}},
            "per_gas": [],
            "confusion_before": [[4, 1], [1, 4]],
            "confusion_after": [[5, 0], [0, 5]],
            "all_models": {},
            "avg_before": 70.0,
            "avg_after": 85.0,
            "improvement": 15.0,
            "relative_error_reduction": 50.0,
        },
        "statistics": {
            "batch_level": {},
            "methods": [],
            "seeds": {},
            "mcnemar": {},
            "bootstrap": {},
            "drift_vs_accuracy": {"pearson_r": -0.9, "pearson_p": 0.01, "spearman_rho": -0.9, "spearman_p": 0.01},
        },
        "final_table": [],
    }

    runtime = AppRuntime(
        spec=spec,
        dataset=dataset,
        analysis=analysis,
        eda_summary=build_eda_summary(dataset, overview, spec),
        raw_pipeline=raw_pipe,
        compensated_pipeline=comp_pipe,
        rng=np.random.default_rng(123),
    )
    app = create_app(runtime=runtime, spec=spec)
    app.config["TESTING"] = True
    return app.test_client()


def test_dashboard_and_analytics_endpoints(test_client):
    assert test_client.get("/").status_code == 200
    for route in (
        "/api/overview",
        "/api/models",
        "/api/confusion/Random%20Forest",
        "/api/cross-batch",
        "/api/eda",
        "/api/drift",
        "/api/drift/distribution?sensor=sensor_1&batch=2",
        "/api/compensation",
        "/api/statistics",
        "/api/pipeline",
        "/api/sample?batch=2",
    ):
        resp = test_client.get(route)
        assert resp.status_code == 200, f"{route} returned {resp.status_code}"


def test_error_responses_and_prediction(test_client):
    assert test_client.get("/api/confusion/Unknown").status_code == 400
    assert test_client.get("/api/sample?batch=99").status_code == 400
    assert test_client.post("/api/predict", json={}).status_code == 400
    assert test_client.post("/api/predict", json={"sensors": [1.0, 2.0]}).status_code == 400

    valid = test_client.post("/api/predict", json={"sensors": [0.1, 0.2, 0.3, 0.4], "batch": 2})
    assert valid.status_code == 200
    body = valid.get_json()
    assert body["compensated"] is True
    assert body["prediction"] in ("Ethanol", "Ethylene")
    assert "uncompensated" in body

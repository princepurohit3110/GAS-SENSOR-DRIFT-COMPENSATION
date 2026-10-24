"""Classifier factory and unified label-encoded estimator wrapper."""

from __future__ import annotations

from typing import Any, Callable

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import SVC
from xgboost import XGBClassifier

from sensor_drift.config import DEFAULT_SPEC


def _build_random_forest(seed: int, _probability: bool) -> RandomForestClassifier:
    return RandomForestClassifier(n_estimators=300, random_state=seed, n_jobs=-1)


def _build_svm(seed: int, probability: bool) -> SVC:
    kwargs: dict[str, Any] = {
        "kernel": "rbf",
        "C": 10,
        "gamma": "scale",
        "random_state": seed,
    }
    if probability:
        kwargs["probability"] = True
    return SVC(**kwargs)


def _build_xgboost(seed: int, _probability: bool) -> XGBClassifier:
    return XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="multi:softprob",
        eval_metric="mlogloss",
        random_state=seed,
    )


_ESTIMATOR_REGISTRY: dict[str, Callable[[int, bool], Any]] = {
    "Random Forest": _build_random_forest,
    "SVM": _build_svm,
    "XGBoost": _build_xgboost,
}


class LabelEncodedClassifier:
    """Wraps heterogeneous scikit-learn/XGBoost classifiers with consistent 0-based encoding."""

    def __init__(
        self,
        model_name: str,
        seed: int = DEFAULT_SPEC.random_seed,
        enable_probabilities: bool = False,
    ) -> None:
        if model_name not in _ESTIMATOR_REGISTRY:
            raise ValueError(f"Unknown classifier {model_name!r}")
        self.model_name = model_name
        self.seed = seed
        self.enable_probabilities = enable_probabilities
        self.estimator = _ESTIMATOR_REGISTRY[model_name](seed, enable_probabilities)
        self._encoder: LabelEncoder | None = None

    @property
    def classes_(self) -> np.ndarray:
        if self._encoder is None:
            raise RuntimeError("Classifier has not been fitted yet")
        return self._encoder.classes_

    def fit(self, features: np.ndarray, labels: np.ndarray) -> "LabelEncodedClassifier":
        self._encoder = LabelEncoder().fit(labels)
        encoded = self._encoder.transform(labels)
        self.estimator.fit(features, encoded)
        return self

    def predict(self, features: np.ndarray) -> np.ndarray:
        if self._encoder is None:
            raise RuntimeError("Classifier has not been fitted yet")
        raw_preds = np.asarray(self.estimator.predict(features), dtype=int)
        return self._encoder.inverse_transform(raw_preds)

    def predict_proba(self, features: np.ndarray) -> np.ndarray | None:
        if self.model_name == "SVM" and not self.enable_probabilities:
            return None
        if hasattr(self.estimator, "predict_proba"):
            return np.asarray(self.estimator.predict_proba(features), dtype=np.float64)
        return None

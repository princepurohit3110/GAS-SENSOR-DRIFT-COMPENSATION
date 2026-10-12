"""Application configuration, domain constants, and filesystem paths."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class ExperimentSpec:
    """Immutable parameters governing dataset layout, models, and drift alignment."""

    sensor_count: int = 128
    reference_batch: int = 1
    batch_ids: tuple[int, ...] = tuple(range(1, 11))
    gas_catalog: dict[int, str] = field(
        default_factory=lambda: {
            1: "Ethanol",
            2: "Ethylene",
            3: "Ammonia",
            4: "Acetaldehyde",
            5: "Acetone",
            6: "Toluene",
        }
    )
    classifier_names: tuple[str, ...] = ("Random Forest", "SVM", "XGBoost")
    compensation_labels: dict[str, str] = field(
        default_factory=lambda: {
            "none": "No compensation (baseline)",
            "batch_standardization": "Batch-wise Standardization",
            "reference_mean": "Reference Mean Alignment",
            "reference_coral": "Reference CORAL Alignment",
        }
    )
    coral_regularization: float = 0.5
    random_seed: int = 42
    stability_seeds: tuple[int, ...] = (0, 1, 2, 3, 4)
    holdout_fraction: float = 0.2
    bootstrap_iterations: int = 1000
    pca_preview_batches: tuple[int, ...] = (1, 2, 5, 7, 10)
    pca_samples_per_batch: int = 100
    histogram_sensor_count: int = 4
    histogram_bins: int = 20

    @property
    def sensor_names(self) -> tuple[str, ...]:
        return tuple(f"sensor_{idx}" for idx in range(1, self.sensor_count + 1))

    @property
    def gas_ids(self) -> tuple[int, ...]:
        return tuple(sorted(self.gas_catalog))

    @property
    def target_batches(self) -> tuple[int, ...]:
        return tuple(b for b in self.batch_ids if b != self.reference_batch)


@dataclass(frozen=True)
class RuntimePaths:
    """Resolved filesystem locations for raw data, cache storage, and web assets."""

    root_dir: Path = PROJECT_ROOT
    raw_data_dir: Path = field(
        default_factory=lambda: Path(
            os.environ.get("SENSOR_DRIFT_DATA_DIR", PROJECT_ROOT / "data" / "raw")
        )
    )
    cache_file: Path = field(
        default_factory=lambda: Path(
            os.environ.get(
                "SENSOR_DRIFT_CACHE_FILE",
                PROJECT_ROOT / "storage" / "analysis_cache.json",
            )
        )
    )
    templates_dir: Path = PROJECT_ROOT / "templates"
    static_dir: Path = PROJECT_ROOT / "static"
    cache_schema_version: str = "drift-v2"


DEFAULT_SPEC = ExperimentSpec()
DEFAULT_PATHS = RuntimePaths()

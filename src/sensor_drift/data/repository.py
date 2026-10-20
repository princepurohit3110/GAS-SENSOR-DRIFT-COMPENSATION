"""UCI Gas Sensor Array Drift dataset repository and validation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from sensor_drift.config import DEFAULT_PATHS, DEFAULT_SPEC, ExperimentSpec, RuntimePaths


@dataclass(frozen=True)
class BatchDataset:
    """Immutable container holding sensor readings, gas class labels, and batch IDs."""

    features: np.ndarray
    labels: np.ndarray
    batches: np.ndarray

    @property
    def sample_count(self) -> int:
        return int(self.labels.shape[0])

    @property
    def feature_count(self) -> int:
        return int(self.features.shape[1])

    def slice_batch(self, batch_id: int) -> tuple[np.ndarray, np.ndarray]:
        mask = self.batches == batch_id
        return self.features[mask], self.labels[mask]

    def batch_mask(self, batch_id: int) -> np.ndarray:
        return self.batches == batch_id


def _parse_batch_file(file_path: Path, expected_features: int) -> tuple[np.ndarray, np.ndarray]:
    """Parse a single UCI SVMLight-style batch file into (features, labels)."""
    parsed_rows: list[list[float]] = []
    parsed_labels: list[int] = []

    with file_path.open("r", encoding="utf-8") as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            tokens = stripped.split()
            label_token = tokens[0].split(";", maxsplit=1)[0]
            parsed_labels.append(int(label_token))

            if len(tokens) - 1 != expected_features:
                raise ValueError(
                    f"{file_path.name}:{line_no} expected {expected_features} features, "
                    f"found {len(tokens) - 1}"
                )
            parsed_rows.append([float(tok.split(":", maxsplit=1)[1]) for tok in tokens[1:]])

    return np.asarray(parsed_rows, dtype=np.float64), np.asarray(parsed_labels, dtype=np.int64)


class DatasetRepository:
    """Loads and fingerprints raw batch files from disk."""

    def __init__(
        self,
        paths: RuntimePaths = DEFAULT_PATHS,
        spec: ExperimentSpec = DEFAULT_SPEC,
    ) -> None:
        self._paths = paths
        self._spec = spec

    def _batch_paths(self, batch_ids: Sequence[int] | None = None) -> list[tuple[int, Path]]:
        targets = batch_ids or self._spec.batch_ids
        resolved: list[tuple[int, Path]] = []
        for batch_id in targets:
            candidate = self._paths.raw_data_dir / f"batch{batch_id}.dat"
            if not candidate.exists():
                raise FileNotFoundError(
                    f"Missing dataset file {candidate}. Expected batch1.dat..batch10.dat "
                    f"under {self._paths.raw_data_dir}."
                )
            resolved.append((batch_id, candidate))
        return resolved

    def load(self) -> BatchDataset:
        """Read all configured batches into a unified BatchDataset."""
        feature_blocks: list[np.ndarray] = []
        label_blocks: list[np.ndarray] = []
        batch_blocks: list[np.ndarray] = []

        for batch_id, file_path in self._batch_paths():
            feats, labels = _parse_batch_file(file_path, self._spec.sensor_count)
            feature_blocks.append(feats)
            label_blocks.append(labels)
            batch_blocks.append(np.full(len(labels), batch_id, dtype=np.int64))

        return BatchDataset(
            features=np.vstack(feature_blocks),
            labels=np.concatenate(label_blocks),
            batches=np.concatenate(batch_blocks),
        )

    def fingerprint(self) -> dict[str, object]:
        """Return a deterministic signature of the raw data files for cache invalidation."""
        sizes = [path.stat().st_size for _, path in self._batch_paths()]
        return {
            "version": self._paths.cache_schema_version,
            "sizes": sizes,
        }

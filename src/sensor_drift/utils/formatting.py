"""Numeric rounding, percentage conversion, and JSON-safe serialization utilities."""

from __future__ import annotations

from typing import Any

import numpy as np


def round_scalar(value: float | int | None, decimals: int = 4) -> float | None:
    """Convert a scalar to a rounded float, returning None for missing or NaN inputs."""
    if value is None:
        return None
    numeric = float(value)
    if np.isnan(numeric):
        return None
    return round(numeric, decimals)


def to_percentage(proportion: float | int | None, decimals: int = 2) -> float | None:
    """Scale a [0, 1] proportion to a rounded percentage."""
    if proportion is None:
        return None
    numeric = float(proportion)
    if np.isnan(numeric):
        return None
    return round(numeric * 100.0, decimals)


def sanitize_record(
    record: dict[str, Any],
    percentage_fields: frozenset[str] = frozenset(),
    decimals: int = 6,
) -> dict[str, Any]:
    """Normalize NumPy scalars in a mapping into native JSON-serializable primitives."""
    normalized: dict[str, Any] = {}
    for key, val in record.items():
        if isinstance(val, (float, np.floating)):
            scaled = val * 100.0 if key in percentage_fields else val
            normalized[key] = round_scalar(scaled, decimals=decimals)
        elif isinstance(val, np.integer):
            normalized[key] = int(val)
        else:
            normalized[key] = val
    return normalized

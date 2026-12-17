"""General utilities for ZI-GMR-Lap experiments."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import yaml


def set_random_seed(seed: int) -> None:
    """Set the global NumPy random seed for reproducibility."""
    np.random.seed(seed)


def ensure_dir(path: str | Path) -> Path:
    """Create *path* (and parents) if it does not exist, then return it."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def load_yaml(path: str | Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def save_yaml(obj: dict[str, Any], path: str | Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(obj, f, sort_keys=False)


def save_json(obj: dict[str, Any], path: str | Path) -> None:
    def _default(x: Any) -> Any:
        if isinstance(x, (np.integer, np.floating)):
            return x.item()
        if isinstance(x, np.ndarray):
            return x.tolist()
        raise TypeError(f"Object of type {type(x)} is not JSON serializable")

    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=_default)


def chronological_split_indices(
    n: int, train_frac: float, val_frac: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return chronological train / validation / test index arrays.

    Parameters
    ----------
    n : int
        Total number of rows (assumed to be sorted by timestamp).
    train_frac, val_frac : float
        Fraction of rows for training and validation; the rest goes to test.
    """
    if not 0 < train_frac < 1 or not 0 < val_frac < 1 or train_frac + val_frac >= 1:
        raise ValueError("Invalid split fractions")
    train_end = int(round(n * train_frac))
    val_end = int(round(n * (train_frac + val_frac)))
    idx = np.arange(n)
    return idx[:train_end], idx[train_end:val_end], idx[val_end:]


def row_normalize_safe(arr: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Row-normalise a matrix, clamping the denominator to *eps*."""
    denom = arr.sum(axis=1, keepdims=True)
    denom = np.clip(denom, eps, None)
    return arr / denom

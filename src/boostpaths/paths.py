"""Exact prefix margins for a fitted binary CatBoost classifier."""

from dataclasses import dataclass

import numpy as np
from catboost import CatBoostClassifier, Pool


@dataclass(frozen=True)
class PredictionPath:
    """Rows are objects, columns are trees in training order (no bias column)."""

    leaf: np.ndarray
    increments: np.ndarray
    raw: np.ndarray
    bias: float


def extract_path(model: CatBoostClassifier, X) -> PredictionPath:
    """Read each leaf once. Per-object Pool baselines are outside this model."""
    if not isinstance(model, CatBoostClassifier) or not model.is_fitted():
        raise ValueError("A fitted binary CatBoostClassifier is required")
    if isinstance(X, Pool) and X.get_baseline().size:
        raise ValueError("Per-object Pool baselines are unsupported")
    counts = model.get_tree_leaf_counts().astype(np.int64)
    values = model.get_leaf_values()
    scale, bias = model.get_scale_and_bias()
    if len(model.classes_) != 2 or values.size != counts.sum() or np.ndim(bias):
        raise ValueError("Expected binary classification with scalar leaves")
    leaf = model.calc_leaf_indexes(X, thread_count=1)
    offsets = counts.cumsum() - counts
    selected = values[leaf + offsets]
    # CatBoost scales the sum and applies the bias once per prefix.
    raw = bias + scale * selected.cumsum(axis=1)
    return PredictionPath(leaf, scale * selected, raw, float(bias))

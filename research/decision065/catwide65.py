"""Calibrated single-CPU CatBoost prefixes for wide matrices, experiment 065."""

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from catboost import Pool
from threadpoolctl import threadpool_limits

_STUDY = str(Path(__file__).resolve().parents[1] / "auto064")
if _STUDY not in sys.path:
    sys.path.insert(0, _STUDY)

from cat64 import _constant, _margin, _oof, _train
from gate64 import _calibrate

from boostpaths.direction import _data, _integer, _matrix
from boostpaths.symmetric import _folds

STEPS = (24, 48, 96)


def configuration(p):
    """Fixed allocation. All columns remain eligible at every level."""
    return {
        "iterations": STEPS[-1],
        "depth": 3,
        "learning_rate": 0.13,
        "border_count": 16,
        "rsm": min(0.5, 96.0 / p),
    }


@dataclass
class CatWide:
    fitted: object
    n_features_in_: int
    weights: np.ndarray
    fit_count_: int
    fallback_: bool

    def decision_function(self, x):
        x = _matrix(x, self.n_features_in_)
        if self.fallback_:
            return np.full(len(x), self.weights[-1])
        query = Pool(x, thread_count=1)
        columns = np.column_stack([_margin(self.fitted, query, t) for t in STEPS])
        return columns @ self.weights[:-1] + self.weights[-1]


def fit(x, y, folds, seed):
    """Fit three cross-fitted prefix columns, their calibration and the refit."""
    x, y = _data(x, y, False)
    if not _integer(seed, 0) or len(y) < 9:
        raise ValueError("Invalid seed or sample size")
    p, seed = x.shape[1], int(seed)
    if min(y.sum(), len(y) - y.sum()) < 3:
        b = _constant(y)
        return CatWide(b, p, np.array([0.0, 0.0, 0.0, b]), 0, True)
    cv = _folds(x, y, seed, folds)
    if any(np.ptp(y[a]) == 0 for a, _ in cv):
        raise ValueError("Each training split must contain both classes")
    cfg = configuration(p)
    with threadpool_limits(limits=1):
        oof, count = _oof(x, y, cv, seed, cfg, STEPS)
        weights = _calibrate(oof.T, y)
        model = _train(x, y, seed + 24576, cfg)
    return CatWide(model, p, weights, count + int(not isinstance(model, float)), False)

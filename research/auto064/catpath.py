"""A three-prefix CatBoost competitor using the GateFull calibrator."""

from dataclasses import dataclass

import numpy as np
from cat64 import _margin, _oof, _train
from catboost import Pool
from gate64 import _calibrate

from boostpaths.direction import _data, _matrix
from boostpaths.symmetric import _folds

CFG = {"iterations": 192, "depth": 3, "learning_rate": 0.07, "border_count": 32}
STEPS = (48, 96, 192)


@dataclass
class CatPath:
    fitted: object
    n_features: int
    weights: np.ndarray

    def decision_function(self, x):
        query = Pool(_matrix(x, self.n_features), thread_count=1)
        columns = np.column_stack([_margin(self.fitted, query, t) for t in STEPS])
        return columns @ self.weights[:-1] + self.weights[-1]


def fit(x, y, folds, seed):
    x, y = _data(x, y, False)
    folds = _folds(x, y, seed, folds)
    oof, _ = _oof(x, y, folds, seed, CFG, STEPS)
    weights = _calibrate(oof.T, y)
    return CatPath(_train(x, y, seed + 24576, CFG), x.shape[1], weights)

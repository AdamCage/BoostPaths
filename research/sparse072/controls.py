"""072. Apply the same two-path stopping and weighting rule to each library."""
from dataclasses import dataclass

import numpy as np
from scipy.special import expit

from boostpaths.pathcontrast import path_weights
from research.hybrid071.baselines import MAX_ROUNDS, _configs, _train


@dataclass
class _Control:
    name: str
    models: tuple
    weights: np.ndarray

    def decision_function(self, X):
        result = np.zeros(len(X), dtype=np.float64)
        for weight, model in zip(self.weights, self.models, strict=True):
            if self.name == "catboost":
                raw = model.predict(X, prediction_type="RawFormulaVal", thread_count=1)
            elif self.name == "lightgbm":
                raw = model.predict(X, raw_score=True, num_threads=1)
            else:
                raw = model.inplace_predict(X, predict_type="margin")
            result += weight * np.asarray(raw, dtype=np.float64)
        return result

    def predict_proba(self, X):
        p = expit(self.decision_function(X))
        return np.column_stack((1 - p, p))


def fit_control(name, X, y, train_idx, val_idx, seed):
    """Tune on a common partition of the outer training rows and refit both paths."""
    X, y = np.asarray(X), np.asarray(y)
    train_idx, val_idx = np.asarray(train_idx), np.asarray(val_idx)
    if X.ndim != 2 or y.shape != (len(X),) or not np.isfinite(X).all():
        raise ValueError("Expected finite 2D numeric X and one label per row")
    indices = train_idx, val_idx
    valid_indices = all(i.ndim == 1 and i.dtype.kind in "iu" and i.size for i in indices)
    if not valid_indices or not np.array_equal(np.sort(np.concatenate(indices)), np.arange(len(y))):
        raise ValueError("Inner split must be a disjoint partition of the training rows")
    if not np.isin(y, [0, 1]).all() or np.unique(y[train_idx]).size != 2:
        raise ValueError("Expected 0/1 labels and both classes in inner training")

    configs = _configs(name, len(train_idx), int(seed))
    inner = X[train_idx], y[train_idx]
    valid = X[val_idx], y[val_idx]
    curves = []
    for params in configs:
        model, curve = _train(name, params, *inner, MAX_ROUNDS, valid)
        del model
        if not np.isfinite(curve).all():
            raise FloatingPointError(f"Nonfinite {name} validation loss")
        curves.append(np.asarray(curve, dtype=np.float64))
    del inner, valid

    rounds, weights = path_weights(curves, len(val_idx))
    models = tuple(
        _train(name, params, X, y, int(n))[0]
        for params, n in zip(configs, rounds, strict=True)
    )
    details = dict(
        rounds=rounds.tolist(), weights=weights.tolist(),
        min_loss=[float(c.min()) for c in curves],
        best_rounds=[int(c.argmin()) + 1 for c in curves],
        evaluated=[len(c) for c in curves],
    )
    return _Control(name, models, weights), details

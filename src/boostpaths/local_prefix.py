"""Post-fit local damping. Four plain fits, no experimental comparison arms."""
import numpy as np
from scipy.special import softmax

from .local_phase import GRID, _path, _pilot, _post, _rule


class LocalPrefixBoost:
    """Assign a prefix to each new row using out-of-fold trajectories.

    k=1 means regression. Otherwise supply labels in 0..k-1. shrink=0 selects
    the hard prefix. shrink=0.15 retains 15 percent of subsequent updates.
    Predicting a new row requires the whole pilot, even when its prefix is short.
    This research estimator assumes independent rows and finite numeric features.
    """

    def __init__(self, k, *, seed=0, shrink=.15, prior=24.):
        self.k = k
        self.seed = seed
        self.shrink = shrink
        self.prior = prior

    def fit(self, x, y):
        """Learn an OOF risk rule, then fit a single ordinary ensemble on all rows."""
        x = np.asarray(x, dtype=np.float32)
        y = np.asarray(y, dtype=float)
        if x.ndim != 2 or not x.shape[1] or len(x) < 18 or y.shape != (len(x),):
            raise ValueError("Expected 2D x and 1D y with at least 18 rows")
        if not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError("Training data must be finite")
        if not isinstance(self.k, (int, np.integer)) or self.k < 1:
            raise ValueError("k=1 for regression or integer number of classes")
        if not isinstance(self.seed, (int, np.integer)) or not 0 <= self.seed <= 2**32-32000000:
            raise ValueError("Invalid seed")
        if not 0 <= self.shrink <= 1 or not 0 < self.prior < np.inf:
            raise ValueError("Expected shrink in [0,1] and positive finite prior")
        k, seed = int(self.k), int(self.seed)
        if k > 1:
            if np.any((y < 0) | (y >= k) | (y != np.floor(y))):
                raise ValueError("Class labels must be integers in [0,k)")
            y = y.astype(int)
            self.classes_ = np.arange(k)
        self.n_features_in_ = x.shape[1]
        self.initial_ = 0. if k > 1 else float(y.mean())
        self.gain_ = float(self.shrink)
        self.grid_ = GRID.copy()
        self.rule_ = _rule(x, y, k, seed, self.prior)
        self.global_transition_ = self.rule_.global_time
        trees = []
        _pilot(x, y, x[:0], k, seed, observer=lambda _, tree: trees.append(tree))
        self.trees_ = trees
        return self

    def _batches(self, x):
        if not hasattr(self, "trees_"):
            raise ValueError("Fit the estimator first")
        x = np.asarray(x, dtype=np.float32)
        if x.ndim != 2 or x.shape[1] != self.n_features_in_ or not len(x) or not np.isfinite(x).all():
            raise ValueError("Invalid query matrix")
        for start in range(0, len(x), 512):
            z = _path(x[start:start+512], self.trees_, self.k, self.initial_)
            yield z, self.rule_.curve(z)

    def risk_curve(self, x):
        """Estimated loss relative to round zero on grid_, one row per query."""
        return np.concatenate([curve for _, curve in self._batches(x)])

    def transition(self, x):
        """Return the last full-strength tree index, from 0 to 65, for each row."""
        curves = self.risk_curve(x)
        return self.grid_[curves.argmin(axis=1)]

    def path(self, x):
        """Postprocessed score path, shape (66, number of rows, k)."""
        return np.concatenate([
            _post(z, self.grid_[curve.argmin(axis=1)], self.gain_)
            for z, curve in self._batches(x)
        ], axis=1)

    def predict_with_transition(self, x):
        """Return (regression estimates or class probabilities, chosen rounds)."""
        scores, times = [], []
        for z, curve in self._batches(x):
            tau = self.grid_[curve.argmin(axis=1)]
            prefix = z[tau, np.arange(len(tau))]
            scores.append(prefix+self.gain_*(z[-1]-prefix))
            times.append(tau)
        score = np.concatenate(scores)
        predictions = score[:, 0] if self.k == 1 else softmax(score, axis=1)
        return predictions, np.concatenate(times)

    def predict_proba(self, x):
        if self.k == 1:
            raise ValueError("Regression has no class probabilities")
        return self.predict_with_transition(x)[0]

    def predict(self, x):
        p, _ = self.predict_with_transition(x)
        return p if self.k == 1 else p.argmax(axis=1)

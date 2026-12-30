"""ForkTableBoost with a broader range of table sizes on a fixed six-path budget."""
from numbers import Integral

import numpy as np
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_is_fitted, validate_data

from .compact_six import CompactBoostSix
from .contrast_kernel import bin_columns
from .fork_table import ForkTableBoost, PATHS, _path, coordinates
from .partition_table import _encode
from .pathcontrast import path_weights
from .stable_duo import entropy_weights


def settings(profile):
    """Keep paths 0, 1, 5 and their seeds intact. Vary only the middle three."""
    if profile not in ("original", "rate", "ladder", "local"):
        raise ValueError("Invalid profile")
    paths = list(PATHS)
    if profile != "original":
        for j, (shape, lr) in enumerate((((2, 2), .10), ((4, 4), .08), ((4, 4, 2), .07)), 2):
            radices, ridge, _, penalty, pooled, nominal, joint = paths[j]
            if profile != "rate":
                radices = shape
            if profile == "local":
                pooled = False
            paths[j] = (radices, ridge, lr, penalty, pooled, nominal, joint)
    return tuple(paths)


class LadderForkBoost(ForkTableBoost):
    """Six mixed-capacity logistic paths with up to two proposals per level.

    The default ladder includes 4, 16 and 32-slot tables alongside three
    larger paths. Pass profile='original' to recover ForkTableBoost at the
    same horizon, or profile='rate' to change only the learning rates.
    """

    def __init__(self, *, n_estimators=768, random_state=0, profile="ladder"):
        super().__init__(n_estimators=n_estimators, random_state=random_state)
        self.profile = profile

    def fit(self, X, y, *, validation_indices=None):
        for name in ("n_estimators", "random_state"):
            v = getattr(self, name)
            if isinstance(v, bool) or not isinstance(v, Integral) or v < int(name == "n_estimators"):
                raise ValueError("Invalid "+name)
        paths = settings(self.profile)
        x, y = validate_data(self, X, y, dtype=np.float64, order="C", ensure_min_samples=6)
        check_classification_targets(y)
        classes, y = np.unique(y, return_inverse=True)
        if len(classes) != 2:
            raise ValueError("Expected binary labels")
        tr, va = CompactBoostSix(random_state=self.random_state)._split(y, validation_indices)
        grid, cuts = bin_columns(x[tr], self.max_bins)
        sizes = np.array([len(c)+1 for c in cuts])
        coords = coordinates(sizes)
        valid = _encode(x[va], cuts), y[va]
        curves = [_path(grid, sizes, coords, y[tr], self.random_state+i, self.n_estimators,
                        params, self, valid)[2] for i, params in enumerate(paths)]
        del valid
        rounds, _ = path_weights(curves, len(va))
        losses = np.array([v[n-1] for v, n in zip(curves, rounds, strict=True)])
        weights = entropy_weights(losses, self.slack)
        grid, cuts = bin_columns(x, self.max_bins)
        sizes = np.array([len(c)+1 for c in cuts])
        coords = coordinates(sizes)
        estimators = []
        for i, length in enumerate(rounds):
            bias, trees, _ = _path(grid, sizes, coords, y, self.random_state+i, int(length), paths[i], self)
            estimators.append((bias, cuts, sizes, trees))
        self.classes_, self.center_ = classes, x.mean(axis=0)
        self.rounds_, self.weights_, self.validation_curves_ = rounds, weights, curves
        self.validation_loss_, self.estimators_ = losses, estimators
        return self

    def predict(self, X):
        check_is_fitted(self, "estimators_")
        return super().predict(X)

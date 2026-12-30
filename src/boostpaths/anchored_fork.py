"""Fit pooled one-column routes on full histograms, alongside stochastic interaction paths."""
from numbers import Integral

import numpy as np
from scipy.special import expit
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import validate_data

from .compact_six import CompactBoostSix
from .contrast_kernel import bin_columns
from .fork_table import coordinates, make_table, _path
from .ladder_fork import LadderForkBoost, settings
from .partition_table import _encode
from .pathcontrast import path_weights
from .stable_duo import entropy_weights


def _pooled(grid, sizes, coords, y, seed, n, params, options, valid=None):
    """Use all rows and columns up to fixed memory limits on axis paths."""
    if params[-1] or not params[-3]:
        raise ValueError("Expected pooled univariate path")
    f0 = float(np.log((y.sum()+.5)/((1.-y).sum()+.5)))
    f = np.full(len(y), f0)
    if valid is not None:
        z, target = valid
        vf = np.full(len(target), f0)
    active = np.flatnonzero(sizes > 1)
    rng = np.random.default_rng(seed)
    all_rows = np.arange(len(y))
    best, trees, losses = 0, [], []
    for t in range(n):
        p = expit(f)
        g, h = y-p, np.maximum(p*(1.-p), 1e-6)
        cols = active if len(active) <= 24 else rng.choice(active, 24, replace=False)
        rows = all_rows if len(y) <= 131072 else rng.choice(len(y), 131072, replace=False)
        table, ids = make_table(grid, sizes, coords, g, h, cols, rows, [seed, t, 165],
                                params, "axis", options.switch, options.max_fields)
        f += table.values[ids]
        if valid is not None:
            vf += table.predict(z, sizes)
            losses.append(np.mean(np.logaddexp(0., vf)-target*vf))
            if losses[-1] < losses[best]:
                best = t
            if t-best >= options.patience:
                break
        else:
            trees.append(table)
    return f0, trees, np.asarray(losses)


class AnchoredForkBoost(LadderForkBoost):
    """LadderForkBoost with three pooled paths using up to 131072 rows and 24 fields.

    Full pooled paths are deterministic conditional on the validation split
    when both limits hold. The three joint paths retain random pilots.
    """

    def __init__(self, *, n_estimators=768, random_state=0):
        super().__init__(n_estimators=n_estimators, random_state=random_state, profile="ladder")

    def fit(self, X, y, *, validation_indices=None):
        for name in ("n_estimators", "random_state"):
            v = getattr(self, name)
            if isinstance(v, bool) or not isinstance(v, Integral) or v < int(name == "n_estimators"):
                raise ValueError("Invalid "+name)
        x, y = validate_data(self, X, y, dtype=np.float64, order="C", ensure_min_samples=6)
        check_classification_targets(y)
        classes, y = np.unique(y, return_inverse=True)
        if len(classes) != 2:
            raise ValueError("Expected binary labels")
        tr, va = CompactBoostSix(random_state=self.random_state)._split(y, validation_indices)
        paths = settings("ladder")

        def train(rows, lengths, tune):
            grid, cuts = bin_columns(x[rows], self.max_bins)
            sizes = np.array([len(c)+1 for c in cuts])
            coords = coordinates(sizes)
            valid = (_encode(x[va], cuts), y[va]) if tune else None
            result = []
            for i, (params, length) in enumerate(zip(paths, lengths, strict=True)):
                path = _path if params[-1] else _pooled
                bias, trees, curve = path(grid, sizes, coords, y[rows], self.random_state+i, int(length),
                                          params, self, valid)
                result.append(curve if tune else (bias, cuts, sizes, trees))
            return result

        curves = train(tr, [self.n_estimators]*6, True)
        rounds, _ = path_weights(curves, len(va))
        losses = np.array([v[n-1] for v, n in zip(curves, rounds, strict=True)])
        self.estimators_ = train(slice(None), rounds, False)
        self.classes_, self.center_ = classes, x.mean(axis=0)
        self.rounds_, self.weights_, self.validation_curves_ = rounds, entropy_weights(losses, self.slack), curves
        self.validation_loss_ = losses
        return self

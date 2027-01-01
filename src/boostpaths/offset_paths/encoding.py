"""Out-of-fold evidence for scalar categorical fields in a numeric matrix."""

from numbers import Integral

import numpy as np


def _matrix(X, width=None):
    a = np.asarray(X)
    if (a.ndim != 2 or not a.shape[0] or not a.shape[1] or a.dtype.kind not in "biuf"
            or (width is not None and a.shape[1] != width) or not np.isfinite(a).all()):
        raise ValueError("Expected a finite nonempty numeric matrix of compatible width")
    x = np.asarray(a, dtype=np.float64, order="C")
    if a.dtype.kind in "iu" and not np.array_equal(x.astype(a.dtype), a):
        raise ValueError("Input IDs must be exactly representable in float64")
    return x


def _columns(x, groups, cats):
    groups, cats = np.asarray(groups), np.asarray(cats)
    if (groups.shape != (x.shape[1],) or groups.dtype.kind not in "iu"
            or not np.array_equal(np.unique(groups), np.arange(len(np.unique(groups))))):
        raise ValueError("Expected contiguous zero-based field IDs, one per input column")
    if (cats.ndim != 1 or (cats.size and cats.dtype.kind not in "iu")
            or len(cats) != len(np.unique(cats)) or not np.isin(cats, groups).all()):
        raise ValueError("Expected distinct categorical IDs from the input field map")
    columns = {}
    for field in sorted(cats.tolist()):
        indexes = np.flatnonzero(groups == field)
        if len(indexes) == 1 and len(np.unique(x[:, indexes[0]])) >= 3:
            columns[field] = int(indexes[0])
    return groups.astype(np.int64), columns


def _evidence(ids, y, size):
    """Rows passed here alone determine both the prior and the category counts."""
    n = np.bincount(ids, minlength=size)
    s = np.bincount(ids, weights=y, minlength=size)
    p = (y.sum() + 0.5) / (len(y) + 1)
    odds = (s + 10 * p) / (n - s + 10 * (1 - p))
    offset = np.log(odds) - np.log(p / (1 - p))
    offset[n == 0] = 0.0
    return np.column_stack((offset, np.log1p(n)))


class FieldEncoder:
    """Append log-odds offsets and log counts without splitting duplicate rows.

    The first columns always reproduce the original matrix. Each categorical
    field represented by one column with at least three training levels adds
    two adjacent columns, in ascending field order. Both inherit its group.
    Use fit_transform on training rows and transform on validation/test rows.
    """

    def __init__(self, n_folds=5, random_state=256011):
        self.n_folds = n_folds
        self.random_state = random_state

    def fit_transform(self, X, y, groups, cats):
        for value, minimum in ((self.n_folds, 2), (self.random_state, 0)):
            if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
                raise ValueError("Expected at least two folds and a nonnegative integer seed")
        x = _matrix(X)
        y = np.asarray(y)
        if y.shape != (len(x),) or y.dtype.kind not in "biuf" or not np.isin(y, [0, 1]).all():
            raise ValueError("Expected one binary label (0 or 1) per row")
        y = y.astype(np.float64)
        groups, columns = _columns(x, groups, cats)

        # Sorted unique profiles make fold assignment independent of row order
        # and of labels. Profile counts differ by at most one between folds.
        unique, inverse = np.unique(x, axis=0, return_inverse=True)
        rng = np.random.default_rng(self.random_state)
        assignment = np.empty(len(unique), dtype=np.int64)
        k = min(int(self.n_folds), len(unique))
        assignment[rng.permutation(len(unique))] = np.arange(len(unique)) % k
        folds = assignment[inverse.reshape(-1)]

        n, width = x.shape
        encoded = np.empty((n, width + 2 * len(columns)))
        encoded[:, :width] = x
        maps = []
        for i, col in enumerate(columns.values()):
            keys, ids = np.unique(x[:, col], return_inverse=True)
            maps.append((col, keys, _evidence(ids, y, len(keys))))
            start = width + 2 * i
            for fold in range(k):
                held = folds == fold
                table = _evidence(ids[~held], y[~held], len(keys))
                encoded[held, start:start + 2] = table[ids[held]]

        self.n_features_in_ = width
        self.fields_ = list(columns)
        self.groups_ = np.concatenate((groups, np.repeat(self.fields_, 2))).astype(np.int64)
        self.fold_ids_ = folds
        self._maps = maps
        return encoded

    def transform(self, X):
        """Use full-training evidence, returning two zeros for an unseen key."""
        if not hasattr(self, "_maps"):
            raise ValueError("Call fit_transform before transform")
        x = _matrix(X, self.n_features_in_)
        encoded = np.zeros((len(x), len(self.groups_)))
        encoded[:, :self.n_features_in_] = x
        for i, (col, keys, table) in enumerate(self._maps):
            ids = np.minimum(np.searchsorted(keys, x[:, col]), len(keys) - 1)
            known = keys[ids] == x[:, col]
            start = self.n_features_in_ + 2 * i
            encoded[known, start:start + 2] = table[ids[known]]
        return encoded

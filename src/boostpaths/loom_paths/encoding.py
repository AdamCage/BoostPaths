"""Support of a categorical pair outside an entire duplicate profile."""
from itertools import combinations
from math import isqrt
from numbers import Integral

import numpy as np

from ..offset_paths.encoding import _columns, _matrix, _evidence


def _lookup(keys, values):
    """Map new values to count-table addresses. The sentinel lives at len(keys)."""
    j = np.minimum(np.searchsorted(keys, values), len(keys)-1)
    return np.where(keys[j] == values, j, len(keys))


def _pair(first, second, width):
    return first * (width + 1) + second


def _support(joint, left, right, total):
    # Log support, and a smoothed pointwise comparison with independent counts.
    # An unobserved constituent carries no evidence of association.
    support = np.log1p(joint)
    expected = left.astype(float)*right/np.maximum(1, total)
    return np.column_stack((support, support-np.log1p(expected)))


def _estimate(ids, y, folds):
    size = int(ids.max())+1
    cross = np.empty(len(y))
    for k in range(int(folds.max())+1):
        test = folds == k
        cross[test] = _evidence(ids[~test], y[~test], size)[ids[test], 0]
    return cross, np.r_[_evidence(ids, y, size)[:, 0], 0.]


class SupportEncoder:
    """Add frequency contrasts and optional pair target statistics.

    Scalar categorical fields with 3..min(64,floor(sqrt(n))) keys use indicator
    columns. Larger fields use out-of-fold log odds and a profile-excluded
    count. Pair screening only inspects training features. The two source
    fields of each generated column remain explicit in parents_.
    """
    def __init__(self, max_pairs=18, pair_targets=False, random_state=257011):
        self.max_pairs = max_pairs
        self.pair_targets = pair_targets
        self.random_state = random_state

    def fit_transform(self, X, y, groups, cats):
        for value in (self.max_pairs, self.random_state):
            if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
                raise ValueError("Expected nonnegative integers for max_pairs and random_state")
        if not isinstance(self.pair_targets, bool):
            raise ValueError("Expected a boolean pair_targets flag")
        x = _matrix(X)
        n, width = x.shape
        y = np.asarray(y)
        if y.shape != (n,) or y.dtype.kind not in "biuf" or not np.isin(y, [0, 1]).all():
            raise ValueError("Expected 0/1 labels")
        groups, anchors = _columns(x, groups, cats)
        cats = sorted(cats)
        columns = {f: int(c[0]) for f in cats if len(c := np.flatnonzero(groups == f)) == 1}
        # A profile is a row of the complete original input, independent of labels.
        unique, first, inv, multiplicity = np.unique(x, axis=0, return_index=True,
                                                     return_inverse=True, return_counts=True)
        inv = inv.reshape(-1)
        drop = multiplicity[inv]
        permutation = np.random.default_rng(self.random_state).permutation(len(unique))
        fold = np.empty_like(permutation)
        fold[permutation] = np.arange(len(unique)) % 5
        self.fold_ids_ = fold[inv]
        self.n_features_in_, self.n_ = width, n
        self.tables_, self.singles_, self.pairs_ = {}, {}, {}
        blocks = [x]
        parents = [(int(g), int(g)) for g in groups]
        ids = {}
        threshold = min(64, isqrt(n))
        for f, column in columns.items():
            keys, ix, counts = np.unique(x[:, column], return_inverse=True, return_counts=True)
            ids[f] = ix
            self.tables_[f] = column, keys, np.r_[counts, 0]
            if f not in anchors:
                continue
            if len(keys) <= threshold:
                self.singles_[f] = None
                block = (x[:, column, None] == keys).astype(float)
            else:
                logits, self.singles_[f] = _estimate(ix, y, self.fold_ids_)
                block = np.column_stack((logits, np.log1p(counts[ix]-drop)))
            blocks.append(block)
            parents.extend([(int(f), int(f))]*block.shape[1])

        candidates = []
        if self.max_pairs:
            for a, b in combinations(columns, 2):
                if a not in anchors and b not in anchors:
                    continue
                # Rank by the number of cells supported by at least two distinct
                # input profiles, breaking ties in field order. No labels enter.
                joint = _pair(ids[a], ids[b], len(self.tables_[b][1]))
                _, counts = np.unique(joint[first], return_counts=True)
                repeated = int((counts >= 2).sum())
                if len(counts) > max(len(self.tables_[a][1]), len(self.tables_[b][1]), threshold) and repeated:
                    candidates.append((-repeated, a, b))
        self.offset_ = len(parents)
        for neg, a, b in sorted(candidates)[:self.max_pairs]:
            joint = _pair(ids[a], ids[b], len(self.tables_[b][1]))
            keys, ix, counts = np.unique(joint, return_inverse=True, return_counts=True)
            block = _support(counts[ix]-drop, self.tables_[a][2][ids[a]]-drop,
                             self.tables_[b][2][ids[b]]-drop, n-drop)
            target = None
            if self.pair_targets:
                logits, target = _estimate(ix, y, self.fold_ids_)
                block = np.column_stack((block, logits))
            self.pairs_[a, b] = keys, np.r_[counts, 0], target, -neg
            blocks.append(block)
            parents.extend([(int(a), int(b))]*block.shape[1])
        self.parents_ = np.asarray(parents, dtype=np.int64)
        return np.ascontiguousarray(np.column_stack(blocks))

    def _index(self, x):
        return {f: _lookup(keys, x[:, j]) for f, (j, keys, _) in self.tables_.items()}

    def _cross(self, left, right):
        blocks = []
        for (a, b), (keys, counts, target, _) in self.pairs_.items():
            idx = _lookup(keys, _pair(left[a], right[b], len(self.tables_[b][1])))
            block = _support(counts[idx], self.tables_[a][2][left[a]],
                             self.tables_[b][2][right[b]], self.n_)
            blocks.append(block)
            if target is not None:
                blocks.append(target[idx])
        return np.column_stack(blocks)

    def transform(self, X):
        if not hasattr(self, "parents_"):
            raise ValueError("Call fit_transform before transform")
        x = _matrix(X, self.n_features_in_)
        ids = self._index(x)
        blocks = [x]
        for f, table in self.singles_.items():
            j, keys, counts = self.tables_[f]
            if table is None:
                blocks.append(x[:, j, None] == keys)
            else:
                blocks.extend((table[ids[f]], np.log1p(counts[ids[f]])))
        if self.pairs_:
            blocks.append(self._cross(ids, ids))
        return np.ascontiguousarray(np.column_stack(blocks))

    def mixed(self, X, reference):
        """Return pair columns only, for both off-diagonals of the coalition game."""
        x = _matrix(X, self.n_features_in_)
        r = _matrix(np.asarray(reference)[None], self.n_features_in_)
        if not self.pairs_:
            return np.empty((len(x), 0)), np.empty((len(x), 0))
        a, b = self._index(x), self._index(r)
        return self._cross(b, a), self._cross(a, b)

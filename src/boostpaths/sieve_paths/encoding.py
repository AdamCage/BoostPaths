"""Nested group cross-fitting of a logit offset and marginal evidence columns."""
from math import isqrt, log
from numbers import Integral, Real

import numpy as np

from ..loom_paths.encoding import _lookup
from ..offset_paths.encoding import _columns, _matrix, _evidence
from .gate import calibrate, evaluate, pilot, screen


def _clusters(x, entities):
    _, first, ids = np.unique(x, axis=0, return_index=True, return_inverse=True)
    ids = ids.reshape(-1)
    if entities is None:
        return ids
    g = np.asarray(entities)
    if g.shape != (len(x),) or g.dtype.kind not in "iu":
        raise ValueError("Expected one integer entity label per row")
    if np.any(g != g[first[ids]]):
        raise ValueError("Entity assignments split a duplicate input profile")
    return np.unique(g, return_inverse=True)[1].reshape(-1)


class SieveEncoder:
    """Column dictionary uses features only. Every fitted quantity excludes its outer fold."""

    def __init__(self, mode="sieve", max_pairs=18, alpha=.1, random_state=257011):
        self.mode = mode
        self.max_pairs = max_pairs
        self.alpha = alpha
        self.random_state = random_state

    def fit_transform(self, X, y, groups, cats, entities=None):
        if self.mode not in ("main", "loose", "sieve"):
            raise ValueError("Unknown offset policy")
        if not isinstance(self.alpha, Real) or not 0 < self.alpha < 1:
            raise ValueError("Expected 0 < alpha < 1")
        for v in (self.max_pairs, self.random_state):
            if isinstance(v, bool) or not isinstance(v, Integral) or v < 0:
                raise ValueError("Expected nonnegative integers for max_pairs and random_state")
        x = _matrix(X)
        y = np.asarray(y)
        if y.shape != (len(x),) or y.dtype.kind not in "biuf" or not np.isin(y, [0, 1]).all():
            raise ValueError("Expected a binary label per row")
        groups, anchors = _columns(x, groups, cats)
        y = y.astype(float)
        g = _clusters(x, entities)
        n = len(x)
        n_units = int(g.max())+1
        if n_units < 2:
            raise ValueError("At least two independent groups are required")
        outer = min(n_units, 5)
        assignment = np.empty(n_units, dtype=np.int64)
        assignment[np.random.default_rng(self.random_state).permutation(n_units)] = np.arange(n_units) % outer
        fold = assignment[g]
        self.fold_ids_, self.width_, self.groups_ = fold, x.shape[1], groups
        columns = {int(f): int(col[0]) for f in sorted(cats)
                   if len(col := np.flatnonzero(groups == f)) == 1}
        keys, ids = {}, {}
        for f, column in columns.items():
            keys[f], ids[f] = np.unique(x[:, column], return_inverse=True)
        sizes = {f: len(v) for f, v in keys.items()}
        fields = tuple(anchors)
        pairs = screen(ids, sizes, g, self.max_pairs if self.mode != "main" else 0)
        self.columns_, self.keys_, self.fields_ = columns, keys, fields
        self.pairs_ = {key: v[0] for key, v in pairs.items()}
        self.threshold_ = min(64, isqrt(n))
        parents, blocks, high = groups.tolist(), [x], {}
        for f in fields:
            if sizes[f] <= self.threshold_:
                block = (x[:, columns[f], None] == keys[f]).astype(float)
            else:
                block = np.empty((n, 2))
                high[f] = block
            blocks.append(block)
            parents.extend([f]*block.shape[1])
        self.mapping_ = np.asarray(parents, dtype=np.int64)
        start = np.zeros(n)
        self.checks_ = []
        self.evidence_ = {}
        self.tables_, self.adjustments_, self.bias_ = {}, {}, 0.
        if fields:
            for k in range(outer+1):
                rows = np.flatnonzero(fold != k)
                seed = [int(self.random_state), k, 259]
                beta, diagnostics = calibrate(ids, sizes, fields, pairs, g, y, rows, seed,
                                              self.alpha, self.mode)
                self.checks_.append(diagnostics)
                fitted = pilot(ids, sizes, fields, pairs, g, y, rows)
                if k < outer:
                    held = np.flatnonzero(fold == k)
                    base, directions = evaluate(fitted, ids, pairs, held)
                    start[held] = base+directions @ beta
                else:
                    self.bias_, self.tables_, matrices = fitted
                    self.adjustments_ = {pair: matrix @ beta[2*i:2*i+2]
                                         for i, (pair, matrix) in enumerate(matrices.items())
                                         if beta[2*i:2*i+2].any()}
                for f, block in high.items():
                    lookup = _evidence(ids[f][rows], y[rows], sizes[f]+1)
                    if k < outer:
                        block[held] = lookup[ids[f][held]]
                    else:
                        self.evidence_[f] = lookup
        else:
            self.bias_ = log(y.sum()/(n-y.sum())) if 0 < y.sum() < n else 0.
            start.fill(self.bias_)
        return np.ascontiguousarray(np.column_stack(blocks)), start

    def _index(self, x):
        return {f: _lookup(self.keys_[f], x[:, column]) for f, column in self.columns_.items()}

    def _cell(self, pair, a, b):
        return self.adjustments_[pair][_lookup(self.pairs_[pair], a*(len(self.keys_[pair[1]])+1)+b)]

    def transform(self, X):
        if not hasattr(self, "columns_"):
            raise ValueError("Fit the encoder first")
        x = _matrix(X, self.width_)
        ids = self._index(x)
        blocks = [x]
        base = np.full(len(x), self.bias_)
        for f in self.fields_:
            base += self.tables_[f][ids[f]]
            if f in self.evidence_:
                blocks.append(self.evidence_[f][ids[f]])
            else:
                blocks.append(x[:, self.columns_[f], None] == self.keys_[f])
        for a, b in self.adjustments_:
            base += self._cell((a, b), ids[a], ids[b])
        return np.ascontiguousarray(np.column_stack(blocks)), base

    def explain(self, X, reference):
        """Exact two-player Shapley decomposition for each overlapping pair."""
        x = _matrix(X, self.width_)
        ids = self._index(x)
        r = self._index(_matrix(np.asarray(reference)[None], self.width_))
        phi = np.zeros((len(x), int(self.groups_.max())+1))
        for f in self.fields_:
            phi[:, f] += self.tables_[f][ids[f]]-self.tables_[f][r[f]]
        for a, b in self.adjustments_:
            key = (a, b)
            delta = self._cell(key, ids[a], ids[b])-self._cell(key, r[a], r[b])
            cross = self._cell(key, ids[a], r[b])-self._cell(key, r[a], ids[b])
            phi[:, a] += (delta+cross)/2.
            phi[:, b] += (delta-cross)/2.
        return phi

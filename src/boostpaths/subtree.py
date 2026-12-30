"""Boost logistic decision tables with local or hierarchical uncertainty over splits."""
from numbers import Integral, Real

import numpy as np
from scipy.special import expit
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import validate_data

from . import fork_kernel as kernel
from .compact_six import CompactBoostSix
from .contrast_kernel import bin_columns
from .fork_table import ARITY, ForkTable, coordinates, dictionary
from .ladder_fork import LadderForkBoost, settings
from .partition_table import _encode
from .pathcontrast import path_weights
from .stable_duo import entropy_weights
from .subtree_kernel import integrate


def _tree(grid, sizes, coords, g, h, cols, rows, key, params, model):
    fanout, ridge, rate, penalty, pooled, nominal, joint = params
    geom = "surface" if joint else "axis"
    tests, masks, dims = dictionary(cols, sizes, key, geom)
    if len(tests):
        proposals = kernel.features(grid, coords, rows, tests)
        nodes, routes, radices = kernel.grow(
            proposals, dims, tests, masks, 5, g[rows], h[rows], np.asarray(fanout, dtype=np.int64),
            ridge, penalty, pooled, nominal, True, .5*penalty*np.log1p(len(tests)))
    else:
        nodes = np.empty((0, 5), np.int32)
        routes = np.empty((0, 31), np.uint8)
        radices = np.empty(0, np.int64)
    ids = kernel.leaves(grid, coords, nodes, routes, radices)
    if model.pruning == "none":
        values = kernel.refit(ids, radices, g, h, ridge, rate)
        stats = np.zeros(4)
    else:
        step, retain, active, z = integrate(ids, radices, g, h, ridge, model.power, model.prior,
                                            model.pruning == "nested")
        values = rate*np.clip(step, -4., 4.)
        q = retain[active]
        stats = np.array([len(q), q.sum(), (q < .5).sum(), z])
    fields = np.array(sorted({int(v) for node in nodes for v in node[1:1+ARITY[node[0]]]}), np.int64)
    return ForkTable(nodes, routes, radices, values, fields, coords), ids, stats


def _path(grid, sizes, coords, y, seed, length, params, model, valid=None):
    f0 = float(np.log((y.sum()+.5)/((1.-y).sum()+.5)))
    f = np.full(len(y), f0)
    if valid is not None:
        z, target = valid
        vf = np.full(len(target), f0)
    active = np.flatnonzero(sizes > 1)
    width = min(24, max(min(6, len(active)), int(np.ceil(.85*len(active)))))
    rng = np.random.default_rng(seed)
    size = min(model.sample, int(np.ceil(.9*len(y))))
    best, trees, losses = 0, [], []
    stats = np.zeros(4)
    for t in range(length):
        p = expit(f)
        g, h = y-p, np.maximum(p*(1.-p), 1e-6)
        cols = rng.permutation(active)[:width]
        rows = rng.choice(len(y), size=size, replace=False, shuffle=False)
        table, ids, summary = _tree(grid, sizes, coords, g, h, cols, rows, [seed, t, 165], params, model)
        stats += summary
        f += table.values[ids]
        if valid is not None:
            vf += table.predict(z, sizes)
            losses.append(np.mean(np.logaddexp(0., vf)-target*vf))
            if losses[-1] < losses[best]:
                best = t
            if t-best >= model.patience:
                break
        else:
            trees.append(table)
    return f0, trees, np.asarray(losses), stats


class SubtreeBoost(LadderForkBoost):
    """Marginalize rooted prunings of every mixed-geometry Newton table.

    The Gaussian integral is exact for a fixed routing structure and the
    current quadratic surrogate, before clipping. It is not selection adjusted.
    Each update is collapsed to the ordinary five-field representation.
    """

    def __init__(self, *, n_estimators=768, random_state=0, pruning="nested", power=1., prior=.5):
        super().__init__(n_estimators=n_estimators, random_state=random_state, profile="ladder")
        self.pruning = pruning
        self.power = power
        self.prior = prior

    def fit(self, X, y, *, validation_indices=None):
        for name in ("n_estimators", "random_state"):
            v = getattr(self, name)
            if isinstance(v, bool) or not isinstance(v, Integral) or v < int(name == "n_estimators"):
                raise ValueError("Invalid "+name)
        if (self.pruning not in ("none", "local", "nested")
                or any(isinstance(v, bool) or not isinstance(v, Real) or not np.isfinite(v)
                       for v in (self.power, self.prior))
                or not .001 <= self.power <= 1 or not 0 < self.prior < 1
                or self.pruning == "none" and (self.prior != .5 or self.power != 1.)):
            raise ValueError("Invalid pruning parameters")
        x, y = validate_data(self, X, y, dtype=np.float64, order="C", ensure_min_samples=6)
        check_classification_targets(y)
        classes, y = np.unique(y, return_inverse=True)
        if len(classes) != 2:
            raise ValueError("Expected binary labels")
        tr, va = CompactBoostSix(random_state=self.random_state)._split(y, validation_indices)
        paths = settings("ladder")
        grid, cuts = bin_columns(x[tr], self.max_bins)
        sizes = np.array([len(c)+1 for c in cuts])
        coords = coordinates(sizes)
        valid = _encode(x[va], cuts), y[va]
        curves = [_path(grid, sizes, coords, y[tr], self.random_state+i, self.n_estimators,
                        params, self, valid)[2] for i, params in enumerate(paths)]
        del valid
        rounds, _ = path_weights(curves, len(va))
        losses = np.array([v[n-1] for v, n in zip(curves, rounds, strict=True)])
        grid, cuts = bin_columns(x, self.max_bins)
        sizes = np.array([len(c)+1 for c in cuts])
        coords = coordinates(sizes)
        estimators, totals = [], []
        for i, length in enumerate(rounds):
            bias, trees, _, stats = _path(grid, sizes, coords, y, self.random_state+i, int(length), paths[i], self)
            estimators.append((bias, cuts, sizes, trees))
            totals.append(stats)
        self.classes_, self.center_ = classes, x.mean(axis=0)
        self.rounds_, self.weights_, self.validation_curves_ = rounds, entropy_weights(losses, self.slack), curves
        self.validation_loss_, self.estimators_ = losses, estimators
        self.pruning_stats_ = np.stack(totals)
        return self

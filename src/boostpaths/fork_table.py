"""Boosted decision tables with two competing routing proposals per level."""
from dataclasses import dataclass
from math import comb
from numbers import Integral, Real

import numpy as np
from scipy.special import expit
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import validate_data

from . import fork_kernel as kernel
from .branch_table import BranchTableBoost
from .compact_six import CompactBoostSix
from .contrast_kernel import bin_columns
from .partition_table import _encode
from .pathcontrast import path_weights
from .stable_duo import entropy_weights


# Radices, ridge, step size, null trace charge, global cut maps, nominal maps, composite proposals.
PATHS = (
    ((4, 4, 4), 6., .16, 1.0, True, False, False),
    ((4, 4, 4, 4), 4., .24, .5, False, True, True),
    ((8, 8, 4, 2), 6., .22, 0., True, False, False),
    ((8, 4, 4), 3., .22, 1.0, False, False, True),
    ((8, 4, 4, 4), 4., .25, 0., True, True, False),
    ((8, 4, 4, 4), 4., .25, 0., False, True, True),
)
NAMES = ("idle", "axis", "grid", "three", "four", "sum", "difference", "product", "radius")
ARITY = (0, 1, 2, 3, 4, 2, 2, 2, 2)
WEIGHTS = np.zeros((7, 64))
for _n in range(1, 7):
    for _mask in range((1 << _n)-1):
        WEIGHTS[_n, _mask] = 1./(_n*comb(_n-1, _mask.bit_count()))


def coordinates(sizes):
    return ((2*np.arange(max(sizes))+1)*8//sizes[:, None]).astype(np.int32)


@dataclass
class ForkTable:
    nodes: np.ndarray
    routes: np.ndarray
    fanout: np.ndarray
    values: np.ndarray
    fields: np.ndarray
    coords: np.ndarray

    def indices(self, bins):
        return kernel.leaves(bins, self.coords, self.nodes, self.routes, self.fanout)

    def predict(self, bins, sizes):
        return self.values[self.indices(bins)]

    def contribute(self, out, x, r, groups):
        kernel.contributions(out, x, r, self.coords, self.nodes, self.routes,
                             self.fanout, self.values, self.fields, groups.astype(np.int64, copy=False), WEIGHTS)

    def describe(self):
        """Return readable rules in the same breadth-first order used at prediction."""
        width, offset = 1, 0
        for i, count in enumerate(self.fanout):
            for k in range(width):
                item = self.nodes[offset+k]
                kind = item[0]
                if not kind:
                    continue
                cols = tuple(map(int, item[1:1+ARITY[kind]]))
                yield dict(level=i, parent=k, family=NAMES[kind], columns=cols, branches=int(count))
            offset += width
            width *= count


def dictionary(active, sizes, seed, geometry):
    """One randomized candidate dictionary per tree, independent of responses."""
    tests, masks, bins = [], [], []
    n = len(active)
    for i, col in enumerate(active):
        tests.append((1, col, 0, 0, 0))
        masks.append(1 << i)
        bins.append(sizes[col])
    rng = np.random.default_rng(seed)
    if geometry != "axis" and n >= 2:
        i, j = np.triu_indices(n, k=1)
        ix = rng.permutation(len(i))[:8]
        for k in ix:
            a, b = int(i[k]), int(j[k])
            tests.append((2, active[a], active[b], 0, 0))
            masks.append((1 << a) | (1 << b))
            bins.append(16)
        if geometry == "surface":
            for k, kind in enumerate((5, 6, 7, 8)):
                a, b = int(i[ix[k % len(ix)]]), int(j[ix[k % len(ix)]])
                tests.append((kind, active[a], active[b], 0, 0))
                masks.append((1 << a) | (1 << b))
                bins.append(31)
            for order in (3, 4):
                if n < order:
                    continue
                subsets = set()
                for _ in range(3):
                    ids = tuple(sorted(map(int, rng.choice(n, order, replace=False))))
                    if ids in subsets:
                        continue
                    subsets.add(ids)
                    tests.append((order, *(active[z] for z in ids), *([0]*(4-order))))
                    masks.append(sum(1 << v for v in ids))
                    bins.append(1 << order)
    return (np.asarray(tests, np.int32).reshape(-1, 5), np.asarray(masks, np.int64),
            np.asarray(bins, np.int64))


def make_table(grid, sizes, coords, g, h, active, rows, seed, params, mode, switch, cap):
    fanout, ridge, rate, penalty, global_bins, nominal, joint = params
    tests, masks, dims = dictionary(active, sizes, seed, mode if joint else "axis")
    if len(tests):
        proposals = kernel.features(grid, coords, rows, tests)
        nodes, routes, radices = kernel.grow(
            proposals, dims, tests, masks, cap, g[rows], h[rows], np.array(fanout, dtype=np.int64),
            ridge, penalty, global_bins, nominal, switch, .5*penalty*np.log1p(len(tests)))
    else:
        nodes, routes = np.empty((0, 5), np.int32), np.empty((0, 31), np.uint8)
        radices = np.empty(0, np.int64)
    ids = kernel.leaves(grid, coords, nodes, routes, radices)
    values = kernel.refit(ids, radices, g, h, ridge, rate)
    fields = np.array(sorted({int(v) for node in nodes for v in node[1:1+ARITY[node[0]]]}), np.int64)
    if len(fields) > cap:
        raise RuntimeError("Too many active fields")
    return ForkTable(nodes, routes, radices, values, fields, coords), ids


def _path(grid, sizes, coords, y, seed, n, params, options, valid=None):
    f0 = float(np.log((y.sum()+.5)/((1.-y).sum()+.5)))
    f = np.full(len(y), f0)
    if valid is not None:
        z, target = valid
        vf = np.full(len(target), f0)
    active = np.flatnonzero(sizes > 1)
    width = min(24, max(min(6, len(active)), int(np.ceil(.85*len(active)))))
    rng = np.random.default_rng(seed)
    size = min(options.sample, int(np.ceil(.9*len(y))))
    best, trees, losses = 0, [], []
    for t in range(n):
        p = expit(f)
        g, h = y-p, np.maximum(p*(1.-p), 1e-6)
        cols = rng.permutation(active)[:width]
        rows = rng.choice(len(y), size=size, replace=False, shuffle=False)
        table, ids = make_table(grid, sizes, coords, g, h, cols, rows, [seed, t, 165],
                                params, options.geometry, options.switch, options.max_fields)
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


class ForkTableBoost(BranchTableBoost):
    """At each depth optimize a menu of one or two tests and its assignment to parents.

    The default five-column cap bounds the single-reference game to 32 coalitions.
    Codes use bin indices learned from training only. Use geometry='axis' to
    disable joint proposals and switch=False to share a single test per level.
    """

    def __init__(self, *, n_estimators=96, patience=50, random_state=0, sample=24576,
                 max_bins=96, geometry="surface", switch=True, max_fields=5, slack=.0005):
        self.n_estimators = n_estimators
        self.patience = patience
        self.random_state = random_state
        self.sample = sample
        self.max_bins = max_bins
        self.geometry = geometry
        self.switch = switch
        self.max_fields = max_fields
        self.slack = slack

    def fit(self, X, y, *, validation_indices=None):
        for name in ("n_estimators", "patience", "random_state", "sample", "max_bins", "max_fields"):
            v = getattr(self, name)
            if isinstance(v, bool) or not isinstance(v, Integral) or v < int(name != "random_state"):
                raise ValueError(f"Invalid parameter {name}")
        if (self.sample < 8 or not 2 <= self.max_bins <= 256 or not 1 <= self.max_fields <= 6
                or self.geometry not in ("axis", "grid", "surface") or not isinstance(self.switch, bool)
                or self.slack is not None and (isinstance(self.slack, bool) or not isinstance(self.slack, Real)
                                           or not np.isfinite(self.slack) or self.slack < 0)):
            raise ValueError("Invalid tree settings")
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
                        params, self, valid)[2] for i, params in enumerate(PATHS)]
        del valid
        rounds, weights = path_weights(curves, len(va))
        losses = np.array([v[n-1] for v, n in zip(curves, rounds, strict=True)])
        if self.slack is not None:
            weights = entropy_weights(losses, self.slack)
        grid, cuts = bin_columns(x, self.max_bins)
        sizes = np.array([len(c)+1 for c in cuts])
        coords = coordinates(sizes)
        estimators = []
        for i, length in enumerate(rounds):
            bias, trees, _ = _path(grid, sizes, coords, y, self.random_state+i, int(length), PATHS[i], self)
            estimators.append((bias, cuts, sizes, trees))
        self.classes_, self.center_ = classes, x.mean(axis=0)
        self.rounds_, self.weights_, self.validation_curves_ = rounds, weights, curves
        self.validation_loss_, self.estimators_ = losses, estimators
        return self

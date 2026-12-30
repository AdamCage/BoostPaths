"""Compete two single-column routing strategies and short bivariate lookups."""
from dataclasses import dataclass
from math import comb
from numbers import Integral

import numpy as np
from scipy.special import expit
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import validate_data

from .branch_table import BranchTableBoost, PATHS, _choose, _move, _path
from .compact_six import CompactBoostSix
from .contrast_kernel import bin_columns
from .direction_kernel import njit
from .partition_table import _detail, _encode, _refine
from .pathcontrast import path_weights

# Same seed and pilot columns within a pair. Only nominal-enabled local
# trajectories are eligible for joint lookup. No additional tuning runs.
PAIRS = ((2, False), (2, True), (4, False), (4, True), (5, False), (5, True))


@njit(cache=True)
def _product(a, b, na, nb):
    # Stable 0..15 code even for ordinal grids with fewer than four bins.
    z = np.empty(len(a), np.uint8)
    for i in range(len(a)):
        z[i] = (4*int(a[i])//na)*4+4*int(b[i])//nb
    return z


def _pairs(candidate, rng):
    """Bounded proposals from the current level's columns, independent of labels."""
    cols = candidate[:12]
    i, j = np.triu_indices(len(cols), k=1)
    pick = rng.permutation(len(i))[:8]
    return np.column_stack((cols[i[pick]], cols[j[pick]]))


@njit(cache=True)
def _utility(code, cells, route, count, g, h, split, ridge):
    """Rowwise out-of-block quadratic improvement after profiling parent offsets."""
    width = len(route)
    ga, ha = np.zeros(width*count), np.zeros(width*count)
    for i in range(split):
        c = cells[i]*count+route[cells[i], code[i]]
        ga[c] += g[i]
        ha[c] += h[i]
    slopes = _detail(ga, ha, width, count, ridge)
    shift, mass = np.zeros(width), np.zeros(width)
    for i in range(split, len(g)):
        p = cells[i]
        shift[p] += h[i]*slopes[p*count+route[p, code[i]]]
        mass[p] += h[i]
    out = np.empty(len(g)-split)
    for i in range(split, len(g)):
        p = cells[i]
        v = slopes[p*count+route[p, code[i]]]-shift[p]/mass[p]
        out[i-split] = g[i]*v-.5*h[i]*v*v
    return out


def _screen(grid, sizes, candidates, cells, width, count, g, h, ridge, key, first_joint):
    """Require a full-pilot joint winner to also win on a subpilot and transfer.

    The subpilot is reused in the full selection. This is a regularizer,
    not an independent statistical test of generalization.
    """
    s = int(.65*len(g))
    if s < 3 or len(g)-s < 2:
        return False

    def nominate(cols):
        return _choose(grid[:, :s], sizes, cols, cells[:s], width, count,
                       g[:s], h[:s], ridge, False, True, True)[:2]

    best, route = nominate(candidates)
    if best != key:
        return False
    diff = _utility(grid[key], cells, route, count, g, h, s, ridge)
    axis, alternative = nominate(candidates[candidates < first_joint])
    if axis >= 0:
        diff -= _utility(grid[axis], cells, alternative, count, g, h, s, ridge)
    return diff.mean() > diff.std(ddof=1)/np.sqrt(len(diff))


@dataclass
class GridTree:
    gates: list  # (first, second or -1, map, fanout)
    values: np.ndarray
    sizes: np.ndarray
    rejected: int

    def predict(self, bins, sizes):
        ids = np.zeros(bins.shape[1], dtype=np.int64)
        for j, k, route, count in self.gates:
            z = bins[j] if k < 0 else _product(bins[j], bins[k], sizes[j], sizes[k])
            _move(ids, z, route, count)
        return self.values[ids]

    def contribute(self, out, x, r, groups):
        active = sorted({groups[i] for j, k, _, _ in self.gates for i in (j, k) if i >= 0})
        m = len(active)
        if not m:
            return
        flags = {v: 1 << i for i, v in enumerate(active)}
        v = np.empty((1 << m, x.shape[1]))
        for mask in range(1 << m):
            cells = np.zeros(x.shape[1], np.int64)
            for j, k, route, count in self.gates:
                a = x[j] if mask & flags[groups[j]] else np.full_like(x[j], r[j])
                if k >= 0:
                    b = x[k] if mask & flags[groups[k]] else np.full_like(x[k], r[k])
                    a = _product(a, b, self.sizes[j], self.sizes[k])
                _move(cells, a, route, count)
            v[mask] = self.values[cells]
        for j, group in enumerate(active):
            for mask in range(1 << m):
                if not mask & (1 << j):
                    out[:, group] += (v[mask | (1 << j)]-v[mask])/(m*comb(m-1, mask.bit_count()))


def _grid_path(grid, sizes, y, settings, n, seed, sample, screened, valid, patience):
    fanout, ridge, lr, guard, nominal = settings
    if guard or not nominal or len(fanout) > 4:
        raise ValueError("Joint grids require a short nominal-capable path")
    bias = float(np.log((y.sum()+.5)/((1.-y).sum()+.5)))
    f = np.full(len(y), bias)
    if valid is not None:
        z, vy = valid
        vf = np.full(len(vy), bias)
    trees, losses, best = [], [], 0
    active = np.flatnonzero(sizes > 1)
    rng, partner = np.random.default_rng(seed), np.random.default_rng([seed, 157])
    p = len(grid)
    for t in range(n):
        prob = expit(f)
        g, h = y-prob, np.maximum(prob*(1.-prob), 1e-6)
        rows = rng.permutation(len(y))[:sample]
        subset = np.empty((p+8, len(rows)), np.uint8)
        subset[:p] = grid[:, rows]
        dims = np.r_[sizes, np.full(8, 16, np.int64)]
        gg, hh = g[rows], h[rows]
        ids = np.zeros(len(y), dtype=np.int64)
        values = np.array([g.sum()/(h.sum()+ridge)])
        gates, rejected, used = [], 0, False
        for count in fanout:
            candidates = rng.permutation(active)[:max(1, min(32, int(np.ceil(.85*len(active)))))]
            pairs = _pairs(candidates, partner) if not used else ()
            for i, (a, b) in enumerate(pairs):
                subset[p+i] = _product(subset[a], subset[b], sizes[a], sizes[b])
            choices = np.r_[candidates, np.arange(p, p+len(pairs))]
            cells = ids[rows]
            args = cells, len(values), count, gg, hh, ridge
            col, route, _ = _choose(subset, dims, choices, *args, False, True, True)
            if col >= p and screened and not _screen(subset, dims, choices, *args, col, p):
                rejected += 1
                col, route, _ = _choose(subset, dims, candidates, *args, False, True, True)
            if col < 0:
                break
            if col >= p:
                j, k = pairs[col-p]
                bins = _product(grid[j], grid[k], sizes[j], sizes[k])
                used = True
            else:
                j, k, bins = col, -1, grid[col]
            _move(ids, bins, route, count)
            values = _refine(values, ids, count, g, h, ridge, 1.)
            gates.append((j, k, route, count))
        table = GridTree(gates, lr*np.clip(values, -4., 4.), sizes, rejected)
        trees.append(table)
        f += table.values[ids]
        if valid is not None:
            vf += table.predict(z, sizes)
            losses.append(np.mean(np.logaddexp(0., vf)-vy*vf))
            if losses[-1] < losses[best]:
                best = t
            if t-best >= patience:
                break
    return bias, trees, np.asarray(losses)


class DuoTableBoost(BranchTableBoost):
    """Three matched pairs of paths with shared versus node-specific routing.

    mode='duo' leaves every predicate univariate. 'grid' also offers a
    discrete bivariate predicate at each level on two local paths. 'screened'
    requires a separate stability check for that predicate. At most one such
    predicate per table, with a total of at most five raw input columns.
    """

    def __init__(self, *, n_estimators=48, patience=50, random_state=0, sample=131072,
                 max_bins=128, mode="screened"):
        self.n_estimators = n_estimators
        self.patience = patience
        self.random_state = random_state
        self.sample = sample
        self.max_bins = max_bins
        self.mode = mode

    def fit(self, X, y, *, validation_indices=None):
        for name in ("n_estimators", "patience", "random_state", "sample", "max_bins"):
            v = getattr(self, name)
            if isinstance(v, bool) or not isinstance(v, Integral) or v < int(name != "random_state"):
                raise ValueError(f"Invalid parameter {name}")
        if (self.sample < 8 or not 2 <= self.max_bins <= 256
                or self.mode not in ("duo", "grid", "screened")):
            raise ValueError("Invalid grid settings or mode")
        x, y = validate_data(self, X, y, dtype=np.float64, order="C", ensure_min_samples=6)
        check_classification_targets(y)
        classes, y = np.unique(y, return_inverse=True)
        if len(classes) != 2:
            raise ValueError("Expected binary labels")
        tr, va = CompactBoostSix(random_state=self.random_state)._split(y, validation_indices)

        def grow(grid, sizes, labels, index, length, valid):
            i, local = PAIRS[index]
            args = grid, sizes, labels, PATHS[i], length, self.random_state+i, self.sample
            if self.mode != "duo" and local and PATHS[i][-1]:
                return _grid_path(*args, self.mode == "screened", valid, self.patience)
            return _path(*args, local, valid, self.patience)

        grid, cuts = bin_columns(x[tr], self.max_bins)
        sizes = np.array([len(c)+1 for c in cuts])
        valid = _encode(x[va], cuts), y[va]
        curves = [grow(grid, sizes, y[tr], i, self.n_estimators, valid)[2] for i in range(len(PAIRS))]
        del valid
        rounds, weights = path_weights(curves, len(va))
        grid, cuts = bin_columns(x, self.max_bins)
        sizes = np.array([len(c)+1 for c in cuts])
        estimators = []
        for i, length in enumerate(rounds):
            bias, tables, _ = grow(grid, sizes, y, i, int(length), None)
            estimators.append((bias, cuts, sizes, tables))
        self.classes_, self.center_ = classes, x.mean(axis=0)
        self.rounds_, self.weights_, self.validation_curves_ = rounds, weights, curves
        self.estimators_ = estimators
        return self

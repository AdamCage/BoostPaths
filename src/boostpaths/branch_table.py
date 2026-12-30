"""Parent-specific multibranch routing within a bounded input support."""
from dataclasses import dataclass
from math import comb
from numbers import Integral

import numpy as np
from scipy.special import expit
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_is_fitted, validate_data

from .compact_six import CompactBoostSix
from .contrast_kernel import bin_columns
from .direction_kernel import njit
from .partition_table import PartitionTableBoost, _detail, _encode, _refine, _xscore
from .pathcontrast import path_weights


@njit(cache=True)
def _buckets(g, h, count, ridge, reorder):
    """Repeatedly split the best interval, with pilot Newton ordering for nominal bins."""
    n = len(g)
    order = np.argsort(g/(h+ridge)) if reorder else np.arange(n)
    out = np.zeros(n, np.int32)
    edges = np.empty(count+1, np.int64)
    edges[0], edges[1] = 0, n
    gg, hh = np.zeros(n+1), np.zeros(n+1)
    for i in range(n):
        gg[i+1] = gg[i]+g[order[i]]
        hh[i+1] = hh[i]+h[order[i]]
    leaves = 1
    while leaves < count:
        best, where, point = 0., -1, 0
        for j in range(leaves):
            a, b = edges[j], edges[j+1]
            for k in range(a+1, b):
                if hh[k] <= hh[k-1]:
                    continue
                gl, hl = gg[k]-gg[a], hh[k]-hh[a]
                gr, hr = gg[b]-gg[k], hh[b]-hh[k]
                if hl < .5 or hr < .5:
                    continue
                z = (hl*gr-hr*gl)/(hl+hr)
                score = z*z/(hl*hr/(hl+hr)+ridge)
                if score > best:
                    best, where, point = score, j+1, k
        if where < 0:
            break
        for j in range(leaves, where-1, -1):
            edges[j+1] = edges[j]
        edges[where] = point
        leaves += 1
    for j in range(leaves):
        for i in range(edges[j], edges[j+1]):
            out[order[i]] = j
    return out


@njit(cache=True)
def _choose(grid, sizes, candidates, cells, width, count, g, h, ridge, guard, nominal, local):
    n = len(g)
    boundary = int(.65*n) if guard else n
    best, winner, factor = -np.inf, -1, 1.
    chosen = np.empty((0, 0), np.int32)
    for col in candidates:
        d = sizes[col]
        rows = width if local else 1
        stats_g = np.zeros((rows, d))
        stats_h = np.zeros((rows, d))
        for i in range(boundary):
            parent = cells[i] if local else 0
            stats_g[parent, grid[col, i]] += g[i]
            stats_h[parent, grid[col, i]] += h[i]
        route = np.empty((width, d), np.int32)
        usable = False
        for k in range(rows):
            route[k] = _buckets(stats_g[k], stats_h[k], count, ridge, nominal and d <= 24)
            if route[k].max() > 0:
                usable = True
        if not usable:
            continue
        if not local:
            for k in range(1, width):
                route[k] = route[0]
        ga, ha = np.zeros(width*count), np.zeros(width*count)
        gb, hb = np.zeros(width*count), np.zeros(width*count)
        for i in range(n):
            k = cells[i]*count+route[cells[i], grid[col, i]]
            if i < boundary:
                ga[k] += g[i]
                ha[k] += h[i]
            else:
                gb[k] += g[i]
                hb[k] += h[i]
        slopes = _detail(ga, ha, width, count, ridge)
        if guard:
            align, energy = _xscore(gb, hb, slopes, width, count)
            scale = min(1., max(.1, align/(1.+energy)))
            gain = scale*align-.5*scale*scale*(1.+energy)
        else:
            scale = 1.
            gain = .5*np.dot(slopes, ga)
        if gain > best:
            best, winner, chosen, factor = gain, col, route, scale
    return winner, chosen, factor


@njit(cache=True)
def _move(ids, bins, route, count):
    for i in range(len(ids)):
        ids[i] = ids[i]*count+route[ids[i], bins[i]]


@dataclass
class BranchTable:
    gates: list
    values: np.ndarray

    def predict(self, bins, sizes):
        ids = np.zeros(bins.shape[1], dtype=np.int64)
        for j, route, count in self.gates:
            _move(ids, bins[j], route, count)
        return self.values[ids]

    def contribute(self, out, x, r, groups):
        active = np.unique([groups[j] for j, _, _ in self.gates])
        m = len(active)
        if not m:
            return
        fields = {v: i for i, v in enumerate(active)}
        v = np.empty((1 << m, x.shape[1]))
        for mask in range(1 << m):
            cells = np.zeros(x.shape[1], np.int64)
            for j, route, count in self.gates:
                b = x[j] if mask & (1 << fields[groups[j]]) else r[j]
                cells = cells*count+route[cells, b]
            v[mask] = self.values[cells]
        for j, group in enumerate(active):
            for mask in range(1 << m):
                if not mask & (1 << j):
                    out[:, group] += (v[mask | (1 << j)]-v[mask])/(m*comb(m-1, mask.bit_count()))


# Children per depth, ridge, learning rate, guard the gain, reorder short grids.
PATHS = (((4, 4, 4, 4), 2., .20, False, False),
         ((8, 4, 4), 2., .25, True, True),
         ((4, 4, 4, 4), 4., .30, False, True),
         ((4, 4, 4, 2, 2), 1., .18, True, False),
         ((8, 8, 4, 2), 6., .22, False, False),
         ((8, 4, 4, 4), 4., .25, False, True))


def _path(grid, sizes, y, settings, n, seed, sample, local, valid, patience):
    fanout, ridge, lr, guard, nominal = settings
    bias = float(np.log((y.sum()+.5)/((1.-y).sum()+.5)))
    f = np.full(len(y), bias)
    if valid is not None:
        z, vy = valid
        vf = np.full(len(vy), bias)
    trees, losses, best = [], [], 0
    active = np.flatnonzero(sizes > 1)
    rng = np.random.default_rng(seed)
    for t in range(n):
        p = expit(f)
        g, h = y-p, np.maximum(p*(1.-p), 1e-6)
        rows = rng.permutation(len(y))[:sample]
        subset = np.ascontiguousarray(grid[:, rows])
        gg, hh = g[rows], h[rows]
        ids = np.zeros(len(y), dtype=np.int64)
        values = np.array([g.sum()/(h.sum()+ridge)])
        gates = []
        for count in fanout:
            candidates = rng.permutation(active)[:max(1, min(32, int(np.ceil(.85*len(active)))))]
            col, route, scale = _choose(subset, sizes, candidates, ids[rows], len(values), count,
                                        gg, hh, ridge, guard, nominal, local)
            if col < 0:
                break
            _move(ids, grid[col], route, count)
            values = _refine(values, ids, count, g, h, ridge, scale)
            gates.append((col, route, count))
        table = BranchTable(gates, lr*np.clip(values, -4., 4.))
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


class BranchTableBoost(PartitionTableBoost):
    """Learn a shared column at each level, with distinct bin assignments within parents.

    The largest table uses at most five raw columns. Short numeric grids can
    be grouped by pilot response on designated paths. The original codes
    must remain stable at inference. Set local=False for shared cut maps.
    """

    def __init__(self, *, n_estimators=48, patience=50, random_state=0, sample=131072,
                 max_bins=128, local=True):
        self.n_estimators = n_estimators
        self.patience = patience
        self.random_state = random_state
        self.sample = sample
        self.max_bins = max_bins
        self.local = local

    def fit(self, X, y, *, validation_indices=None):
        for name in ("n_estimators", "patience", "random_state", "sample", "max_bins"):
            v = getattr(self, name)
            if isinstance(v, bool) or not isinstance(v, Integral) or v < int(name != "random_state"):
                raise ValueError(f"Invalid parameter {name}")
        if self.sample < 8 or not 2 <= self.max_bins <= 256 or not isinstance(self.local, bool):
            raise ValueError("Invalid grid settings")
        x, y = validate_data(self, X, y, dtype=np.float64, order="C", ensure_min_samples=6)
        check_classification_targets(y)
        classes, y = np.unique(y, return_inverse=True)
        if len(classes) != 2:
            raise ValueError("Expected binary labels")
        tr, va = CompactBoostSix(random_state=self.random_state)._split(y, validation_indices)
        grid, cuts = bin_columns(x[tr], self.max_bins)
        sizes = np.array([len(c)+1 for c in cuts])
        valid = _encode(x[va], cuts), y[va]
        curves = [_path(grid, sizes, y[tr], opts, self.n_estimators, self.random_state+i,
                        self.sample, self.local, valid, self.patience)[2] for i, opts in enumerate(PATHS)]
        del valid
        rounds, weights = path_weights(curves, len(va))
        grid, cuts = bin_columns(x, self.max_bins)
        sizes = np.array([len(c)+1 for c in cuts])
        estimators = []
        for i, length in enumerate(rounds):
            bias, tables, _ = _path(grid, sizes, y, PATHS[i], int(length), self.random_state+i,
                                    self.sample, self.local, None, self.patience)
            estimators.append((bias, cuts, sizes, tables))
        self.classes_, self.center_ = classes, x.mean(axis=0)
        self.rounds_, self.weights_, self.validation_curves_ = rounds, weights, curves
        self.estimators_ = estimators
        return self

    def explain(self, X, *, reference=None, groups=None):
        check_is_fitted(self, "estimators_")
        x = validate_data(self, X, reset=False, dtype=float, order="C")
        ref = self.center_ if reference is None else np.asarray(reference, dtype=float)
        if ref.shape != self.center_.shape or not np.isfinite(ref).all():
            raise ValueError("Expected a finite reference row")
        g = np.arange(x.shape[1]) if groups is None else np.asarray(groups)
        if (g.shape != ref.shape or g.dtype.kind not in "iu"
                or not np.array_equal(np.unique(g), np.arange(len(np.unique(g))))):
            raise ValueError("Expected consecutive group IDs starting at zero")
        out = np.zeros((len(x), len(np.unique(g))))
        base = 0.
        for w, (bias, cuts, sizes, tables) in zip(self.weights_, self.estimators_, strict=True):
            bins, r = _encode(x, cuts), _encode(ref[None, :], cuts)
            tmp, v = np.zeros_like(out), bias
            for table in tables:
                v += table.predict(r, sizes)[0]
                table.contribute(tmp, bins, r[:, 0], g)
            base += w*v
            out += w*tmp
        return base, out

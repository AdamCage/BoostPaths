"""Cross-fitted multibranch refinements for discretized binary tables."""
from dataclasses import dataclass
from itertools import combinations
from math import comb
from numbers import Integral

import numpy as np
from scipy.special import expit
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_is_fitted, validate_data

from .compact_six import CompactBoostSix
from .contrast_kernel import bin_columns
from .direction_kernel import njit
from .pathcontrast import path_weights


@njit(cache=True)
def _detail(g, h, width, count, ridge):
    """Solve the diagonal ridge problem subject to zero parent curvature mean."""
    step = np.zeros(len(g))
    for k in range(width):
        start = k*count
        numer, denom = 0., 0.
        for j in range(start, start+count):
            a = h[j]/(h[j]+ridge)
            numer += a*g[j]
            denom += a*h[j]
        if denom > 0.:
            shift = numer/denom
            for j in range(start, start+count):
                step[j] = (g[j]-shift*h[j])/(h[j]+ridge)
    return step


@njit(cache=True)
def _xscore(g, h, d, width, count):
    """Evaluate the other half's transferred slopes with a free level in each parent."""
    align, energy = 0., 0.
    for k in range(width):
        offset, mass = 0., 0.
        start = k*count
        for j in range(start, start+count):
            offset += h[j]*d[j]
            mass += h[j]
        if mass > 0.:
            offset /= mass
            for j in range(start, start+count):
                v = d[j]-offset
                align += g[j]*v
                energy += h[j]*v*v
    return align, energy


@njit(cache=True)
def _scan(bins, sizes, candidates, ids, width, g, h, ridge, limit, cross):
    """Compare single and paired categorical refinements in one pooled search."""
    best, factor, index = 0., 0., -1
    n = len(g)
    for proposal in range(len(candidates)):
        a, b = candidates[proposal]
        count = sizes[a]
        if b >= 0:
            count *= sizes[b]
        if width*count > limit:
            continue
        gg = np.zeros((2, width*count))
        hh = np.zeros_like(gg)
        for i in range(n):
            col = int(bins[a, i])
            if b >= 0:
                col = col*sizes[b]+bins[b, i]
            cell = ids[i]*count+col
            k = int(i >= n//2) if cross else 0
            gg[k, cell] += g[i]
            hh[k, cell] += h[i]
        gain, shrink = 0., 1.
        if cross:
            u = _detail(gg[0], hh[0], width, count, ridge*.5)
            v = _detail(gg[1], hh[1], width, count, ridge*.5)
            x, y = _xscore(gg[0], hh[0], v, width, count)
            z, w = _xscore(gg[1], hh[1], u, width, count)
            alignment, energy = x+z, y+w
            shrink = min(1., max(0., alignment/(1.+energy)))
            gain = shrink*alignment-.5*shrink*shrink*(1.+energy)
        else:
            d = _detail(gg[0], hh[0], width, count, ridge)
            gain = .5*np.dot(d, gg[0])
        if gain > best:
            best, factor, index = gain, shrink, proposal
    return index, factor, best


@njit(cache=True)
def _advance(ids, bins, sizes, columns):
    for c in columns:
        for i in range(len(ids)):
            ids[i] = ids[i]*sizes[c]+bins[c, i]


@njit(cache=True)
def _refine(values, ids, nchildren, g, h, ridge, factor):
    gg = np.zeros(len(values)*nchildren)
    hh = np.zeros_like(gg)
    for i in range(len(ids)):
        gg[ids[i]] += g[i]
        hh[ids[i]] += h[i]
    delta = _detail(gg, hh, len(values), nchildren, ridge)
    for j in range(len(delta)):
        delta[j] = values[j//nchildren]+factor*delta[j]
    return delta


@dataclass
class PartitionTable:
    columns: np.ndarray
    values: np.ndarray
    widths: tuple
    factors: tuple

    def predict(self, bins, sizes):
        ids = np.zeros(bins.shape[1], dtype=np.int64)
        _advance(ids, bins, sizes, self.columns)
        return self.values[ids]


def grow(bins, sizes, g, h, rng, order, ridge, rate, joint, cross, sample, limit):
    rows = rng.permutation(len(g))[:sample]
    active = np.flatnonzero(sizes > 1)
    pool = rng.permutation(active)[:32]
    grid = np.ascontiguousarray(bins[pool[:, None], rows])
    counts = sizes[pool]
    gg, hh = g[rows], h[rows]
    ids = np.zeros(len(g), dtype=np.int64)
    values = np.array([g.sum()/(h.sum()+ridge)])
    used, widths, factors = [], [], []
    while len(used) < order:
        free = [j for j in range(len(pool)) if j not in used]
        if not free:
            break
        proposals = [(j, -1) for j in free]
        if not used and joint and order >= 2:
            proposals.extend(combinations(free[:12], 2))
        candidates = np.asarray(proposals, dtype=np.int64)
        best, scale, _ = _scan(grid, counts, candidates, ids[rows], len(values), gg, hh, ridge, limit, cross)
        if best < 0:
            break
        choice = candidates[best]
        choice = choice[choice >= 0]
        used.extend(choice)
        nchildren = int(np.prod(counts[choice]))
        _advance(ids, bins, sizes, pool[choice])
        values = _refine(values, ids, nchildren, g, h, ridge, scale)
        widths.append(len(choice))
        factors.append(scale)
    v = rate*np.clip(values, -4., 4.)
    return PartitionTable(pool[used], v, tuple(widths), tuple(factors)), v[ids]


def _encode(x, cuts):
    return np.array([np.searchsorted(c, x[:, i]) for i, c in enumerate(cuts)], dtype=np.uint8)


def _path(x, y, settings, n, seed, sample, limit, valid=None, patience=50):
    bins_count, order, ridge, rate, joint, cross = settings
    grid, cuts = bin_columns(x, bins_count)
    sizes = np.array([len(c)+1 for c in cuts])
    bias = float(np.log((y.sum()+.5)/((1.-y).sum()+.5)))
    f = np.full(len(y), bias)
    if valid is not None:
        z = _encode(valid[0], cuts)
        vf = np.full(len(valid[1]), bias)
    tables, losses, best = [], [], 0
    rng = np.random.default_rng(seed)
    for step in range(n):
        p = expit(f)
        table, delta = grow(grid, sizes, y-p, np.maximum(p*(1.-p), 1e-6), rng, order, ridge, rate,
                            joint, cross, sample, limit)
        f += delta
        tables.append(table)
        if valid is not None:
            vf += table.predict(z, sizes)
            losses.append(np.mean(np.logaddexp(0., vf)-valid[1]*vf))
            if losses[-1] < losses[best]:
                best = step
            if step-best >= patience:
                break
    return (bias, cuts, sizes, tables), np.array(losses)


def _contribute(out, table, x, r, sizes, groups):
    columns = table.columns
    fields, index = np.unique(groups[columns], return_inverse=True)
    m = len(fields)
    if not m:
        return
    values = np.zeros((1 << m, x.shape[1]))
    for mask in range(1 << m):
        cells = np.zeros(x.shape[1], dtype=np.int64)
        for j, field in zip(columns, index, strict=True):
            cells *= sizes[j]
            cells += x[j] if mask & (1 << field) else r[j]
        values[mask] = table.values[cells]
    for j, field in enumerate(fields):
        for mask in range(1 << m):
            if not (mask & (1 << j)):
                out[:, field] += (values[mask | (1 << j)]-values[mask])/(m*comb(m-1, mask.bit_count()))


# bins, maximum number of columns per table, ridge, learning rate, root pairs, cross scoring
PATHS = ((16, 2, 4., .25, True, True), (24, 3, 5., .25, True, True),
         (16, 4, 8., .20, False, True), (32, 3, 1., .30, False, True),
         (12, 4, 2., .20, True, True), (24, 3, 10., .20, False, False))


class PartitionTableBoost(ClassifierMixin, BaseEstimator):
    """Low-order multibranch tables. Supply finite numeric columns and binary labels.

    Each level can branch on all occupied intervals of a numeric column, or
    the product of two grids at the root. Unobserved cells get zero innovation.
    No list of training observations is retained. The model supports grouped
    fixed-reference Shapley values. Input codes should be stable at prediction.
    """

    def __init__(self, *, n_estimators=48, patience=50, random_state=0, sample=131072,
                 max_cells=4096, selection="mixed"):
        self.n_estimators = n_estimators
        self.patience = patience
        self.random_state = random_state
        self.sample = sample
        self.max_cells = max_cells
        self.selection = selection

    def fit(self, X, y, *, validation_indices=None):
        for name in ("n_estimators", "patience", "random_state", "sample", "max_cells"):
            v = getattr(self, name)
            if isinstance(v, bool) or not isinstance(v, Integral) or v < int(name != "random_state"):
                raise ValueError(f"Invalid parameter {name}")
        if self.sample < 8 or self.max_cells > 65536 or self.selection not in ("mixed", "single", "pooled"):
            raise ValueError("Invalid search options")
        x, y = validate_data(self, X, y, dtype=np.float64, order="C", ensure_min_samples=6)
        check_classification_targets(y)
        classes, y = np.unique(y, return_inverse=True)
        if len(classes) != 2:
            raise ValueError("Expected a binary response")
        tr, va = CompactBoostSix(random_state=self.random_state)._split(y, validation_indices)
        inner = x[tr], y[tr]
        valid = x[va], y[va]
        paths = []
        for bins, depth, ridge, lr, pairs, cross in PATHS:
            paths.append((bins, depth, ridge, lr, pairs and self.selection != "single",
                          cross and self.selection != "pooled"))
        curves = [_path(*inner, opts, self.n_estimators, self.random_state+i,
                        self.sample, self.max_cells, valid, self.patience)[1]
                  for i, opts in enumerate(paths)]
        del inner, valid
        rounds, weights = path_weights(curves, len(va))
        estimators = [_path(x, y, paths[i], int(n), self.random_state+i,
                            self.sample, self.max_cells)[0] for i, n in enumerate(rounds)]
        self.classes_, self.center_ = classes, x.mean(axis=0)
        self.rounds_, self.weights_, self.validation_curves_ = rounds, weights, curves
        self.estimators_ = estimators
        return self

    def decision_function(self, X):
        check_is_fitted(self, "estimators_")
        x = validate_data(self, X, reset=False, dtype=float, order="C")
        out = np.zeros(len(x))
        for w, (bias, cuts, sizes, tables) in zip(self.weights_, self.estimators_, strict=True):
            bins = _encode(x, cuts)
            f = np.full(len(x), bias)
            for table in tables:
                f += table.predict(bins, sizes)
            out += w*f
        return out

    def predict_proba(self, X):
        p = expit(self.decision_function(X))
        return np.column_stack((1-p, p))

    def predict(self, X):
        return self.classes_[(self.decision_function(X) > 0).astype(int)]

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
                _contribute(tmp, table, bins, r[:, 0], sizes, g)
            base += w*v
            out += w*tmp
        return base, out

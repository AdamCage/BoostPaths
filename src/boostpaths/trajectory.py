"""Small binary histogram booster for the controlled A–D interventions.

Values stored in trees are actual logit changes. No second shrinkage at prediction.
See research/trajectory-method.md for the precise one-step objectives.
"""
from dataclasses import dataclass

import numpy as np
from numba import njit

MODES = ("standard", "length", "direction", "curvature", "adaptive", "shrink", "business")
# Node statistics: G, H, n, sum(d+), sum(d-), sum(d^2), n_high, sum_high(d), sum_high(d^2).
G, H, N, POS, NEG, SQ, K, S, Q = range(9)


@njit(cache=True)
def leaf(stats, mode, lam, eta, l2, l1):
    """Minimizer and minimum, including constants that depend on the split."""
    g, a, n = stats[G], (stats[H]+l2)/eta, stats[N]
    offset = 0.
    pos, neg = l1, l1
    if mode == 2:
        pos -= lam*stats[NEG]
        neg += lam*stats[POS]
    if mode >= 3:
        w = 1. if mode == 3 else 1./np.sqrt(1.+n)
        mass = n*w
        moment = (stats[POS]+stats[NEG])*w
        square = stats[SQ]*w
        if mode == 5:
            moment, square = 0., 0.
        if mode == 6:
            k = stats[K]
            high, low = 1./np.sqrt(k+1.), 1./np.sqrt(n-k+1.)
            mass = k*high+(n-k)*low
            moment = (stats[POS]+stats[NEG])*low + stats[S]*(high-low)
            square = stats[SQ]*low + stats[Q]*(high-low)
        g -= lam*moment
        a += lam*mass
        offset = .5*lam*square
    v = (max(0., -g-pos) - max(0., g-neg)) / a
    return v, offset - .5*a*v*v


@njit(cache=True)
def length_leaf(stats, margins, lam, eta, l2, l1):
    """Exact conditional A minimizer by scanning all saturation breakpoints."""
    sign = -1. if stats[G] > 0 else 1.
    linear, a = abs(stats[G])-l1, (stats[H]+l2)/eta
    if linear <= 0.:
        return 0., 0.
    opposite = -sign*margins
    limits = np.sort(opposite[opposite > 0.])
    best, cost, left, saturated = 0., 0., 0., 0.
    for i in range(len(limits)+1):
        right = limits[i] if i < len(limits) else np.inf
        b = linear - 2*lam*(len(limits)-i)
        step = max(left, min(right, b/a))
        value = (.5*a*step-b)*step+2*lam*saturated
        if value < cost:
            cost, best = value, sign*step
        saturated += right
        left = right
    return best, cost


@njit(cache=True)
def _grow(bins, stats, membership, t, node, n_bins, mode, lam, eta, l2, l1, min_rows,
          features, borders, values, margins):
    ids = np.where(membership == node)[0]
    if len(ids) == 0:
        return
    total = np.zeros(9)
    for i in ids:
        for j in range(9):
            total[j] += stats[i, j]
    val, minimum = leaf(total, mode, lam, eta, l2, l1)
    best, split = -1, -1
    if 2*node+1 < features.shape[1] and len(ids) >= 2*min_rows:
        hist = np.empty((n_bins, 9))
        left, right = np.empty(9), np.empty(9)
        for f in range(bins.shape[1]):
            hist.fill(0.)
            for i in ids:
                b = bins[i, f]
                for j in range(9):
                    hist[b, j] += stats[i, j]
            left.fill(0.)
            for b in range(n_bins-1):
                if hist[b, N] == 0:
                    continue
                for j in range(9):
                    left[j] += hist[b, j]
                    right[j] = total[j] - left[j]
                if left[N] < min_rows or right[N] < min_rows:
                    continue
                cost = (leaf(left, mode, lam, eta, l2, l1)[1]
                        + leaf(right, mode, lam, eta, l2, l1)[1])
                if cost < minimum-1e-12:
                    minimum, best, split = cost, f, b
    if best == -1:
        if mode == 1 and lam > 0:
            val = length_leaf(total, margins[ids], lam, eta, l2, l1)[0]
        values[t, node] = val
    else:
        features[t, node], borders[t, node] = best, split
        for i in ids:
            membership[i] = 2*node+1+int(bins[i, best] > split)


@njit(cache=True)
def _train(bins, labels, high, n_bins, rounds, depth, min_rows, mode, lam, eta, l2, l1):
    shape = (rounds, 2**(depth+1)-1)
    features = np.full(shape, -1, np.int32)
    borders = np.full(shape, -1, np.int32)
    values = np.zeros(shape)
    margins = np.zeros(len(labels))
    previous = np.zeros(len(labels))
    stats = np.empty((len(labels), 9))
    membership = np.empty(len(labels), dtype=np.int32)
    for t in range(rounds):
        membership.fill(0)
        for i in range(len(labels)):
            p = 1./(1.+np.exp(-margins[i]))
            d = previous[i]
            stats[i, G], stats[i, H], stats[i, N] = p-labels[i], p*(1.-p), 1.
            stats[i, POS], stats[i, NEG], stats[i, SQ] = max(d, 0.), min(d, 0.), d*d
            stats[i, K], stats[i, S], stats[i, Q] = high[i], high[i]*d, high[i]*d*d
        for node in range(shape[1]):
            _grow(bins, stats, membership, t, node, n_bins, mode, lam if t else 0.,
                  eta, l2, l1, min_rows, features, borders, values, margins)
        for i in range(len(labels)):
            previous[i] = values[t, membership[i]]
            margins[i] += previous[i]
    return features, borders, values


@njit(cache=True)
def _apply(bins, features, borders, values):
    ids = np.empty((len(bins), len(features)), dtype=np.int32)
    inc = np.empty(ids.shape)
    for i in range(len(bins)):
        for t in range(len(features)):
            node = 0
            while features[t, node] >= 0:
                node = 2*node+1+int(bins[i, features[t, node]] > borders[t, node])
            ids[i, t], inc[i, t] = node, values[t, node]
    return ids, inc


def _bin(X, thresholds):
    X = np.asarray(X, float)
    if (X.ndim != 2 or not X.size or X.shape[1] != len(thresholds)
            or not np.isfinite(X).all()):
        raise ValueError("Invalid features")
    return np.column_stack([np.searchsorted(b, x, side="left")
                            for b, x in zip(thresholds, X.T, strict=True)]).astype(np.int32)


@dataclass
class Booster:
    thresholds: tuple
    features: np.ndarray
    borders: np.ndarray
    values: np.ndarray

    def trace(self, X):
        return _apply(_bin(X, self.thresholds), self.features, self.borders, self.values)

    def margin(self, X):
        return self.trace(X)[1].sum(axis=1)


def fit(X, y, *, mode="standard", lam=0., eta=.12, l2=3., l1=0.,
        rounds=64, depth=3, min_rows=8, n_bins=16, high=None):
    """Deterministic numeric binary log-loss model, initialized at zero."""
    X, y = np.asarray(X, float), np.ascontiguousarray(y, dtype=float)
    if (X.ndim != 2 or not X.size or not np.isfinite(X).all()
            or y.shape != (len(X),) or not np.isin(y, [0, 1]).all()):
        raise ValueError("Invalid training data")
    if (mode not in MODES or not np.isfinite([lam, eta, l1, l2]).all() or lam < 0
            or not 0 < eta <= 1 or l2 <= 0 or l1 < 0 or min_rows < 1
            or not 1 <= depth <= 10 or rounds < 1 or n_bins < 2):
        raise ValueError("Invalid tree settings")
    if high is None:
        if mode == "business":
            raise ValueError("business requires training-segment flags")
        high = np.zeros(len(y))
    high = np.ascontiguousarray(high, dtype=float)
    if high.shape != y.shape or not np.isin(high, [0, 1]).all():
        raise ValueError("Invalid high flags")
    grid = np.quantile(X, np.arange(1, n_bins)/n_bins, axis=0, method="lower")
    thresholds = tuple(np.unique(b) for b in grid.T)
    return Booster(thresholds, *_train(_bin(X, thresholds), y, high, n_bins, rounds, depth,
                                       min_rows, MODES.index(mode), float(lam), float(eta),
                                       float(l2), float(l1)))

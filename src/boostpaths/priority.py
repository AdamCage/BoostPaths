"""Numerical binary booster for the split-priority experiments (026–027).

Growth changes the queue, history changes the price of *every* threshold.
Leaves always store ordinary shrunken Newton increments. No extra input is
needed at prediction time. Uses the project's env/regularization environment.
"""
from dataclasses import dataclass
from numbers import Integral

import numpy as np
from numba import njit
from scipy.special import expit

from .trajectory import _bin

MODES = ("standard", "history", "zero", "shuffle")
EVENTS = ("same", "other_split", "other_leaf", "stop")
_EPS = 1e-12


@njit(cache=True)
def _scan(bins, ids, stats, n_bins, eta, l2, min_rows, lam, cutoff):
    """Best eligible (gain, feature, bin) for each rule in *this* leaf.

    stats columns are count, gradient, Hessian, previous step, shuffled step.
    Compute histogram sums only once, and compare the same candidates.
    """
    best = np.full(4, cutoff)
    feat = np.full(4, -1, np.int32)
    cut = np.full(4, -1, np.int32)
    total = np.zeros(5)
    for i in ids:
        for k in range(5):
            total[k] += stats[i, k]
    vp = -eta * total[1] / (total[2] + l2)
    if len(ids) < 2 * min_rows:
        return vp, best, feat, cut
    hist = np.empty((n_bins, 5))
    left = np.empty(5)
    for j in range(bins.shape[1]):
        hist.fill(0.)
        for i in ids:
            b = bins[i, j]
            for k in range(5):
                hist[b, k] += stats[i, k]
        left.fill(0.)
        for b in range(n_bins - 1):
            if hist[b, 0] == 0:
                continue
            for k in range(5):
                left[k] += hist[b, k]
            nl, nr = left[0], total[0] - left[0]
            if nl < min_rows or nr < min_rows:
                continue
            gl, gr = left[1], total[1] - left[1]
            hl, hr = left[2], max(0., total[2] - left[2])
            vl, vr = -eta * gl / (hl + l2), -eta * gr / (hr + l2)
            gain = .5 * (total[1] * vp - gl * vl - gr * vr)
            if gain <= cutoff:
                continue  # no nonnegative penalty can rescue this candidate
            dr0 = nl * vl**2 + nr * vr**2 - total[0] * vp**2
            # sum(d^2) cancels. The cross term is evaluated separately for
            # true and shuffled previous increments, on the same partition.
            dr = dr0 - 2 * ((vl - vr) * left[3] + (vr - vp) * total[3])
            ds = dr0 - 2 * ((vl - vr) * left[4] + (vr - vp) * total[4])
            scores = (gain, gain - .5 * lam * max(0., dr),
                      gain - .5 * lam * max(0., dr0),
                      gain - .5 * lam * max(0., ds))
            for rule in range(4):
                if scores[rule] > best[rule]:
                    best[rule], feat[rule], cut[rule] = scores[rule], j, b
    return vp, best, feat, cut


@njit(cache=True)
def _winner(features, depths, best, active, rule, depth_first, cutoff):
    """Only accepted gains compete. Strict comparison preserves creation order."""
    winner = -1
    for node in range(active):
        if features[node] != -1 or best[node, rule] <= cutoff:
            continue
        if winner == -1:
            winner = node
        elif depth_first and depths[node] != depths[winner]:
            if depths[node] < depths[winner]:
                winner = node
        elif best[node, rule] > best[winner, rule]:
            winner = node
    return winner


@njit(cache=True)
def _tree(bins, stats, n_bins, eta, l2, min_rows, lam, cutoff, mode, depth_first,
          audit, features, borders, children, values, depths, events):
    size = len(features)
    best = np.empty((size, 4))
    feat = np.empty((size, 4), np.int32)
    cut = np.empty((size, 4), np.int32)
    membership = np.zeros(len(bins), np.int32)
    depths[0] = 0
    active, first_new = 1, 0
    while True:
        # Older open leaves still have the same rows, derivatives and prices.
        for node in range(first_new, active):
            ids = np.where(membership == node)[0]
            values[node], best[node], feat[node], cut[node] = _scan(
                bins, ids, stats, n_bins, eta, l2, min_rows, lam, cutoff)
        if active == size:
            break
        current = _winner(features, depths, best, active, mode, depth_first, cutoff)
        if current < 0:
            break
        j, b = feat[current, mode], cut[current, mode]
        if audit:
            for rule in range(1, 4):
                alternative = _winner(features, depths, best, active, rule, depth_first, cutoff)
                if alternative == -1:
                    event = 3
                elif alternative != current:
                    event = 2
                elif feat[current, rule] != j or cut[current, rule] != b:
                    event = 1
                else:
                    event = 0
                events[rule - 1, event] += 1
        features[current], borders[current], children[current] = j, b, active
        depths[active:active+2] = depths[current] + 1
        for i in range(len(bins)):
            if membership[i] == current:
                membership[i] = active + int(bins[i, j] > b)
        first_new, active = active, active + 2
    return values[membership]


@njit(cache=True)
def _trace(bins, features, borders, children, values):
    ids = np.empty((len(bins), len(features)), np.int32)
    inc = np.empty(ids.shape)
    for i in range(len(bins)):
        for t in range(len(features)):
            node = 0
            while features[t, node] != -1:
                right = bins[i, features[t, node]] > borders[t, node]
                node = children[t, node] + int(right)
            ids[i, t] = node
            inc[i, t] = values[t, node]
    return ids, inc


@dataclass
class PriorityBooster:
    thresholds: tuple
    features: np.ndarray
    borders: np.ndarray
    children: np.ndarray
    values: np.ndarray
    depths: np.ndarray
    events: np.ndarray

    def trace(self, X):
        """Return leaf IDs and actual logit increments, both of shape (n, T)."""
        return _trace(_bin(X, self.thresholds), self.features, self.borders,
                      self.children, self.values)

    def margin(self, X):
        return self.trace(X)[1].sum(axis=1)


def fit(X, y, *, mode="standard", lam=0., growth="leaf", eta=.1, l2=3.,
        rounds=64, leaves=8, min_rows=8, n_bins=16, min_gain=0., seed=0,
        audit_lam=None):
    """Fit numerical trees from zero. Input X must be finite, y binary.

    'leaf' chooses by score, 'depth' by minimum depth then score. With
    audit_lam, compare all three alternative rules at every standard decision
    from tree two, storing event counts by (tree, MODES[1:], EVENTS).
    """
    X, y = np.asarray(X, float), np.asarray(y, float)
    if (X.ndim != 2 or not X.size or not np.isfinite(X).all()
            or y.shape != (len(X),) or not np.isin(y, [0, 1]).all()):
        raise ValueError("Invalid training data")
    if (mode not in MODES or growth not in ("leaf", "depth")
            or not np.isfinite([lam, eta, l2, min_gain]).all()
            or min_gain < 0 or lam < 0 or not 0 < eta <= 1 or l2 <= 0
            or any(isinstance(v, bool) or not isinstance(v, Integral) or v < 1
                   for v in (rounds, leaves, min_rows, n_bins)) or n_bins < 2):
        raise ValueError("Invalid tree settings")
    if audit_lam is not None:
        if mode != "standard" or not np.isfinite(audit_lam) or audit_lam < 0:
            raise ValueError("Audit requires standard growth and a nonnegative charge")
        lam = audit_lam
    grid = np.quantile(X, np.arange(1, n_bins) / n_bins, axis=0, method="lower")
    thresholds = tuple(np.unique(b) for b in grid.T)
    bins = _bin(X, thresholds)
    shape = (rounds, 2 * leaves - 1)
    features, borders, children, depths = (np.full(shape, -1, np.int32) for _ in range(4))
    values = np.zeros(shape)
    events = np.zeros((rounds, 3, 4), np.int32)
    rng = np.random.default_rng(seed)
    margin = np.zeros(len(y))
    stats = np.zeros((len(y), 5))
    stats[:, 0] = 1.
    for t in range(rounds):
        p = expit(margin)
        stats[:, 1] = p - y
        stats[:, 2] = p * (1. - p)
        if t and (mode == "shuffle" or audit_lam is not None):
            stats[:, 4] = rng.permutation(stats[:, 3])
        step = _tree(bins, stats, n_bins, float(eta), float(l2), min_rows,
                     float(lam) if t else 0., float(min_gain) + _EPS, MODES.index(mode),
                     growth == "depth", audit_lam is not None and t > 0,
                     features[t], borders[t], children[t], values[t], depths[t], events[t])
        margin += step
        stats[:, 3] = step
    return PriorityBooster(thresholds, features, borders, children, values, depths, events)

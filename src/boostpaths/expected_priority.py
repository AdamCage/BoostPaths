"""032. Price each split by its expected rectified charge under spherical noise.

The expectation is taken for a fixed candidate under an unselected noise draw.
The same vector is shared within a random tree, so this is not the conditional
mean after learning which splits won earlier in that tree.
"""
from functools import lru_cache
from numbers import Integral

import numpy as np
from numba import njit
from scipy.special import betaln, betaincc, expit

from . import priority
from .random_priority import _noise
from .trajectory import _bin

RESOLUTION = 4096


@lru_cache(maxsize=32)
def _table(n, resolution=RESOLUTION):
    """Uniform interpolation of E[(x+U)+] - x+ for x >= 0. U has variance 1."""
    m = n - 1
    if m < 3:  # small n handled analytically below
        return np.zeros(2), 1.
    end = min(np.sqrt(m), 10.)
    segments = int(np.ceil(end * resolution))
    x = np.linspace(0., end, segments + 1)
    power = .5 * (m-1)
    c = np.exp(-betaln(.5, power)) / np.sqrt(m)
    ratio = np.minimum(x*x/m, 1.)
    tail = .5 * betaincc(.5, power, ratio)
    excess = c * m / (m-1) * (1.-ratio)**power - x * tail
    excess = np.maximum(0., excess)
    excess[-1] = 0.
    return excess, float(segments / end)


@njit(cache=True)
def _positive(d, scale, n, table, inverse):
    """Expected positive part of d + scale * U. No large d/scale products."""
    base = max(d, 0.)
    if scale <= 0. or n < 2:
        return base
    x = abs(d) / scale
    if n == 2:  # sphere in one dimension, U is equiprobable +/-1
        return base + .5 * scale * max(0., 1.-x)
    if n == 3:  # circle, arcsine density with integrable boundary singularity
        if x >= np.sqrt(2.):
            return base
        extra = (np.sqrt(2.-x*x) - x * np.arccos(x / np.sqrt(2.))) / np.pi
        return base + scale * max(0., extra)
    t = x * inverse
    if t >= len(table)-1:
        return base
    j = int(t)
    return base + scale * (table[j] + (t-j) * (table[j+1] - table[j]))


@njit(cache=True)
def _scan(bins, ids, stats, n_bins, eta, l2, min_rows, lam, amp, cutoff,
          table, inverse, audit):
    """Indices 0,1,2 refer to standard, expected and (for audit) gaussian."""
    best = np.full(3, cutoff)
    feat = np.full(3, -1, np.int32)
    cut = np.full(3, -1, np.int32)
    n = len(bins)  # all training rows, including those outside the parent
    total = np.zeros(4)
    for i in ids:
        for k in range(4):
            total[k] += stats[i, k]
    vp = -eta * total[1] / (total[2] + l2)
    if len(ids) < 2*min_rows:
        return vp, best, feat, cut
    hist = np.empty((n_bins, 4))
    left = np.empty(4)
    for j in range(bins.shape[1]):
        hist.fill(0.)
        for i in ids:
            b = bins[i, j]
            for k in range(4):
                hist[b, k] += stats[i, k]
        left.fill(0.)
        for b in range(n_bins-1):
            if hist[b, 0] == 0:
                continue
            for k in range(4):
                left[k] += hist[b, k]
            nl, nr = left[0], total[0] - left[0]
            if nl < min_rows or nr < min_rows:
                continue
            gl, gr = left[1], total[1] - left[1]
            hl, hr = left[2], max(0., total[2] - left[2])
            vl, vr = -eta * gl / (hl + l2), -eta * gr / (hr + l2)
            gain = .5 * (total[1] * vp - gl * vl - gr * vr)
            if gain <= cutoff:
                continue
            d = nl * vl**2 + nr * vr**2 - total[0] * vp**2
            if audit:
                if gain > best[0]:
                    best[0], feat[0], cut[0] = gain, j, b
                draw = d - 2 * ((vl - vr) * left[3] + (vr - vp) * total[3])
                sampled = gain - .5 * lam * max(0., draw)
                if sampled > best[2]:
                    best[2], feat[2], cut[2] = sampled, j, b
            # A nonnegative charge cannot improve on an already higher score.
            if gain <= best[1]:
                continue
            wl, wr = vl - vp, vr - vp
            mean_w = (nl*wl + nr*wr) / n
            centered = (nl * (wl-mean_w)**2 + nr * (wr-mean_w)**2
                        + (n-total[0]) * mean_w**2)
            scale = 2 * amp * np.sqrt(n/(n-1) * centered)
            expected = gain - .5 * lam * _positive(d, scale, n, table, inverse)
            if expected > best[1]:
                best[1], feat[1], cut[1] = expected, j, b
    return vp, best, feat, cut


@njit(cache=True)
def _tree(bins, stats, n_bins, eta, l2, min_rows, lam, amp, cutoff, table, inverse,
          depth_first, audit, features, borders, children, values, depths, events):
    size = len(features)
    best = np.empty((size, 3))
    feat = np.empty((size, 3), np.int32)
    cut = np.empty((size, 3), np.int32)
    membership = np.zeros(len(bins), np.int32)
    winners = np.empty(3, np.int32)
    depths[0] = 0
    active, first_new = 1, 0
    while True:
        for node in range(first_new, active):
            ids = np.where(membership == node)[0]
            values[node], best[node], feat[node], cut[node] = _scan(
                bins, ids, stats, n_bins, eta, l2, min_rows, lam, amp, cutoff,
                table, inverse, audit)
        if active == size:
            break
        rule = 0 if audit else 1
        current = priority._winner(features, depths, best, active, rule, depth_first, cutoff)
        if current == -1:
            break
        if audit:
            winners[0] = current
            for a in range(1, 3):
                winners[a] = priority._winner(features, depths, best, active,
                                              a, depth_first, cutoff)
            for slot, pair in enumerate(((0, 1), (0, 2), (1, 2))):
                a, b = pair
                u, v = winners[a], winners[b]
                if u == -1 or v == -1:
                    event = 0 if u == v else 3
                elif u != v:
                    event = 2
                elif feat[u, a] != feat[v, b] or cut[u, a] != cut[v, b]:
                    event = 1
                else:
                    event = 0
                events[slot, event] += 1
        j, b = feat[current, rule], cut[current, rule]
        features[current], borders[current], children[current] = j, b, active
        depths[active:active+2] = depths[current] + 1
        for i in range(len(bins)):
            if membership[i] == current:
                membership[i] = active + int(bins[i, j] > b)
        first_new, active = active, active + 2
    return values[membership]


def fit(X, y, *, mode="expected", k=.5, lam=.5, growth="leaf", eta=.1, l2=3.,
        rounds=64, leaves=8, min_rows=8, n_bins=16, min_gain=0., seed=0, audit=False,
        resolution=RESOLUTION):
    """Fit the deterministic expectation rule, or audit fixed standard states.

    With audit=True events[:, i, :] compares (standard, expected), (standard,
    gaussian), (expected, gaussian), in this order, at the same decisions.
    The seed affects the audit only.
    """
    X, y = np.asarray(X, float), np.asarray(y, float)
    if (X.ndim != 2 or not X.size or not np.isfinite(X).all()
            or y.shape != (len(X),) or not np.isin(y, [0, 1]).all()):
        raise ValueError("Invalid training data")
    if (mode != "expected" or growth not in ("leaf", "depth")
            or not np.isfinite([lam, eta, l2, min_gain, k]).all()
            or min_gain < 0 or lam < 0 or k < 0 or not 0 < eta <= 1 or l2 <= 0
            or any(isinstance(v, bool) or not isinstance(v, Integral) or v < 1
                   for v in (rounds, leaves, min_rows, n_bins, resolution)) or n_bins < 2):
        raise ValueError("Invalid tree settings")
    grid = np.quantile(X, np.arange(1, n_bins) / n_bins, axis=0, method="lower")
    thresholds = tuple(np.unique(b) for b in grid.T)
    bins = _bin(X, thresholds)
    shape = (rounds, 2 * leaves - 1)
    features, borders, children, depths = (np.full(shape, -1, np.int32) for _ in range(4))
    values = np.zeros(shape)
    events = np.zeros((rounds, 3, 4), np.int32)
    rng = np.random.default_rng(seed) if audit else None
    margin = np.zeros(len(y))
    stats = np.zeros((len(y), 4))
    stats[:, 0] = 1.
    table, inverse = _table(len(y), resolution)
    for t in range(rounds):
        p = expit(margin)
        stats[:, 1] = p - y
        stats[:, 2] = p * (1. - p)
        if audit and t:
            stats[:, 3] = k * eta * _noise(len(y), rng)
        step = _tree(
            bins, stats, n_bins, float(eta), float(l2), min_rows, float(lam) if t else 0.,
            float(k*eta), float(min_gain) + priority._EPS, table, inverse,
            growth == "depth", audit and t > 0, features[t], borders[t], children[t],
            values[t], depths[t], events[t])
        margin += step
    return priority.PriorityBooster(thresholds, features, borders, children, values, depths, events)

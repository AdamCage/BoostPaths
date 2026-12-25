"""034. Average rectified split charges over permutations before taking the maximum."""
from numbers import Integral

import numpy as np
from numba import njit
from scipy.special import expit

from . import priority
from .trajectory import _bin


def _permutations(previous, first, extra, buffer):
    """Draw once per tree, sharing each column across all candidate splits.

    The leading stream uses exactly one permutation per round, independent of
    the number of auxiliary draws. NumPy permutes each auxiliary row in turn.
    """
    buffer[0] = first.permutation(previous)
    if len(buffer) > 1:
        repeated = np.broadcast_to(previous, buffer[1:].shape)
        extra.permuted(repeated, axis=1, out=buffer[1:])
    return np.ascontiguousarray(buffer.T)


@njit(cache=True)
def _scan(bins, ids, g, h, draws, n_bins, eta, l2, min_rows, lam, cutoff, terminal):
    """Scan ordinary histograms first. Prune only by a nonnegative-charge bound."""
    gp, hp = 0., 0.
    for i in ids:
        gp += g[i]
        hp += h[i]
    vp = -eta * gp / (hp + l2)
    best, feat, cut = cutoff, -1, -1
    if terminal or len(ids) < 2 * min_rows:
        return vp, best, feat, cut
    m = draws.shape[1]
    total = np.zeros(m)
    for i in ids:
        for r in range(m):
            total[r] += draws[i, r]
    hist = np.empty((n_bins, 3))
    # Keep the draws contiguous in the innermost loop. For an entire feature
    # with no viable ordinary gain the expensive histogram is never built.
    mass = np.empty((n_bins, m))
    prefix = np.empty(m)
    for j in range(bins.shape[1]):
        hist.fill(0.)
        for i in ids:
            b = bins[i, j]
            hist[b, 0] += 1.
            hist[b, 1] += g[i]
            hist[b, 2] += h[i]
        nl, gl, hl = 0., 0., 0.
        start = 0
        for b in range(n_bins-1):
            if hist[b, 0] == 0:
                continue
            nl += hist[b, 0]
            gl += hist[b, 1]
            hl += hist[b, 2]
            nr = len(ids) - nl
            if nr < min_rows:
                break
            if nl < min_rows:
                continue
            gr, hr = gp - gl, max(0., hp - hl)
            vl, vr = -eta * gl / (hl + l2), -eta * gr / (hr + l2)
            gain = .5 * (gp * vp - gl * vl - gr * vr)
            if gain <= best:
                continue
            if lam > 0.:
                if start == 0:
                    mass.fill(0.)
                    prefix.fill(0.)
                    for i in ids:
                        k = bins[i, j]
                        for r in range(m):
                            mass[k, r] += draws[i, r]
                for k in range(start, b+1):
                    for r in range(m):
                        prefix[r] += mass[k, r]
                start = b+1
                d0 = nl * vl**2 + nr * vr**2 - len(ids) * vp**2
                positive = 0.
                for r in range(m):
                    dr = d0 - 2 * ((vl - vr) * prefix[r] + (vr - vp) * total[r])
                    positive += max(0., dr)
                gain -= .5 * lam * (positive / m)
            if gain > best:
                best, feat, cut = gain, j, b
    return vp, best, feat, cut


@njit(cache=True)
def _tree(bins, g, h, draws, n_bins, eta, l2, min_rows, lam, cutoff, depth_first,
          features, borders, children, values, depths):
    size = len(features)
    best = np.empty((size, 1))
    feat = np.empty(size, np.int32)
    cut = np.empty(size, np.int32)
    membership = np.zeros(len(bins), np.int32)
    depths[0] = 0
    active, first_new = 1, 0
    while True:
        for node in range(first_new, active):
            ids = np.where(membership == node)[0]
            values[node], best[node, 0], feat[node], cut[node] = _scan(
                bins, ids, g, h, draws, n_bins, eta, l2, min_rows, lam, cutoff, active == size)
        if active == size:
            break
        current = priority._winner(features, depths, best, active, 0, depth_first, cutoff)
        if current == -1:
            break
        j, b = feat[current], cut[current]
        features[current], borders[current], children[current] = j, b, active
        depths[active:active+2] = depths[current] + 1
        for i in range(len(bins)):
            if membership[i] == current:
                membership[i] = active + int(bins[i, j] > b)
        first_new, active = active, active + 2
    return values[membership]


def fit(X, y, *, draws=1, seed=0, lam=.5, growth="leaf", eta=.1, l2=3.,
        rounds=64, leaves=8, min_rows=8, n_bins=16, min_gain=0.):
    """Fit one ensemble. Every tree shares one matrix of permuted previous steps.

    The arithmetic mean is over the positive parts of curvature increments,
    separately for each threshold. Model output remains a PriorityBooster.
    """
    X, y = np.asarray(X, float), np.asarray(y, float)
    if (X.ndim != 2 or not X.size or not np.isfinite(X).all()
            or y.shape != (len(X),) or not np.isin(y, [0, 1]).all()):
        raise ValueError("Invalid training data")
    if (growth not in ("leaf", "depth") or not np.isfinite([lam, eta, l2, min_gain]).all()
            or min_gain < 0 or lam < 0 or not 0 < eta <= 1 or l2 <= 0
            or any(isinstance(v, bool) or not isinstance(v, Integral) or v < 1
                   for v in (rounds, leaves, min_rows, n_bins, draws)) or n_bins < 2
            or isinstance(seed, bool) or not isinstance(seed, Integral) or seed < 0):
        raise ValueError("Invalid tree settings")
    grid = np.quantile(X, np.arange(1, n_bins) / n_bins, axis=0, method="lower")
    thresholds = tuple(np.unique(b) for b in grid.T)
    bins = _bin(X, thresholds)
    shape = (rounds, 2 * leaves - 1)
    features, borders, children, depths = (np.full(shape, -1, np.int32) for _ in range(4))
    values = np.zeros(shape)
    events = np.zeros((rounds, 3, 4), np.int32)
    first = np.random.default_rng(seed)
    extra = np.random.default_rng(np.random.SeedSequence([seed, 34000]))
    margin = np.zeros(len(y))
    buffer = np.empty((draws, len(y)))
    sampled = np.zeros((len(y), 1))
    for t in range(rounds):
        p = expit(margin)
        if t:
            sampled = _permutations(previous, first, extra, buffer)
        previous = _tree(
            bins, p - y, p * (1.-p), sampled, n_bins, float(eta), float(l2), min_rows,
            float(lam) if t else 0., float(min_gain) + priority._EPS, growth == "depth",
            features[t], borders[t], children[t], values[t], depths[t])
        margin += previous
    return priority.PriorityBooster(thresholds, features, borders, children, values, depths, events)

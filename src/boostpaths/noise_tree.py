"""Numerical, best-first binary boosting for the random split experiments.

All modes use identical training-only bin edges and ordinary Newton leaf values.
Only the within-leaf proposal and (for deletion penalties) its priority differ.
"""
from dataclasses import dataclass
from numbers import Integral

import numpy as np
from numba import njit

from .noise_kernel import MODES, select


_SHARED, _QUADRATIC = MODES.index("shared"), MODES.index("quadratic")
_INDEPENDENT, _UNIFORM, _EXTRA = (MODES.index(m) for m in ("independent", "uniform", "extra"))


@dataclass(frozen=True)
class Prepared:
    train: np.ndarray
    query: np.ndarray
    thresholds: tuple
    k: int


def _integer(value, low=1):
    return isinstance(value, Integral) and not isinstance(value, bool) and value >= low


def prepare(x, query, k=16):
    """Map numeric observations to at most k bins per feature, with ties on the left."""
    x, query = np.asarray(x, dtype=np.float64), np.asarray(query, dtype=np.float64)
    if (x.ndim != 2 or not x.size or query.ndim != 2 or query.shape[1] != x.shape[1]
            or not np.isfinite(x).all() or not np.isfinite(query).all()):
        raise ValueError("Expected finite train and query matrices of equal width")
    if not _integer(k, 2) or k > 16:
        raise ValueError("k must be an integer in [2, 16]")
    grid = np.quantile(x, np.arange(1, k) / k, axis=0, method="lower")
    cuts = tuple(np.unique(col[col < high]) for col, high in zip(grid.T, x.max(axis=0), strict=True))
    train = np.empty(x.shape, dtype=np.uint8, order="F")
    test = np.empty(query.shape, dtype=np.uint8)
    for j, edge in enumerate(cuts):
        train[:, j] = np.searchsorted(edge, x[:, j], side="left")
        test[:, j] = np.searchsorted(edge, query[:, j], side="left")
    return Prepared(train, test, cuts, int(k))


def _ratio(a, b):
    return np.divide(a, b, where=b > 0, out=np.zeros_like(a, dtype=float))


@dataclass(frozen=True)
class Fit:
    """Cumulative statistics at each requested prefix, including the first failed root.

    Counts and gains refer to executed splits. 'changed' compares with the
    ordinary winner in the same leaf, 'queue_changed' also includes leaf changes.
    'scanned' counts calls to select and 'rejected' counts those returning no
    split despite positive ordinary gain. Undefined ratios are reported as zero.
    """
    steps: tuple
    logits: np.ndarray
    trees: np.ndarray
    leaves: np.ndarray
    splits: np.ndarray
    changed: np.ndarray
    q_best: np.ndarray
    q_selected: np.ndarray
    admitted: np.ndarray
    candidates: np.ndarray
    feature_counts: np.ndarray
    queue_changed: np.ndarray
    queue_q_best: np.ndarray
    scanned: np.ndarray
    rejected: np.ndarray

    @property
    def changed_fraction(self):
        return _ratio(self.changed, self.splits)

    @property
    def q_deficit(self):
        return self.q_best - self.q_selected

    @property
    def relative_q_deficit(self):
        return _ratio(self.q_deficit, self.q_best)

    @property
    def mean_admitted(self):
        return _ratio(self.admitted, self.splits)

    @property
    def feature_frequency(self):
        return _ratio(self.feature_counts, self.splits[:, None])


@njit(cache=True)
def _grow(x, g, h, k, mode, eps, tau, l2, eta, nmin, hmin, max_depth, rng,
          features, borders, left, values, counts, gains, usage, margin):
    n, p = x.shape
    size = len(features)
    xi = rng.standard_normal(n) if mode == _SHARED or mode == _QUADRATIC else np.empty(0)
    empty = np.empty((0, 0))
    membership = np.zeros(n, np.int32)
    depths = np.zeros(size, np.int32)
    # Each leaf is evaluated once. Its proposal stays frozen while its
    # siblings compete. Strict comparisons preserve order of creation.
    proposals = [(-1, -1, 0., 0., 0., 0, 0, -1, -1) for _ in range(size)]
    start, active = 0, 1
    while True:
        for node in range(start, active):
            ids = np.flatnonzero(membership == node)
            grad = hess = 0.
            for i in ids:
                grad += g[i]
                hess += h[i]
            values[node] = -eta * grad / (hess + l2) if hess + l2 > 0 else 0.
            if (active == size or depths[node] >= max_depth or len(ids) < 2*nmin
                    or hess < 2*hmin):
                continue
            draws = empty
            if mode == _INDEPENDENT:
                draws = rng.standard_normal((p, k))
            elif mode == _UNIFORM or mode == _EXTRA:
                draws = rng.random((p, k))
            proposal = select(x, ids, g, h, xi, k, mode, eps, tau, l2, nmin, hmin, draws)
            proposals[node] = proposal
            counts[4] += 1
            if proposal[0] < 0 and proposal[4] > 0.:
                counts[5] += 1
        if active == size:
            break
        current, reference = -1, -1
        for node in range(active):
            if features[node] >= 0:
                continue
            item = proposals[node]
            if item[0] >= 0 and (current < 0 or item[3] > proposals[current][3]):
                current = node
            if item[4] > 0. and (reference < 0 or item[4] > proposals[reference][4]):
                reference = node
        if current < 0:
            break
        j, b, q, _, best, admitted, feasible, j0, b0 = proposals[current]
        changed = (j != j0 or b != b0)
        counts[0] += int(changed)
        counts[1] += int(changed or current != reference)
        counts[2] += admitted
        counts[3] += feasible
        gains[0] += best
        gains[1] += q
        gains[2] += proposals[reference][4]
        usage[j] += 1
        features[current], borders[current], left[current] = j, b, active
        depths[active] = depths[active+1] = depths[current] + 1
        for i in range(n):
            if membership[i] == current:
                membership[i] = active + int(x[i, j] > b)
        start, active = active, active + 2
    if active == 1:
        return False
    for i in range(n):
        margin[i] += values[membership[i]]
    return True


@njit(cache=True)
def _predict(x, steps, base, completed, features, borders, left, values):
    """Traverse each fitted tree once per query row, retaining only requested logits."""
    scores = np.empty((len(x), len(steps)))
    for i in range(len(x)):
        margin = base
        t = 0
        for s in range(len(steps)):
            while t < min(steps[s], completed):
                node = 0
                while features[t, node] >= 0:
                    j = features[t, node]
                    node = left[t, node] + int(x[i, j] > borders[t, node])
                margin += values[t, node]
                t += 1
            scores[i, s] = margin
    return scores


@njit(cache=True)
def _fit(x, y, query, steps, base, k, mode, eps, tau, l2, eta, nmin, hmin, depth, leaves, rng):
    n, p = x.shape
    rounds = steps[-1]
    shape = (rounds, 2*leaves-1)
    features = np.full(shape, -1, np.int32)
    borders = np.empty(shape, np.uint8)
    left = np.empty(shape, np.int32)
    values = np.empty(shape)
    counts = np.zeros((rounds, 6), np.int64)
    gains = np.zeros((rounds, 3))
    usage = np.zeros((rounds, p), np.int64)
    margin = np.full(n, base)
    g, h = np.empty(n), np.empty(n)
    completed = 0
    for t in range(rounds):
        for i in range(n):
            e = np.exp(-abs(margin[i]))
            pr = (1. if margin[i] >= 0 else e) / (1. + e)
            g[i] = pr - y[i]
            h[i] = pr * (1. - pr)
        if not _grow(x, g, h, k, mode, eps, tau, l2, eta, nmin, hmin, depth, rng,
                     features[t], borders[t], left[t], values[t], counts[t], gains[t], usage[t], margin):
            break
        completed += 1
    logits = _predict(query, steps, base, completed, features, borders, left, values)
    return logits, completed, counts, gains, usage


def fit(prepared, y, mode, seed, steps=(5, 20, 80), *, depth=3, leaves=6, min_data=10,
        min_hessian=1., l2=3., eta=.07, epsilon=.1, tau=.25):
    """Fit paired numeric trees with a common Gaussian row vector per tree where required.

    No successful split at the root terminates the ensemble in every mode.
    Steps count trees starting at one. Later prefixes retain the final logits.
    """
    x, query = prepared.train, prepared.query
    y = np.asarray(y, dtype=np.float64)
    steps = tuple(steps)
    if y.shape != (len(x),) or not np.isin(y, [0., 1.]).all():
        raise ValueError("Expected one binary label per training row")
    if (mode not in MODES or not _integer(seed, 0) or seed >= 2**31
            or not all(_integer(v) for v in (depth, leaves, min_data))
            or not np.isfinite([min_hessian, l2, eta, epsilon, tau]).all()
            or min_hessian < 0 or l2 < 0 or not 0 < eta <= 1 or not 0 <= epsilon <= 1 or tau < 0):
        raise ValueError("Invalid mode, seed or tree settings")
    if (not steps or not all(_integer(t) for t in steps)
            or any(t >= u for t, u in zip(steps, steps[1:]))):
        raise ValueError("Steps must be strictly increasing positive integers")
    times = np.asarray(steps, dtype=np.int64)
    events = y.sum()
    single = events == 0 or events == len(y)
    prob = (events+.5) / (len(y)+1) if single else events / len(y)
    base = float(np.log(prob / (1. - prob)))
    if single:
        logits = np.full((len(query), len(steps)), base)
        completed = 0
        counts = np.zeros((len(steps), 6), dtype=np.int64)
        gains = np.zeros((len(steps), 3))
        usage = np.zeros((len(steps), x.shape[1]), dtype=np.int64)
    else:
        logits, completed, counts, gains, usage = _fit(
            x, np.ascontiguousarray(y), query, times, base, prepared.k, MODES.index(mode),
            float(epsilon), .25 if mode == "uniform" else float(tau), float(l2), float(eta),
            int(min_data), float(min_hessian), int(depth), min(int(leaves), len(y)),
            np.random.default_rng(int(seed)))
        counts = np.cumsum(counts, axis=0)[times-1]
        gains = np.cumsum(gains, axis=0)[times-1]
        usage = np.cumsum(usage, axis=0)[times-1]
    if not np.isfinite(logits).all():
        raise FloatingPointError("Non-finite query logits")
    trees = np.minimum(times, completed)
    splits = usage.sum(axis=1)
    return Fit(steps, logits, trees, trees+splits, splits, counts[:, 0], gains[:, 0],
               gains[:, 1], counts[:, 2], counts[:, 3], usage, counts[:, 1],
               gains[:, 2], counts[:, 4], counts[:, 5])

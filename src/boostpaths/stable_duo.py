"""Entropy-constrained path weights and mean-preserving projection for DuoTableBoost."""
from numbers import Real

import numpy as np
from scipy.special import softmax

from .branch_table import _move
from .duo_table import DuoTableBoost, GridTree, _product
from .partition_table import _detail, _encode


def _positive(value, label):
    if (isinstance(value, bool) or not isinstance(value, Real) or not np.isfinite(value) or value < 0):
        raise ValueError(f"{label} must be finite and nonnegative")


def entropy_weights(losses, slack):
    """Maximize entropy given a bound on mean excess validation loss of selected paths."""
    _positive(slack, "slack")
    v = np.asarray(losses, dtype=float)
    if v.ndim != 1 or not v.size or not np.isfinite(v).all() or np.any(v < 0):
        raise ValueError("Expected finite nonnegative losses")
    gap = v-v.min()
    if slack == 0:
        return (gap == 0)/np.sum(gap == 0)
    if np.mean(gap) <= slack:
        return np.full(len(v), 1./len(v))
    # Normalize by the largest gap to bracket the solution in dimensionless units.
    scale = gap.max()
    d, bound = gap/scale, slack/scale
    lo, hi = 0., 1.
    while softmax(-hi*d) @ d > bound:
        lo, hi = hi, hi*2.
        if not np.isfinite(hi):
            return (gap == 0)/np.sum(gap == 0)
    for _ in range(60):
        beta = (hi+lo)/2.
        if softmax(-beta*d) @ d <= bound:
            hi = beta
        else:
            lo = beta
    return softmax(-hi*d)


def _indices(table, bins, sizes):
    ids = np.zeros(bins.shape[1], np.int64)
    if isinstance(table, GridTree):
        for j, k, route, count in table.gates:
            z = bins[j] if k < 0 else _product(bins[j], bins[k], sizes[j], sizes[k])
            _move(ids, z, route, count)
    else:
        for j, route, count in table.gates:
            _move(ids, bins[j], route, count)
    return ids


def _update(ids, target, width):
    """Ridge fit of the requested logit change under zero empirical mean."""
    n = np.bincount(ids, minlength=width).astype(float)
    g = np.bincount(ids, weights=target, minlength=width)
    return _detail(g, n, 1, width, 2.)


def _calibrate(m, x, groups, slack, threshold):
    """Modify a fresh full-data fit only. The original validation curves stay unchanged."""
    g = np.arange(x.shape[1]) if groups is None else np.asarray(groups)
    if (g.shape != (x.shape[1],) or g.dtype.kind not in "iu" or
            not np.array_equal(np.unique(g), np.arange(len(np.unique(g))))):
        raise ValueError("Expected consecutive field IDs starting at zero")
    g = g.astype(np.int64)
    _positive(threshold, "threshold")
    m.initial_weights_ = m.weights_.copy()
    loss = np.array([v[n-1] for v, n in zip(m.validation_curves_, m.rounds_, strict=True)])
    if slack is not None:
        m.weights_ = entropy_weights(loss, slack)
    m.validation_excess_ = float(m.weights_ @ (loss-loss.min()))
    m.field_retention_ = np.ones(1+g.max())
    m.mean_drift_ = 0.
    if not threshold:
        return m
    rng = np.random.default_rng([m.random_state, 163])
    rows = x[rng.choice(len(x), min(1024, len(x)), replace=False)]
    # Only training rows determine the marginal sizes of field contributions.
    a = m.explain(rows, groups=g, reference=rows[0])[1]
    a += m.explain(rows, groups=g, reference=rows[1])[1]
    a = .5*(a-a.mean(axis=0))
    rms = np.sqrt(np.mean(a*a, axis=0))
    scale = np.sqrt(np.mean(rms*rms))
    if scale <= 1e-14:
        return m
    keep = np.minimum(1., (rms/scale)/threshold)
    m.field_retention_ = keep
    if np.all(keep >= 1.):
        return m
    drift = 0.
    for w, (_, cuts, sizes, tables) in zip(m.weights_, m.estimators_, strict=True):
        bins = _encode(rows, cuts)
        for table in tables:
            phi = np.zeros_like(a)
            for ref in (0, 1):
                table.contribute(phi, bins, bins[:, ref], g)
            target = .5*(phi-phi.mean(axis=0)) @ (keep-1.)
            ids = _indices(table, bins, sizes)
            delta = _update(ids, target, len(table.values))
            table.values += delta
            drift += w*delta[ids].mean()
    m.mean_drift_ = float(drift)
    return m


class StableDuoBoost(DuoTableBoost):
    """Fixed routing family with optional entropy weighting and grouped terminal corrections.

    slack=None keeps the original evidence weights. threshold=0 disables
    leaf changes. The slack bound refers to the convex combination of
    selected single-path losses before refit, not to the test loss.
    """

    def __init__(self, *, n_estimators=96, patience=50, random_state=0, sample=131072,
                 max_bins=128, mode="grid", slack=.0005, threshold=.65):
        super().__init__(n_estimators=n_estimators, patience=patience, random_state=random_state,
                         sample=sample, max_bins=max_bins, mode=mode)
        self.slack = slack
        self.threshold = threshold

    def fit(self, X, y, *, validation_indices=None, groups=None):
        if self.slack is not None:
            _positive(self.slack, "slack")
        _positive(self.threshold, "threshold")
        super().fit(X, y, validation_indices=validation_indices)
        return _calibrate(self, np.asarray(X, dtype=float), groups, self.slack, self.threshold)

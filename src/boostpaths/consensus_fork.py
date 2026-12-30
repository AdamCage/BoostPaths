"""Preserve consensual field effects by projecting disagreement into existing leaves."""
from numbers import Real

import numpy as np

from .fork_table import ForkTableBoost
from .partition_table import _encode
from .stable_duo import _update


def _check(strength, threshold):
    for v in (strength, threshold):
        if isinstance(v, bool) or not isinstance(v, Real) or not np.isfinite(v) or v < 0:
            raise ValueError("Nonnegative finite regularization required")


def retention(effects, weights, strength, threshold):
    """Minimize one quadratic per raw field. Arrays have shape (path, row, field)."""
    _check(strength, threshold)
    w = weights[:, None, None]
    mu = (w*effects).sum(axis=0)
    signal = np.mean(mu*mu, axis=0)
    scatter = np.mean((w*(effects-mu)**2).sum(axis=0), axis=0)
    denominator = signal+strength*scatter
    reliability = np.divide(signal, denominator, out=np.ones_like(signal), where=denominator > 0)
    scale = np.sqrt(np.mean(signal))
    if threshold and scale > 1e-14:
        reliability *= np.minimum(1., (np.sqrt(signal)/scale)/threshold)
    return reliability, signal, scatter


def _fields(groups, d):
    g = np.arange(d) if groups is None else np.asarray(groups)
    if (g.shape != (d,) or g.dtype.kind not in "iu" or
            not np.array_equal(np.unique(g), np.arange(len(np.unique(g))))):
        raise ValueError("Expected consecutive field IDs starting at zero")
    return g.astype(np.int64, copy=False)


def _project(m, x, groups, strength, threshold):
    """One training-only pass to estimate agreement, one to adjust existing leaves."""
    _check(strength, threshold)
    g = _fields(groups, x.shape[1])
    rng = np.random.default_rng([m.random_state, 168])
    rows = x[rng.choice(len(x), min(512, len(x)), replace=False)]
    signals = np.zeros((len(m.weights_), len(rows), int(g.max())+1))
    for out, (_, cuts, _, trees) in zip(signals, m.estimators_, strict=True):
        bins = _encode(rows, cuts)
        for t in trees:
            for j in (0, 1):
                t.contribute(out, bins, bins[:, j], g)
        out -= out.mean(axis=0)
        out *= .5
    keep, energy, noise = retention(signals, m.weights_, strength, threshold)
    m.field_retention_, m.field_energy_, m.field_scatter_ = keep, energy, noise
    drift = np.zeros(len(rows))
    if np.any(keep < 1.):
        for w, (_, cuts, _, trees) in zip(m.weights_, m.estimators_, strict=True):
            bins = _encode(rows, cuts)
            for t in trees:
                phi = np.zeros_like(signals[0])
                for j in (0, 1):
                    t.contribute(phi, bins, bins[:, j], g)
                target = .5*(phi-phi.mean(axis=0)) @ (keep-1.)
                ids = t.indices(bins)
                shift = _update(ids, target, len(t.values))
                t.values += shift
                drift += w*shift[ids]
    m.mean_drift_ = float(drift.mean())
    m.rms_shift_ = float(np.sqrt(np.mean(drift*drift)))
    return m


class ConsensusForkBoost(ForkTableBoost):
    """Post-fit leaf projection using path disagreement in exact grouped contributions."""

    def __init__(self, *, n_estimators=96, patience=50, random_state=0, sample=24576,
                 max_bins=96, geometry="surface", switch=True, max_fields=5, slack=.0005,
                 strength=1., threshold=0.):
        super().__init__(n_estimators=n_estimators, patience=patience, random_state=random_state,
                         sample=sample, max_bins=max_bins, geometry=geometry, switch=switch,
                         max_fields=max_fields, slack=slack)
        self.strength = strength
        self.threshold = threshold

    def fit(self, X, y, *, validation_indices=None, groups=None):
        _check(self.strength, self.threshold)
        super().fit(X, y, validation_indices=validation_indices)
        return _project(self, np.asarray(X, dtype=float), groups, self.strength, self.threshold)

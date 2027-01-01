"""One-sided simultaneous bounds for a fixed dictionary of logit increments."""
from math import log, sqrt
from numbers import Real

import numpy as np
from scipy.special import expit


def _invert(costs, rates, threshold):
    """Solve log(mean(exp(rate*c - cost))) = threshold in normalized units."""
    target = threshold + log(len(rates))
    rates = rates[:, None]
    # One component alone reaches the target at this upper bracket.
    high = ((costs + target) / rates).min(axis=0)
    low = np.zeros_like(high)
    for _ in range(56):
        mid = (low + high) * .5
        below = np.logaddexp.reduce(rates * mid - costs, axis=0) < target
        low = np.where(below, mid, low)
        high = np.where(below, high, mid)
    return high


def penalties(base, directions, y, groups, alpha):
    """Return (minimum, Hoeffding, betting) charges per nonnegative coefficient.

    All values are on the scale of summed log loss. Each integer group ID
    denotes one independent unit, with arbitrary dependence inside the unit.
    The baseline logits and direction matrix must be fixed independently of
    the scoring labels given the construction sample and scoring design.
    Alpha covers this call, including both methods and all supplied columns.
    """
    f, matrix, labels, group = map(np.asarray, (base, directions, y, groups))
    if (f.ndim != 1 or not f.size or matrix.ndim != 2 or matrix.shape[0] != f.size
            or f.dtype.kind not in "biuf" or matrix.dtype.kind not in "biuf"
            or not np.isfinite(f).all() or not np.isfinite(matrix).all()):
        raise ValueError("Expected finite baseline (n,) and directions (n,m)")
    if labels.shape != f.shape or labels.dtype.kind not in "biuf" or not np.isin(labels, [0, 1]).all():
        raise ValueError("Expected binary 0/1 scoring labels")
    if group.shape != f.shape or group.dtype.kind not in "iu":
        raise ValueError("Expected one integer group ID per row")
    if not isinstance(alpha, Real) or not 0 < float(alpha) < 1:
        raise ValueError("Expected 0 < alpha < 1")
    m = matrix.shape[1]
    if not m:
        return np.zeros(0), np.zeros(0), np.zeros(0)
    ids = np.unique(group, return_inverse=True)[1]
    sign = 2.*labels - 1.
    f = f.astype(np.float64, copy=False)
    p, complement = expit(f), expit(-f)
    threshold = log(2*m) - log(float(alpha))
    rates = sqrt(8*threshold) * 2.**np.arange(-3, 6)
    norms, observed = np.zeros(m), np.zeros(m)
    costs = np.zeros((len(rates), m))
    for j in range(m):
        d = matrix[:, j].astype(np.float64, copy=False)
        scale = np.abs(d).max()
        if not scale:
            continue
        # Normalize by ||(sum_{i in g} |d_i|)_g||_2. Scale first to
        # avoid squaring extreme raw logits. No (groups x m) table needed.
        d = d / scale
        widths = np.bincount(ids, weights=np.abs(d))
        norm = sqrt(float(np.square(widths).sum()))
        norms[j] = scale * norm
        d /= norm
        u = np.bincount(ids, weights=np.maximum(d*sign, 0.))
        center = np.bincount(ids, weights=np.where(d >= 0., d*p, -d*complement))
        observed[j] = u.sum()
        t = rates[:, None]*u - np.minimum(rates[:, None]*center, .9)
        costs[:, j] = (t - np.log1p(t)).sum(axis=1)
    hoeffding = sqrt(.5*threshold)*norms
    # The unknown total mean of the nonnegative contributions is at least 0.
    betting = np.minimum(observed, _invert(costs, rates, threshold))*norms
    return np.minimum(hoeffding, betting), hoeffding, betting

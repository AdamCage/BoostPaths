"""One-split Bayesian model averaging and a training-only logit adjustment."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.special import expit, gammaln, logit, softmax


@lru_cache(maxsize=32)
def counts(n):
    k = np.arange(n + 1)
    return gammaln(k + 0.5) - gammaln(0.5), gammaln(k + 1)


@dataclass
class Stumps:
    intercept: float
    columns: np.ndarray
    cuts: np.ndarray
    increments: np.ndarray
    weight: float
    leader: float
    mass: np.ndarray

    def margin(self, x):
        out = np.full(len(x), self.intercept)
        # Each column stores the cumulative effect of crossing its ordered cuts.
        for j, k in enumerate(self.columns):
            bins = np.searchsorted(self.cuts[j], x[:, k], side="left")
            out += self.increments[j, bins]
        return logit(out)


def fit(x, y):
    """Fit the null and a feature-balanced alternative in O(p n log n)."""
    n, p = x.shape
    u = int(y.sum())
    base = (u + 0.5) / (n + 1)
    order = x.T.argsort(axis=1)
    values = np.take_along_axis(x.T, order, axis=1)
    a = values[:, :-1]
    b = values[:, 1:]
    sizes = np.arange(1, n)
    mask = (a < b) & (sizes >= 3) & (sizes <= n - 3)
    freq = mask.sum(axis=1)
    eligible = np.flatnonzero(freq)
    if not len(eligible):
        return Stumps(
            base, eligible, np.empty((0, 0)), np.empty((0, 0)), 0.0, 0.0, np.zeros(p)
        )
    i, j = np.nonzero(mask)
    left = sizes[j]
    ones = np.cumsum(y[order], axis=1, dtype=np.int64)[i, j]
    g, h = counts(n)

    def score(pos, total):
        return g[pos] + g[total - pos] - h[total]

    ll = score(ones, left) + score(u - ones, n - left) - score(u, n)
    # Equal prior odds null:alternative and uniform priors within each level.
    posterior = softmax(np.r_[0.0, ll - np.log(len(eligible) * freq[i])])
    w = posterior[1:]
    l = (ones + 0.5) / (left + 1)
    r = (u - ones + 0.5) / (n - left + 1)
    intercept = posterior[0] * base + w @ l
    cuts = a * 0.5 + b * 0.5
    cuts = np.where((cuts >= b) | (cuts < a), a, cuts)
    increments = np.zeros((p, n))
    increments[i, j + 1] = w * (r - l)
    mass = np.bincount(i, weights=w, minlength=p)
    return Stumps(
        intercept,
        eligible,
        cuts[eligible],
        increments[eligible].cumsum(axis=1),
        w.sum(),
        mass.max(),
        mass,
    )


def weights(x, y, folds, z):
    """z contains fold-excluded base components after training-only calibration."""
    b = logit((y.sum() + 0.5) / (len(y) + 1))
    v = np.full(len(y), np.nan)
    for train, test in folds:
        y0 = y[train]
        centre = logit((y0.sum() + 0.5) / (len(y0) + 1))
        v[test] = fit(x[train], y0).margin(x[test]) - centre + b
    assert np.isfinite(v).all()
    full = fit(x, y)
    d = v - z
    s = d @ (y - expit(z))
    radius = 0.25 * (d @ d)
    fixed = full.leader * 0.5

    def weight(q):
        return min(0.75, max(0.0, q) / (4.0 + radius))

    return full, {
        "residual": weight(s),
        "guard": weight(s - 0.5 * np.sqrt(radius)),
        "prior": weight(s + 1),
        "sparse": weight(s) * full.weight,
        "top": weight(s + 4 * fixed),
        "fixed": fixed,
    }

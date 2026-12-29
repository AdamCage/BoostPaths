"""067. Auxiliary estimates used by the experimental BlendPairBoost classifier."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.special import expit, gammaln, logit, softmax

from .decisionpair import _ranks, baseline
from .pairboost import boundaries

SCALES = (0.5, 2.0, 6.0)


def ridge(z, y, b, s):
    penalty = np.full(z.shape[1], 1.0 / s**2)
    penalty[-1] = 1.0
    beta = np.zeros(z.shape[1])

    def cost(w):
        eta = b + z @ w
        return np.logaddexp(0.0, eta).sum() - eta @ y + 0.5 * ((penalty * w) @ w)

    for _ in range(60):
        prob = expit(b + z @ beta)
        grad = z.T @ (prob - y) + penalty * beta
        if np.max(np.abs(grad)) < 1.0e-8:
            return beta
        hessian = z.T @ ((prob * (1.0 - prob))[:, None] * z)
        hessian.flat[:: hessian.shape[1] + 1] += penalty
        direction = np.linalg.solve(hessian, grad)
        value = cost(beta)
        for _attempt in range(30):
            if cost(beta - direction) <= value + 1.0e-12 * (1 + abs(value)):
                break
            direction *= 0.5
        beta -= direction
    raise RuntimeError("ridge logistic fit did not converge")


@dataclass
class Linear:
    ix: np.ndarray
    scale: np.ndarray
    centre: np.ndarray
    inv: np.ndarray
    beta: np.ndarray | None = None

    def design(self, x, kernel, *, training=False):
        with np.errstate(over="ignore"):
            raw = np.clip(
                (x[:, self.ix] / self.scale - self.centre) * self.inv, -3.0, 3.0
            )
        basis = kernel.basis if training else _ranks(kernel.columns, x) * kernel.factor
        z = 0.5 * (raw * (kernel.factor / np.sqrt(1.35)) + np.sqrt(3.0 / 1.35) * basis)
        return np.column_stack((z, np.ones(len(x))))

    @classmethod
    def fit(cls, x, y, kernel):
        ix = np.array([j for j, _ in kernel.columns], dtype=int)
        raw = x[:, ix]
        scale = np.maximum(1e-100, np.abs(raw).max(axis=0))
        v = raw / scale
        model = cls(ix, scale, v.mean(axis=0), 1.0 / np.maximum(v.std(axis=0), 1e-12))
        design = model.design(x, kernel, training=True)
        model.beta = np.column_stack([ridge(design, y, baseline(y), s) for s in SCALES])
        return model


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


def stumps(x, y):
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


@dataclass
class Term:
    pair: tuple
    cuts: tuple
    grid: np.ndarray

    def margin(self, x):
        a, b = self.pair
        return self.grid[
            np.searchsorted(self.cuts[0], x[:, a]),
            np.searchsorted(self.cuts[1], x[:, b]),
        ]


def term(x, y, pair):
    """Integrate all admissible splits, storing one at most 8 by 8 function."""
    active, cuts = boundaries(x[:, pair], 8)
    if len(active) != 2:
        return None
    aa, bb = cuts
    a, b = pair
    i, j = np.searchsorted(aa, x[:, a]), np.searchsorted(bb, x[:, b])
    n, m = len(aa) + 1, len(bb) + 1
    idx = i * m + j

    def cells(weight):
        grid = np.bincount(idx, weights=weight, minlength=n * m).reshape(n, m)
        cum = grid.cumsum(axis=0).cumsum(axis=1)
        both = cum[:-1, :-1]
        lower, left = cum[None, -1, :-1] - both, cum[:-1, -1, None] - both
        return np.stack((both, lower, left, cum[-1, -1] - lower - left - both), axis=-1)

    sizes = cells(None)
    u, v = np.where(sizes.min(axis=2) >= 3)
    if not u.size:
        return None
    counts = sizes[u, v]
    pos = cells(y.astype(float))[u, v]
    harmonic = 4.0 / (1.0 / counts).sum(axis=1)
    contrast = harmonic[:, None] * np.array([1.0, -1.0, -1.0, 1.0]) / counts
    s = (pos * contrast).sum(axis=1)
    # sum(n_k * contrast_k**2) = 4 * harmonic
    precision = 1.0 + harmonic
    weight = softmax(0.5 * (s * s / precision - np.log(precision)))
    rows = contrast * (weight * s / precision)[:, None]
    which = (np.arange(n)[None, :, None] > u[:, None, None]).astype(int) + 2 * (
        np.arange(m)[None, None, :] > v[:, None, None]
    )
    table = rows[np.arange(len(rows))[:, None, None], which].sum(axis=0)
    return Term(pair, cuts, table)

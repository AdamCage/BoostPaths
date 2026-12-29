"""Conditional likelihood ratios for 066. Read honest.md before interpreting them."""

from itertools import combinations

import numpy as np
from scipy.special import logsumexp


def log_partition(z, k):
    """Log elementary symmetric polynomial of degree k in exp(z)."""
    if not 0 <= k <= len(z):
        raise ValueError("Invalid conditional count")
    accum = np.full(k + 1, -np.inf)
    accum[0] = 0.0
    for value in z:
        accum[1:] = np.logaddexp(accum[1:], accum[:-1] + value)
    return accum[k]


def log_e(y, z, d, *, first=None):
    """One block, one fixed direction. first is the LOCAL position of global row 0."""
    y, z, d = (np.asarray(v, dtype=float) for v in (y, z, d))
    if (
        y.ndim != 1
        or not len(y)
        or z.shape != y.shape
        or d.shape != y.shape
        or not np.isin(y, [0.0, 1.0]).all()
        or not np.isfinite([z, d]).all()
    ):
        raise ValueError("Require finite vectors and binary labels")
    keep = np.ones(len(y), dtype=bool)
    if first is not None:
        if not isinstance(first, (int, np.integer)) or not 0 <= first < len(y):
            raise ValueError("Invalid position of first observation")
        keep[first] = False
    y, z, d = y[keep], z[keep], d[keep]
    k = int(y.sum())
    if not k or k == len(y):
        return 0.0
    return float(y @ d + log_partition(z, k) - log_partition(z + d, k))


def approved(folds, alpha=0.05):
    """Input three dictionaries, each containing log e-values by proposed pair."""
    if len(folds) != 3 or any(len(f) > 8 for f in folds) or not 0 < alpha < 1:
        raise ValueError("Expected three folds with at most eight proposals each")
    keys = set().union(*folds)
    return {
        key
        for key in keys
        if logsumexp([f[key] for f in folds if key in f]) >= np.log(24 / alpha)
    }


def verify():
    rng = np.random.default_rng(660712)
    for n in (1, 5, 8):
        z, d = rng.normal(size=(2, n))
        for first in (None, n // 2):
            for k in range(n + 1):
                subsets = list(combinations(range(n), k))
                y = np.zeros((len(subsets), n))
                for i, s in enumerate(subsets):
                    y[i, list(s)] = 1
                for rows in (
                    [y] if first is None else [y[y[:, first] == f] for f in (0, 1)]
                ):
                    if not len(rows):
                        continue
                    a, b = rows @ z, rows @ (z + d)
                    lp = a - logsumexp(a)
                    expected = b - logsumexp(b) - lp
                    found = np.array([log_e(row, z, d, first=first) for row in rows])
                    np.testing.assert_allclose(found, expected, rtol=0, atol=1.0e-12)
                    np.testing.assert_allclose(
                        np.exp(found + lp).sum(), 1, rtol=0, atol=1.0e-12
                    )
    assert approved([{"x": np.log(170)}, {"x": np.log(170)}, {"x": np.log(170)}]) == {
        "x"
    }
    assert not approved([{"x": np.log(170)}, {"y": np.log(170)}, {"x": np.log(170)}])
    print("Conditional likelihood ratios and averaging verified")


if __name__ == "__main__":
    verify()

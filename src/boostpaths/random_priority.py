"""Split-price controls with static or moment-matched noise (031–032)."""
from functools import lru_cache
import json
from numbers import Integral
from pathlib import Path

import numpy as np
from scipy.special import expit

from . import priority
from .trajectory import _bin

MODES = (*priority.MODES, "mean", "moment", "gaussian")
RANDOM = ("shuffle", "moment", "gaussian")
GRID = tuple(j / 40 for j in range(41)) + (1.25, 1.5, 2.)


@lru_cache(maxsize=1)
def calibrated_k():
    """Read the released amplitude once. Pass k explicitly outside the repo."""
    data = json.loads(Path("results/031/calibration.json").read_bytes())
    return float(data["k"])


def delta_moments(parent, children, previous):
    """Mean and variance of the unrectified curvature change under permutation.

    All three vectors cover the full training set. Outside the node the two
    candidate predictions coincide. Variance uses the population denominator.
    """
    a, b, d = (np.asarray(z, float) for z in (parent, children, previous))
    if (a.ndim != 1 or a.size < 1 or a.shape != b.shape or a.shape != d.shape
            or not np.isfinite([a, b, d]).all()):
        raise ValueError("Expected three finite row vectors of equal size")
    w = b - a
    expected = (b**2 - a**2).sum() - 2 * d.mean() * w.sum()
    variance = (4 * d.var() * len(d) / (len(d)-1) * ((w - w.mean())**2).sum()
                if len(d) > 1 else 0.)
    return float(expected), float(variance)


def _noise(n, rng):
    z = rng.standard_normal(n)
    z -= z.mean()
    sd = np.sqrt(np.mean(z**2))
    return z / sd if sd else np.zeros(n)


def _center(mode, previous, rng, n, eta, k):
    if mode == "gaussian":
        return k * eta * _noise(n, rng)
    if mode == "moment":
        return previous.mean() + previous.std() * _noise(n, rng)
    if mode == "mean":
        return previous.mean()
    if mode == "shuffle":
        return rng.permutation(previous)
    if mode == "history":
        return previous
    if mode == "zero":
        return 0.
    raise ValueError(f"Unknown control: {mode}")


def fit(X, y, *, mode="standard", lam=0., growth="leaf", eta=.1, l2=3.,
        rounds=64, leaves=8, min_rows=8, n_bins=16, min_gain=0., seed=0, k=None,
        audit=False):
    """Return a PriorityBooster. The tuning and prediction API matches 026.

    With audit=True fit ordinary trees and tally decisions of the specified
    alternative on their states; the relevant counts are events[:, 0, :].
    The nonhistorical Gaussian rule does not retain previous increments.
    """
    if mode in priority.MODES and not audit:
        return priority.fit(X, y, mode=mode, lam=lam, growth=growth, eta=eta, l2=l2,
                            rounds=rounds, leaves=leaves, min_rows=min_rows, n_bins=n_bins,
                            min_gain=min_gain, seed=seed)
    X, y = np.asarray(X, float), np.asarray(y, float)
    if (X.ndim != 2 or not X.size or not np.isfinite(X).all()
            or y.shape != (len(X),) or not np.isin(y, [0, 1]).all()):
        raise ValueError("Invalid training data")
    if (mode not in MODES[1:] or growth not in ("leaf", "depth")
            or not np.isfinite([lam, eta, l2, min_gain]).all()
            or min_gain < 0 or lam < 0 or not 0 < eta <= 1 or l2 <= 0
            or any(isinstance(v, bool) or not isinstance(v, Integral) or v < 1
                   for v in (rounds, leaves, min_rows, n_bins)) or n_bins < 2):
        raise ValueError("Invalid tree settings or audit mode")
    if mode == "gaussian":
        if k is None:
            k = calibrated_k()
        if not np.isfinite(k) or k < 0:
            raise ValueError("Expected a finite nonnegative Gaussian amplitude")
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
    previous = None
    for t in range(rounds):
        p = expit(margin)
        stats[:, 1] = p - y
        stats[:, 2] = p * (1. - p)
        if t:
            stats[:, 3] = _center(mode, previous, rng, len(y), eta, k)
        # Column 3 of the sufficient statistics is the rule's centre. Rule
        # index 1 prices this column; index 0 always grows ordinary trees.
        step = priority._tree(
            bins, stats, n_bins, float(eta), float(l2), min_rows, float(lam) if t else 0.,
            float(min_gain) + priority._EPS, 0 if audit else 1, growth == "depth",
            audit and t > 0, features[t], borders[t], children[t], values[t], depths[t], events[t])
        margin += step
        if mode not in ("gaussian", "zero"):
            previous = step
    events[:, 1:, :] = 0  # auxiliary rule slots do not refer to this audit
    return priority.PriorityBooster(thresholds, features, borders, children, values, depths, events)

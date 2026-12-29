"""Weighted rank / raw design and three ridge logistic smoothers."""

from dataclasses import dataclass

import numpy as np
from scipy.special import expit, softmax

from boostpaths.decisionpair import (
    _ranks,
    baseline,
    boundaries,
    encode,
    marginal_scores,
)

SCALES = (0.5, 2.0, 6.0)


@dataclass
class Transform:
    columns: list
    scale: np.ndarray
    centre: np.ndarray
    inv: np.ndarray
    factor: np.ndarray
    active: np.ndarray

    @classmethod
    def fit(cls, x, y):
        active, cuts = boundaries(x, 8)
        bins = encode(x, active, cuts)
        width = np.array([len(t) + 1 for t in cuts], dtype=np.int64)
        w = 1.0 + np.sqrt(marginal_scores(bins, width, y))
        columns = [(j, np.sort(x[:, j])) for j in active]
        a = x[:, active]
        scale = np.maximum(1.0e-100, np.abs(a).max(axis=0))
        v = a / scale
        return cls(
            columns,
            scale,
            v.mean(axis=0),
            1.0 / np.maximum(v.std(axis=0), 1.0e-12),
            np.sqrt(w / w.sum()),
            active,
        )

    def design(self, x):
        with np.errstate(over="ignore"):
            u = np.clip(
                (x[:, self.active] / self.scale - self.centre) * self.inv, -3.0, 3.0
            )
        z = (u + np.sqrt(3.0) * _ranks(self.columns, x)) * (0.5 * self.factor)
        return np.column_stack((z, np.ones(len(x))))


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


def fit(x, y):
    transform = Transform.fit(x, y)
    z = transform.design(x)
    b = baseline(y)
    return transform, np.column_stack([ridge(z, y, b, s) for s in SCALES])


def oof(x, y, folds):
    matrix = np.full((len(y), len(SCALES)), np.nan)
    for a, v in folds:
        sub, beta = fit(x[a], y[a])
        matrix[v] = sub.design(x[v]) @ beta
    assert np.isfinite(matrix).all()
    z = matrix + baseline(y)
    loss = np.sum(np.logaddexp(0.0, z) - y[:, None] * z, axis=0)
    weights = softmax(np.log([0.25, 0.5, 0.25]) - loss / 4.0)
    return matrix, weights


def linear_weights(y, z, cv, k, s, weights):
    """Mixing coefficients use training-fold components only."""
    agreement = float(np.clip(s / 6.0, 0.0, 1.0))
    out = {}
    for name, w in (("soft", weights), ("medium", np.array([0.0, 1.0, 0.0]))):
        d = cv @ w
        grad = d @ (y - expit(z))
        radius = 0.25 * (d @ d)
        out[name + "_half"] = k * 0.5
        out[name + "_full"] = k
        out[name + "_signal"] = k * (0.25 + 0.5 * agreement)
        out[name + "_guard"] = min(
            k, max(0.0, grad - 0.5 * np.sqrt(radius)) / (radius + 4.0)
        )
        out[name + "_mix"] = 0.25 * agreement
    return out

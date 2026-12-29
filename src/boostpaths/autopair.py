"""064. PairBoost with a cross-fitted decision on repeated pair search."""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve
from scipy.optimize import least_squares, minimize
from scipy.spatial.distance import cdist
from scipy.special import expit
from sklearn.utils.validation import check_is_fitted

from .direction import _data, _integer, _matrix
from .pairboost import PairBoost, gate_paths, pair_parts, paths
from .symmetric import _folds, _margin


def replay_decision(y, fresh, replay, guard=0.5):
    """Choose one policy for the whole final path from training OOF margins."""
    n = len(y)
    d = np.logaddexp(0.0, fresh) - np.logaddexp(0.0, replay) - y * (fresh - replay)
    if n < 2 or d.shape != (n,) or not np.isfinite(d).all():
        raise ValueError("Invalid paired OOF predictions")
    gain = float(d.mean())
    spread = float(d.std(ddof=1) / np.sqrt(n))
    # A preference margin, not a significance test on independent errors.
    return gain, spread, bool(gain > guard * spread + 1.0e-10 / n)


def _ranks(columns, values):
    if not columns:
        return np.zeros((len(values), 1))
    return np.column_stack(
        [
            (
                np.searchsorted(u, values[:, j], side="left")
                + np.searchsorted(u, values[:, j], side="right")
            )
            / len(u)
            - 1.0
            for j, u in columns
        ]
    )


def _similarity(q, a):
    return np.exp((-1.35 / a.shape[1]) * cdist(q, a, "sqeuclidean"))


@dataclass
class RankSmoother:
    """Ridge regression of +/-1 labels with a free intercept on rank features."""

    columns: list
    basis: np.ndarray
    weights: np.ndarray
    intercept: float

    @classmethod
    def fit(cls, x, y):
        x, y = _data(x, y, False)
        cols = [(j, np.sort(v)) for j, v in enumerate(x.T) if np.any(v != v[0])]
        basis = _ranks(cols, x)
        gram = _similarity(basis, basis)
        gram.flat[:: len(x) + 1] += 0.5
        v = solve(gram, np.column_stack([2 * y - 1, np.ones(len(y))]), assume_a="pos")
        intercept = float(v[:, 0].sum() / v[:, 1].sum())
        return cls(cols, basis, v[:, 0] - intercept * v[:, 1], intercept)

    def margin(self, x):
        z = (
            self.intercept
            + _similarity(_ranks(self.columns, x), self.basis) @ self.weights
        )
        return 2 * np.arctanh(np.clip(z, -0.975, 0.975))


def combine(data, y, *, paired=True, smooth=True, strength=8.0):
    """Nonnegative slopes. Penalize the sum of the three main effects jointly."""
    design = np.column_stack([data, np.ones(len(y))])
    keep = [0] + ([1, 2] if paired else []) + ([3] if smooth else []) + [4]
    active = np.eye(5)[:, keep]
    x = design @ active
    template = np.array([1.0, 0.2, 0.1, 0.2, 0.0])[keep]
    penalty = np.eye(len(keep))
    penalty[0] = np.array([1.0, 1.0, 0.0, 1.0, 0.0])[keep]
    start = np.linalg.solve(penalty, template)

    def cost(w):
        logits = x @ w
        diff = penalty @ w - template
        value = (np.logaddexp(0.0, logits) - y * logits).sum() + strength * (
            diff @ diff
        )
        grad = x.T @ (expit(logits) - y) + 2 * strength * (penalty.T @ diff)
        return value, grad

    def valid(w):
        if not np.isfinite(w).all() or w[:-1].min() < 0:
            return False
        grad = cost(w)[1]
        grad[:-1] = np.where(w[:-1] > 1.0e-12, grad[:-1], np.minimum(grad[:-1], 0.0))
        return bool(np.max(np.abs(grad)) <= 1.0e-5)

    w = minimize(
        cost,
        start,
        jac=True,
        bounds=[(0, None)] * (len(keep) - 1) + [(None, None)],
        options={"ftol": 1.0e-14, "gtol": 1.0e-10, "maxls": 60},
    ).x
    if valid(w):
        return active @ w
    # Positive definite penalty. Solve KKT conditions on at most 16 faces.
    for mask in range(1 << (len(keep) - 1)):
        z = np.eye(len(keep))[:, [j for j in range(len(keep)) if not mask & (1 << j)]]

        def fun(v, z=z):
            return z.T @ cost(z @ v)[1]

        def jac(v, z=z):
            p = expit(x @ (z @ v))
            return (
                z.T
                @ (
                    x.T @ ((p * (1 - p))[:, None] * x)
                    + 2 * strength * penalty.T @ penalty
                )
                @ z
            )

        w = (
            z
            @ least_squares(
                fun, z.T @ start, jac=jac, gtol=1.0e-13, ftol=1.0e-13, xtol=1.0e-13
            ).x
        )
        if valid(w):
            return active @ w
    raise RuntimeError("AutoPair calibration failed first-order conditions")


def fold_features(x, y, folds, seed, members, *, paired=True, smooth=True):
    """One OOF column per component. No validation labels in base predictions."""
    data = np.zeros((len(y), 6))
    for k, (a, v) in enumerate(_folds(x, y, seed, folds)):
        sub = seed + 8192 * k
        xt, yt = x[a], y[a]
        if np.ptp(yt) == 0:
            raise ValueError("Empty training class")
        data[v, 0] = _margin(gate_paths(xt, yt, sub), x[v])
        if smooth:
            data[v, 5] = RankSmoother.fit(xt, yt).margin(x[v])
        if paired:
            for j, policy in ((1, "fresh"), (3, "coverage")):
                data[v, j : j + 2] = pair_parts(
                    paths(xt, yt, sub, policy, members=members), x[v]
                )
    if not np.isfinite(data).all():
        raise ValueError("Invalid OOF components")
    return data


class AutoPairBoost(PairBoost):
    """Binary small-sample PairBoost with a training-only choice of replay.

    policy='auto' chooses between 'fresh' and 'coverage' for the final fit.
    Fixed policies keep identical OOF search work for controlled comparisons.
    'off' omits the pair paths. Coefficients multiply Gate, A, I, K, and 1.
    """

    def __init__(
        self, *, policy="auto", members=2, smooth=True, guard=0.5, strength=8.0, seed=0
    ):
        self.policy = policy
        self.members = members
        self.smooth = smooth
        self.guard = guard
        self.strength = strength
        self.seed = seed

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.classifier_tags.multi_class = False
        return tags

    def fit(self, x, y, *, folds=None):
        x, y = _data(x, y, False)
        if not (
            self.policy in ("auto", "fresh", "coverage", "off")
            and _integer(self.members, 1)
            and _integer(self.seed, 0)
            and isinstance(self.smooth, bool)
            and isinstance(self.guard, (int, float))
            and 0 <= self.guard < np.inf
            and isinstance(self.strength, (int, float))
            and 0 < self.strength < np.inf
            and len(x) >= 9
        ):
            raise ValueError("Invalid AutoPair settings or sample size")
        self.n_features_in_ = x.shape[1]
        self.classes_ = np.arange(2)
        self.constant_logit_ = float(np.log((y.sum() + 0.5) / (len(y) - y.sum() + 0.5)))
        self.fallback_ = bool(min(y.sum(), len(y) - y.sum()) < 3)
        self.paths_, self.anchor_, self.smoother_ = [], [], None
        self.gain_, self.spread_, self.replay_ = 0.0, 0.0, False
        self.policy_ = "off"
        if self.fallback_:
            self.coef_ = np.array([0.0, 0.0, 0.0, 0.0, self.constant_logit_])
            self.raw_coef_ = self.coef_.copy()
            return self
        paired = self.policy != "off"
        seed = int(self.seed)
        xx = fold_features(
            x, y, folds, seed, self.members, paired=paired, smooth=self.smooth
        )
        self.gain_, self.spread_, decision = replay_decision(
            y, xx[:, 1] + xx[:, 2], xx[:, 3] + xx[:, 4], self.guard
        )
        self.replay_ = decision if self.policy == "auto" else self.policy == "coverage"
        if paired:
            self.policy_ = "coverage" if self.replay_ else "fresh"
        self.coef_ = combine(
            xx[:, [0, 3, 4, 5] if self.replay_ else [0, 1, 2, 5]],
            y,
            paired=paired,
            smooth=self.smooth,
            strength=self.strength,
        )
        a = 0.2 * paired
        w = 0.2 * self.smooth
        self.raw_coef_ = np.array([1 - a - w, a, a / 2, w, 0.0])
        self.anchor_ = gate_paths(x, y, seed + 24576)
        if self.smooth:
            self.smoother_ = RankSmoother.fit(x, y)
        if paired:
            self.paths_ = paths(x, y, seed + 24576, self.policy_, members=self.members)
        return self

    def predict_components(self, x):
        check_is_fitted(self, ["coef_", "paths_"])
        x = _matrix(x, self.n_features_in_)
        xx = np.zeros((len(x), 4))
        if self.anchor_:
            xx[:, 0] = _margin(self.anchor_, x)
        if self.paths_:
            xx[:, 1:3] = pair_parts(self.paths_, x)
        if self.smoother_ is not None:
            xx[:, 3] = self.smoother_.margin(x)
        return xx

    def decision_function(self, x):
        return self.predict_components(x) @ self.coef_[:-1] + self.coef_[-1]

    def raw_margin(self, x):
        return self.predict_components(x) @ self.raw_coef_[:-1] + self.raw_coef_[-1]

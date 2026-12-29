"""065. Decide on each replay using a conditional contrast and the next planned visit."""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve
from scipy.optimize import least_squares, minimize
from scipy.spatial.distance import cdist
from scipy.special import expit
from sklearn.utils.validation import check_is_fitted

from .autopair import AutoPairBoost, _ranks
from .decision_kernel import marginal_scores, paths_local
from .pairboost import (
    _data,
    _integer,
    _matrix,
    boundaries,
    encode,
    gate_paths,
    pair_parts,
    paths,
)
from .prefixpair import agreement, checkpoints
from .symmetric import _folds


def baseline(y):
    return float(np.log((y.sum() + 0.5) / (len(y) - y.sum() + 0.5)))


@dataclass
class WeightedRanks:
    columns: list
    factor: np.ndarray
    basis: np.ndarray
    weights: np.ndarray
    intercept: float

    @classmethod
    def fit(cls, x, y):
        active, cuts = boundaries(x, 8)
        bins = encode(x, active, cuts)
        width = np.array([len(t) + 1 for t in cuts], dtype=np.int64)
        weights = 1 + np.sqrt(marginal_scores(bins, width, y))
        columns = [(j, np.sort(x[:, j])) for j in active]
        factor = np.sqrt(1.35 * weights / weights.sum())
        z = _ranks(columns, x) * factor
        gram = np.exp(-cdist(z, z, "sqeuclidean")) + 0.5 * np.eye(len(y))
        inv = solve(gram, np.column_stack([2 * y - 1, np.ones(len(y))]), assume_a="pos")
        beta = inv[:, 0].sum() / inv[:, 1].sum()
        return cls(columns, factor, z, inv[:, 0] - beta * inv[:, 1], beta)

    def margin(self, x):
        gram = np.exp(
            -cdist(_ranks(self.columns, x) * self.factor, self.basis, "sqeuclidean")
        )
        return 2 * np.arctanh(
            np.clip(self.intercept + gram @ self.weights, -0.975, 0.975)
        )


def calibrate(data, y, offset, alpha, paired):
    """Fit a penalized logistic regression around the training prior log odds."""
    design = np.column_stack([data, np.ones(len(y))])
    keep = [0, 1, 2, 3, 4] if paired else [0, 3, 4]
    active = np.eye(5)[:, keep]
    x = design @ active
    template = alpha * np.array([1.0, 0.2, 0.1, 0.3, 0.0])[keep]
    penalty = np.eye(len(keep))
    penalty[0] = np.array([1.0, 1.0, 0.0, 1.0, 0.0])[keep]
    start = np.linalg.solve(penalty, template)
    strength = 8.0

    def cost(w):
        logits = x @ w + offset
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
            p = expit(x @ (z @ v) + offset)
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
    raise RuntimeError("DecisionPair calibration failed first-order conditions")


def fit_base(x, y, seed, policy):
    if policy in ("auto", "static"):
        pair = paths_local(x, y, seed, members=2, clock=policy == "auto")
    elif policy == "off":
        pair = []
    elif policy == "coverage":
        allow = np.ones((2, 128), dtype=np.bool_)
        allow[:, 0] = False
        pair = paths_local(x, y, seed, fixed=allow)
    else:
        pair = paths(x, y, seed, policy, members=2)
    return gate_paths(x, y, seed), pair, WeightedRanks.fit(x, y)


def base_columns(model, x, prior):
    anchor, pair, kernel = model
    g = checkpoints(anchor, x)
    if pair:
        parts = pair_parts(pair, x)
    else:
        parts = np.zeros((len(x), 2))
        parts[:, 0] = prior
    return np.column_stack((g, parts, kernel.margin(x))) - prior * np.array(
        [1.0, 1.0, 1.0, 0.0, 1.0]
    )


def mix(matrix, rho):
    return np.column_stack((matrix[:, :2] @ np.array([1.0 - rho, rho]), matrix[:, 2:]))


class DecisionPairBoost(AutoPairBoost):
    """Small-sample binary classifier with a training-only per-tree replay rule.

    policy='auto' uses the schedule-aware rule. 'static' ignores time until
    the next visit. 'fresh', 'coverage' and 'off' are costed controls.
    predict_components returns centered Gate, main, interaction and kernel.
    """

    def __init__(self, *, seed=0, policy="auto"):
        self.seed = seed
        self.policy = policy

    def fit(self, x, y, *, folds=None):
        x, y = _data(x, y, False)
        if not (
            _integer(self.seed, 0)
            and self.policy in ("auto", "static", "fresh", "coverage", "off")
            and len(y) >= 9
        ):
            raise ValueError("Invalid DecisionPairBoost settings or sample size")
        self.n_features_in_ = x.shape[1]
        self.classes_ = np.arange(2)
        self.constant_logit_ = baseline(y)
        self.fallback_ = bool(min(y.sum(), len(y) - y.sum()) < 3)
        self.policy_ = "off" if self.fallback_ else self.policy
        self.replay_ = False
        self.permits_ = self.repeat_count_ = 0
        self.rho_ = self.agreement_ = self.alpha_ = 0.0
        if self.fallback_:
            self.paths_, self.anchor_, self.smoother_ = [], [], None
            self.coef_ = np.array([0.0, 0.0, 0.0, 0.0, self.constant_logit_])
            self.raw_coef_ = self.coef_.copy()
            return self
        seed = int(self.seed)
        cv = np.zeros((len(y), 5))
        for k, (a, v) in enumerate(_folds(x, y, seed, folds)):
            if np.ptp(y[a]) == 0:
                raise ValueError("Empty training class")
            base = fit_base(x[a], y[a], seed + 8192 * k, self.policy)
            cv[v] = base_columns(base, x[v], baseline(y[a]))
        paired = self.policy != "off"
        prior = (
            np.array([0.6, 0.2, 0.1, 0.2]) if paired else np.array([0.8, 0.0, 0.0, 0.2])
        )
        self.agreement_, self.rho_ = agreement(y, mix(cv, 1.0) @ prior)
        self.alpha_ = 0.5 + 0.5 * float(np.clip(self.agreement_ / 6.0, 0.0, 1.0))
        self.raw_coef_ = np.r_[prior, self.constant_logit_]
        self.coef_ = calibrate(
            mix(cv, self.rho_), y, self.constant_logit_, self.alpha_, paired
        )
        self.coef_[-1] += self.constant_logit_
        self.anchor_, self.paths_, self.smoother_ = fit_base(
            x, y, seed + 24576, self.policy
        )
        if self.policy in ("auto", "static", "coverage"):
            self.permits_ = int(sum(path.trace[:, 8].sum() for path in self.paths_))
            self.repeat_count_ = int(
                sum(path.trace[:, 9].sum() for path in self.paths_)
            )
        self.replay_ = self.repeat_count_ > 0
        return self

    def predict_components(self, x):
        check_is_fitted(self, ["coef_", "paths_"])
        x = _matrix(x, self.n_features_in_)
        if self.fallback_:
            return np.zeros((len(x), 4))
        model = (self.anchor_, self.paths_, self.smoother_)
        return mix(base_columns(model, x, self.constant_logit_), self.rho_)

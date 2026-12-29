"""066. Grant pair rechecks using held-out incremental log likelihood."""

import numpy as np
from scipy.special import expit
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_is_fitted

from .decision_kernel import paths_local
from .decisionpair import WeightedRanks, baseline
from .pairboost import _data, _integer, _matrix, gate_paths, pair_parts, paths
from .prefixpair import agreement
from .symmetric import _folds
from .validated_kernel import evidence, paths_validated

POLICIES = ("auto", "fresh", "coverage", "off", "local", "final_fresh", "final_always")


def fit_block(x, y, seed, policy, approved=()):
    """Fit the three components on a single training block."""
    if policy == "off":
        pair = []
    elif policy == "auto":
        pair = paths_validated(x, y, seed, approved)
    elif policy == "fresh":
        pair = paths(x, y, seed, "fresh", members=2)
    elif policy == "coverage":
        mask = np.ones((2, 128), dtype=bool)
        mask[:, 0] = False
        pair = paths_local(x, y, seed, fixed=mask)
    elif policy == "local":
        pair = paths_local(x, y, seed)
    else:
        raise ValueError(policy)
    return gate_paths(x, y, seed), WeightedRanks.fit(x, y), pair


def columns(fitted, x, b):
    anchor, kernel, pair = fitted
    g = sum(p.margins(x, (128, 512)) for p in anchor) / len(anchor)
    a = pair_parts(pair, x) - [b, 0.0] if pair else np.zeros((len(x), 2))
    return np.column_stack((g - b, kernel.margin(x) - b, a))


def calibration(y, cv):
    """Newton fit in total scale, kernel weight and shift, then clip slopes."""
    b = baseline(y)
    s, _ = agreement(y, cv[:, 1:3] @ [0.7, 0.3])
    rho = float(np.clip((s - 1.0) / 4.0, 0.0, 1.0))
    v = float(np.clip(s / 6.0, 0.0, 1.0))
    alpha = 0.5 + 0.625 * v
    k = 0.3 + 0.15 * v
    g = cv[:, :2] @ [1.0 - rho, rho]
    design = np.column_stack([g, cv[:, 2] - g, np.ones(len(y))])
    center = np.array([alpha, k * alpha, 0.0])
    beta = center.copy()
    for _ in range(50):
        p = expit(b + design @ beta)
        grad = design.T @ (p - y) + 16 * (beta - center)
        if np.max(np.abs(grad)) < 1e-8:
            break
        hessian = design.T @ ((p * (1.0 - p))[:, None] * design) + 16 * np.eye(3)
        delta = np.linalg.solve(hessian, grad)

        # Backtrack if the step increases the penalized objective.
        def objective(q):
            logits = b + design @ q
            return np.sum(np.logaddexp(0.0, logits) - y * logits) + 8 * np.sum(
                (q - center) ** 2
            )

        old = objective(beta)
        for _attempt in range(32):
            if objective(beta - delta) <= old + 1e-12 * (1 + abs(old)):
                break
            delta *= 0.5
        beta -= delta
    else:
        raise RuntimeError("Signal calibration failed to converge")
    a, k, t = beta
    gate = max(a - k, 0.0)
    kernel = max(k, 0.0)
    z = g * gate + cv[:, 2] * kernel + (b + t)
    directions = np.column_stack([cv[:, 3] - g, cv[:, 4]])
    score = directions.T @ (y - expit(z))
    radius = 0.25 * np.sum(directions**2, axis=0)
    step = np.minimum(
        [gate, 1.0], np.maximum(0.0, score - np.sqrt(radius)) / (radius + 4.0)
    )
    return np.array([gate, kernel, b + t]), step, s, rho, alpha


def inner_fit(x, y, seed, folds, policy):
    inner = policy if policy in ("fresh", "coverage", "off") else "local"
    cv = np.full((len(y), 5), np.nan)
    proposals = {}
    for i, (a, v) in enumerate(_folds(x, y, seed, folds)):
        if np.ptp(y[a]) == 0:
            raise ValueError("Both classes required in each training block")
        sub = fit_block(x[a], y[a], seed + 8192 * i, inner)
        b = baseline(y[a])
        cv[v] = columns(sub, x[v], b)
        if policy == "auto":
            ref = cv[v, 1:3] @ [0.7, 0.3] + b
            for key, (score, radius) in evidence(sub[2], x[v], y[v], ref).items():
                proposals[key] = proposals.get(key, 0.0) + score - 0.5 * radius
    if not np.isfinite(cv).all():
        raise ValueError("Incomplete internal predictions")
    return cv, proposals


class SignalPairBoost(ClassifierMixin, BaseEstimator):
    """Binary boosted classifier, calibrated on three internal folds.

    Input is finite numeric data and 0/1 labels. In auto mode, each of the
    inner fits nominates up to eight pairs. Only pairs whose held-out gain
    bound exceeds log(2) may take a spare search slot during the full refit.
    This is a selection heuristic, not a significance threshold.
    """

    def __init__(self, *, seed=0, policy="auto"):
        self.seed = seed
        self.policy = policy

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.classifier_tags.multi_class = False
        return tags

    def fit(self, x, y, *, folds=None):
        x, y = _data(x, y, False)
        if not (_integer(self.seed, 0) and self.policy in POLICIES and len(y) >= 9):
            raise ValueError("Invalid SignalPairBoost settings or sample size")
        seed = int(self.seed)
        self.n_features_in_ = x.shape[1]
        self.classes_ = np.arange(2)
        self.constant_logit_ = baseline(y)
        self.fallback_ = bool(min(y.sum(), len(y) - y.sum()) < 3)
        self.policy_ = "off" if self.fallback_ else self.policy
        self.active_ = self.replay_ = False
        self.permits_ = self.repeat_count_ = 0
        self.approved_ = frozenset()
        self.gains_ = {}
        self.rho_ = self.agreement_ = self.alpha_ = 0.0
        self.paths_, self.anchor_, self.smoother_ = [], [], None
        if self.fallback_:
            self.coef_ = np.array([0.0, 0.0, 0.0, 0.0, self.constant_logit_])
            return self
        cv, gains = inner_fit(x, y, seed, folds, self.policy)
        self.gains_ = gains
        self.approved_ = frozenset(k for k, g in gains.items() if g > np.log(2.0))
        base, step, self.agreement_, self.rho_, self.alpha_ = calibration(y, cv)
        if self.policy == "off":
            step[:] = 0.0
        self.coef_ = np.array([base[0] - step[0], base[1], step[0], step[1], base[2]])
        self.active_ = bool(step.max() > 0.0)
        final = {"final_fresh": "fresh", "final_always": "coverage"}.get(
            self.policy, self.policy
        )
        self.anchor_, self.smoother_, self.paths_ = fit_block(
            x, y, seed + 24576, final if self.active_ else "off", self.approved_
        )
        for path in self.paths_:
            if path.trace.shape[1] >= 10:
                self.permits_ += int(path.trace[:, 8].sum())
                self.repeat_count_ += int(path.trace[:, 9].sum())
        self.replay_ = self.repeat_count_ > 0
        return self

    def predict_components(self, x):
        """Columns are Gate, kernel, pair main component and interaction."""
        check_is_fitted(self, ["coef_", "paths_"])
        x = _matrix(x, self.n_features_in_)
        if self.fallback_:
            return np.zeros((len(x), 4))
        fitted = self.anchor_, self.smoother_, self.paths_
        u = columns(fitted, x, self.constant_logit_)
        return np.column_stack((u[:, :2] @ [1.0 - self.rho_, self.rho_], u[:, 2:]))

    def decision_function(self, x):
        data = self.predict_components(x)
        return data @ self.coef_[:4] + self.coef_[4]

    def predict_proba(self, x):
        p = expit(self.decision_function(x))
        return np.column_stack([1.0 - p, p])

    def predict(self, x):
        return (self.decision_function(x) > 0.0).astype(int)

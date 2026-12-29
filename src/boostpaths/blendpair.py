"""067. Experimental PairBoost with held-out replay and a targeted interaction step."""

import numpy as np
from scipy.special import expit, softmax
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_is_fitted

from .blend_components import Linear, stumps, term
from .decisionpair import baseline
from .pairboost import _data, _integer, _matrix
from .signalpair import POLICIES, calibration, columns, fit_block
from .symmetric import _folds
from .validated_kernel import evidence


def heldout(x, y, folds, seed, policy):
    """Fold-specific components, retaining the nomination blocks for the winning pair."""
    inner = policy if policy in ("fresh", "coverage", "off") else "local"
    cv = np.full((len(y), 5), np.nan)
    linear = np.empty((len(x), 3))
    simple = np.empty(len(y))
    gains = {}
    blocks = {}
    for i, (a, v) in enumerate(folds):
        xx, yy = x[a], y[a]
        if np.ptp(yy) == 0:
            raise ValueError("Both classes required in each training block")
        sub = fit_block(xx, yy, seed + 8192 * i, inner)
        b = baseline(yy)
        cv[v] = columns(sub, x[v], b)
        model = Linear.fit(xx, yy, sub[1])
        linear[v] = model.design(x[v], sub[1]) @ model.beta
        simple[v] = stumps(xx, yy).margin(x[v]) - b
        if policy == "auto":
            ref = cv[v, 1:3] @ [0.7, 0.3] + b
            for key, (s, r) in evidence(sub[2], x[v], y[v], ref).items():
                gains[key] = gains.get(key, 0.0) + s - 0.5 * r
                blocks.setdefault(key, []).append((a, v, ref))
    if not np.isfinite(cv).all():
        raise ValueError("Incomplete internal predictions")
    return cv, linear, simple, gains, blocks


def targeted(x, y, gains, blocks):
    """Only revisit proposals that passed the stronger per-pair threshold."""
    if not gains:
        return None, 0.0
    key = max(sorted(gains), key=gains.get)
    if gains[key] <= np.log(24.0):
        return None, 0.0
    score = radius = 0.0
    for a, v, ref in blocks[key]:
        on_fold = term(x[a], y[a], key)
        if on_fold is None:
            continue
        d = on_fold.margin(x[v])
        score += d @ (y[v] - expit(ref))
        radius += 0.25 * (d @ d)
    step = float(np.clip(score / (4.0 + radius), 0.0, 1.0))
    if step == 0:
        return None, 0.0
    fitted = term(x, y, key)
    return fitted, step if fitted is not None else 0.0


def mix(y, cv, lin, simple, policy):
    fitted, step, s, rho, _ = calibration(y, cv)
    if policy == "off":
        step[:] = 0.0
    coef = np.array([fitted[0] - step[0], fitted[1], step[0], step[1], fitted[2]])
    g = cv[:, :2] @ [1 - rho, rho]
    z = coef[0] * g + coef[1] * cv[:, 2] + coef[4] + cv[:, 3:] @ step
    b = baseline(y)
    logits = lin + b
    losses = np.sum(np.logaddexp(0.0, logits) - y[:, None] * logits, axis=0)
    weights = softmax(np.log([0.25, 0.5, 0.25]) - 0.25 * losses)
    d = simple + b - z
    v = 0.25 * (d @ d)
    w = float(np.clip((d @ (y - expit(z)) - 0.5 * np.sqrt(v)) / (v + 4.0), 0.0, 0.75))
    return coef, weights, w, s, rho


class BlendPairBoost(ClassifierMixin, BaseEstimator):
    """Binary classifier with three inner fits, sparse replay and logit shrinkage.

    All columns must be finite numeric features. Labels must be 0/1.
    The extra interaction has its own admission decision and counter.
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
            raise ValueError("Invalid BlendPairBoost settings or sample size")
        seed = int(self.seed)
        self.n_features_in_ = x.shape[1]
        self.classes_ = np.arange(2)
        b = self.constant_logit_ = baseline(y)
        self.fallback_ = bool(min(y.sum(), len(y) - y.sum()) < 3)
        self.policy_ = "off" if self.fallback_ else self.policy
        self.active_ = self.replay_ = False
        self.permits_ = self.repeat_count_ = 0
        self.approved_ = frozenset()
        self.gains_ = {}
        self.rho_ = self.agreement_ = self.simple_weight_ = self.target_weight_ = 0.0
        self.fitted_ = self.linear_ = self.stumps_ = self.target_ = None
        self.linear_weights_ = np.zeros(3)
        if self.fallback_:
            self.coef_ = np.array([0.0, 0.0, 0.0, 0.0, b])
            return self
        parts = _folds(x, y, seed, folds)
        cv, lin, simple, gains, blocks = heldout(x, y, parts, seed, self.policy)
        self.gains_ = gains
        self.approved_ = frozenset(k for k, g in gains.items() if g > np.log(2.0))
        (
            self.coef_,
            self.linear_weights_,
            self.simple_weight_,
            self.agreement_,
            self.rho_,
        ) = mix(y, cv, lin, simple, self.policy)
        self.active_ = bool(self.coef_[2:4].max() > 0.0)
        final = {"final_fresh": "fresh", "final_always": "coverage"}.get(
            self.policy, self.policy
        )
        self.fitted_ = fit_block(
            x, y, seed + 24576, final if self.active_ else "off", self.approved_
        )
        self.linear_ = Linear.fit(x, y, self.fitted_[1])
        if self.simple_weight_ > 0.0:
            self.stumps_ = stumps(x, y)
        self.target_, self.target_weight_ = targeted(x, y, gains, blocks)
        for path in self.fitted_[2]:
            if path.trace.shape[1] >= 10:
                self.permits_ += int(path.trace[:, 8].sum())
                self.repeat_count_ += int(path.trace[:, 9].sum())
        self.replay_ = self.repeat_count_ > 0
        return self

    def predict_components(self, x):
        """Columns: Signal logit, linear adjustment, stump logit, targeted adjustment."""
        check_is_fitted(self, ["coef_", "fitted_"])
        x = _matrix(x, self.n_features_in_)
        if self.fallback_:
            out = np.zeros((len(x), 4))
            out[:, 0] = self.constant_logit_
            return out
        cv = columns(self.fitted_, x, self.constant_logit_)
        g = cv[:, :2] @ [1.0 - self.rho_, self.rho_]
        z = (
            self.coef_[0] * g
            + self.coef_[1] * cv[:, 2]
            + self.coef_[4]
            + cv[:, 3:] @ self.coef_[2:4]
        )
        linear = (
            self.linear_.design(x, self.fitted_[1])
            @ self.linear_.beta
            @ self.linear_weights_
        )
        change = 0.5 * self.coef_[1] * (linear - cv[:, 2])
        simple = (
            self.stumps_.margin(x) if self.stumps_ is not None else np.zeros(len(x))
        )
        target = (
            self.target_weight_ * self.target_.margin(x)
            if self.target_ is not None
            else np.zeros(len(x))
        )
        return np.column_stack((z, change, simple, target))

    def decision_function(self, x):
        z, change, simple, target = self.predict_components(x).T
        u = z + change + target
        return u + self.simple_weight_ * (simple - u)

    def predict_proba(self, x):
        p = expit(self.decision_function(x))
        return np.column_stack([1.0 - p, p])

    def predict(self, x):
        return (self.decision_function(x) > 0.0).astype(int)

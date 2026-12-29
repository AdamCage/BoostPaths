"""069. Decide whether to revisit a nominated pair with a contrast model."""

import numpy as np
from scipy.special import expit
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_is_fitted

from .blend_components import Linear, stumps, term
from .blendpair import heldout, mix
from .decisionpair import baseline
from .pair_screen import Decision, assess
from .pairboost import _data, _integer, _matrix
from .signalpair import columns, fit_block
from .symmetric import _folds

RULES = ("soft", "stable", "robust", "hard", "smooth", "force", "off")
SEARCH = ("scan", "path")


class ProbePairBoost(ClassifierMixin, BaseEstimator):
    """Two-pass interaction boosting on top of the pair-free 067 forecast.

    The first pass nominates one pair. Internal refits of the second pass give
    held-out scores for the nomination procedure, not for a fixed pair. The
    final refit, when requested, uses the pair selected on all training rows.
    """

    def __init__(self, *, seed=0, search="path", rule="soft"):
        self.seed = seed
        self.search = search
        self.rule = rule

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.classifier_tags.multi_class = False
        return tags

    def _anchor(self, x, y, parts):
        """Share the exact pair-free internal forecasts with the policy."""
        cv, lin, simple, _, _ = heldout(x, y, parts, int(self.seed), "off")
        self.coef_, self.linear_weights_, self.simple_weight_, _, self.rho_ = mix(
            y, cv, lin, simple, "off"
        )
        self.fitted_ = fit_block(x, y, int(self.seed) + 24576, "off")
        self.linear_ = Linear.fit(x, y, self.fitted_[1])
        if self.simple_weight_ > 0:
            self.stumps_ = stumps(x, y)
        return cv

    def fit(self, x, y, *, folds=None):
        x, y = _data(x, y, False)
        if not (
            _integer(self.seed, 0)
            and self.search in SEARCH
            and self.rule in RULES
            and len(y) >= 9
        ):
            raise ValueError("Invalid ProbePairBoost settings or sample size")
        seed = int(self.seed)
        self.n_features_in_ = x.shape[1]
        self.classes_ = np.arange(2)
        self.constant_logit_ = baseline(y)
        self.fallback_ = bool(min(y.sum(), len(y) - y.sum()) < 3)
        self.fitted_ = self.linear_ = self.stumps_ = self.target_ = None
        self.simple_weight_ = self.rho_ = self.target_weight_ = 0.0
        self.linear_weights_ = np.zeros(3)
        self.coef_ = np.array([0.0, 0.0, 0.0, 0.0, self.constant_logit_])
        self.decision_ = Decision(None, (), (), ())
        self.replay_ = False
        if self.fallback_:
            return self
        parts = _folds(x, y, seed, folds)
        cv = self._anchor(x, y, parts)
        if self.rule == "off":
            return self
        if self.rule == "force":
            from .pair_screen import path, scan

            nominate = scan if self.search == "scan" else path
            self.decision_ = Decision(nominate(x, y, seed + 24576), (), (), ())
        else:
            self.decision_ = assess(x, y, parts, seed, cv, self.search)
        w = self.decision_.weight(self.rule)
        if w > 0:
            self.target_ = term(x, y, self.decision_.pair)
            if self.target_ is not None:
                self.target_weight_ = w
                self.replay_ = True
        return self

    def base_margin(self, x):
        check_is_fitted(self, ["decision_", "fitted_"])
        x = _matrix(x, self.n_features_in_)
        if self.fallback_:
            return np.full(len(x), self.constant_logit_)
        cv = columns(self.fitted_, x, self.constant_logit_)
        g = cv[:, :2] @ [1.0 - self.rho_, self.rho_]
        z = self.coef_[0] * g + self.coef_[1] * cv[:, 2] + self.coef_[4]
        linear = (
            self.linear_.design(x, self.fitted_[1])
            @ self.linear_.beta
            @ self.linear_weights_
        )
        z += 0.5 * self.coef_[1] * (linear - cv[:, 2])
        if self.stumps_ is not None:
            z += self.simple_weight_ * (self.stumps_.margin(x) - z)
        return z

    def decision_function(self, x):
        z = self.base_margin(x)
        if self.target_ is not None:
            z += self.target_weight_ * self.target_.margin(
                _matrix(x, self.n_features_in_)
            )
        return z

    def predict_proba(self, x):
        p = expit(self.decision_function(x))
        return np.column_stack((1 - p, p))

    def predict(self, x):
        return (self.decision_function(x) > 0.0).astype(int)

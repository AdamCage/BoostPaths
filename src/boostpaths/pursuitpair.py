"""070. Recheck selected feature pairs with a learned mixture of oblique splits."""

import numpy as np
from scipy.special import expit
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_is_fitted

from .decisionpair import baseline
from .pairboost import _data, _integer, _matrix
from .pursuit_base import BASES, Basis, aggregate
from .pursuit_search import RULES, Projections, Vote, assess, nominate, review
from .symmetric import _folds


def heldout(x, y, parts, seed, check=True):
    """Return seven centered columns and the held-out pair expert."""
    z = np.empty((len(x), 7))
    pred = np.zeros(len(x))
    proposals = []
    for i, (a, v) in enumerate(parts):
        if np.ptp(y[a]) == 0:
            raise ValueError("Both classes required in each training block")
        local = seed + i * 8192
        z[v] = Basis.fit(x[a], y[a], local).matrix(x[v])
        if check:
            pred[v], pairs = review(x[a], y[a], x[v], local)
            proposals.append(pairs)
    return z, pred, tuple(proposals)


class PursuitPairBoost(ClassifierMixin, BaseEstimator):
    """Use three internal blocks to decide whether to revisit pairs.

    The first pass collects winners on two Fresh paths. The second pass
    searches projected and product cuts. Their predictions compete against
    a calibrated anchor. All internal decisions use training labels only.
    """

    def __init__(self, *, seed=0, base="classic", rule="strict"):
        self.seed = seed
        self.base = base
        self.rule = rule

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.classifier_tags.multi_class = False
        return tags

    def fit(self, x, y, *, folds=None):
        x, y = _data(x, y, False)
        if not (
            _integer(self.seed, 0)
            and self.base in BASES
            and self.rule in RULES
            and len(y) >= 9
        ):
            raise ValueError("Invalid PursuitPairBoost settings or sample size")
        seed = int(self.seed)
        self.n_features_in_ = x.shape[1]
        self.classes_ = np.arange(2)
        self.fallback_ = bool(min(y.sum(), len(y) - y.sum()) < 3)
        self.intercept_ = baseline(y)
        self.coef_ = np.zeros(7)
        self.anchor_ = self.target_ = None
        self.pairs_ = self.proposals_ = ()
        self.target_weight_ = 0.0
        self.vote_ = Vote(0.0, 0.0, 0.0)
        self.replay_ = False
        if self.fallback_:
            return self
        parts = _folds(x, y, seed, folds)
        check = self.rule not in ("force", "off")
        cv, expert, self.proposals_ = heldout(x, y, parts, seed, check)
        self.coef_, self.intercept_ = aggregate(y, cv, self.base)
        self.anchor_ = Basis.fit(x, y, seed + 24576)
        if check:
            self.vote_ = assess(
                y, cv @ self.coef_ + self.intercept_, expert + baseline(y)
            )
        w = self.vote_.weight(self.rule)
        if w > 0:
            self.pairs_ = nominate(x, y, seed + 24576)
            self.target_ = Projections.fit(x, y, self.pairs_)
            if self.target_ is not None:
                self.target_weight_ = w
                self.replay_ = True
        return self

    def base_margin(self, x):
        check_is_fitted(self, ["anchor_", "coef_"])
        x = _matrix(x, self.n_features_in_)
        if self.anchor_ is None:
            return np.full(len(x), self.intercept_)
        return self.anchor_.matrix(x) @ self.coef_ + self.intercept_

    def decision_function(self, x):
        z = self.base_margin(x)
        if self.target_ is not None:
            z += self.target_weight_ * (
                self.target_.margin(_matrix(x, self.n_features_in_)) - z
            )
        return z

    def predict_proba(self, x):
        p = expit(self.decision_function(x))
        return np.column_stack((1 - p, p))

    def predict(self, x):
        return (self.decision_function(x) > 0).astype(int)

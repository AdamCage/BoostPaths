"""PathContrastBoost: preserve a tree path alongside the hybrid trajectory."""

import numpy as np
from scipy.special import expit, logsumexp
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_is_fitted, validate_data

from .contrast import ContrastBoost


def path_weights(curves, n_valid):
    """Exponential weights over (path, horizon), median horizon within path.

    Each path starts with the same prior mass. A shifted log-uniform prior on
    length is normalized over the observed prefix. Use logsumexp twice to
    prevent underflow even if one trajectory dominates on the whole grid.
    """
    if not len(curves) or n_valid <= 0:
        raise ValueError("Nonempty curves and validation data required")
    evidence, rounds = [], []
    for curve in curves:
        loss = np.asarray(curve, dtype=float)
        if loss.ndim != 1 or not loss.size or not np.isfinite(loss).all():
            raise ValueError("Invalid validation curve")
        prior = -np.log(20 + np.arange(1, len(loss) + 1))
        logw = prior - logsumexp(prior) - n_valid * loss
        z = logsumexp(logw)
        evidence.append(z)
        rounds.append(1 + int(np.searchsorted(np.exp(logw - z).cumsum(), 0.5)))
    return np.array(rounds), np.exp(evidence - logsumexp(evidence))


class PathContrastBoost(ClassifierMixin, BaseEstimator):
    """Average two fitted logit paths using training-only validation curves.

    The first path is a depth-six tree model, the second is a depth-four
    hybrid. For the matched ablation select policy='tree'. Pass validation
    indices for an explicit group-aware or temporal split of the training set.
    """

    def __init__(self, *, penalty=2.04, policy="split", n_estimators=768, patience=50,
                 random_state=0):
        self.penalty = penalty
        self.policy = policy
        self.n_estimators = n_estimators
        self.patience = patience
        self.random_state = random_state

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.classifier_tags.multi_class = False
        return tags

    def fit(self, X, y, *, validation_indices=None):
        x, y = validate_data(self, X, y, dtype=np.float64, order="C", ensure_min_samples=6)
        check_classification_targets(y)
        classes, y = np.unique(y, return_inverse=True)
        if len(classes) != 2:
            raise ValueError("PathContrastBoost requires two classes")
        if validation_indices is None:
            rng = np.random.default_rng(self.random_state)
            parts = []
            for group in (0, 1):
                ids = rng.permutation(np.flatnonzero(y == group))
                parts.append(ids[:min(len(ids) - 1, (len(ids) + 4) // 5)])
            validation_indices = np.sort(np.concatenate(parts))
        val = np.asarray(validation_indices)
        if (val.ndim != 1 or not len(val) or val.dtype.kind not in "iu" or val.min() < 0
                or val.max() >= len(y) or len(np.unique(val)) != len(val)):
            raise ValueError("Invalid validation indices")
        train = np.setdiff1d(np.arange(len(y)), val)
        if len(train) < 4 or len(np.unique(y[train])) != 2:
            raise ValueError("Need at least four training rows with both classes")
        paths = [
            dict(depth=6, l2=3.0, policy="tree"),
            dict(depth=4, l2=6.0, policy=self.policy, penalty=self.penalty),
        ]
        curves = []
        for config in paths:
            tune = ContrastBoost(n_estimators=self.n_estimators, random_state=self.random_state, **config)
            tune.fit(x[train], y[train], eval_set=(x[val], y[val]), patience=self.patience)
            curves.append(tune.validation_loss_)
        rounds, weights = path_weights(curves, len(val))
        fitted = [ContrastBoost(n_estimators=int(t), random_state=self.random_state, **config).fit(x, y)
                  for config, t in zip(paths, rounds, strict=True)]
        self.classes_ = classes
        self.validation_curves_ = curves
        self.rounds_, self.weights_, self.estimators_ = rounds, weights, fitted
        return self

    def decision_function(self, X):
        check_is_fitted(self, "estimators_")
        x = validate_data(self, X, reset=False, dtype=float)
        return sum(w * m.decision_function(x) for w, m in zip(self.weights_, self.estimators_))

    def predict_proba(self, X):
        p = expit(self.decision_function(X))
        return np.column_stack((1 - p, p))

    def predict(self, X):
        return self.classes_[(self.decision_function(X) > 0).astype(int)]

    def explain(self, X, *, reference=None):
        """One reference shared by both refitted paths, additive in logit units."""
        check_is_fitted(self, "estimators_")
        x = validate_data(self, X, reset=False, dtype=float)
        base = 0.0
        out = np.zeros_like(x)
        for w, m in zip(self.weights_, self.estimators_):
            origin, effects = m.explain(x, reference=reference)
            base += w * origin
            out += w * effects
        return base, out

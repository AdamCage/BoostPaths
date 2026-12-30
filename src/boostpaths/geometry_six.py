"""Six-path classifier replacing one compact path with node-local geometry."""
from numbers import Integral

import numpy as np
from scipy.special import expit
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_is_fitted, validate_data

from .compact_six import CompactBoostSix
from .geometry import GeometryBoost
from .pathcontrast import path_weights


class GeometryBoostSix(ClassifierMixin, BaseEstimator):
    """Replace path four by a depth-three GeometryBoost path.

    Five paths retain exactly the CompactBoostSix training and refit procedure.
    The fourth keeps its original depth, learning rate and leaf penalty.
    All six paths compete for validation mass via the same stopping rule.
    explain() uses one common reference on the original feature scale.
    """

    def __init__(self, *, families="all", n_estimators=768, patience=50, random_state=0):
        self.families = families
        self.n_estimators = n_estimators
        self.patience = patience
        self.random_state = random_state

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.classifier_tags.multi_class = False
        return tags

    def fit(self, X, y, *, validation_indices=None):
        for name in ("n_estimators", "patience"):
            n = getattr(self, name)
            if isinstance(n, bool) or not isinstance(n, Integral) or n < 1:
                raise ValueError(f"{name} must be a positive integer")
        x, y = validate_data(self, X, y, dtype=np.float64, order="C", ensure_min_samples=6)
        check_classification_targets(y)
        classes, target = np.unique(y, return_inverse=True)
        if len(classes) != 2:
            raise ValueError("Only binary classification is supported. Expected exactly two classes.")
        base = CompactBoostSix(n_estimators=self.n_estimators, patience=self.patience,
                               random_state=self.random_state)
        train, val = base._split(target, validation_indices)
        geometry = GeometryBoost(n_estimators=self.n_estimators, patience=self.patience,
                                 random_state=self.random_state, families=self.families,
                                 depth=3, learning_rate=.10, l2=1.)
        flags = geometry._check()
        a, b = x[train], target[train]
        valid = x[val], target[val]
        curves = []
        for i in range(6):
            if i == 3:
                curves.append(geometry._train(a, b.astype(float), self.n_estimators, flags, valid)[-1])
            else:
                path = base._path(i, self.n_estimators)
                path.fit(a, b, eval_set=valid, patience=self.patience)
                curves.append(path.validation_loss_)
        rounds, weights = path_weights(curves, len(val))
        paths = []
        for i, n in enumerate(rounds):
            path = geometry.set_params(n_estimators=int(n)) if i == 3 else base._path(i, int(n))
            paths.append(path.fit(x, target))
        self.classes_ = classes
        self.estimators_, self.validation_curves_ = paths, curves
        self.weights_, self.rounds_ = weights, rounds
        return self

    def decision_function(self, X):
        check_is_fitted(self, "estimators_")
        x = validate_data(self, X, reset=False, dtype=float, order="C")
        return sum(w*p.decision_function(x) for w,p in zip(self.weights_, self.estimators_, strict=True))

    def predict_proba(self, X):
        p = expit(self.decision_function(X))
        return np.column_stack((1-p,p))

    def predict(self, X):
        raw = self.decision_function(X)
        return self.classes_[(raw > 0).astype(int)]

    def explain(self, X, *, reference=None, groups=None):
        """Return the baseline logit and exact contributions for one reference."""
        check_is_fitted(self, "estimators_")
        x = validate_data(self, X, reset=False, dtype=float, order="C")
        ref = self.estimators_[0].center_ if reference is None else reference
        base, phi = 0., 0.
        for w, path in zip(self.weights_, self.estimators_, strict=True):
            intercept, terms = path.explain(x, reference=ref, groups=groups)
            base += w*intercept
            phi += w*terms
        return base, phi

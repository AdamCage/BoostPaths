"""The six-path predictor used in experiment 255, without any research imports."""
import numpy as np
from scipy.special import expit
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_is_fitted

from .model import EnergyBoost


class EnergyBoostEnsemble(ClassifierMixin, BaseEstimator):
    """Average six early-stopped logits and their grouped reference explanations.

    The validation pair is mandatory. As in the comparison, its rows never
    determine the thresholds, the class prior or the fitted jump sizes.
    """
    settings = ((8, .05, 6.), (8, .09, 2.), (6, .12, 2.),
                (4, .07, 6.), (6, .07, 3.), (3, .10, 1.))

    def __init__(self, n_estimators=1536, patience=50, strength=.4,
                 feature_fraction=.8, random_state=255011):
        self.n_estimators = n_estimators
        self.patience = patience
        self.strength = strength
        self.feature_fraction = feature_fraction
        self.random_state = random_state

    def fit(self, X, y, *, eval_set, groups=None):
        if eval_set is None:
            raise ValueError("Provide a disjoint validation pair for early stopping")
        models = [EnergyBoost(max_depth=d, learning_rate=eta, l2=reg, **self.get_params())
                  .fit(X, y, eval_set=eval_set, groups=groups)
                  for d, eta, reg in self.settings]
        self.estimators_ = tuple(models)
        self.classes_ = models[0].classes_
        self.n_features_in_ = models[0].n_features_in_
        self.groups_ = models[0].groups_
        self.n_estimators_ = sum(m.n_estimators_ for m in models)
        return self

    def decision_function(self, X):
        check_is_fitted(self, "estimators_")
        return np.mean([model.decision_function(X) for model in self.estimators_], axis=0)

    def predict_proba(self, X):
        p = expit(self.decision_function(X))
        return np.column_stack((1.-p, p))

    def predict(self, X):
        return self.classes_[(self.decision_function(X) > 0.).astype(int)]

    def explain(self, X, *, reference):
        """Average exact field contributions over one reference row or a matrix of rows."""
        check_is_fitted(self, "estimators_")
        ref = np.asarray(reference, dtype=np.float64)
        if ref.ndim == 1:
            ref = ref[None]
        if ref.ndim != 2 or not len(ref):
            raise ValueError("Expected one or more reference rows")
        base, phi = 0., None
        for r in ref:
            for model in self.estimators_:
                b, values = model.explain(X, reference=r)
                base += b
                if phi is None:
                    phi = np.zeros_like(values)
                phi += values
        n = len(ref)*len(self.estimators_)
        return base/n, phi/n

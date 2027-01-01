"""Equal logit mixture of six SieveBoost paths."""
from numbers import Integral

from ..energy_paths.ensemble import EnergyBoostEnsemble
from .model import SieveBoost


class SieveBoostEnsemble(EnergyBoostEnsemble):
    """Use one common schema for all components and their grouped explanations."""

    def __init__(self, n_estimators=1536, patience=50, strength=.2,
                 feature_fraction=.8, random_state=257011, max_pairs=18, alpha=.1,
                 policy="sieve"):
        super().__init__(n_estimators, patience, strength, feature_fraction, random_state)
        self.max_pairs = max_pairs
        self.alpha = alpha
        self.policy = policy

    def fit(self, X, y, *, eval_set, groups=None, cats=(), entities=None):
        if eval_set is None:
            raise ValueError("Provide a disjoint validation pair for early stopping")
        if (isinstance(self.random_state, bool) or not isinstance(self.random_state, Integral)
                or self.random_state < 0):
            raise ValueError("Expected a nonnegative integer seed")
        models = []
        for i, (d, eta, reg) in enumerate(self.settings):
            params = dict(self.get_params(), random_state=int(self.random_state)+i)
            model = SieveBoost(max_depth=d, learning_rate=eta, l2=reg, **params)
            models.append(model.fit(X, y, eval_set=eval_set, groups=groups, cats=cats, entities=entities))
        self.estimators_ = tuple(models)
        self.classes_ = models[0].classes_
        self.n_features_in_ = models[0].n_features_in_
        self.groups_ = models[0].groups_
        self.n_estimators_ = sum(m.n_estimators_ for m in models)
        return self

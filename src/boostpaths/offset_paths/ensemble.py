"""Equal logit mixture of six OffsetBoost paths."""
from ..energy_paths.ensemble import EnergyBoostEnsemble
from .model import OffsetBoost


class OffsetBoostEnsemble(EnergyBoostEnsemble):
    """Use one common schema for all components and their grouped explanations."""

    def __init__(self, n_estimators=1536, patience=50, strength=.2,
                 feature_fraction=.8, random_state=256011, offset=2., evidence=True):
        super().__init__(n_estimators, patience, strength, feature_fraction, random_state)
        self.offset = offset
        self.evidence = evidence

    def fit(self, X, y, *, eval_set, groups=None, cats=()):
        if eval_set is None:
            raise ValueError("Provide a disjoint validation pair for early stopping")
        models = [OffsetBoost(max_depth=d, learning_rate=eta, l2=reg, **self.get_params())
                  .fit(X, y, eval_set=eval_set, groups=groups, cats=cats)
                  for d, eta, reg in self.settings]
        self.estimators_ = tuple(models)
        self.classes_ = models[0].classes_
        self.n_features_in_ = models[0].n_features_in_
        self.groups_ = models[0].groups_
        self.n_estimators_ = sum(m.n_estimators_ for m in models)
        return self

"""An explicit compute-for-stability control for PairedTableBoost."""
from numbers import Integral

import numpy as np
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import validate_data

from .geometry_six import GeometryBoostSix
from .paired import PairedTableBoost


class SplitAveragedBoost(GeometryBoostSix):
    """Average independent fits of the full six-path algorithm on the logit scale.

    Each component selects its own horizons and weights on its internal split
    and refits on the full supplied sample. Supply validation_splits as one
    index vector per repetition for grouped, profile or temporal data.
    Explanation uses one common reference, even if a component is nonlinear.
    All components contribute equally. Both training and inference costs grow
    approximately linearly with repeats.
    """

    def __init__(self, *, repeats=4, n_estimators=768, patience=50, random_state=0):
        self.repeats = repeats
        self.n_estimators = n_estimators
        self.patience = patience
        self.random_state = random_state

    def seeds(self):
        for name in ("repeats", "n_estimators", "patience", "random_state"):
            value = getattr(self, name)
            if (isinstance(value, bool) or not isinstance(value, Integral)
                    or value < (0 if name == "random_state" else 1)):
                raise ValueError(f"Invalid {name}")
        # Preserve the first fit as a paired, reproducible single-run control.
        return tuple(int(self.random_state) + 1000*j for j in range(self.repeats))

    def fit(self, X, y, *, validation_splits=None):
        """Learn all components on separate validation splits of one training set."""
        seeds = self.seeds()
        x, y = validate_data(self, X, y, dtype=np.float64, order="C", ensure_min_samples=6)
        check_classification_targets(y)
        classes = np.unique(y)
        if len(classes) != 2:
            raise ValueError("Only binary classification is supported. Expected exactly two classes.")
        splits = [None]*len(seeds) if validation_splits is None else list(validation_splits)
        if len(splits) != len(seeds):
            raise ValueError("Provide one validation index array per repetition")
        components = [PairedTableBoost(n_estimators=self.n_estimators, patience=self.patience,
                                       random_state=seed).fit(x, y, validation_indices=indices)
                      for seed, indices in zip(seeds, splits, strict=True)]
        self.classes_ = classes
        self.components_ = components
        self.estimators_ = [path for m in components for path in m.estimators_]
        self.rounds_ = np.concatenate([m.rounds_ for m in components])
        self.weights_ = np.concatenate([m.weights_ for m in components]) / len(components)
        return self

"""Sample-dependent stabilization of paths and weak field contributions."""
from numbers import Real

import numpy as np

from .compact_six import CompactBoostSix
from .consensus_fork import _fields, _project
from .stable_duo import entropy_weights
from .subtree import SubtreeBoost


def tuning(n, n_valid, slack, allowance, threshold):
    """The slack is in mean log loss, allowance in total log loss."""
    for v in (allowance, threshold):
        if isinstance(v, bool) or not isinstance(v, Real) or not np.isfinite(v) or v < 0:
            raise ValueError("Invalid regularization")
    return max(slack, allowance/n_valid), threshold*min(1., np.sqrt(1500./n))


def stabilize(model, x, n_valid, groups, allowance, threshold):
    slack, cutoff = tuning(len(x), n_valid, model.slack, allowance, threshold)
    model.weights_ = entropy_weights(model.validation_loss_, slack)
    model.slack_, model.threshold_ = slack, cutoff
    if cutoff:
        _project(model, x, groups, 0., cutoff)
    return model


class RegularizedSubtreeBoost(SubtreeBoost):
    """Six paths with an entropy constraint and optional field projection.

    allowance limits the cost of diversifying paths in total validation nats
    when the ordinary average slack is too small. The field projection
    threshold decreases as inverse square root of training size above 1500.
    """
    def __init__(self, *, n_estimators=768, random_state=0, pruning="nested", power=1., prior=.5,
                 allowance=1.5, threshold=.65):
        super().__init__(n_estimators=n_estimators, random_state=random_state, pruning=pruning,
                         power=power, prior=prior)
        self.allowance = allowance
        self.threshold = threshold

    def fit(self, X, y, *, validation_indices=None, groups=None):
        tuning(1, 1, self.slack, self.allowance, self.threshold)
        super().fit(X, y, validation_indices=validation_indices)
        x = np.asarray(X, dtype=float)
        groups = _fields(groups, x.shape[1])
        _, va = CompactBoostSix(random_state=self.random_state)._split(
            np.unique(y, return_inverse=True)[1], validation_indices)
        for key in ("field_retention_", "field_energy_", "field_scatter_", "rms_shift_", "mean_drift_"):
            self.__dict__.pop(key, None)
        return stabilize(self, x, len(va), groups, self.allowance, self.threshold)

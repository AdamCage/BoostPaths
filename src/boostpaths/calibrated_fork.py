"""Default settings selected on the development panel before study 169."""
from sklearn.utils.validation import check_is_fitted

from .consensus_fork import ConsensusForkBoost


class CalibratedForkBoost(ConsensusForkBoost):
    """Binary boosted tables using competing split geometries and grouped leaf shrinkage.

    Use fit(X, y, validation_indices=..., groups=...) on finite numeric inputs.
    Pass the same consecutive, zero-based field IDs to explain for grouped effects.
    The default reference is the training mean. A real reference row is preferable
    for discrete inputs. Positive contributions point to classes_[1] in log odds.
    """

    def __init__(self, *, n_estimators=96, patience=50, random_state=0, sample=24576,
                 max_bins=96, geometry="surface", switch=True, max_fields=5, slack=.0005,
                 strength=0., threshold=.65):
        super().__init__(n_estimators=n_estimators, patience=patience, random_state=random_state,
                         sample=sample, max_bins=max_bins, geometry=geometry, switch=switch,
                         max_fields=max_fields, slack=slack, strength=strength, threshold=threshold)

    def predict(self, X):
        check_is_fitted(self, "estimators_")
        return super().predict(X)

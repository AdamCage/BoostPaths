"""Distance attenuation for the optional two-coordinate LocalPairBoost correction."""
import numpy as np

from .local_pair import LocalPairBoost


def support_weight(distance, radius):
    """Unit weight within two local radii, inverse-square attenuation thereafter."""
    ratio = np.divide(2*radius, distance, out=np.ones_like(distance, dtype=float), where=distance > 0)
    return np.minimum(1., ratio)**2


def radii(index, k):
    """Distance to kth other point, accounting for the row itself at distance zero."""
    tree = index.tree
    # Request a single order statistic in 2D. No dense distance matrix.
    return tree.query(tree.data, k=[k+1], workers=1)[0].ravel()


def attenuate(index, radius, k, xy):
    """Weight a query by coverage of its neighbors in the training design."""
    output = np.empty(len(xy))
    for start in range(0, len(xy), 1024):
        rows = (xy[start:start+1024]-index.center)/index.scale
        distances, ids = index.tree.query(rows, k=k, workers=1)
        typical = np.median(radius[ids], axis=1)
        output[start:start+len(rows)] = support_weight(distances[:, -1], typical)
    return output


class RadiusPairBoost(LocalPairBoost):
    """Shrink the learned local logit correction for points outside its support.

    Uses the LocalPairBoost selector and the same two-column Shapley formula.
    An active model retains training coordinates and label-derived values.
    """

    def fit(self, X, y, *, validation_indices=None):
        super().fit(X, y, validation_indices=validation_indices)
        self.radii_ = None if self.index_ is None else radii(self.index_, self.choice_["k"])
        return self

    def _local(self, xy):
        raw = super()._local(xy)
        return raw*attenuate(self.index_, self.radii_, self.choice_["k"], xy)

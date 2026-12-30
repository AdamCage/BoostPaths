"""Grouped validation and antithetic cluster perturbations for concentrated tables."""
import numpy as np
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import validate_data
from threadpoolctl import threadpool_limits

from .adaptive_paths import perturbations
from .adaptive_table import AdaptiveTableBoost
from .concentrated import ConcentratedTableBoost
from .streamed import StreamedTableBoost


def _units(units, n):
    ids = np.asarray(units)
    if ids.shape != (n,) or ids.dtype.kind not in "iu":
        raise ValueError("Provide one integer cluster ID per training row")
    _, index = np.unique(ids, return_inverse=True)
    if len(np.unique(index)) < 4:
        raise ValueError("Need at least four independent clusters")
    return index


def cluster_split(y, units, seed):
    """Hold out entire clusters. Try random orderings until both labels occur on both sides."""
    y = np.asarray(y)
    ids = _units(units, len(y))
    counts = np.bincount(ids)
    rng = np.random.default_rng(seed)
    for _ in range(128):
        order = rng.permutation(len(counts))
        sizes = np.cumsum(counts[order])[1:-2]
        k = 2+np.argmin(abs(sizes-.2*len(y)))
        holdout = np.isin(ids, order[:k])
        if (min(holdout.sum(), (~holdout).sum()) >= 4
                and all(len(np.unique(y[a])) == 2 for a in (holdout, ~holdout))):
            return np.flatnonzero(~holdout), np.flatnonzero(holdout)
    raise ValueError("Could not find a grouped binary holdout")


def multipliers(ids, pairs, seed):
    """Zero-sum paired increments, constant on each comparison unit, with magnitude <= 1."""
    _, index = np.unique(ids, return_inverse=True)
    signs = perturbations(int(index.max())+1, pairs, seed)[:, index]
    centered = signs-signs.mean(axis=1, keepdims=True)
    return centered/np.maximum(1., abs(centered).max(axis=1, keepdims=True))


class _ClusterPath(AdaptiveTableBoost):
    def fit_units(self, x, y, val, ids):
        self._comparison = ids[val]
        try:
            return self.fit(x, y, validation_indices=val)
        finally:
            del self._comparison

    def select(self, curves, traces, vy):
        signs = multipliers(self._comparison, self.pairs, self.random_state)
        with threadpool_limits(limits=1, user_api="blas"):
            reduced = [signs @ (np.logaddexp(0., raw)-vy*raw).T for raw in traces]
        return StreamedTableBoost.select(self, curves, reduced, vy)


class ClusterTableBoost(ConcentratedTableBoost):
    """Keep connected observations together in selection and validation perturbations.

    units identifies clusters of rows. groups identifies groups of columns.
    Neither raw identifier array enters the feature matrix. For repeated
    measurements, supply the transitive closure of all grouping constraints
    (including identical predictor profiles when the evaluation requires it).
    The default weighted loss still targets an average row, not an average unit.
    """

    def fit(self, X, y, *, units, groups=None):
        seeds = self.seeds()
        if (isinstance(self.threshold, bool) or not isinstance(self.threshold, (int, float, np.number))
                or not np.isrealobj(self.threshold) or not 0 <= self.threshold < np.inf):
            raise ValueError("Invalid threshold")
        x, y = validate_data(self, X, y, dtype=np.float64, order="C", ensure_min_samples=8)
        check_classification_targets(y)
        classes = np.unique(y)
        if len(classes) != 2:
            raise ValueError("Only binary classification is supported")
        g = np.arange(x.shape[1]) if groups is None else np.asarray(groups)
        if (g.shape != (x.shape[1],) or g.dtype.kind not in "iu"
                or not np.array_equal(np.unique(g), np.arange(len(np.unique(g))))):
            raise ValueError("Expected contiguous integer feature groups from zero")
        ids = _units(units, len(y))
        models, sizes = [], []
        for seed in seeds:
            train, val = cluster_split(y, ids, seed)
            component = _ClusterPath(n_estimators=self.n_estimators, patience=self.patience,
                                     random_state=seed).fit_units(x, y, val, ids)
            models.append(component)
            sizes.append((len(train), len(val), len(np.unique(ids[val]))))
        self.validation_sizes_ = np.asarray(sizes)
        return self._combine(models, x, classes, g.astype(np.int64))

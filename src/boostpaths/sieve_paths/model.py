"""Group cross-fitted logit offsets followed by shared-threshold Newton trees."""
import math
import numpy as np
from sklearn.utils.validation import check_is_fitted

from ..canopy_paths.kernel import advance, predict
from ..canopy_paths.model import _cuts, _encode, _labels
from ..energy_paths.model import EnergyBoost
from ..loom_paths.explain import explain_bins
from ..loom_paths.kernel import grow
from ..offset_paths.encoding import _matrix
from .encoding import SieveEncoder


class SieveBoost(EnergyBoost):
    """Learn a group-screened initial function before fitting residual trees.

    groups identifies the original field of each column. entities identifies
    dependent rows. By default identical input profiles form an entity.
    Use policy='main' to remove both pair corrections, or policy='loose'
    to fit their unpenalized nonnegative coefficients on the same half splits.
    """

    def __init__(self, n_estimators=1536, max_depth=8, learning_rate=.05,
                 min_leaf=8, l2=6., max_bins=128, patience=50, logit_l2=.05,
                 strength=.2, feature_fraction=.8, random_state=257011,
                 max_pairs=18, alpha=.1, policy="sieve"):
        super().__init__(n_estimators, max_depth, learning_rate, min_leaf, l2, max_bins,
                         patience, logit_l2, strength, feature_fraction, random_state)
        self.max_pairs = max_pairs
        self.alpha = alpha
        self.policy = policy

    def fit(self, X, y, *, eval_set=None, groups=None, cats=(), entities=None):
        self._check()
        n, width = _matrix(X).shape
        labels = np.unique(_labels(y, n))
        if len(labels) != 2:
            raise ValueError("SieveBoost requires two classes")
        y = (np.asarray(y) == labels[1]).astype(np.float64)
        encoder = SieveEncoder(self.policy, self.max_pairs, self.alpha, self.random_state)
        groups = np.arange(width) if groups is None else np.asarray(groups)
        X, raw = encoder.fit_transform(X, y, groups, cats, entities)
        parents = np.repeat(encoder.mapping_[:, None], 2, axis=1)
        p = X.shape[1]
        fields = int(groups.max())+1
        rng = np.random.default_rng(self.random_state)
        sampled = math.ceil(self.feature_fraction*fields)
        tau = float(self.strength*math.sqrt(2.*math.log(max(2, fields))))
        cuts = tuple(_cuts(X[:, j], self.max_bins) for j in range(p))
        x = _encode(X, cuts)
        sizes = np.array([len(c) for c in cuts], dtype=np.int32)
        d = int(self.max_depth)
        limit = (1 << d)-1
        rules = np.full((self.n_estimators, limit, 5), -1, dtype=np.int32)
        values = np.zeros((self.n_estimators, 2*limit+1))
        start = math.log(y.sum()/(n-y.sum()))
        if eval_set is not None:
            v, z = eval_set
            v, check = encoder.transform(v)
            v = _encode(v, cuts)
            z = _labels(z, len(v))
            if not np.isin(z, labels).all():
                raise ValueError("Unknown validation class")
            z = (z == labels[1]).astype(np.float64)
        m = max(1, min(1 << (d-1), n//(2*self.min_leaf)))
        bins = int(sizes.max())+1
        workspace = (np.empty((p, bins, 3)), np.empty((p, bins)),
                     np.empty((2, m, 3), np.int64), np.empty((m, 2)))
        levels = np.zeros((self.n_estimators, d, 9))
        charges = parents
        energy = np.full(int(charges.max())+1, (2.*tau)**2)
        masks = np.ones((d, fields), dtype=bool)
        best, keep, curve = np.inf, int(self.n_estimators), []
        stabilizer = float(self.logit_l2/math.sqrt(n))
        for t in range(int(self.n_estimators)):
            if sampled < fields:
                masks.fill(False)
                indices = rng.random(masks.shape).argpartition(sampled-1, axis=1)
                np.put_along_axis(masks, indices[:, :sampled], True, axis=1)
            grow(x, sizes, y, raw, rules[t], values[t], float(self.l2), int(self.min_leaf),
                 float(self.learning_rate), start, stabilizer, parents, charges, energy,
                 tau, masks, workspace, levels[t])
            if eval_set is not None:
                change = predict(v, 0., rules[t:t+1], values[t:t+1])
                loss = advance(check, change, z)
                curve.append(loss)
                if loss < best:
                    best, keep = loss, t+1
                    retained = energy.copy()
                if t+1-keep >= self.patience:
                    break
        self.energy_ = energy if eval_set is None else retained
        self.encoder_, self.parents_ = encoder, parents
        self.n_features_in_, self.classes_ = width, labels
        self.intercept_, self.thresholds_ = encoder.bias_, cuts
        self.rules_, self.values_ = rules[:keep].copy(), values[:keep].copy()
        self.n_estimators_, self.evaluated_ = keep, t+1
        self.validation_curve_ = np.asarray(curve)
        self.levels_ = levels[:keep].copy()
        self.stabilizer_, self.tau_, self.groups_ = stabilizer, tau, groups.astype(np.int64, copy=True)
        return self

    def decision_function(self, X):
        check_is_fitted(self, "encoder_")
        design, offset = self.encoder_.transform(X)
        return offset+predict(_encode(design, self.thresholds_), 0., self.rules_, self.values_)

    def explain(self, X, *, reference, groups=None):
        """Return the reference logit and exact contributions of the original fields."""
        check_is_fitted(self, "encoder_")
        if groups is not None and not np.array_equal(groups, self.groups_):
            raise ValueError("Expected the original training groups")
        design, _ = self.encoder_.transform(X)
        anchor, offset = self.encoder_.transform(np.asarray(reference)[None])
        x = _encode(design, self.thresholds_)
        ref = _encode(anchor, self.thresholds_)[0]
        base, phi = explain_bins(x, ref, x, x, self.parents_, self.rules_,
                                 self.values_, int(self.groups_.max())+1)
        return float(base+offset[0]), phi+self.encoder_.explain(X, reference)

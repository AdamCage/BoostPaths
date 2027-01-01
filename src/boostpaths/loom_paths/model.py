"""Binary shared-threshold trees with a history-dependent field penalty."""
import math

import numpy as np

from ..canopy_paths.kernel import advance, predict
from ..canopy_paths.model import _cuts, _encode, _labels, _matrix
from sklearn.utils.validation import check_is_fitted

from .kernel import grow
from ..energy_paths.model import EnergyBoost
from .encoding import SupportEncoder


class LoomBoost(EnergyBoost):
    """Penalize a two-field split through both evolving original-field norms.

    parents_ maps every deployed column to two original field IDs. Repeated
    IDs mean a univariate transformation. levels_ has the same eight entries
    as EnergyBoost plus the previous energy of the second field. Its seventh
    entry stores the previous energy of the first field. With coupled=False
    each pair instead pays into a separate account. Sampling and explanations
    still operate on the original fields.
    """
    def __init__(self, n_estimators=1536, max_depth=8, learning_rate=.05,
                 min_leaf=8, l2=6., max_bins=128, patience=50, logit_l2=.05,
                 strength=.2, feature_fraction=.8, random_state=257011,
                 max_pairs=18, pair_targets=False, coupled=True):
        super().__init__(n_estimators, max_depth, learning_rate, min_leaf, l2, max_bins,
                         patience, logit_l2, strength, feature_fraction, random_state)
        self.max_pairs = max_pairs
        self.pair_targets = pair_targets
        self.coupled = coupled

    def fit(self, X, y, *, eval_set=None, groups=None, cats=()):
        """Fit using training-only pair counts and full maps for validation."""
        self._check()
        if not isinstance(self.coupled, bool):
            raise ValueError("Expected a boolean coupled flag")
        n, width = _matrix(X).shape
        labels = np.unique(_labels(y, n))
        if len(labels) != 2:
            raise ValueError("LoomBoost requires two classes")
        y = (np.asarray(y) == labels[1]).astype(np.float64)
        encoder = SupportEncoder(self.max_pairs, self.pair_targets, self.random_state)
        groups = np.arange(width) if groups is None else np.asarray(groups)
        X = encoder.fit_transform(X, y, groups, cats)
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
        raw = np.full(n, start)
        if eval_set is not None:
            v, z = eval_set
            v = _encode(encoder.transform(v), cuts)
            z = _labels(z, len(v))
            if not np.isin(z, labels).all():
                raise ValueError("Unknown validation class")
            z = (z == labels[1]).astype(np.float64)
            check = np.full(len(v), start)
        m = max(1, min(1 << (d-1), n//(2*self.min_leaf)))
        bins = int(sizes.max())+1
        workspace = (np.empty((p, bins, 3)), np.empty((p, bins)),
                     np.empty((2, m, 3), np.int64), np.empty((m, 2)))
        levels = np.zeros((self.n_estimators, d, 9))
        charges = encoder.parents_.copy()
        if not self.coupled:
            for idx, pair in enumerate(encoder.pairs_):
                charges[(encoder.parents_ == pair).all(axis=1)] = fields+idx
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
                 float(self.learning_rate), start, stabilizer, encoder.parents_, charges, energy,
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
        self.encoder_, self.parents_ = encoder, encoder.parents_.copy()
        self.charges_ = charges
        self.n_features_in_, self.classes_ = width, labels
        self.intercept_, self.thresholds_ = start, cuts
        self.rules_, self.values_ = rules[:keep].copy(), values[:keep].copy()
        self.n_estimators_, self.evaluated_ = keep, t+1
        self.validation_curve_ = np.asarray(curve)
        self.levels_ = levels[:keep].copy()
        self.stabilizer_, self.tau_, self.groups_ = stabilizer, tau, groups.astype(np.int64, copy=True)
        return self

    def decision_function(self, X):
        check_is_fitted(self, "encoder_")
        x = _encode(self.encoder_.transform(X), self.thresholds_)
        return predict(x, self.intercept_, self.rules_, self.values_)

    def explain(self, X, *, reference, groups=None):
        """Explain the deployed logit using exactly the training field map."""
        from .explain import explain_bins
        check_is_fitted(self, "encoder_")
        if groups is not None and not np.array_equal(groups, self.groups_):
            raise ValueError("Expected the original training groups")
        x = _encode(self.encoder_.transform(X), self.thresholds_)
        ref = self.encoder_.transform(np.asarray(reference)[None])
        r = _encode(ref, self.thresholds_)[0]
        off = self.encoder_.offset_
        m01, m10 = np.zeros_like(x), np.zeros_like(x)
        if self.encoder_.pairs_:
            first, second = self.encoder_.mixed(X, reference)
            m01[:, off:] = _encode(first, self.thresholds_[off:])
            m10[:, off:] = _encode(second, self.thresholds_[off:])
        base, phi = explain_bins(x, r, m01, m10, self.parents_, self.rules_,
                                 self.values_, int(self.groups_.max())+1)
        return float(base+self.intercept_), phi

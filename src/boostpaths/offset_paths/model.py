"""Binary shared-threshold trees with a history-dependent field penalty."""
import math
from numbers import Real

import numpy as np

from ..canopy_paths.kernel import advance, predict
from ..canopy_paths.model import _cuts, _encode, _labels, _matrix
from sklearn.utils.validation import check_is_fitted

from ..energy_paths.kernel import grow
from ..energy_paths.model import EnergyBoost
from .encoding import FieldEncoder


class OffsetBoost(EnergyBoost):
    """Smoothed field penalty with optional out-of-fold categorical evidence.

    groups maps numeric columns to original fields. cats contains *field*
    indices. A nonnegative offset initializes the field norm at offset*tau.
    energy_ includes this initial squared norm. Column IDs in levels_ refer
    to encoder_.groups_. Explanations always operate on original fields.
    """
    def __init__(self, n_estimators=1536, max_depth=8, learning_rate=.05,
                 min_leaf=8, l2=6., max_bins=128, patience=50, logit_l2=.05,
                 strength=.2, feature_fraction=.8, random_state=256011,
                 offset=2., evidence=True):
        super().__init__(n_estimators, max_depth, learning_rate, min_leaf, l2, max_bins,
                         patience, logit_l2, strength, feature_fraction, random_state)
        self.offset = offset
        self.evidence = evidence

    def fit(self, X, y, *, eval_set=None, groups=None, cats=()):
        """Fit using out-of-fold training evidence and full maps for validation."""
        self._check()
        if (isinstance(self.offset, bool) or not isinstance(self.offset, Real)
                or not math.isfinite(self.offset) or self.offset < 0):
            raise ValueError("Expected finite nonnegative offset")
        if not isinstance(self.evidence, bool):
            raise ValueError("Expected a boolean evidence flag")
        n, width = _matrix(X).shape
        labels = np.unique(_labels(y, n))
        if len(labels) != 2:
            raise ValueError("OffsetBoost requires two classes")
        y = (np.asarray(y) == labels[1]).astype(np.float64)
        encoder = FieldEncoder(random_state=self.random_state)
        groups = np.arange(width) if groups is None else np.asarray(groups)
        X = encoder.fit_transform(X, y, groups, cats if self.evidence else ())
        p, groups = X.shape[1], encoder.groups_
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
        levels = np.zeros((self.n_estimators, d, 8))
        energy = np.full(fields, (float(self.offset)*tau)**2)
        masks = np.ones((d, fields), dtype=bool)
        best, keep, curve = np.inf, int(self.n_estimators), []
        stabilizer = float(self.logit_l2/math.sqrt(n))
        for t in range(int(self.n_estimators)):
            if sampled < fields:
                masks.fill(False)
                indices = rng.random(masks.shape).argpartition(sampled-1, axis=1)
                np.put_along_axis(masks, indices[:, :sampled], True, axis=1)
            grow(x, sizes, y, raw, rules[t], values[t], float(self.l2), int(self.min_leaf),
                 float(self.learning_rate), start, stabilizer, groups, energy, tau,
                 0, masks, workspace, levels[t])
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
        self.encoder_ = encoder
        self.n_features_in_, self.classes_ = width, labels
        self.intercept_, self.thresholds_ = start, cuts
        self.rules_, self.values_ = rules[:keep].copy(), values[:keep].copy()
        self.n_estimators_, self.evaluated_ = keep, t+1
        self.validation_curve_ = np.asarray(curve)
        self.levels_ = levels[:keep].copy()
        self.stabilizer_, self.tau_, self.groups_ = stabilizer, tau, groups[:width].copy()
        return self

    def decision_function(self, X):
        check_is_fitted(self, "encoder_")
        x = _encode(self.encoder_.transform(X), self.thresholds_)
        return predict(x, self.intercept_, self.rules_, self.values_)

    def explain(self, X, *, reference, groups=None):
        """Explain the deployed logit using exactly the training field map."""
        from ..canopy_paths.explain import explain_bins
        check_is_fitted(self, "encoder_")
        if groups is not None and not np.array_equal(groups, self.groups_):
            raise ValueError("Expected the original training groups")
        x = _encode(self.encoder_.transform(X), self.thresholds_)
        ref = self.encoder_.transform(np.asarray(reference)[None])
        r = _encode(ref, self.thresholds_)[0]
        base, phi = explain_bins(x, r, self.encoder_.groups_, self.rules_, self.values_)
        return float(base+self.intercept_), phi

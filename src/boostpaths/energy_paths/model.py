"""Binary shared-threshold trees with a history-dependent field penalty."""
import math
from numbers import Integral, Real

import numpy as np

from ..canopy_paths.kernel import advance, predict
from ..canopy_paths.model import CanopyBoost, _cuts, _encode, _labels, _matrix
from .kernel import grow

PENALTIES = ("energy", "fee", "fresh")


class EnergyBoost(CanopyBoost):
    """Regularize all jumps charged to the same original field.

    Pass finite numeric columns and optionally their original field indices to
    fit. A level draws a subset of whole fields without replacement. 'energy'
    charges the increment of the field norm, 'fee' charges tau squared on first
    use only, 'fresh' forgets history. Set strength=0 to remove the penalty.

    levels_ records split count, column, bin, raw and profiled gains, jump
    multiplier, previous field energy and energy added (before learning rate).
    Unused levels are zero. energy_ includes only the retained trees.
    """
    def __init__(self, n_estimators=1536, max_depth=8, learning_rate=.05,
                 min_leaf=8, l2=6., max_bins=128, patience=50, logit_l2=.05,
                 strength=.4, feature_fraction=.8, random_state=255011,
                 penalty="energy"):
        super().__init__(n_estimators, max_depth, learning_rate, min_leaf,
                         l2, max_bins, "axis", patience)
        self.logit_l2 = logit_l2
        self.strength = strength
        self.feature_fraction = feature_fraction
        self.random_state = random_state
        self.penalty = penalty

    def _check(self):
        super()._check()
        for v in (self.strength, self.logit_l2, self.feature_fraction):
            if isinstance(v, bool) or not isinstance(v, Real) or not math.isfinite(v) or v < 0:
                raise ValueError("Expected finite nonnegative scales")
        if not 0 < self.feature_fraction <= 1 or self.penalty not in PENALTIES:
            raise ValueError("Invalid feature fraction or penalty")
        if (isinstance(self.random_state, bool) or not isinstance(self.random_state, Integral)
                or self.random_state < 0):
            raise ValueError("Expected a nonnegative integer seed")

    def fit(self, X, y, *, eval_set=None, groups=None):
        """Fit trees and, with eval_set=(Xv, yv), keep the first loss minimum."""
        self._check()
        X = _matrix(X)
        n, p = X.shape
        groups = np.arange(p) if groups is None else np.asarray(groups)
        if (groups.shape != (p,) or groups.dtype.kind not in "iu" or
                not np.array_equal(np.unique(groups), np.arange(len(np.unique(groups))))):
            raise ValueError("Expected one contiguous zero-based field ID per column")
        groups = groups.astype(np.int64, copy=True)
        fields = int(groups.max())+1
        rng = np.random.default_rng(self.random_state)
        sampled = math.ceil(self.feature_fraction*fields)
        tau = float(self.strength*math.sqrt(2.*math.log(max(2, fields))))
        y = _labels(y, n)
        labels = np.unique(y)
        if len(labels) != 2:
            raise ValueError("EnergyBoost requires two classes")
        y = (y == labels[1]).astype(np.float64)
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
            v = _encode(_matrix(v, p), cuts)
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
        energy = np.zeros(fields)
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
                 PENALTIES.index(self.penalty), masks, workspace, levels[t])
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
        self.n_features_in_, self.classes_ = p, labels
        self.intercept_, self.thresholds_ = start, cuts
        self.rules_, self.values_ = rules[:keep].copy(), values[:keep].copy()
        self.n_estimators_, self.evaluated_ = keep, t+1
        self.validation_curve_ = np.asarray(curve)
        self.levels_ = levels[:keep].copy()
        self.stabilizer_, self.tau_, self.groups_ = stabilizer, tau, groups
        return self

    def explain(self, X, *, reference, groups=None):
        """Use the original training groups by default for exact logit Shapley values."""
        return super().explain(X, reference=reference,
                               groups=self.groups_ if groups is None else groups)

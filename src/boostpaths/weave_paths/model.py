"""Threshold trees with separate shrinkage of contrasts between nodes."""
import math
from numbers import Real

import numpy as np

from ..canopy_paths.kernel import advance, predict
from ..canopy_paths.model import _cuts, _encode, _labels, _matrix
from ..loom_paths.model import LoomBoost
from ..loom_paths.encoding import SupportEncoder
from ..strand_paths.model import StrandBoost
from ..strand_paths.trees import EntityMap
from .kernel import grow


class WeavePath(LoomBoost):
    """Single trajectory on univariate columns with an optional column-to-field map.

    levels_[..., :8] follows EnergyBoost with profiled rather than raw gain
    in column 3. Columns 8:14 give the common slope, contrast multiplier,
    initial contrast energy, noise trace, deferrals and resumed splits.
    """
    def __init__(self, n_estimators=1536, max_depth=8, learning_rate=.05,
                 min_leaf=3, l2=6., max_bins=128, patience=50, logit_l2=.05,
                 strength=.2, feature_fraction=.8, random_state=257011,
                 kappa=1., defer=True):
        super().__init__(n_estimators, max_depth, learning_rate, min_leaf, l2, max_bins,
                         patience, logit_l2, strength, feature_fraction, random_state, max_pairs=0)
        self.kappa = kappa
        self.defer = defer

    def fit(self, X, y, *, eval_set=None, groups=None):
        """Use group indices to charge all encodings of a field together."""
        self._check()
        if (isinstance(self.kappa, bool) or not isinstance(self.kappa, Real)
                or not math.isfinite(self.kappa) or self.kappa < 0. or not isinstance(self.defer, bool)):
            raise ValueError("Expected finite nonnegative kappa and boolean defer")
        n, width = _matrix(X).shape
        labels = np.unique(_labels(y, n))
        if len(labels) != 2:
            raise ValueError("WeavePath requires two classes")
        y = (np.asarray(y) == labels[1]).astype(np.float64)
        encoder = SupportEncoder(self.max_pairs, self.pair_targets, self.random_state)
        groups = np.arange(width) if groups is None else np.asarray(groups)
        X = encoder.fit_transform(X, y, groups, ())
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
        workspace = (np.empty((p, bins, 3)), np.empty((p, bins, 5)),
                     np.empty((2, m, 4), np.int64), np.empty((m, 2)))
        levels = np.zeros((self.n_estimators, d, 14))
        energy = np.full(fields, (2.*tau)**2)
        masks = np.ones((d, fields), dtype=bool)
        best, keep, curve = np.inf, int(self.n_estimators), []
        stabilizer = float(self.logit_l2/math.sqrt(n))
        for t in range(int(self.n_estimators)):
            if sampled < fields:
                masks.fill(False)
                indices = rng.random(masks.shape).argpartition(sampled-1, axis=1)
                np.put_along_axis(masks, indices[:, :sampled], True, axis=1)
            grow(x, sizes, y, raw, rules[t], values[t], float(self.l2), int(self.min_leaf),
                 float(self.learning_rate), start, stabilizer, groups, energy, tau, masks,
                 workspace, levels[t], float(self.kappa), self.defer)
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
        self.n_features_in_, self.classes_ = width, labels
        self.intercept_, self.thresholds_ = start, cuts
        self.rules_, self.values_ = rules[:keep].copy(), values[:keep].copy()
        self.n_estimators_, self.evaluated_ = keep, t+1
        self.validation_curve_ = np.asarray(curve)
        self.levels_ = levels[:keep].copy()
        self.stabilizer_, self.tau_, self.groups_ = stabilizer, tau, groups.astype(np.int64, copy=True)
        return self


class WeaveBoost(StrandBoost):
    """Binary classifier with shared cut schedules and shrunk node contrasts.

    Supply X with numeric columns and identify nominal fields via cats. Pass
    disjoint training and validation roles. Entity IDs link rows within a role.
    Set policy="tree" to omit match tables, kappa=0 to remove contrast shrinkage,
    or defer=False to finish branches that cannot accept the current cut.
    Contrast shrinkage applies only to the two depth-eight trajectories.
    """

    def __init__(self, n_estimators=1536, patience=50, strength=.2,
                 feature_fraction=.8, random_state=257011, policy="strand", min_leaf=3,
                 kappa=.45, defer=True):
        super().__init__(n_estimators, patience, strength, feature_fraction, random_state, policy, min_leaf)
        self.kappa = kappa
        self.defer = defer

    def _trees(self, x, y, cats, group, v, labels):
        paths = []
        for j, (depth, rate, reg) in enumerate(self.settings):
            seed = int(self.random_state)+j
            encoder = EntityMap()
            training = encoder.fit_transform(x, y, cats, group, seed)
            learner = WeavePath(n_estimators=self.n_estimators, max_depth=depth,
                                min_leaf=self.min_leaf, learning_rate=rate, l2=reg,
                                strength=self.strength, feature_fraction=self.feature_fraction,
                                random_state=seed, patience=self.patience,
                                kappa=self.kappa if depth == 8 else 0., defer=self.defer)
            # All predicates are univariate. Pass through the already expanded
            # matrix once, then bind the fixed deployment lookup to the path.
            learner.fit(training, y, groups=encoder.parents_[:, 0],
                        eval_set=(encoder.transform(v), labels))
            if not np.array_equal(encoder.parents_, learner.parents_):
                raise ArithmeticError("Split field map changed")
            learner.encoder_ = encoder
            learner.n_features_in_ = x.shape[1]
            paths.append(learner)
        return paths

"""Shared-threshold boosting with unit-specific replication in each candidate."""
from copy import copy
from numbers import Integral, Real
import math

import numpy as np
from threadpoolctl import threadpool_limits

from ..canopy_paths.kernel import predict
from ..canopy_paths.model import _cuts, _encode, _labels, _matrix
from ..crest_paths.basis import compile_path, merge
from ..crest_paths.model import clusters
from ..loom_paths.encoding import SupportEncoder
from ..offset_paths.encoding import _columns
from ..strand_paths.atlas import train
from ..strand_paths.model import POLICIES
from ..strand_paths.trees import EntityMap
from ..weave_paths import WeaveBoost, WeavePath
from .calibration import basis, calibrate, unit_weights
from .kernel import advance, grow

ADJUSTMENTS = ("local", "global", "none")


def _ids(values, n):
    if values is None:
        return np.arange(n)
    v = np.asarray(values)
    if v.shape != (n,) or v.dtype.kind not in "iu":
        raise ValueError("Provide one integer unit ID per row")
    return v


def _weights(ids, balance):
    return unit_weights(ids) if balance else np.ones(len(ids))


def _groups(X, entities, ids):
    # A leakage-prevention group can contain several scoring units.
    group = clusters(X, ids if entities is None else entities)
    _, first, pos = np.unique(ids, return_index=True, return_inverse=True)
    if not np.array_equal(group[first[pos]], group):
        raise ValueError("A unit spans several split groups")
    return group


class CohortPath(WeavePath):
    """One path. groups maps encoded columns to original fields, units identifies rows.

    levels_[..., :14] follows WeavePath. The last five columns record the sum
    and minimum of information factors, count reduced by more than 1e-10,
    raw and adjusted curvature summed over selected splits.
    """
    def __init__(self, n_estimators=1536, max_depth=8, learning_rate=.05,
                 min_leaf=3, l2=6., max_bins=128, patience=50, logit_l2=.05,
                 strength=.2, feature_fraction=.8, random_state=257011,
                 kappa=.45, defer=True, adjustment="local", balance=True):
        super().__init__(n_estimators, max_depth, learning_rate, min_leaf, l2, max_bins,
                         patience, logit_l2, strength, feature_fraction, random_state,
                         kappa, defer)
        self.adjustment = adjustment
        self.balance = balance

    def fit(self, X, y, *, eval_set=None, groups=None, units=None, validation_units=None):
        """Pass units within each role to weight and group repeated measurements."""
        if self.adjustment not in ADJUSTMENTS or not isinstance(self.balance, bool):
            raise ValueError("Invalid adjustment or balance")
        if eval_set is None and validation_units is not None:
            raise ValueError("Validation IDs need a validation pair")
        self._check()
        if (isinstance(self.kappa, bool) or not isinstance(self.kappa, Real)
                or not math.isfinite(self.kappa) or self.kappa < 0. or not isinstance(self.defer, bool)):
            raise ValueError("Expected finite nonnegative kappa and boolean defer")
        n, width = _matrix(X).shape
        labels = np.unique(_labels(y, n))
        if len(labels) != 2:
            raise ValueError("CohortPath requires two classes")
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
        _, ids = np.unique(_ids(units, n), return_inverse=True)
        ids = ids.ravel().astype(np.int64)
        weight = _weights(ids, self.balance)
        count = int(ids.max()+1)
        multiplier = {"none": 1., "local": -1., "global": count/n}[self.adjustment]
        if count == n:
            multiplier = 1.
        positives = weight @ y
        start = math.log(positives/(weight @ (1.-y)))
        raw = np.full(n, start)
        if eval_set is not None:
            v, z = eval_set
            v = _encode(encoder.transform(v), cuts)
            z = _labels(z, len(v))
            if not np.isin(z, labels).all():
                raise ValueError("Unknown validation class")
            z = (z == labels[1]).astype(np.float64)
            check = np.full(len(v), start)
            validation_weight = _weights(_ids(validation_units, len(v)), self.balance)
        m = max(1, min(1 << (d-1), n//(2*self.min_leaf)))
        bins = int(sizes.max())+1
        workspace = (np.empty((p, bins, 3)), np.empty((p, bins, 5)),
                     np.empty((2, m, 4), np.int64), np.empty((m, 2)))
        scratch = (np.empty(bins, np.int64), np.empty(n, np.int64), np.empty(count), np.empty(count))
        levels = np.zeros((self.n_estimators, d, 19))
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
                 workspace, levels[t], float(self.kappa), self.defer, ids, weight, multiplier, scratch)
            if eval_set is not None:
                change = predict(v, 0., rules[t:t+1], values[t:t+1])
                loss = advance(check, change, z, validation_weight)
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


class CohortBoost(WeaveBoost):
    """Binary prediction for rows from new subjects, with exact field contributions.

    Fit accepts integer units and validation_units for repeated measurements.
    IDs only affect training. The default balances unit mass, using a local
    variance factor at every cut. With no unit IDs every row is a singleton.
    Larger split blocks for encodings and calibration can be passed separately
    as entities and validation_entities. The learner needs a validation pair.
    """
    def __init__(self, n_estimators=1536, patience=50, strength=.2,
                 feature_fraction=.8, random_state=257011, policy="strand", min_leaf=3,
                 kappa=.45, defer=True, adjustment="local", balance=True):
        super().__init__(n_estimators, patience, strength, feature_fraction, random_state,
                         policy, min_leaf, kappa, defer)
        self.adjustment = adjustment
        self.balance = balance

    def _trees(self, x, y, cats, group, v, labels, units, validation_units):
        paths = []
        for j, (depth, rate, reg) in enumerate(self.settings):
            seed = int(self.random_state)+j
            encoder = EntityMap()
            training = encoder.fit_transform(x, y, cats, group, seed)
            learner = CohortPath(n_estimators=self.n_estimators, max_depth=depth,
                                min_leaf=self.min_leaf, learning_rate=rate, l2=reg,
                                strength=self.strength, feature_fraction=self.feature_fraction,
                                random_state=seed, patience=self.patience,
                                kappa=self.kappa if depth == 8 else 0., defer=self.defer,
                                adjustment=self.adjustment, balance=self.balance)
            # All predicates are univariate. Pass through the already expanded
            # matrix once, then bind the fixed deployment lookup to the path.
            learner.fit(training, y, groups=encoder.parents_[:, 0],
                        eval_set=(encoder.transform(v), labels), units=units,
                        validation_units=validation_units)
            if not np.array_equal(encoder.parents_, learner.parents_):
                raise ArithmeticError("Split field map changed")
            learner.encoder_ = encoder
            learner.n_features_in_ = x.shape[1]
            paths.append(learner)
        return paths

    def fit(self, X, y, *, eval_set, cats=(), entities=None, validation_entities=None,
            units=None, validation_units=None):
        models = self.fit_family(X, y, eval_set=eval_set, cats=cats, entities=entities,
                                 validation_entities=validation_entities, policies=(self.policy,),
                                 units=units, validation_units=validation_units)
        self.__dict__.update(models[self.policy].__dict__)
        return self

    def fit_family(self, X, y, *, eval_set, cats=(), entities=None,
                   validation_entities=None, policies=POLICIES, units=None, validation_units=None):
        """Share the six pairs of stopping paths and the dictionary across controls."""
        if (not policies or any(k not in POLICIES for k in policies) or len(set(policies)) != len(policies)
                or eval_set is None or len(eval_set) != 2 or isinstance(self.random_state, bool)
                or not isinstance(self.random_state, Integral) or self.random_state < 0):
            raise ValueError("Expected known policies, a validation pair and a nonnegative seed")
        x = _matrix(X)
        v = _matrix(eval_set[0], x.shape[1])
        y, z = _labels(y, len(x)), _labels(eval_set[1], len(v))
        classes = np.unique(y)
        if len(classes) != 2 or not np.isin(z, classes).all():
            raise ValueError("Two training classes and known validation labels required")
        y, z = (y == classes[1]).astype(float), (z == classes[1]).astype(float)
        _columns(x, np.arange(x.shape[1]), cats)
        if (units is None) != (validation_units is None):
            raise ValueError("Supply both sets of unit IDs or neither")
        if self.adjustment not in ADJUSTMENTS or not isinstance(self.balance, bool):
            raise ValueError("Invalid adjustment or balance")
        u = _ids(units, len(x))
        vu = _ids(validation_units, len(v))
        if units is not None and not set(map(int, u)).isdisjoint(map(int, vu)):
            raise ValueError("Training and validation units must be disjoint")
        g, h = _groups(x, entities, u), _groups(v, validation_entities, vu)
        weights = _weights(u, self.balance)
        count = int(h.max())+1
        if count < 2 or g.max() < 2:
            raise ValueError("At least three training and two validation groups required")
        assign = np.random.default_rng([int(self.random_state), 260, 0]).permutation(count)[h] % 2
        with threadpool_limits(limits=1):
            maps, trace = train(x, y, cats, g, policies)
            centers = {k: (m.predict(x).mean(0) if np.all(weights == 1.)
                           else np.average(m.predict(x), axis=0, weights=weights))
                       for k, m in maps.items()}
            values = {k: m.predict(v) for k, m in maps.items()}
            pieces = {k: [] for k in maps}
            halves = []
            for side in range(2):
                stop = assign == side
                models = self._trees(x, y, cats, g, v[stop], z[stop], u, vu[stop])
                nodes, center, design, report = basis(models, x, v[~stop], weights)
                mu = center[-1]
                report.update(paths=[dict(kept=m.n_estimators_, curve=m.validation_curve_.tolist())
                                     for m in models], stop=int(stop.sum()), calibrate=int((~stop).sum()),
                              groups=int(len(np.unique(h[~stop]))), fits={})
                for k in maps:
                    a = values[k][~stop]-centers[k]
                    b, w, alpha, stats = calibrate(design, a, z[~stop], mu, h[~stop],
                                                   _weights(vu[~stop], self.balance))
                    shift = float(mu+b-center @ w-centers[k] @ alpha)
                    fitted = [compile_path(m, vals, w, shift)
                              for m, vals in zip(models, nodes, strict=True)]
                    predicted = np.mean([m.decision_function(v) for m in fitted], axis=0)+values[k] @ alpha
                    gap = float(np.max(np.abs(predicted[~stop]-(mu+b+design @ w+a @ alpha))))
                    if gap > 1.e-9:
                        raise ArithmeticError("Compilation error")
                    report["fits"][k] = dict(weights=w.tolist(), blocks=alpha.tolist(), b=b,
                                             shift=shift, center=centers[k].tolist(), compile_error=gap,
                                             **stats)
                    pieces[k].append((fitted, alpha, predicted))
                halves.append(report)
            family = {}
            for k, ((a, alpha_a, f), (b, alpha_b, r)) in pieces.items():
                answer = copy(self)
                answer.policy = k
                answer.estimators_ = tuple(merge(s, t) for s, t in zip(a, b, strict=True))
                answer.n_estimators_ = sum(m.n_estimators_ for m in answer.estimators_)
                answer.tables_, answer.slopes_ = maps[k], (alpha_a+alpha_b)*.5
                answer.classes_, answer.n_features_in_ = classes, x.shape[1]
                answer.validation_fold_ = assign
                answer.dictionary_, answer.calibration_ = trace, tuple(halves)
                err = np.abs(answer.decision_function(v)-(f+r)*.5)
                answer.merge_error_ = float(np.max(err))
                if answer.merge_error_ > 1.e-9:
                    raise ArithmeticError("Prefix merge error")
                family[k] = answer
        return family

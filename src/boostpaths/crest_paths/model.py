"""Cross-fit a nonnegative mixture of stopped tree ensembles, then compile it into six paths."""
from collections import defaultdict
from copy import copy
from numbers import Integral

import numpy as np
from threadpoolctl import threadpool_limits

from ..canopy_paths.model import _encode, _labels
from ..energy_paths.ensemble import EnergyBoostEnsemble
from ..loom_paths.model import LoomBoost
from ..offset_paths.encoding import _matrix
from .basis import budgets, compile_path, expansion, merge, priority, vector_predict
from .calibrate import RankLoss, optimize
from .credits import credits

POLICIES = ("crest", "loss", "scale", "base")


def clusters(x, entities):
    """Union validation rows with the same group or the same encoded profile."""
    _, ids = np.unique(x, axis=0, return_inverse=True)
    ids = ids.ravel()
    if entities is None:
        return ids
    identities = np.asarray(entities)
    if identities.shape != ids.shape or identities.dtype.kind not in "iu":
        raise ValueError("Provide one integer entity per validation row")
    parent = np.arange(ids.max()+1)

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    first = {}
    for value, key in zip(ids, identities, strict=True):
        a, b = root(value), root(first.setdefault(key, value))
        parent[max(a, b)] = min(a, b)
    return np.unique([root(i) for i in ids], return_inverse=True)[1].ravel()


def _draw(x, seed):
    if len(x) < 9:
        raise ValueError("At least nine training rows are required")
    rows = np.random.default_rng([seed, 260, 1]).permutation(len(x))
    return rows[:8], rows[8:136]


def _mean(models, a):
    return np.mean([model.decision_function(a) for model in models], axis=0)


def _basis(models, x, v, seed):
    """Accumulate the logit and attribution designs before consulting calibration labels."""
    rank, mass = priority(models)
    p = len(rank)
    if p < 2:
        raise ValueError("The robust signed top set needs at least two fields")
    limits = budgets(p, max(model.max_depth for model in models))
    refs, query = _draw(x, seed)
    n = len(models)
    phi = np.zeros((8, len(query), p, len(limits)))
    center = np.zeros(len(limits))
    design = np.zeros((len(v), len(limits)))
    nodes = []
    error = 0.
    for model in models:
        fields = model.parents_[:, 0].copy()
        values = expansion(model.rules_, model.values_, fields, rank, limits)
        nodes.append(values)
        bins = _encode(model.encoder_.transform(x), model.thresholds_)
        raw = vector_predict(bins, model.intercept_, model.rules_, values)
        center += raw.mean(0)/n
        encoded = _encode(model.encoder_.transform(v), model.thresholds_)
        design += vector_predict(encoded, model.intercept_, model.rules_, values)/n
        for a, ref in enumerate(refs):
            base, effects = credits(bins[query], bins[ref], fields, model.rules_, values, p)
            phi[a] += effects/n
            error = max(error, float(np.max(np.abs(base+model.intercept_-raw[ref]))),
                        float(np.max(np.abs(base+model.intercept_+effects.sum(1)-raw[query]))))
    if error > 1.e-8 or not np.allclose(design[:, -1], _mean(models, v), atol=1.e-10, rtol=0.):
        raise ArithmeticError("Budget attribution or full-model identity failed")
    return (design-center, center, nodes, RankLoss(phi),
            dict(mass=mass.tolist(), rank=rank.tolist(), budgets=limits.tolist(),
                 center=center.tolist(), attribution_error=error, queries=len(query)))


def _correct(models, x, v, y, entities, seed, policies):
    z, center, nodes, penalty, record = _basis(models, x, v, seed)
    mu = center[-1]
    result = {}
    record["solutions"] = {}
    for policy in policies:
        if policy == "base":
            weights = np.zeros(len(center))
            weights[-1] = 1.
            b, checks = 0., {}
        else:
            b, weights, checks = optimize(z, y, mu, entities, penalty if policy == "crest" else None,
                                          scale_only=policy == "scale")
        shift = float(mu+b-center @ weights)
        fitted = tuple(compile_path(model, out, weights, shift)
                       for model, out in zip(models, nodes, strict=True))
        err = float(np.max(np.abs(_mean(fitted, v)-(mu+b+z @ weights))))
        if err > 1.e-9:
            raise ArithmeticError("Mixture compilation mismatch")
        violations, _ = penalty.separate(weights)
        result[policy] = fitted
        record["solutions"][policy] = dict(
            b=b, weights=weights.tolist(), compile_error=err, shift=shift,
            robust=int(np.sum(violations < penalty.target-1.e-10)),
            margin=int(np.sum(violations <= 0.)),
            tail=float(weights @ (penalty.gram @ weights)), **checks)
    return result, record


class CrestBoost(EnergyBoostEnsemble):
    """Binary classification with a calibrated path budget and exact field attributions.

    Supply a validation pair and optionally integer validation_entities. The
    estimator uses two disjoint validation halves, exchanging their roles for
    early stopping and calibration. All training and validation rows should
    be separated by entity by the caller. 'groups' maps columns to fields.

    policy='loss' removes the explanation penalty, 'scale' only fits a shift
    and a common nonnegative multiplier, and 'base' keeps the unmodified
    cross-fitted prefixes. All share the same six tree-growing settings.
    """

    def __init__(self, n_estimators=1536, patience=50, strength=.2,
                 feature_fraction=.8, random_state=257011, policy="crest"):
        super().__init__(n_estimators, patience, strength, feature_fraction, random_state)
        self.policy = policy

    def fit(self, X, y, *, eval_set, groups=None, cats=(), validation_entities=None):
        """Fit one policy. Published comparisons can share the same fits with fit_family."""
        output = self.fit_family(X, y, eval_set=eval_set, groups=groups, cats=cats,
                                 validation_entities=validation_entities, policies=(self.policy,))
        self.__dict__.update(output[self.policy].__dict__)
        return self

    def _grow(self, x, y, v, labels, cats, groups):
        models = []
        for j, (depth, rate, reg) in enumerate(self.settings):
            learner = LoomBoost(n_estimators=self.n_estimators, patience=self.patience,
                                strength=self.strength, feature_fraction=self.feature_fraction,
                                random_state=int(self.random_state)+j, max_depth=depth,
                                learning_rate=rate, l2=reg, max_pairs=0)
            models.append(learner.fit(x, y, eval_set=(v, labels), cats=cats, groups=groups))
        return models

    def fit_family(self, X, y, *, eval_set, groups=None, cats=(), validation_entities=None,
                   policies=POLICIES):
        """Return fitted copies, one per policy. No test inputs are needed."""
        if (not policies or any(k not in POLICIES for k in policies) or len(set(policies)) != len(policies)
                or eval_set is None or isinstance(self.random_state, bool)
                or not isinstance(self.random_state, Integral) or self.random_state < 0):
            raise ValueError("Expected known policies, a validation pair and a nonnegative seed")
        x = _matrix(X)
        y = _labels(y, len(x))
        v = _matrix(eval_set[0], x.shape[1])
        labels = _labels(eval_set[1], len(v))
        classes = np.unique(y)
        if len(classes) != 2 or not np.isin(labels, classes).all():
            raise ValueError("Expected two classes and known validation labels")
        g = clusters(v, validation_entities)
        count = int(g.max())+1
        if count < 2:
            raise ValueError("Need at least two validation groups")
        seed = int(self.random_state)
        assignment = np.random.default_rng([seed, 260, 0]).permutation(count)[g] % 2
        pieces = defaultdict(list)
        traces = []
        with threadpool_limits(limits=1):
            for i in (0, 1):
                stop = assignment == i
                models = self._grow(x, y, v[stop], labels[stop], cats, groups)
                variants, report = _correct(models, x, v[~stop], (labels[~stop] == classes[1]).astype(float),
                                            g[~stop], seed, policies)
                traces.append(dict(stop=int(stop.sum()), calibrate=int((~stop).sum()),
                                   groups=int(len(np.unique(g[~stop]))),
                                   paths=[dict(kept=m.n_estimators_, curve=m.validation_curve_.tolist())
                                          for m in models], **report))
                for k, models_k in variants.items():
                    pieces[k].append(models_k)
            family = {}
            for k, (a, b) in pieces.items():
                answer = copy(self)
                answer.policy = k
                answer.estimators_ = tuple(merge(u, w) for u, w in zip(a, b, strict=True))
                answer.n_estimators_ = sum(m.n_estimators_ for m in answer.estimators_)
                answer.n_features_in_, answer.classes_, answer.groups_ = x.shape[1], classes, a[0].groups_
                answer.validation_fold_ = assignment
                answer.calibration_ = tuple(traces)
                check = (_mean(a, v)+_mean(b, v))*.5
                answer.merge_error_ = float(np.max(np.abs(check-answer.decision_function(v))))
                if answer.merge_error_ > 1.e-9:
                    raise ArithmeticError("Prefix merge mismatch")
                family[k] = answer
        return family

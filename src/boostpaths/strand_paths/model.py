"""StrandBoost: cross-group match variance and shared-threshold trees."""
from copy import copy
from numbers import Integral

import numpy as np
from sklearn.utils.validation import check_is_fitted
from threadpoolctl import threadpool_limits

from ..canopy_paths.model import _labels
from ..crest_paths.basis import compile_path, merge
from ..crest_paths.model import clusters
from ..energy_paths.ensemble import EnergyBoostEnsemble
from ..loom_paths.model import LoomBoost
from ..offset_paths.encoding import _columns, _matrix
from .atlas import train
from .trees import EntityMap, basis, calibrate

POLICIES = ("strand", "tree", "single", "diagonal")


class StrandBoost(EnergyBoostEnsemble):
    """Binary classification on one numeric column per original field.

    cats identifies nominal columns. Provide training and validation group IDs
    when one entity can contribute multiple rows. Use disjoint entities between
    roles. Within each role identical feature profiles are always connected.
    """

    def __init__(self, n_estimators=1536, patience=50, strength=.2,
                 feature_fraction=.8, random_state=257011, policy="strand", min_leaf=3):
        super().__init__(n_estimators, patience, strength, feature_fraction, random_state)
        self.policy = policy
        self.min_leaf = min_leaf

    def _trees(self, x, y, cats, group, v, labels):
        paths = []
        for j, (depth, rate, reg) in enumerate(self.settings):
            seed = int(self.random_state)+j
            encoder = EntityMap()
            training = encoder.fit_transform(x, y, cats, group, seed)
            learner = LoomBoost(n_estimators=self.n_estimators, max_depth=depth,
                                min_leaf=self.min_leaf, learning_rate=rate, l2=reg,
                                strength=self.strength, feature_fraction=self.feature_fraction,
                                random_state=seed, max_pairs=0, patience=self.patience)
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

    def fit(self, X, y, *, eval_set, cats=(), entities=None, validation_entities=None):
        models = self.fit_family(X, y, eval_set=eval_set, cats=cats, entities=entities,
                                 validation_entities=validation_entities, policies=(self.policy,))
        self.__dict__.update(models[self.policy].__dict__)
        return self

    def fit_family(self, X, y, *, eval_set, cats=(), entities=None,
                   validation_entities=None, policies=POLICIES):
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
        g, h = clusters(x, entities), clusters(v, validation_entities)
        count = int(h.max())+1
        if count < 2 or g.max() < 2:
            raise ValueError("At least three training and two validation groups required")
        assign = np.random.default_rng([int(self.random_state), 260, 0]).permutation(count)[h] % 2
        with threadpool_limits(limits=1):
            maps, trace = train(x, y, cats, g, policies)
            centers = {k: m.predict(x).mean(0) for k, m in maps.items()}
            values = {k: m.predict(v) for k, m in maps.items()}
            pieces = {k: [] for k in maps}
            halves = []
            for side in range(2):
                stop = assign == side
                models = self._trees(x, y, cats, g, v[stop], z[stop])
                nodes, center, design, report = basis(models, x, v[~stop])
                mu = center[-1]
                report.update(paths=[dict(kept=m.n_estimators_, curve=m.validation_curve_.tolist())
                                     for m in models], stop=int(stop.sum()), calibrate=int((~stop).sum()),
                              groups=int(len(np.unique(h[~stop]))), fits={})
                for k in maps:
                    a = values[k][~stop]-centers[k]
                    b, w, alpha, stats = calibrate(design, a, z[~stop], mu, h[~stop])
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
            for k, ((a, u, f), (b, w, r)) in pieces.items():
                answer = copy(self)
                answer.policy = k
                answer.estimators_ = tuple(merge(s, t) for s, t in zip(a, b, strict=True))
                answer.n_estimators_ = sum(m.n_estimators_ for m in answer.estimators_)
                answer.tables_, answer.slopes_ = maps[k], (u+w)*.5
                answer.classes_, answer.n_features_in_ = classes, x.shape[1]
                answer.validation_fold_ = assign
                answer.dictionary_, answer.calibration_ = trace, tuple(halves)
                err = np.abs(answer.decision_function(v)-(f+r)*.5)
                answer.merge_error_ = float(np.max(err))
                if answer.merge_error_ > 1.e-9:
                    raise ArithmeticError("Prefix merge error")
                family[k] = answer
        return family

    def decision_function(self, X):
        check_is_fitted(self, "tables_")
        x = _matrix(X, self.n_features_in_)
        # Sum three terms in fixed order independently of prediction batch size.
        return super().decision_function(x)+(self.tables_.predict(x)*self.slopes_).sum(axis=1)

    def explain(self, X, *, reference):
        """Return a reference logit and raw-field Shapley values for the deployed model."""
        check_is_fitted(self, "tables_")
        x = _matrix(X, self.n_features_in_)
        refs = np.asarray(reference)
        refs = _matrix(refs[None] if refs.ndim == 1 else refs, self.n_features_in_)
        base, phi = super().explain(x, reference=refs)
        base += float(self.tables_.predict(refs).mean(0) @ self.slopes_)
        for ref in refs:
            phi += (self.tables_.explain(x, ref) @ self.slopes_)/len(refs)
        return base, phi

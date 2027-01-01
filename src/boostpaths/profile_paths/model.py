"""Trees with a profiled scalar match-table direction and field-level explanations."""
from copy import copy
from hashlib import sha256
import math
from numbers import Integral, Real

import numpy as np
from threadpoolctl import threadpool_limits

from ..canopy_paths.kernel import advance, predict
from ..canopy_paths.model import _cuts, _encode, _labels, _matrix
from ..loom_paths.model import LoomBoost
from ..loom_paths.encoding import SupportEncoder
from ..strand_paths.model import StrandBoost
from ..crest_paths.basis import compile_path, merge
from ..crest_paths.model import clusters
from ..offset_paths.encoding import _columns
from ..strand_paths.atlas import train
from ..strand_paths.trees import EntityMap, basis, calibrate
from .offset import crossfit
from .kernel import grow


MODES = ("after", "residual", "profile")
POLICIES = ("bundle", "late", "tree")


class ProfilePath(LoomBoost):
    """Tree component of a jointly trained trajectory. Table slopes are separate.

    levels_[..., :8] follows EnergyBoost using the norm appropriate to the
    selected mode. Columns 8:12 store coupling/A, extra gain, b/A and resumed
    splits. For profile, 12:16 flag cut and field disagreements with after
    and residual respectively at the current training state.
    """
    def __init__(self, n_estimators=1536, max_depth=8, learning_rate=.05,
                 min_leaf=3, l2=6., max_bins=128, patience=50, logit_l2=.05,
                 strength=.2, feature_fraction=.8, random_state=257011,
                 strategy="profile", ridge=4.):
        super().__init__(n_estimators, max_depth, learning_rate, min_leaf, l2, max_bins,
                         patience, logit_l2, strength, feature_fraction, random_state, max_pairs=0)
        self.strategy = strategy
        self.ridge = ridge

    def fit(self, X, y, *, eval_set=None, groups=None, offsets=None):
        """Pass a pair of fixed signals for training and stopping when using eval_set."""
        self._check()
        if (isinstance(self.ridge, bool) or not isinstance(self.ridge, Real)
                or not math.isfinite(self.ridge) or self.ridge <= 0. or self.strategy not in MODES):
            raise ValueError("Expected positive finite ridge and a recognized strategy")
        mode = MODES.index(self.strategy)
        if offsets is None or len(offsets) != 2:
            raise ValueError("Expected a pair of training and stopping signals")

        def signal(a, n):
            value = np.asarray(a, dtype=np.float64, order="C")
            if value.shape != (n,) or not np.isfinite(value).all():
                raise ValueError("One finite scalar offset signal required per row")
            return value

        n, width = _matrix(X).shape
        labels = np.unique(_labels(y, n))
        if len(labels) != 2:
            raise ValueError("ProfilePath requires two classes")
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
        train_signal = signal(offsets[0], n)
        steps = np.zeros(self.n_estimators)
        if eval_set is not None:
            v, z = eval_set
            v = _encode(encoder.transform(v), cuts)
            z = _labels(z, len(v))
            if not np.isin(z, labels).all():
                raise ValueError("Unknown validation class")
            z = (z == labels[1]).astype(np.float64)
            check = np.full(len(v), start)
            stop_signal = signal(offsets[1], len(v))
        m = max(1, min(1 << (d-1), n//(2*self.min_leaf)))
        bins = int(sizes.max())+1
        workspace = (np.empty((p, bins, 4)), np.empty((p, bins, 4)),
                     np.empty((2, m, 4), np.int64), np.empty((m, 3)))
        levels = np.zeros((self.n_estimators, d, 16))
        energy = np.full(fields, (2.*tau)**2)
        masks = np.ones((d, fields), dtype=bool)
        best, keep, curve = np.inf, int(self.n_estimators), []
        stabilizer = float(self.logit_l2/math.sqrt(n))
        for t in range(int(self.n_estimators)):
            if sampled < fields:
                masks.fill(False)
                indices = rng.random(masks.shape).argpartition(sampled-1, axis=1)
                np.put_along_axis(masks, indices[:, :sampled], True, axis=1)
            steps[t] = grow(x, sizes, y, raw, train_signal, rules[t], values[t], float(self.l2),
                            int(self.min_leaf), float(self.learning_rate), start, stabilizer,
                            groups, energy, tau, masks, workspace, levels[t], mode, float(self.ridge))
            if eval_set is not None:
                change = predict(v, 0., rules[t:t+1], values[t:t+1])
                loss = advance(check, change+steps[t]*stop_signal, z)
                curve.append(loss)
                if loss < best:
                    best, keep = loss, t+1
                    retained = energy.copy()
                if t+1-keep >= self.patience:
                    break
        self.steps_ = steps[:keep].copy()
        self.slope_ = float(self.steps_.sum())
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


class ProfileBoost(StrandBoost):
    """Match-table offsets jointly fitted with univariate tree splits.

    Pass a disjoint validation set. Specify categorical columns by position and
    group repeated rows using integer entity IDs within each role. strategy is
    'profile', 'residual' or 'after'. policy is 'bundle', 'late' or 'tree'.
    The public ensemble includes table effects in both prediction and explain.
    """

    def __init__(self, n_estimators=1536, patience=50, strength=.2,
                 feature_fraction=.8, random_state=257011, policy="bundle", min_leaf=3,
                 strategy="profile", ridge=4.):
        super().__init__(n_estimators, patience, strength, feature_fraction, random_state, policy, min_leaf)
        self.strategy = strategy
        self.ridge = ridge

    def _paths(self, x, y, cats, group, v, labels, signal, offset):
        paths = []
        for j, (depth, rate, reg) in enumerate(self.settings):
            seed = int(self.random_state)+j
            encoder = EntityMap()
            training = encoder.fit_transform(x, y, cats, group, seed)
            learner = ProfilePath(n_estimators=self.n_estimators, max_depth=depth,
                                  min_leaf=self.min_leaf, learning_rate=rate, l2=reg,
                                  strength=self.strength, feature_fraction=self.feature_fraction,
                                  random_state=seed, patience=self.patience,
                                  strategy=self.strategy, ridge=self.ridge)
            learner.fit(training, y, groups=encoder.parents_[:, 0], offsets=(signal, offset),
                        eval_set=(encoder.transform(v), labels))
            if not np.array_equal(encoder.parents_, learner.parents_):
                raise ArithmeticError("Split field map changed")
            learner.encoder_ = encoder
            learner.n_features_in_ = x.shape[1]
            logits = learner.decision_function(v)+offset*learner.slope_
            score = np.logaddexp(0., (1.-2.*labels)*logits).mean()
            if abs(score-learner.validation_curve_.min()) > 1.e-9:
                raise ArithmeticError("Prefix or table step changed")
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
        cats = tuple(cats)
        _columns(x, np.arange(x.shape[1]), cats)
        g, h = clusters(x, entities), clusters(v, validation_entities)
        count = int(h.max())+1
        if count < 2 or g.max() < 2:
            raise ValueError("At least three training and two validation groups required")
        assign = np.random.default_rng([int(self.random_state), 260, 0]).permutation(count)[h] % 2
        with threadpool_limits(limits=1):
            signal, fold, records = crossfit(x, y, cats, g, self.random_state)
            table, trace = train(x, y, cats, g, ("strand", "tree"))
            maps = {k: table["tree" if k == "tree" else "strand"] for k in policies}
            full = table["strand"]
            offset = full.predict(v).sum(axis=1)-full.predict(x).sum(axis=1).mean()
            centers = {k: m.predict(x).mean(0) for k, m in maps.items()}
            values = {k: m.predict(v) for k, m in maps.items()}
            pieces = {k: [] for k in maps}
            halves = []
            for side in range(2):
                stop = assign == side
                models = self._paths(x, y, cats, g, v[stop], z[stop], signal, offset[stop])
                beta = float(np.mean([m.slope_ for m in models]))
                nodes, center, design, report = basis(models, x, v[~stop])
                mu = center[-1]
                report.update(beta=beta, paths=[dict(kept=m.n_estimators_, slope=m.slope_,
                                               curve=m.validation_curve_.tolist())
                                     for m in models], stop=int(stop.sum()), calibrate=int((~stop).sum()),
                              groups=int(len(np.unique(h[~stop]))), fits={})
                for k in maps:
                    a = values[k][~stop]-centers[k]
                    # The first column family retains the table direction learnt in the
                    # tree trajectories. Controls allow a late fit or no match readout.
                    slope = beta if k == "bundle" else 0.
                    u = design+slope*a.sum(axis=1, keepdims=True)
                    b, w, correction, stats = calibrate(u, a, z[~stop], mu, h[~stop])
                    alpha = correction+slope*w.sum()
                    shift = float(mu+b-center @ w-centers[k] @ alpha)
                    fitted = [compile_path(m, vals, w, shift)
                              for m, vals in zip(models, nodes, strict=True)]
                    predicted = np.mean([m.decision_function(v) for m in fitted], axis=0)+values[k] @ alpha
                    gap = float(np.max(np.abs(predicted[~stop]-(mu+b+u @ w+a @ correction))))
                    if gap > 1.e-9:
                        raise ArithmeticError("Compilation error")
                    report["fits"][k] = dict(weights=w.tolist(), blocks=alpha.tolist(), b=b,
                                             shift=shift, correction=correction.tolist(),
                                             center=centers[k].tolist(), compile_error=gap,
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
                answer.crossfit_ = dict(records=records, partition=sha256(fold.tobytes()).hexdigest(),
                                        signal=sha256(signal.tobytes()).hexdigest(),
                                        mean=float(signal.mean()), rms=float(np.sqrt((signal**2).mean())))
                answer.dictionary_, answer.calibration_ = trace, tuple(halves)
                err = np.abs(answer.decision_function(v)-(f+r)*.5)
                answer.merge_error_ = float(np.max(err))
                if answer.merge_error_ > 1.e-9:
                    raise ArithmeticError("Prefix merge error")
                family[k] = answer
        return family

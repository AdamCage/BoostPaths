"""An optional two-field, multiscale nearest-neighbor Newton correction."""
from itertools import combinations

import numpy as np
from scipy.spatial import cKDTree
from scipy.special import expit
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_is_fitted, validate_data

from .compact_six import CompactBoostSix
from .group_tail import _groups
from .tail import TailBoost, _fit, collapse

SIZES = (4, 16, 64, 256)


def pairs(x):
    """High-cardinality pairs, using construction rows alone."""
    if len(x) < 2000:
        return []
    counts = np.asarray([len(np.unique(column)) for column in x.T])
    order = np.argsort(-counts, kind="stable")[:4]
    return list(combinations([int(j) for j in order if counts[j] >= 256], 2))


def line_search(f, y, d):
    """Maximize a simultaneous lower bound on validation loss reduction."""
    q = np.divide(np.tanh(f/2), 2*f, out=np.full_like(f, .25, dtype=float), where=f != 0)
    slope = float((y-expit(f)) @ d)
    curvature = float(q @ (d*d))
    if slope <= 0 or curvature == 0:
        return 0., 0.
    step = min(1., slope/curvature)
    return step, step*(slope-.5*step*curvature)


class Neighborhood:
    """One local index. Retains training coordinates, residuals and curvatures."""

    def __init__(self, x, y, f):
        self.center = x.mean(axis=0)
        self.scale = x.std(axis=0)
        self.scale[self.scale == 0] = 1.
        self.tree = cKDTree((x-self.center)/self.scale)
        p = expit(f)
        self.r = y-p
        self.h = p*(1-p)

    def evaluate(self, x, sizes):
        # Query the same maximum k during selection and prediction to keep
        # SciPy's handling of exact distance ties identical. Bound batch memory.
        result = np.empty((len(x), len(sizes)))
        for start in range(0, len(x), 1024):
            chunk = x[start:start+1024]
            _, ids = self.tree.query((chunk-self.center)/self.scale, k=SIZES[-1], workers=1)
            for j, k in enumerate(sizes):
                r = self.r[ids[:, :k]].sum(axis=1)
                h = self.h[ids[:, :k]].sum(axis=1)
                result[start:start+len(chunk), j] = np.clip(r/(1+h), -3., 3.)
        return result


def _construction(model, large, x, y, test):
    """Reconstruct the selected inner predictors, without labels from test."""
    train_f = np.zeros(len(x))
    test_f = np.zeros(len(test))
    for i, (n, w) in enumerate(zip(model.rounds_, model.weights_, strict=True)):
        if w == 0:
            continue
        if large:
            path, _ = _fit(model, i, int(n), len(x), x, y)
            collapse(path, model.tail_weights_[i])
        else:
            path = model._path(i, int(n)).fit(x, y)
        train_f += w*path.decision_function(x)
        test_f += w*path.decision_function(test)
    return train_f, test_f


def _loss(y, f):
    return float((np.logaddexp(0., f)-y*f).sum())


def choose(candidates, x, y, f, valid, vy, vf):
    best = None
    penalty = np.log(2*len(candidates)*len(SIZES))
    for pair in candidates:
        index = Neighborhood(x[:, pair], y, f)
        directions = index.evaluate(valid[:, pair], SIZES)
        for k, d in zip(SIZES, directions.T, strict=True):
            step, gain = line_search(vf, vy, d)
            if best is None or gain > best["bound"]:
                best = dict(pair=pair, k=k, multiplier=step, bound=gain, threshold=float(penalty),
                            before=_loss(vy, vf), after=_loss(vy, vf+step*d))
    return best


class LocalPairBoost(ClassifierMixin, BaseEstimator):
    """Six-path binary classifier plus at most one two-column local correction.

    The default base is CompactBoostSix on up to 16,384 construction rows and
    TailBoost above that size. The optional neighbor index stores two training
    columns and label-derived values. Treat a fitted model as sensitive data.
    Use explicit validation_indices for a grouped or temporal validation set.
    The built-in explain method handles the local term exactly on the logit scale.
    """

    def __init__(self, *, n_estimators=768, patience=50, random_state=0):
        self.n_estimators = n_estimators
        self.patience = patience
        self.random_state = random_state

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.classifier_tags.multi_class = False
        return tags

    def fit(self, X, y, *, validation_indices=None):
        """Learn the baseline and select a correction on its validation split."""
        x, y = validate_data(self, X, y, dtype=np.float64, order="C", ensure_min_samples=6)
        check_classification_targets(y)
        classes, target = np.unique(y, return_inverse=True)
        if len(classes) != 2:
            raise ValueError("Only binary classification is supported. Expected exactly two classes.")
        model = CompactBoostSix(**self.get_params())
        tr, val = model._split(target, validation_indices)
        large = len(tr) > 16384
        if large:
            model = TailBoost(**self.get_params())
        model.fit(x, target, validation_indices=val)
        candidates = pairs(x[tr])
        choice, index = None, None
        if candidates:
            a, b = x[tr], target[tr]
            f, vf = _construction(model, large, a, b, x[val])
            choice = choose(candidates, a, b, f, x[val], target[val], vf)
            if choice["bound"] > choice["threshold"]:
                index = Neighborhood(x[:, choice["pair"]], target, model.decision_function(x))
        self.base_, self.classes_ = model, classes
        self.choice_, self.index_ = choice, index
        self.n_pairs_ = len(candidates)
        return self

    def _local(self, xy):
        return self.choice_["multiplier"]*self.index_.evaluate(xy, [self.choice_["k"]])[:, 0]

    def decision_function(self, X):
        check_is_fitted(self, "base_")
        x = validate_data(self, X, dtype=np.float64, order="C", reset=False)
        logits = self.base_.decision_function(x)
        if self.index_ is not None:
            logits += self._local(x[:, self.choice_["pair"]])
        return logits

    def predict_proba(self, X):
        p = expit(self.decision_function(X))
        return np.column_stack((1-p, p))

    def predict(self, X):
        scores = self.decision_function(X)
        return self.classes_[(scores > 0).astype(int)]

    def explain(self, X, *, reference=None, groups=None):
        """Exact additive Shapley values for a single reference and grouped fields."""
        check_is_fitted(self, "base_")
        x = validate_data(self, X, dtype=np.float64, order="C", reset=False)
        g = _groups(groups, x.shape[1])
        ref = self.base_.estimators_[0].center_ if reference is None else np.asarray(reference, dtype=float)
        base, phi = self.base_.explain(x, reference=ref, groups=g)
        if self.index_ is not None:
            a, b = self.choice_["pair"]
            z = x[:, [a, b]]
            start = float(self._local(ref[None, [a, b]])[0])
            delta = self._local(z)-start
            if g[a] == g[b]:
                phi[:, g[a]] += delta
            else:
                first, second = z.copy(), z.copy()
                first[:, 1], second[:, 0] = ref[b], ref[a]
                contrast = self._local(first)-self._local(second)
                phi[:, g[a]] += .5*(delta+contrast)
                phi[:, g[b]] += .5*(delta-contrast)
            base += start
        return base, phi

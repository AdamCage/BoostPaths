"""Boosting with intermittent search over a two-dimensional set of updates."""
from dataclasses import dataclass
from numbers import Integral, Real

import numpy as np
from scipy.special import expit
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import validate_data

from .contrast import (ContrastBoost, Direction, Step, Tree, _dictionary, _encode,
                       _fit_direction, _projections)
from .contrast_kernel import best_products, bin_columns, grow
from .pathcontrast import PathContrastBoost, path_weights
from .pulse_kernel import select


@dataclass
class PulseStep(Step):
    """share is the added fraction of the proposal radius, removed is independent."""
    removed: float
    searched: bool


def _search(x, z, y, f, a, b, r, h, active, medians, tree, rng, model):
    xa, za, fa = x[a], z[a], f[a]
    candidates = []
    if model.projection:
        columns = rng.permutation(active)[:48]
        candidates.extend(_projections(za, r, h, columns, model.l2, model.history))
    if model.max_order >= 2:
        subsets = _dictionary(rng, active, model.max_order, 96)
        screen = min(len(a), 768)
        signs = np.ascontiguousarray(np.where(xa[:screen] > medians, 1, -1).T, dtype=np.int8)
        top = best_products(signs, subsets, r[:screen], h[:screen], model.l2)
        for k in top[top >= 0]:
            group = subsets[k][subsets[k] >= 0]
            candidates.append(Direction("product" + str(len(group)), group, medians[group]))
    usable = [c for c in candidates if _fit_direction(c, xa, za, fa, r, h, model.l2)]
    if not usable:
        return None, 0.0, 0.0, 0.0
    xb, zb, fb = x[b], z[b], f[b]
    anchor = model.learning_rate * tree.predict(xb)
    base = fb + anchor
    curvature = np.full_like(base, 0.25)
    np.divide(np.tanh(base / 2), 2 * base, out=curvature, where=base != 0)
    alternatives = np.vstack([model.radius * c.predict(xb, zb, fb) for c in usable])
    rule = ("box", "line", "add").index(model.rule)
    j, removed, added, bound = select(y[b] - expit(base), curvature, anchor,
                                      alternatives, float(model.penalty), rule)
    return (usable[j] if added > 0 else None), removed, added, bound


class PulsePath(ContrastBoost):
    """A tree path with occasional probes for high-gain geometric corrections.

    Each probe uses the same proposal rows as the current tree. Remaining
    rows in the batch compare corrections to that tree. A miss doubles the
    waiting interval up to max_gap. Accepted corrections restart probing.
    """

    def __init__(self, *, n_estimators=200, learning_rate=0.07, depth=4, l2=6.0,
                 max_bins=64, penalty=0.9, max_order=4, projection=True, history=True,
                 radius=0.35, rule="box", max_gap=16, adaptive=True, random_state=0):
        super().__init__(n_estimators=n_estimators, learning_rate=learning_rate, depth=depth,
                         l2=l2, max_bins=max_bins, penalty=penalty, max_order=max_order,
                         projection=projection, history=history, random_state=random_state)
        self.radius = radius
        self.rule = rule
        self.max_gap = max_gap
        self.adaptive = adaptive

    def _check_params(self):
        super()._check_params()
        if self.rule not in ("box", "line", "add"):
            raise ValueError("rule must be box, line or add")
        if not isinstance(self.radius, Real) or not 0 < self.radius <= 1:
            raise ValueError("radius must be in (0, 1]")
        if not isinstance(self.max_gap, Integral) or self.max_gap < 1:
            raise ValueError("max_gap must be a positive integer")

    def fit(self, X, y, *, eval_set=None, patience=50):
        """Train a path. With eval_set, retain the best validation prefix."""
        self._check_params()
        x, y = validate_data(self, X, y, dtype=np.float64, order="C", ensure_min_samples=4)
        check_classification_targets(y)
        classes, target = np.unique(y, return_inverse=True)
        if len(classes) != 2:
            raise ValueError("PulsePath requires two classes")
        if not isinstance(patience, Integral) or patience < 1:
            raise ValueError("patience must be positive")
        y = target.astype(float)
        self.classes_ = classes
        self.center_ = x.mean(axis=0)
        self.scale_ = x.std(axis=0)
        self.scale_[self.scale_ == 0] = 1
        self.intercept_ = float(np.log((y.sum() + 0.5) / ((1 - y).sum() + 0.5)))
        f = np.full(len(x), self.intercept_)
        z = _encode(x, self.center_, self.scale_)
        if eval_set is not None:
            vx, vy = validate_data(self, *eval_set, reset=False, dtype=np.float64, order="C")
            if not np.isin(vy, classes).all():
                raise ValueError("Unknown validation class")
            vy = (vy == classes[1]).astype(float)
            vz = _encode(vx, self.center_, self.scale_)
            vf = np.full(len(vx), self.intercept_)

        bins, thresholds = bin_columns(x, self.max_bins)
        sizes = np.array(list(map(len, thresholds)), dtype=np.int64)
        active = np.flatnonzero(sizes)
        medians = np.array([t[len(t) // 2] if len(t) else 0 for t in thresholds])
        # Choose the gap closest to a balanced partition, including tied features.
        for j in active:
            mass = np.bincount(bins[j], minlength=sizes[j] + 1).cumsum()[:-1]
            medians[j] = thresholds[j][np.argmin(abs(mass - len(y) / 2))]
        rng, extra_rng = map(np.random.default_rng, np.random.SeedSequence(self.random_state).spawn(2))
        n = len(y)
        m = min(n, 16384)
        split = int(0.7 * m)
        eta = self.learning_rate
        steps, losses = [], []
        best, next_search, gap = 0, 0, 1
        for iteration in range(self.n_estimators):
            batch = rng.choice(n, m, replace=False)
            a, b = batch[:split], batch[split:]
            prob = expit(f[a])
            r, h = y[a] - prob, np.maximum(1e-6, prob * (1 - prob))
            features = rng.permutation(active)[:max(1, int(np.ceil(0.8 * len(active))))]
            cols, ids, values = grow(bins, sizes, features, a, r, h, self.depth, float(self.l2))
            cuts = np.array([thresholds[c][k] for c, k in zip(cols, ids)], dtype=float)
            tree = Tree(cols, cuts, values)
            winner, removed, share, bound = None, 0.0, 0.0, 0.0
            searched = iteration == next_search and len(active) > 0
            if searched:
                winner, removed, share, bound = _search(
                    x, z, y, f, a, b, r, h, active, medians, tree, extra_rng, self)
                if self.adaptive:
                    gap = 1 if winner is not None else min(2 * gap, self.max_gap)
                else:
                    gap = self.max_gap
                next_search += gap
            tree.values *= eta * (1 - removed)
            if winner is not None:
                winner.slope *= self.radius * share
                winner.offset *= self.radius * share
            step = PulseStep(tree, winner, share, bound, removed, searched)
            steps.append(step)
            f += step.predict(x, z, f)
            if eval_set is not None:
                vf += step.predict(vx, vz, vf)
                losses.append(float(np.mean(np.logaddexp(0, vf) - vy * vf)))
                if losses[-1] < losses[best]:
                    best = iteration
                if iteration - best >= patience:
                    break
        self.validation_loss_ = np.array(losses)
        self.steps_ = steps if eval_set is None else steps[:best + 1]
        self.n_estimators_ = len(self.steps_)
        return self


class PulseBoost(PathContrastBoost):
    """Binary classification using a tree path and an intermittent hybrid path.

    Input is a finite numeric matrix. Validation indices refer only to X passed
    to fit. The public predictions and explanation use the same path weights.
    """

    def __init__(self, *, penalty=0.9, radius=0.35, max_gap=16, rule="box",
                 adaptive=True, max_order=4, projection=True, history=True,
                 n_estimators=768, patience=50, random_state=0):
        super().__init__(penalty=penalty, n_estimators=n_estimators, patience=patience,
                         random_state=random_state)
        self.radius = radius
        self.max_gap = max_gap
        self.rule = rule
        self.adaptive = adaptive
        self.max_order = max_order
        self.projection = projection
        self.history = history

    def _path(self, index, length):
        if index == 0:
            return ContrastBoost(n_estimators=length, policy="tree", random_state=self.random_state)
        return PulsePath(n_estimators=length, penalty=self.penalty, radius=self.radius,
                         max_gap=self.max_gap, rule=self.rule, adaptive=self.adaptive,
                         max_order=self.max_order, projection=self.projection,
                         history=self.history, random_state=self.random_state)

    def fit(self, X, y, *, validation_indices=None):
        x, y = validate_data(self, X, y, dtype=np.float64, order="C", ensure_min_samples=6)
        check_classification_targets(y)
        classes, y = np.unique(y, return_inverse=True)
        if len(classes) != 2:
            raise ValueError("PulseBoost requires two classes")
        if validation_indices is None:
            rng = np.random.default_rng(self.random_state)
            parts = []
            for group in (0, 1):
                ids = rng.permutation(np.flatnonzero(y == group))
                parts.append(ids[:min(len(ids) - 1, (len(ids) + 4) // 5)])
            validation_indices = np.sort(np.concatenate(parts))
        val = np.asarray(validation_indices)
        if (val.ndim != 1 or not len(val) or val.dtype.kind not in "iu" or val.min() < 0
                or val.max() >= len(y) or len(np.unique(val)) != len(val)):
            raise ValueError("Invalid validation indices")
        train = np.setdiff1d(np.arange(len(y)), val)
        if len(train) < 4 or len(np.unique(y[train])) != 2:
            raise ValueError("Need at least four training rows with both classes")
        curves = []
        for index in range(2):
            tune = self._path(index, self.n_estimators)
            tune.fit(x[train], y[train], eval_set=(x[val], y[val]), patience=self.patience)
            curves.append(tune.validation_loss_)
        rounds, weights = path_weights(curves, len(val))
        fitted = [self._path(i, int(t)).fit(x, y) for i, t in enumerate(rounds)]
        self.classes_ = classes
        self.validation_curves_ = curves
        self.rounds_, self.weights_, self.estimators_ = rounds, weights, fitted
        return self

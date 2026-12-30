"""Binary boosting with competing sparse decision surfaces inside each node."""
from dataclasses import dataclass
from itertools import combinations
from math import comb
from numbers import Integral, Real

import numpy as np
from scipy.special import expit
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_is_fitted, validate_data

from .contrast_kernel import bin_columns
from .geometry_kernel import grow, predict, attribute

FAMILIES = ("leaf", "axis", "projection", "radial", "product", "xor")
FULL = sum(1 << j for j in range(2, 6))


def _flags(families):
    if families == "fixed":
        return FULL | (1 << 6)
    if families in ("axis", "all"):
        return 0 if families == "axis" else FULL
    for i, label in enumerate(FAMILIES[2:], 2):
        if families == label:
            return 1 << i
        if families == "no_"+label:
            return FULL ^ (1 << i)
    raise ValueError("Invalid split families")


def _supports(active, rng, limit):
    """Enumerate short lists. Sample larger sets directly without a p^4 array."""
    out = []
    for order in range(2,5):
        if len(active) < order:
            break
        total = comb(len(active), order)
        cap = min(limit, 96) if order == 2 else limit
        if total <= cap:
            supports = list(combinations(active, order))
        elif total <= 4*cap:
            options = list(combinations(active, order))
            supports = [options[i] for i in rng.choice(total, cap, replace=False)]
        else:
            unique = set()
            while len(unique) < cap:
                # A batch of independent columns, conditioning on distinct indices,
                # is uniform over unordered subsets after sorting.
                batch = rng.choice(active, (2*cap, order), replace=True)
                batch.sort(axis=1)
                ok = np.all(np.diff(batch, axis=1)>0, axis=1)
                unique.update(map(tuple,batch[ok]))
            options = sorted(unique)
            supports = [options[i] for i in rng.choice(len(options), cap, replace=False)]
        out.extend([(*s, *([-1]*(4-order))) for s in supports])
    return np.asarray(out,dtype=np.int64).reshape(-1,4)


@dataclass
class GeometryTree:
    """Heap-ordered nodes. Column indices, weights and cuts act on standardized data."""
    kind: np.ndarray
    arity: np.ndarray
    columns: np.ndarray
    weights: np.ndarray
    cuts: np.ndarray
    leaves: np.ndarray

    def arrays(self):
        return self.kind, self.arity, self.columns, self.weights, self.cuts, self.leaves

    def predict_standardized(self, z):
        return predict(z, *self.arrays())


class GeometryBoost(ClassifierMixin, BaseEstimator):
    """Boost asymmetric trees with a node-wise choice of decision surface.

    families='all' compares axis thresholds, two-dimensional projections,
    squared radius, products and two-to-four-way parity. 'axis' disables
    geometry, a single family keeps it alongside axis thresholds, and
    'no_<family>' removes it. 'fixed' removes the local gradient direction
    while keeping sums, differences and other fixed maps.
    terminal=True stops both children of a
    multivariate predicate. root_only=True limits geometry to the root.
    penalty controls the complexity charge for each multivariate challenger.
    guard=False ranks on proposal rows without a separate comparison sample.
    support caps the number of distinct input columns on each leaf path.
    """

    def __init__(self, *, n_estimators=160, depth=3, learning_rate=.10, l2=3.,
                 min_leaf=8, families="all", penalty=.25, guard=True, terminal=False,
                 root_only=False, support=8, screen=256, limit=512, patience=24, random_state=0):
        self.n_estimators = n_estimators
        self.depth = depth
        self.learning_rate = learning_rate
        self.l2 = l2
        self.min_leaf = min_leaf
        self.families = families
        self.penalty = penalty
        self.guard = guard
        self.terminal = terminal
        self.root_only = root_only
        self.support = support
        self.screen = screen
        self.limit = limit
        self.patience = patience
        self.random_state = random_state

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.classifier_tags.multi_class = False
        return tags

    def _check(self):
        for name in ("n_estimators", "depth", "min_leaf", "support", "screen", "limit", "patience"):
            n = getattr(self, name)
            if isinstance(n, bool) or not isinstance(n, Integral) or n < 1:
                raise ValueError(f"{name} must be a positive integer")
        if not self.depth <= self.support <= 8:
            raise ValueError("Require depth <= support <= 8")
        for name in ("learning_rate", "l2", "penalty"):
            v = getattr(self, name)
            if (isinstance(v, bool) or not isinstance(v, Real) or not np.isfinite(v)
                    or v < 0 or (v == 0 and name != "penalty")):
                raise ValueError(f"Invalid {name}")
        for flag in (self.guard, self.terminal, self.root_only):
            if not isinstance(flag, (bool, np.bool_)):
                raise ValueError("Expected boolean switches")
        return _flags(self.families)

    def _train(self, x, y, length, flags, valid=None):
        with np.errstate(over="ignore", invalid="ignore"):
            center = np.median(x, axis=0)
            scale = np.std(x, axis=0)
        if (not np.isfinite(scale).all() or not np.isfinite(center).all()
                or np.any((scale == 0.) & (x.max(axis=0) != x.min(axis=0)))):
            raise ValueError("Rescale features before fitting to avoid numerical overflow or underflow")
        scale[scale == 0.] = 1.
        z = np.ascontiguousarray((x-center)/scale)
        if not np.isfinite(z).all():
            raise ValueError("Nonfinite standardized features")
        bins, ranges = bin_columns(z, 64)
        sizes = np.array(list(map(len, ranges)), dtype=np.int64)
        active = np.flatnonzero(sizes)
        thresholds = np.zeros((x.shape[1], 64))
        for j in active:
            thresholds[j, :sizes[j]] = ranges[j]
        intercept = float(np.log((y.sum()+.5)/(len(y)-y.sum()+.5)))
        logits = np.full(len(y), intercept)
        if valid is not None:
            vx, vy = valid
            vz = np.ascontiguousarray((vx-center)/scale)
            if not np.isfinite(vz).all():
                raise ValueError("Nonfinite standardized validation data")
            vf = np.full(len(vy), intercept)
        rng, draw = map(np.random.default_rng, np.random.SeedSequence(self.random_state).spawn(2))
        m = min(16384, len(y))
        split = int(.7*m)
        fixed = len(active) < 2 or all(comb(len(active), k) <= (min(96,self.limit) if k == 2 else self.limit)
                                       for k in (2,3,4))
        candidates = np.empty((0,4), dtype=np.int64)
        if fixed and flags:
            candidates = _supports(active, draw, self.limit)
        trees, losses, best = [], [], 0
        for j in range(length):
            if flags and not fixed:
                candidates = _supports(active, draw, self.limit)
            order = rng.choice(len(y), m, replace=False)
            p = expit(logits)
            tree = GeometryTree(*grow(z, bins, thresholds, sizes, candidates, order[:split], order[split:],
                                      y-p, np.maximum(1e-6,p*(1-p)), self.depth, self.min_leaf,
                                      float(self.l2), float(self.penalty), flags, self.terminal,
                                      self.root_only, self.guard, self.screen, self.support))
            tree.leaves *= self.learning_rate
            logits += tree.predict_standardized(z)
            trees.append(tree)
            if valid is not None:
                vf += tree.predict_standardized(vz)
                losses.append(float(np.mean(np.logaddexp(0., vf)-vy*vf)))
                if losses[-1] < losses[best]:
                    best = j
                if j-best >= self.patience:
                    break
        return center, scale, intercept, trees, np.asarray(losses)

    def fit(self, X, y, *, validation_indices=None):
        """Use all rounds by default, or select a round and refit with the supplied validation split."""
        flags = self._check()
        x, y = validate_data(self, X, y, dtype=np.float64, order="C", ensure_min_samples=4)
        check_classification_targets(y)
        classes, y = np.unique(y, return_inverse=True)
        if len(classes) != 2:
            raise ValueError("Only binary classification is supported. Expected exactly two classes.")
        y = y.astype(float)
        rounds = self.n_estimators
        losses = np.empty(0)
        if validation_indices is not None:
            val = np.asarray(validation_indices)
            if (val.ndim != 1 or val.dtype.kind not in "iu" or not len(val)
                    or val.min() < 0 or val.max() >= len(y) or len(np.unique(val)) != len(val)):
                raise ValueError("Invalid validation indices")
            tr = np.setdiff1d(np.arange(len(y)), val)
            if len(tr) < 4 or len(np.unique(y[tr])) < 2:
                raise ValueError("Need at least four training rows with both classes")
            losses = self._train(x[tr], y[tr], rounds, flags, (x[val], y[val]))[-1]
            rounds = int(np.argmin(losses))+1
        self.center_, self.scale_, self.intercept_, self.estimators_, _ = self._train(x, y, rounds, flags)
        self.classes_, self.rounds_, self.validation_loss_ = classes, rounds, losses
        return self

    def _input(self, X):
        check_is_fitted(self, "estimators_")
        x = validate_data(self, X, reset=False, dtype=float, order="C")
        z = np.ascontiguousarray((x-self.center_)/self.scale_)
        if not np.isfinite(z).all():
            raise ValueError("Nonfinite standardized input")
        return z

    def decision_function(self, X):
        z = self._input(X)
        raw = np.full(len(z), self.intercept_)
        for tree in self.estimators_:
            raw += tree.predict_standardized(z)
        return raw

    def predict_proba(self, X):
        p = expit(self.decision_function(X))
        return np.column_stack((1-p,p))

    def predict(self, X):
        raw = self.decision_function(X)
        return self.classes_[(raw > 0).astype(int)]

    def explain(self, X, *, reference=None, groups=None):
        """Exact logit Shapley values by leaf games with at most eight players."""
        z = self._input(X)
        ref = self.center_ if reference is None else np.asarray(reference, dtype=float)
        if ref.shape != self.center_.shape or not np.isfinite(ref).all():
            raise ValueError("Expected a finite reference row")
        g = np.arange(len(ref)) if groups is None else np.asarray(groups)
        if (g.shape != ref.shape or g.dtype.kind not in "iu"
                or not np.array_equal(np.unique(g), np.arange(len(np.unique(g))))):
            raise ValueError("Expected consecutive integer group IDs from zero")
        g = g.astype(np.int64)
        r = (ref-self.center_)/self.scale_
        if not np.isfinite(r).all():
            raise ValueError("Nonfinite standardized reference")
        out = np.zeros((len(z), int(g.max())+1))
        base = self.intercept_
        fractions = np.zeros((9,9))
        for n in range(1,9):
            for j in range(n):
                fractions[n,j] = 1./(n*comb(n-1,j))
        for tree in self.estimators_:
            base += tree.predict_standardized(r[None, :])[0]
            attribute(out, z, r, g, *tree.arrays(), fractions)
        return base, out

"""ContrastBoost. Compare alternative Newton updates with an incumbent tree.

The comparison sample is separate from the current proposal sample only.
See research/hybrid071/model.md for the bound and its limitations.
"""
from dataclasses import dataclass
from itertools import combinations
from math import comb
from numbers import Integral, Real

import numpy as np
from scipy.special import expit
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_is_fitted, validate_data

from .contrast_kernel import add_tree_shap, best_products, bin_columns, eval_tree, grow


@dataclass
class Tree:
    columns: np.ndarray
    cuts: np.ndarray
    values: np.ndarray

    def predict(self, x):
        return eval_tree(x, self.columns, self.cuts, self.values)


@dataclass
class Direction:
    """A signed product, linear projection or tanh of linear/quadratic inputs."""
    kind: str
    columns: np.ndarray
    weights: np.ndarray
    state: float = 0.0
    slope: float = 1.0
    offset: float = 0.0

    def raw(self, x, z, margin):
        if self.kind.startswith("product"):
            signs = x[:, self.columns] > self.weights
            return 1.0 - 2.0 * (np.sum(~signs, axis=1) % 2)
        block = z[:, self.columns]
        if self.kind == "spectral":
            return np.tanh((block @ self.weights[0])**2 - (block @ self.weights[1])**2)
        projection = block @ self.weights
        if self.kind == "linear":
            return projection
        return np.tanh(projection + self.state * margin)

    def predict(self, x, z, margin):
        return self.offset + self.slope * self.raw(x, z, margin)


@dataclass
class Step:
    tree: Tree
    challenger: Direction | None
    share: float
    bound: float

    def predict(self, x, z, margin):
        delta = self.tree.predict(x)
        if self.challenger is not None:
            delta += self.challenger.predict(x, z, margin)
        return delta


def contrast(y, margin, anchor, differences, penalty):
    """Best conservative interpolation with each alternative, in logit units.

    differences has one row per alternative. Returns shares, guaranteed empirical
    improvements net of the margin, and the margin for a full replacement.
    """
    base = margin + anchor
    score = differences @ (y - expit(base))
    # Global quadratic majorizer for log(2 cosh(f / 2)), tangent at base.
    curvature = np.full_like(base, 0.25, dtype=float)
    np.divide(np.tanh(base / 2), 2 * base, out=curvature, where=base != 0)
    radius2 = (differences * differences) @ curvature
    charge = penalty * np.sqrt(radius2)
    net = score - charge
    share = np.clip(net / np.maximum(radius2, 1e-30), 0.0, 1.0)
    return share, share * (net - 0.5 * share * radius2), charge


def _dictionary(rng, active, order, budget):
    """Include every order, independently of lower-order marginal utility."""
    groups = []
    for k in range(2, min(order, len(active)) + 1):
        if comb(len(active), k) <= budget:
            subset = np.array(list(combinations(active, k)))
        else:
            # Partial Fisher-Yates via rejection of rows containing duplicates.
            parts = []
            remaining = budget
            while remaining:
                sample = np.sort(rng.integers(len(active), size=(2 * remaining, k)), axis=1)
                ok = sample[(np.diff(sample, axis=1) != 0).all(axis=1)][:remaining]
                parts.append(active[ok])
                remaining -= len(ok)
            subset = np.vstack(parts)
        groups.append(np.pad(subset, ((0, 0), (0, 4 - k)), constant_values=-1))
    return np.vstack(groups) if groups else np.empty((0, 4), dtype=int)


def _projections(z, r, h, columns, l2, history):
    """Ridge IRLS direction and a rank-two quadratic from residual covariance."""
    u = z[:, columns]
    centered = u - h @ u / h.sum()
    gram = centered.T @ (centered * h[:, None])
    gram.flat[::len(columns) + 1] += l2 + 0.025 * h.sum()
    beta = np.linalg.solve(gram, centered.T @ r)
    yield Direction("linear", columns, beta)
    scale = np.sqrt(np.mean((u @ beta)**2))
    if scale > 1e-10:
        yield Direction("neuron", columns, beta / scale)
        if history:
            yield Direction("state", columns, beta / scale, state=0.5)
            yield Direction("state", columns, beta / scale, state=-0.5)
    if len(columns) >= 2:
        # Contrast between two squared projections. For a rotated XOR the
        # extreme eigenvectors estimate the rotated sum and difference axes.
        centered = u - u.mean(axis=0)
        matrix = centered.T @ (centered * (r - r.mean())[:, None])
        _, vectors = np.linalg.eigh(matrix)
        axes = vectors[:, [-1, 0]].T.copy()
        axes /= np.maximum(0.1, np.std(u @ axes.T, axis=0))[:, None]
        yield Direction("spectral", columns, axes)


def _fit_direction(candidate, x, z, f, r, h, l2):
    v = candidate.raw(x, z, f)
    center = (v @ h) / h.sum()
    v -= center
    mass = (v * v) @ h
    if mass < 1e-14:
        return False
    # Regularize in units of the empirical RMS to avoid penalizing small scales.
    slope = (v @ r) / (mass + l2 * (v @ v) / len(v))
    cap = 4.0 / max(1e-12, abs(v).max())
    candidate.slope = float(np.clip(slope, -cap, cap))
    candidate.offset = float(np.clip(r.sum() / (h.sum() + l2), -4, 4) - center * candidate.slope)
    return True


def _choose(candidates, x, z, f, y, tree, idx, eta, penalty):
    if not candidates:
        return None, 0.0, 0.0
    x_b, z_b, f_b = x[idx], z[idx], f[idx]
    anchor = eta * tree.predict(x_b)
    changes = np.vstack([eta * c.predict(x_b, z_b, f_b) - anchor for c in candidates])
    shares, bounds, _ = contrast(y[idx], f_b, anchor, changes, penalty)
    best = int(bounds.argmax())
    if bounds[best] <= 0.0:
        return None, 0.0, 0.0
    return candidates[best], float(shares[best]), float(bounds[best])


def _encode(x, center, scale):
    return np.clip((x - center) / scale, -4.0, 4.0)


class ContrastBoost(ClassifierMixin, BaseEstimator):
    """Binary boosting with a paired comparison against a histogram tree.

    policy='split' scores on a disjoint sample within the current step;
    'train' scores on the proposal sample, 'tree' disables challengers.
    Use a separate validation set for stopping. Predictions are deterministic
    for an integer random_state. X must be a finite numeric matrix.
    """

    def __init__(self, *, n_estimators=200, learning_rate=0.07, depth=6, l2=3.0,
                 max_bins=64, policy="split", penalty=0.5, max_order=4,
                 projection=True, history=True, random_state=0):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.depth = depth
        self.l2 = l2
        self.max_bins = max_bins
        self.policy = policy
        self.penalty = penalty
        self.max_order = max_order
        self.projection = projection
        self.history = history
        self.random_state = random_state

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.classifier_tags.multi_class = False
        return tags

    def _check_params(self):
        for name, lo, hi in (("depth", 1, 8), ("max_bins", 2, 256), ("max_order", 1, 4),
                             ("n_estimators", 1, np.inf)):
            v = getattr(self, name)
            if not isinstance(v, Integral) or not lo <= v <= hi:
                raise ValueError(f"{name} must be an integer in [{lo}, {hi}]")
        for name in ("learning_rate", "l2", "penalty"):
            v = getattr(self, name)
            if not isinstance(v, Real) or not np.isfinite(v) or v < 0:
                raise ValueError(f"Invalid {name}")
        if self.l2 == 0 or not 0 < self.learning_rate <= 1:
            raise ValueError("Require l2 > 0 and 0 < learning_rate <= 1")
        if self.policy not in ("split", "tree", "train"):
            raise ValueError("Use split, tree or train policy")

    def fit(self, X, y, *, eval_set=None, patience=50):
        """Train a path. With eval_set, retain the best validation prefix."""
        self._check_params()
        x, y = validate_data(self, X, y, dtype=np.float64, order="C", ensure_min_samples=4)
        check_classification_targets(y)
        classes, target = np.unique(y, return_inverse=True)
        if len(classes) != 2:
            raise ValueError("ContrastBoost requires two classes")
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
        best = 0
        for iteration in range(self.n_estimators):
            batch = rng.choice(n, m, replace=False)
            a, b = batch[:split], batch[split:]
            prob = expit(f[a])
            r, h = y[a] - prob, np.maximum(1e-6, prob * (1 - prob))
            features = rng.permutation(active)[:max(1, int(np.ceil(0.8 * len(active))))]
            cols, ids, values = grow(bins, sizes, features, a, r, h, self.depth, float(self.l2))
            cuts = np.array([thresholds[c][k] for c, k in zip(cols, ids)], dtype=float)
            tree = Tree(cols, cuts, values)
            winner, share, bound = None, 0.0, 0.0
            if len(active) and self.policy != "tree":
                candidates = []
                xa, za, fa = x[a], z[a], f[a]
                if self.projection:
                    selected = extra_rng.permutation(active)[:48]
                    candidates.extend(_projections(za, r, h, selected, self.l2, self.history))
                if self.max_order >= 2:
                    subsets = _dictionary(extra_rng, active, self.max_order, 96)
                    screen = min(len(a), 768)
                    signs = np.ascontiguousarray(
                        np.where(xa[:screen] > medians, 1, -1).T, dtype=np.int8)
                    top = best_products(signs, subsets, r[:screen], h[:screen], self.l2)
                    for k in top[top >= 0]:
                        group = subsets[k][subsets[k] >= 0]
                        candidates.append(Direction("product" + str(len(group)), group, medians[group]))
                usable = [c for c in candidates if _fit_direction(c, xa, za, fa, r, h, self.l2)]
                idx = b if self.policy == "split" else a[:len(b)]
                winner, share, bound = _choose(usable, x, z, f, y, tree, idx, eta, self.penalty)
            tree.values *= eta * (1 - share)
            if winner is not None:
                winner.slope *= eta * share
                winner.offset *= eta * share
            step = Step(tree, winner, share, bound)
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

    def _input(self, X):
        check_is_fitted(self, "steps_")
        x = validate_data(self, X, reset=False, dtype=np.float64, order="C")
        return x, _encode(x, self.center_, self.scale_)

    def staged_decision_function(self, X):
        x, z = self._input(X)
        f = np.full(len(x), self.intercept_)
        for step in self.steps_:
            f += step.predict(x, z, f)
            yield f.copy()

    def decision_function(self, X):
        x, z = self._input(X)
        f = np.full(len(x), self.intercept_)
        for step in self.steps_:
            f += step.predict(x, z, f)
        return f

    def predict_proba(self, X):
        p = expit(self.decision_function(X))
        return np.column_stack((1 - p, p))

    def predict(self, X):
        return self.classes_[(self.decision_function(X) > 0).astype(int)]

    def explain(self, X, *, reference=None):
        """Return (reference logit, n by p additive contributions in logit units).

        Trees and sign products use single-reference Shapley values. Smooth
        terms use secants in encoded coordinates, propagated through the state.
        These are not Shapley values for the whole recurrent model.
        """
        x, z = self._input(X)
        ref = self.center_ if reference is None else np.asarray(reference, dtype=float)
        if ref.shape != (self.n_features_in_,) or not np.isfinite(ref).all():
            raise ValueError("reference must be a single finite feature vector")
        z0 = _encode(ref, self.center_, self.scale_)
        out = np.zeros_like(x)
        f = np.full(len(x), self.intercept_)
        base = self.intercept_
        for step in self.steps_:
            tree, c = step.tree, step.challenger
            prev = base
            f_next = f + step.predict(x, z, f)
            if c is not None:
                j, w = c.columns, c.weights
                at_ref = c.raw(ref[None, :], z0[None, :], np.array([prev]))[0]
                base += c.offset + c.slope * at_ref
                if c.kind.startswith("product"):
                    changed = (x[:, j] > w) != (ref[j] > w)
                    delta = c.slope * (c.raw(x, z, f) - at_ref)
                    out[:, j] += changed * (delta / np.maximum(1, changed.sum(axis=1)))[:, None]
                else:
                    block, r = z[:, j], z0[j]
                    if c.kind == "spectral":
                        a, b = block @ w[0], block @ w[1]
                        a0, b0 = r @ w[0], r @ w[1]
                        parts = (block - r) * ((a + a0)[:, None] * w[0] - (b + b0)[:, None] * w[1])
                        left, right = a0**2 - b0**2, a**2 - b**2
                    else:
                        parts = (block - r) * w
                        left, right = r @ w + c.state * prev, block @ w + c.state * f
                    if c.kind == "linear":
                        out[:, j] += c.slope * parts
                    else:
                        diff = right - left
                        ratio = np.full_like(diff, 1.0 - np.tanh(left)**2)
                        np.divide(np.tanh(right) - np.tanh(left), diff, out=ratio, where=diff != 0)
                        factor = c.slope * ratio[:, None]
                        if c.state:
                            out *= 1 + c.state * factor
                        out[:, j] += factor * parts
            base += add_tree_shap(out, x, ref, tree.columns, tree.cuts, tree.values)
            f = f_next
        return float(base), out

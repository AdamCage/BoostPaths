"""CompactBoost. Refine low-dimensional updates and explain the full logit exactly."""
from dataclasses import dataclass
from numbers import Integral, Real

import numpy as np
from scipy.special import expit
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_is_fitted, validate_data

from .compact_kernel import forward, move_cuts, pool_depth, smooth_shap, refit_leaves
from .contrast import Direction, Tree, _dictionary, _encode, _fit_direction
from .contrast_kernel import best_products, bin_columns, grow
from .pulse import PulseBoost, PulsePath, PulseStep
from .pulse_kernel import select
from .shapley import _direct


@dataclass
class CompactStep(PulseStep):
    depth_weights: np.ndarray


def _local(z, r, h, columns, l2, width, dense):
    """Select a residual projection and a separate spectral subspace."""
    k = min(width, len(columns))
    u = z[:, columns]
    centered = u - h @ u / h.sum()
    gram = centered.T @ (centered * h[:, None])
    gram.flat[::len(columns)+1] += l2 + 0.025*h.sum()
    target = centered.T @ r
    use = forward(gram, target, k)
    beta = np.linalg.solve(gram[np.ix_(use, use)], target[use])
    yield Direction("linear", columns[use], beta)
    if dense and k < len(columns):
        yield Direction("linear", columns, np.linalg.solve(gram, target))
    scale = np.sqrt(np.mean((u[:, use] @ beta)**2))
    if scale > 1e-10:
        yield Direction("neuron", columns[use], beta/scale)
    if k >= 2:
        uc = u - u.mean(axis=0)
        mat = uc.T @ (uc * (r - r.mean())[:, None])
        # Include interactions with little univariate score. Use the strongest
        # joint covariance and fill remaining slots by connection to the pair.
        np.fill_diagonal(mat, 0)
        i, j = np.unravel_index(np.abs(mat).argmax(), mat.shape)
        strength = mat[i]**2 + mat[j]**2
        strength[[i, j]] = np.inf
        idx = np.argsort(-strength, kind="stable")[:k]
        _, vectors = np.linalg.eigh(mat[np.ix_(idx, idx)])
        axes = vectors[:, [-1, 0]].T.copy()
        axes /= np.maximum(0.1, np.std(u[:, idx] @ axes.T, axis=0))[:, None]
        yield Direction("spectral", columns[idx], axes)


def _search(x, z, y, f, a, b, r, h, active, medians, tree, rng, model, penalty,
            bins, thresholds, sizes, initial):
    xa, za, fa = x[a], z[a], f[a]
    candidates = []
    if model.projection:
        columns = rng.permutation(active)[:48]
        candidates.extend(_local(za, r, h, columns, model.l2, model.width, model.dense))
    if model.max_order >= 2:
        subsets = _dictionary(rng, active, model.max_order, 96)
        screen = min(len(a), 768)
        signs = np.ascontiguousarray(np.where(xa[:screen] > medians, 1, -1).T, dtype=np.int8)
        top = best_products(signs, subsets, r[:screen], h[:screen], model.l2)
        for k in top[top >= 0]:
            group = subsets[k][subsets[k] >= 0]
            candidates.append(Direction("product" + str(len(group)), group, medians[group]))
            if model.refine:
                indices, start, end = move_cuts(bins, sizes, a, group, initial[group],
                                                r, h, float(model.l2), 2)
                if end > start + 1e-10:
                    tuned = np.array([thresholds[c][idx] for c, idx in zip(group, indices)])
                    candidates.append(Direction("product" + str(len(group)), group, tuned))
    usable = [c for c in candidates if _fit_direction(c, xa, za, fa, r, h, model.l2)]
    if not usable:
        return None, 0.0, 0.0, 0.0
    xb, zb, fb = x[b], z[b], f[b]
    anchor = model.learning_rate * tree.predict(xb)
    base = fb + anchor
    curvature = np.full_like(base, 0.25)
    np.divide(np.tanh(base / 2), 2 * base, out=curvature, where=base != 0)
    alternatives = np.vstack([model.radius * c.predict(xb, zb, fb) for c in usable])
    j, removed, added, bound = select(y[b] - expit(base), curvature, anchor,
                                      alternatives, float(penalty), 0)
    return (usable[j] if added > 0 else None), removed, added, bound


def _explain(model, paths, X, reference, groups):
    x = validate_data(model, X, reset=False, dtype=float, order="C")
    ref = paths[0][1].center_ if reference is None else np.asarray(reference, dtype=float)
    if ref.shape != (x.shape[1],) or not np.isfinite(ref).all():
        raise ValueError("reference must be a single finite vector")
    groups = np.arange(x.shape[1]) if groups is None else np.asarray(groups)
    if (groups.shape != ref.shape or groups.dtype.kind not in "iu" or
            not np.array_equal(np.unique(groups), np.arange(len(np.unique(groups))))):
        raise ValueError("Expected consecutive integer group IDs from zero")
    groups = groups.astype(np.int64)
    values = _direct(paths, x, ref, groups)
    base = 0.
    for weight, path in paths:
        base += weight * path.decision_function(ref[None])[0]
        z = _encode(x, path.center_, path.scale_)
        z0 = _encode(ref, path.center_, path.scale_)
        for step in path.steps_:
            c = step.challenger
            if c is None or c.kind == "linear" or c.kind.startswith("product"):
                continue
            if c.kind not in ("spectral", "neuron") or c.state != 0 or len(c.columns) > 4:
                raise ValueError("Nonlocal term in CompactBoost")
            spectral = c.kind == "spectral"
            w, v = c.weights if spectral else (c.weights, c.weights)
            smooth_shap(values, z, z0, groups, c.columns, w, v, spectral, weight*c.slope)
    return float(base), values


class CompactPath(PulsePath):
    """Single compact path, including a tree-only control via hybrid=False."""

    def __init__(self, *, n_estimators=200, learning_rate=0.07, depth=4, l2=6.,
                 max_bins=64, penalty=0.5, max_order=4, projection=True,
                 radius=0.35, max_gap=16, width=4, dense=False, hybrid=True,
                 pool=False, scale=0.5, cost=0.25, extra=1., drift=2.2, refine=True, random_state=0):
        super().__init__(n_estimators=n_estimators, learning_rate=learning_rate, depth=depth,
                         l2=l2, max_bins=max_bins, penalty=penalty, max_order=max_order,
                         projection=projection, history=False, radius=radius,
                         max_gap=max_gap, random_state=random_state)
        self.width = width
        self.dense = dense
        self.hybrid = hybrid
        self.pool = pool
        self.scale = scale
        self.cost = cost
        self.extra = extra
        self.drift = drift
        self.refine = refine

    def _check_params(self):
        super()._check_params()
        if isinstance(self.width, bool) or not isinstance(self.width, Integral) or not 1 <= self.width <= 4:
            raise ValueError("width must be an integer in [1, 4]")
        if not isinstance(self.scale, Real) or not 0 < self.scale <= 1:
            raise ValueError("scale must be in (0,1]")
        if not isinstance(self.cost, Real) or not np.isfinite(self.cost) or self.cost < 0:
            raise ValueError("cost must be nonnegative and finite")
        for value in (self.extra, self.drift):
            if isinstance(value, bool) or not isinstance(value, Real) or not np.isfinite(value) or value < 0:
                raise ValueError("extra and drift must be finite and nonnegative")
        for value in (self.dense, self.hybrid, self.pool, self.projection, self.refine):
            if not isinstance(value, (bool, np.bool_)):
                raise ValueError("Expected boolean switches")

    def fit(self, X, y, *, eval_set=None, patience=50):
        """Train a path. With eval_set, retain the best validation prefix."""
        self._check_params()
        x, y = validate_data(self, X, y, dtype=np.float64, order="C", ensure_min_samples=4)
        check_classification_targets(y)
        classes, target = np.unique(y, return_inverse=True)
        if len(classes) != 2:
            raise ValueError("CompactPath requires two classes")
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
        medians = np.zeros(x.shape[1])
        initial = np.zeros(x.shape[1], dtype=np.int64)
        # Choose the gap closest to a balanced partition, including tied features.
        for j in active:
            mass = np.bincount(bins[j], minlength=sizes[j] + 1).cumsum()[:-1]
            initial[j] = np.argmin(abs(mass - len(y) / 2))
            medians[j] = thresholds[j][initial[j]]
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
            searched = self.hybrid and iteration == next_search and len(active) > 0
            if self.pool:
                fb = f[b]
                qb = np.divide(np.tanh(fb/2), 2*fb, out=np.full_like(fb, .25), where=fb != 0)
                values, dw, _ = pool_depth(bins, cols, ids, a, r, h, b, y[b] - expit(fb), qb,
                                           float(self.l2), float(self.scale), float(self.cost))
            else:
                dw = np.zeros(len(cols)+1)
                dw[-1] = 1.
                if self.extra and not searched:
                    pb = expit(f[b])
                    values = refit_leaves(bins, cols, ids, a, r, h, b, y[b]-pb,
                                          np.maximum(1e-6, pb*(1-pb)), self.l2, self.extra)
            tree = Tree(cols, cuts, values)
            winner, removed, share, bound = None, 0.0, 0.0, 0.0
            if searched:
                penalty = self.penalty + self.drift*iteration/(iteration+15.)
                winner, removed, share, bound = _search(
                    x, z, y, f, a, b, r, h, active, medians, tree, extra_rng, self,
                    penalty, bins, thresholds, sizes, initial)
                gap = 1 if winner is not None else min(2 * gap, self.max_gap)
                next_search += gap
            tree.values *= eta * (1 - removed)
            if winner is not None:
                winner.slope *= self.radius * share
                winner.offset *= self.radius * share
            step = CompactStep(tree, winner, share, bound, removed, searched, dw)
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

    def explain(self, X, *, reference=None, groups=None):
        check_is_fitted(self, "steps_")
        return _explain(self, [(1., self)], X, reference, groups)


class CompactBoost(PulseBoost):
    """Two-path binary classifier with exact grouped reference Shapley values.

    One path contains trees. The other may add projections and sign products.
    Each nonlinear challenger uses at most four columns. In the default
    unpooled setting, unused comparison rows contribute to leaf estimation
    on steps without a search. On search steps only construction rows are
    used to refine the sign thresholds. Optional pooling replaces leaf
    re-estimation with depth weighting using 'scale' and 'cost'.
    """

    def __init__(self, *, penalty=0.5, radius=0.35, max_gap=16, max_order=4,
                 projection=True, width=4, dense=False, hybrid=True, pool="none",
                 scale=0.5, cost=0.25, extra=1., drift=2.2, refine=True, n_estimators=768, patience=50,
                 random_state=0):
        super().__init__(penalty=penalty, radius=radius, max_gap=max_gap, max_order=max_order,
                         projection=projection, history=False, n_estimators=n_estimators,
                         patience=patience, random_state=random_state)
        self.width = width
        self.dense = dense
        self.hybrid = hybrid
        self.pool = pool
        self.scale = scale
        self.cost = cost
        self.extra = extra
        self.drift = drift
        self.refine = refine

    def _path(self, index, length):
        if self.pool not in ("none", "hybrid", "both"):
            raise ValueError("pool must be none, hybrid or both")
        return CompactPath(n_estimators=length, penalty=self.penalty, radius=self.radius,
                           depth=(6, 4)[index], l2=(3., 6.)[index], max_gap=self.max_gap,
                           max_order=self.max_order, projection=self.projection, width=self.width,
                           dense=self.dense, hybrid=self.hybrid if index == 1 else False,
                           pool=self.pool == "both" or (index == 1 and self.pool == "hybrid"),
                           scale=self.scale, cost=self.cost, extra=self.extra, drift=self.drift,
                           refine=self.refine, random_state=self.random_state)

    def explain(self, X, *, reference=None, groups=None):
        """Exact logit attributions. Switch encoded columns of a group together."""
        check_is_fitted(self, "estimators_")
        paths = list(zip(self.weights_, self.estimators_, strict=True))
        return _explain(self, paths, X, reference, groups)

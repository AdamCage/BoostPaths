"""Boosting with joint leaf updates penalized along cross-fitted pilot disagreements.

For numeric, finite, independent rows. The model stores no pilot or training observations.
See research/direction/design.md and research/strategy_review/candidate.md.
"""
from dataclasses import dataclass
from numbers import Integral
import warnings

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.model_selection import StratifiedKFold

from .direction_kernel import grow, pilot
from .direction_calibration import refine


def _integer(k, low):
    return isinstance(k, Integral) and not isinstance(k, (bool, np.bool_)) and k >= low


def _matrix(x, width=None):
    a = np.ascontiguousarray(x, dtype=np.float64)
    if a.ndim != 2 or not a.size or not np.isfinite(a).all() or (
            width is not None and a.shape[1] != width):
        raise ValueError("Expected a nonempty finite numeric matrix of the fitted width")
    return a


def _data(x, y, regression):
    x = _matrix(x)
    y = np.asarray(y, dtype=np.float64)
    if y.shape != (len(x),) or not np.isfinite(y).all():
        raise ValueError("Expected one finite response per row")
    if not regression and not np.isin(y, [0., 1.]).all():
        raise ValueError("Class labels must be 0 or 1")
    return x, np.ascontiguousarray(y)


def _settings(beta, strength, min_leaf, depth):
    if (not _integer(min_leaf, 1) or not _integer(depth, 1) or depth > 2
            or not np.isfinite([strength, beta]).all() or beta <= 0 or strength < 0):
        raise ValueError("Require depth 1 or 2, min_leaf>=1, beta>0 and strength>=0")


def _order(x):
    return np.ascontiguousarray(np.argsort(x.T, axis=1, kind="stable"))


@dataclass(frozen=True)
class Tree:
    splits: tuple
    weights: np.ndarray
    score: float
    n_features: int

    def _values(self, x):
        leaf = np.zeros(len(x), dtype=np.int32)
        for new, (old, j, cut) in enumerate(self.splits, 1):
            leaf[(leaf == old) & (x[:, j] > cut)] = new
        return self.weights[leaf]

    def predict(self, x):
        return self._values(_matrix(x, self.n_features))


def _tree(cuts, values, score, p):
    rules = tuple((int(i), int(j), float(t)) for i, j, t in cuts)
    return Tree(rules, values, float(score), p)


def fit_tree(x, gradient, hessian, factor, beta=3., strength=1., min_leaf=6, depth=2):
    """Fit one quadratic-surrogate tree with P=factor @ factor.T, without shrinkage."""
    _settings(beta, strength, min_leaf, depth)
    x = _matrix(x)
    g, h, f = (np.ascontiguousarray(a, dtype=float) for a in (gradient, hessian, factor))
    if (g.shape != (len(x),) or h.shape != g.shape or f.ndim != 2 or len(f) != len(x)
            or (h < 0).any() or not all(np.isfinite(a).all() for a in (g, h, f))):
        raise ValueError("Invalid derivatives or direction factor")
    cuts, w, score, _ = grow(x, _order(x), g, h, f, float(beta), float(strength),
                              int(min_leaf), int(depth))
    return _tree(cuts, w, score, x.shape[1])


def pilot_blocks(n, seed):
    """Yield disjoint validation rows, paired training subsets, and random-cut seeds."""
    if not _integer(n, 6) or not _integer(seed, 0):
        raise ValueError("Need at least 6 rows and a nonnegative seed")
    rng = np.random.default_rng(seed)
    for val in np.array_split(rng.permutation(n), 3):
        train = np.setdiff1d(np.arange(n), val)
        pairs = []
        for _ in range(4):
            a, b = [rng.choice(train, 4*len(train)//5, replace=False) for _ in range(2)]
            pairs.append((a, b, int(rng.integers(2**32))))
        yield val, pairs


def _standardize(y):
    center = y.mean()
    scale = y.std()
    if scale == 0:
        scale = 1.
    return (y-center)/scale, center, scale


def pilot_factor(x, y, seed=0, rho=1., regression=False):
    """Return n x 12 block-supported B with BB' the disagreement penalty."""
    x, y = _data(x, y, regression)
    if not np.isfinite(rho) or rho <= 0:
        raise ValueError("rho must be positive")
    result = np.zeros((len(x), 12))
    for j, (val, pairs) in enumerate(pilot_blocks(len(x), seed)):
        query = x[val]
        d = np.empty((len(val), 4))
        for k, (a, b, s) in enumerate(pairs):
            draws = np.random.default_rng(s).random((64, 7, x.shape[1]))
            za, zb = y[a], y[b]
            if regression:
                za, ca, sa = _standardize(za)
                zb, cb, sb = _standardize(zb)
            first = pilot(x[a], za, query, draws, regression)
            second = pilot(x[b], zb, query, draws, regression)
            if regression:
                first, second = ca+sa*first, cb+sb*second
            d[:, k] = first-second
        if regression:
            # Convert to a common scale using only the complement of this block.
            scale = y[np.setdiff1d(np.arange(len(y)), val)].std()
            d /= scale if scale else 1.
        c = d - d.mean(axis=0)
        chol = np.linalg.cholesky(c.T @ c + rho*np.eye(4))
        result[val, 4*j:4*j+4] = np.linalg.solve(chol, c.T).T
    return result


class DirectionBoost:
    """Fixed-profile binary or squared-error boosting. For independent numeric rows.

    The default penalty starts on tree 17. Set strength=0 for the exact reference
    booster. A full pilot ensemble is fitted only during training. For a calibrated
    binary predictor use CalibratedDirectionBoost.
    """

    def __init__(self, *, seed=0, rounds=64, rate=.1, min_leaf=6, depth=2,
                 beta=3., strength=1., start=17, rho=1., regression=False):
        self.seed, self.rounds, self.rate = seed, rounds, rate
        self.min_leaf, self.depth, self.beta = min_leaf, depth, beta
        self.strength, self.start, self.rho = strength, start, rho
        self.regression = regression

    def fit(self, x, y):
        return self._fit(x, y)

    def _fit(self, x, y, factor=None, diagonal=None):
        """Internal hooks for reusing a fixed training-only factor in paired controls."""
        _settings(self.beta, self.strength, self.min_leaf, self.depth)
        if (not _integer(self.seed, 0) or not _integer(self.rounds, 1)
                or not _integer(self.start, 1) or not 0 < self.rate <= 1
                or not np.isfinite(self.rho) or self.rho <= 0
                or not isinstance(self.regression, (bool, np.bool_))):
            raise ValueError("Invalid boosting parameters")
        x, y = _data(x, y, self.regression)
        if len(y) < 6:
            raise ValueError("At least 6 training observations required")
        n, self.n_features_in_ = x.shape
        active = self.strength > 0 and self.start <= self.rounds
        if factor is None and active and diagonal is None and np.ptp(y) > 0:
            factor = pilot_factor(x, y, self.seed, self.rho, self.regression)
        f = np.empty((n, 0)) if factor is None else np.ascontiguousarray(factor, dtype=float)
        if f.ndim != 2 or len(f) != n or not np.isfinite(f).all():
            raise ValueError("Incorrect factor")
        diag = np.zeros(n) if diagonal is None else np.asarray(diagonal, float)
        if diag.shape != (n,) or not np.isfinite(diag).all() or (diag < 0).any():
            raise ValueError("Incorrect diagonal")
        self.trace_ = float((f*f).sum()+diag.sum())
        self.trees_, self.update_norms_, self.train_loss_ = [], [], []
        self.rate_ = float(self.rate)
        self.regression_ = self.regression
        if self.regression:
            y, self.center_, self.scale_ = _standardize(y)
            self.initial_, curvature = 0., 1.
        else:
            self.classes_ = np.arange(2)
            self.center_, self.scale_ = 0., 1.
            self.initial_ = float(np.log((y.sum()+.5)/(n-y.sum()+.5)))
            curvature = .25
        z = np.full(n, self.initial_)
        order = _order(x)
        for t in range(1, self.rounds+2):
            if self.regression:
                grad = z-y
                loss = .5*np.mean(grad**2)
            else:
                grad = expit(z)-y
                loss = (np.logaddexp(0., z)-y*z).mean()
            self.train_loss_.append(float(loss))
            if t > self.rounds or (t == 1 and np.ptp(y) == 0):
                break
            lam = float(self.strength) if t >= self.start else 0.
            h = curvature + lam*diag
            cuts, w, score, member = grow(x, order, grad, h, f, float(self.beta),
                                         lam, int(self.min_leaf), int(self.depth))
            if np.max(np.abs(w)) <= 1.e-14:
                break
            update = self.rate_*w[member]
            z += update
            self.update_norms_.append(float(np.sqrt(np.mean(update**2))))
            self.trees_.append(_tree(cuts, w, score, x.shape[1]))
        self.n_estimators_ = len(self.trees_)
        return self

    def predict_prefixes(self, x, steps):
        """Return raw margins (regression in original units) at ordered tree counts."""
        if not hasattr(self, "trees_"):
            raise ValueError("Fit the estimator first")
        x = _matrix(x, self.n_features_in_)
        steps = tuple(steps)
        if (not steps or not all(_integer(v, 0) for v in steps)
                or any(a >= b for a, b in zip(steps, steps[1:]))):
            raise ValueError("Expected increasing nonnegative tree counts")
        z = np.full(len(x), self.initial_)
        out = np.empty((len(x), len(steps)))
        t = 0
        for j, stop in enumerate(steps):
            while t < min(stop, len(self.trees_)):
                z += self.rate_*self.trees_[t]._values(x)
                t += 1
            out[:, j] = self.center_+self.scale_*z
        return out

    def decision_function(self, x):
        return self.predict_prefixes(x, [len(getattr(self, "trees_", []))])[:, 0]

    def predict_proba(self, x):
        if self.regression:
            raise ValueError("Classification only")
        p = expit(self.decision_function(x))
        return np.column_stack([1-p, p])

    def predict(self, x):
        z = self.decision_function(x)
        return z if self.regression_ else (z > 0).astype(int)


def calibration_params(logits, y):
    """Regularized logistic calibration with fixed penalty centred on identity."""
    z, y = np.asarray(logits, float), np.asarray(y, float)
    if (not z.size or z.ndim != 1 or y.shape != z.shape or not np.isfinite(z).all()
            or not np.isin(y, [0., 1.]).all()):
        raise ValueError("Expected finite OOF margins and binary labels")

    def objective(ab):
        margin = ab[0]*z+ab[1]
        shift = ab-[1., 0.]
        error = expit(margin)-y
        loss = (np.logaddexp(0., margin)-margin*y).sum()+4*(shift @ shift)
        return loss, np.array([error @ z, error.sum()])+8*shift

    opt = minimize(objective, [1., 0.], jac=True, bounds=[(0, None), (None, None)],
                   options={"ftol": 1.e-13, "gtol": 1.e-9, "maxls": 50})
    if not opt.success:
        warnings.warn(f"Refining affine calibration after L-BFGS-B: {opt.message}", RuntimeWarning)
        return refine(z, y, opt.x)
    return opt.x


class CalibratedDirectionBoost:
    """Three-fold binary calibration and refit within the supplied label budget."""

    def __init__(self, seed=0, **settings):
        self.seed, self.settings = seed, settings

    def fit(self, x, y, *, folds=None):
        x, y = _data(x, y, False)
        if (len(y) < 9 or not _integer(self.seed, 0) or self.settings.get("regression", False)):
            raise ValueError("Expected binary data with at least 9 rows and a nonnegative seed")
        self.classes_, self.n_features_in_ = np.arange(2), x.shape[1]
        self.fallback_ = min(y.sum(), len(y)-y.sum()) < 3
        if self.fallback_:
            self.constant_ = float((y.sum()+.5)/(len(y)+1))
            self.model_, self.coef_ = None, np.array([1., 0.])
            return self
        if folds is None:
            folds = StratifiedKFold(3, shuffle=True, random_state=int(self.seed) % 2**32).split(x, y)
        folds = list(folds)
        all_rows = np.arange(len(y))
        if (len(folds) != 3 or any(not len(a) or not len(v)
                or not np.array_equal(np.sort(np.r_[a, v]), all_rows) for a, v in folds)
                or not np.array_equal(np.sort(np.concatenate([v for _, v in folds])), all_rows)):
            raise ValueError("Need three disjoint validation folds covering all training rows")
        oof = np.empty(len(y))
        for k, (a, v) in enumerate(folds):
            model = DirectionBoost(seed=self.seed+8192*k, **self.settings).fit(x[a], y[a])
            oof[v] = model.decision_function(x[v])
        self.coef_ = calibration_params(oof, y)
        self.model_ = DirectionBoost(seed=self.seed+3*8192, **self.settings).fit(x, y)
        return self

    def decision_function(self, x):
        if not hasattr(self, "model_"):
            raise ValueError("Fit the estimator first")
        if self.fallback_:
            n = len(_matrix(x, self.n_features_in_))
            return np.full(n, np.log(self.constant_/(1.-self.constant_)))
        a, b = self.coef_
        return a*self.model_.decision_function(x)+b

    def predict_proba(self, x):
        p = expit(self.decision_function(x))
        return np.column_stack([1-p, p])

    def predict(self, x):
        return (self.decision_function(x) > 0).astype(int)

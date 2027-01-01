"""Group-excluded categorical inputs and nonnegative path/table calibration."""
from math import isqrt

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from ..canopy_paths.model import _encode
from ..crest_paths.basis import priority, budgets, expansion, vector_predict
from ..loom_paths.encoding import _lookup, _estimate
from ..offset_paths.encoding import _matrix


class EntityMap:
    """Inputs for the one-field tree learner. No cross-field predicate at deployment."""
    pairs_ = ()

    def fit_transform(self, x, y, cats, group, seed):
        n, self.width_ = x.shape
        self.levels_ = {}
        block = _matrix(x).copy()
        blocks = [block]
        parents = list(range(self.width_))
        count = int(group.max())+1
        fold = np.empty(count, dtype=np.int64)
        fold[np.random.default_rng(seed).permutation(count)] = np.arange(count) % 5
        self.fold_ = fold[group]
        for j in sorted(cats):
            keys, ids = np.unique(x[:, j], return_inverse=True)
            ids = ids.ravel()
            if len(keys) <= 2:
                continue
            if len(keys) <= min(64, isqrt(n)):
                blocks.append(x[:, j, None] == keys)
                self.levels_[j] = (keys, None)
                parents.extend([j]*len(keys))
            else:
                logit, table = _estimate(ids, y, self.fold_)
                units = np.unique(group*len(keys)+ids) % len(keys)
                counts = np.r_[np.bincount(units, minlength=len(keys)), 0]
                block[:, j] = np.log(counts[ids])
                blocks.append(logit)
                self.levels_[j] = (keys, (table, counts))
                parents.append(j)
        self.offset_ = len(parents)
        self.parents_ = np.repeat(np.array(parents, dtype=np.int64)[:, None], 2, axis=1)
        return np.ascontiguousarray(np.column_stack(blocks))

    def transform(self, x):
        block = _matrix(x, self.width_).copy()
        blocks = [block]
        for j, (keys, stats) in self.levels_.items():
            if stats is None:
                blocks.append(block[:, j, None] == keys)
            else:
                table, counts = stats
                ids = _lookup(keys, block[:, j])
                block[:, j] = np.log1p(counts[ids])
                blocks.append(table[ids])
        return np.ascontiguousarray(np.column_stack(blocks))


def basis(models, x, v):
    rank, mass = priority(models)
    limits = budgets(len(rank), max(m.max_depth for m in models))
    center = np.zeros(len(limits))
    design = np.zeros((len(v), len(limits)))
    nodes = []
    for m in models:
        values = expansion(m.rules_, m.values_, m.parents_[:, 0], rank, limits)
        nodes.append(values)
        bins = _encode(m.encoder_.transform(x), m.thresholds_)
        center += vector_predict(bins, m.intercept_, m.rules_, values).mean(0)/len(models)
        bins = _encode(m.encoder_.transform(v), m.thresholds_)
        design += vector_predict(bins, m.intercept_, m.rules_, values)/len(models)
    desc = dict(rank=rank.tolist(), mass=mass.tolist(), budgets=limits.tolist(), center=center.tolist())
    return nodes, center, design-center, desc


def calibrate(z, a, y, mu, groups):
    """Allow the primary table block to replace full paths without a scale penalty.

    Additional joint and support terms have separate slopes. All coefficients
    other than the intercept shift are constrained to the nonnegative orthant.
    """
    _, counts = np.unique(groups, return_counts=True)
    size = len(y)**2/float(counts @ counts)
    p = z.shape[1]
    enabled = np.flatnonzero(np.any(a != 0., axis=0))
    design = np.column_stack((np.ones(len(y)), z, a[:, enabled]))
    n = design.shape[1]
    origin = np.zeros(n)
    origin[p] = 1.
    # Quadratic penalty has a two-by-two block with minimum eigenvalue > 1.
    diag = np.full(n, 20.)
    diag[0], diag[p], diag[p+1:] = 64., 0., 4.
    exchange = origin.copy()
    if 0 in enabled:
        exchange[p+1] = 1.
    total = exchange.copy()
    total[1:p] = 1.
    q = np.diag(diag)+64.*np.outer(exchange, exchange)+32.*np.outer(total, total)

    def value(x):
        f = mu+design @ x
        d = x-origin
        loss = float(size*np.logaddexp(0., (1.-2.*y)*f).mean()+.5*d @ (q @ d))
        return loss, design.T @ ((expit(f)-y)*(size/len(y)))+q @ d

    result = minimize(value, origin, method="L-BFGS-B", jac=True,
                      bounds=[(None, None)]+[(0., None)]*(n-1),
                      options=dict(ftol=5.e-15, gtol=1.e-10, maxiter=800, maxls=50))
    x = result.x
    current, grad = value(x)
    start = value(origin)[0]
    step = -grad
    step[1:] = np.maximum(step[1:], -x[1:])
    gap = max(0., float(-step @ (grad+.5*step)))
    if not np.isfinite(current+gap) or current > start+1.e-7 or np.min(x[1:]) < 0:
        raise ArithmeticError("Calibration objective increased or invalid coefficients")
    alpha = np.zeros(3)
    alpha[enabled] = x[p+1:]
    return float(x[0]), x[1:p+1], alpha, dict(start=start, gap=gap, value=current,
                                               effective=size, steps=int(result.nit))

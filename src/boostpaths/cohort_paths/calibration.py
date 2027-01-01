"""Equal-unit row weights, weighted training centers and validation calibration."""
from numbers import Real

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from ..canopy_paths.model import _encode
from ..crest_paths.basis import budgets, expansion, priority, vector_predict
from ..strand_paths import trees


def unit_weights(units):
    """Give each unit the same total weight and keep the mean row weight at one."""
    units = np.asarray(units)
    if units.ndim != 1 or not units.size or units.dtype.kind not in "iu":
        raise ValueError("Expected a nonempty vector of integer unit IDs")
    _, inverse, counts = np.unique(units, return_inverse=True, return_counts=True)
    return len(units)/(float(len(counts))*counts[inverse])


def _weights(weights, n):
    rows = np.asarray(weights)
    if not n or rows.shape != (n,) or rows.dtype.kind not in "iuf":
        raise ValueError("Expected a numeric weight per row")
    rows = rows.astype(np.float64, copy=False)
    if not np.isfinite(rows).all() or np.any(rows <= 0.):
        raise ValueError("Row weights must be positive and finite")
    # Squaring group masses must be safe even if callers change the weight unit.
    peak = rows.max()
    limits = np.finfo(np.float64)
    if peak < np.sqrt(limits.tiny) or peak > np.sqrt(limits.max)/n:
        rows = rows/peak
    return rows


def basis(models, x, v, weights):
    """Center all path budgets on weighted training rows, then transform validation."""
    rows = _weights(weights, len(x))
    if np.all(rows == rows[0]):
        return trees.basis(models, x, v)
    rank, mass = priority(models)
    limits = budgets(len(rank), max(m.max_depth for m in models))
    center = np.zeros(len(limits))
    design = np.zeros((len(v), len(limits)))
    nodes = []
    for m in models:
        values = expansion(m.rules_, m.values_, m.parents_[:, 0], rank, limits)
        nodes.append(values)
        bins = _encode(m.encoder_.transform(x), m.thresholds_)
        predictions = vector_predict(bins, m.intercept_, m.rules_, values)
        center += np.average(predictions, axis=0, weights=rows)/len(models)
        bins = _encode(m.encoder_.transform(v), m.thresholds_)
        design += vector_predict(bins, m.intercept_, m.rules_, values)/len(models)
    report = dict(rank=rank.tolist(), mass=mass.tolist(), budgets=limits.tolist(), center=center.tolist())
    return nodes, center, design-center, report


def calibrate(z, a, y, mu, groups, weights):
    """Fit the StrandBoost penalty to a weighted mean loss on calibration rows.

    The multiplier on the mean loss is the effective number of split groups.
    Their IDs may link several units, even if the weights balance those units.
    The last column of z is the full ensemble. With that column alone and
    three zero table columns, the intercept and slope curvatures are 64 and 96.
    """
    z, a, y, groups = map(np.asarray, (z, a, y, groups))
    if (z.ndim != 2 or not z.shape[1] or a.shape != (len(z), 3) or y.shape != (len(z),)
            or groups.shape != y.shape or groups.dtype.kind not in "iu"
            or any(t.dtype.kind not in "biuf" or not np.isfinite(t).all() for t in (z, a, y))
            or not np.isin(y, [0, 1]).all() or not isinstance(mu, Real) or not np.isfinite(mu)):
        raise ValueError("Invalid tree, table, label or group inputs for calibration")
    rows = _weights(weights, len(y))
    if np.all(rows == rows[0]):
        return trees.calibrate(z, a, y, mu, groups)
    _, ids = np.unique(groups, return_inverse=True)
    masses = np.bincount(ids, weights=rows)
    total = rows.sum()
    size = float(total**2/(masses @ masses))
    importance = rows*(size/total)

    p = z.shape[1]
    enabled = np.flatnonzero(np.any(a != 0., axis=0))
    design = np.column_stack((np.ones(len(y)), z, a[:, enabled]))
    n = design.shape[1]
    origin = np.zeros(n)
    origin[p] = 1.
    diag = np.full(n, 20.)
    diag[0], diag[p], diag[p+1:] = 64., 0., 4.
    exchange = origin.copy()
    if 0 in enabled:
        exchange[p+1] = 1.
    combined = exchange.copy()
    combined[1:p] = 1.
    q = np.diag(diag)+64.*np.outer(exchange, exchange)+32.*np.outer(combined, combined)

    def value(x):
        f = mu+design @ x
        d = x-origin
        loss = importance @ np.logaddexp(0., (1.-2.*y)*f) + .5*d @ (q @ d)
        return float(loss), design.T @ ((expit(f)-y)*importance)+q @ d

    result = minimize(value, origin, method="L-BFGS-B", jac=True,
                      bounds=[(None, None)]+[(0., None)]*(n-1),
                      options=dict(ftol=5.e-15, gtol=1.e-10, maxiter=800, maxls=50))
    x = result.x
    current, grad = value(x)
    start = value(origin)[0]
    # Q dominates the identity, so minimizing this quadratic lower bound
    # on the feasible orthant certifies the remaining objective gap.
    step = -grad
    step[1:] = np.maximum(step[1:], -x[1:])
    gap = float(-step @ (grad+.5*step))
    if not np.isfinite(start+current+gap) or current > start+1.e-7 or np.min(x[1:]) < 0:
        raise ArithmeticError("Calibration objective increased or invalid coefficients")
    alpha = np.zeros(3)
    alpha[enabled] = x[p+1:]
    return float(x[0]), x[1:p+1], alpha, dict(start=start, gap=max(0., gap), value=current,
                                              effective=size, steps=int(result.nit))

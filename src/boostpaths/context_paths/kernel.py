"""Separate proposal dictionaries and posterior recombination at a fixed root."""
import numpy as np

from ..direction_kernel import njit
from ..lattice_paths.search import _axis, _append


@njit(cache=True)
def thresholds(grid, sizes, cols, rows, ids, width, g, h, ridge, depth):
    """Choose subsequent thresholds conditional on a fixed partition of rows."""
    fields, cuts = np.empty(depth, np.int64), np.empty(depth, np.int64)
    grad, info = g[rows], h[rows]
    used = 0
    for level in range(depth):
        _, j, cut = _axis(grid, sizes, cols, rows, ids, width, grad, info, ridge)
        if j < 0:
            break
        fields[level], cuts[level] = j, cut
        used += 1
        ids = _append(grid, rows, ids, j, cut)
        width *= 2
    return fields[:used].copy(), cuts[:used].copy()


@njit(cache=True)
def histogram(grid, fields, cuts, rows, g, h):
    """Accumulate the Newton statistics on all observations routed to one side."""
    ids = np.zeros(len(rows), np.int64)
    for level in range(len(fields)):
        ids = _append(grid, rows, ids, fields[level], cuts[level])
    grad, mass = np.zeros(1 << len(fields)), np.zeros(1 << len(fields))
    for r, idx in enumerate(rows):
        grad[ids[r]] += g[idx]
        mass[ids[r]] += h[idx]
    return ids, grad, mass


def combine(left, right, pair, ridge, power, prior):
    """Integrate stop vs. one root followed by two independent local hierarchies.

    Each argument is (gradient sum, Hessian sum, local means, diagnostics).
    The means include the branch intercept, which is not a descendant contrast.
    """
    g0, h0, a, s = left
    g1, h1, b, t = right
    u, v = 1./h0, 1./h1
    num, info, norm = g0*u - g1*v, u+v, u*u+v*v
    coef = power*num/(ridge*norm + power*info)
    gain = .5*(power*coef*num - np.log1p(power*info/(ridge*norm)))
    opened = np.log(prior) + gain + s[3] + t[3]
    logz = np.logaddexp(np.log1p(-prior), opened)
    q = np.exp(opened-logz)
    center = power*(g0+g1)/(ridge + power*(h0+h1))
    first = center + q*(a - power*g0/(ridge+power*h0) + u*coef)
    second = center + q*(b - power*g1/(ridge+power*h1) - v*coef)
    # Counts of explored states are unweighted. Split masses are posterior means.
    continued = q*(1.-(1.-s[5])*(1.-t[5])) if pair else 0.
    stats = np.array([1.+s[0]+t[0], q*(1.+s[1]+t[1]), int(q<.5)+s[2]+t[2],
                      logz, q*(s[4]+t[4]), q, q if pair else 0., continued])
    return first, second, stats

"""Safeguarded scalar logistic refinements on a fixed table."""
from math import copysign, exp, log1p
import numpy as np

from ..direction_kernel import njit


@njit(cache=True, inline="always")
def _loss(t, y):
    return log1p(exp(-abs(t))) + (max(0., -t) if y else max(0., t))


@njit(cache=True)
def _stats(ids, f, y, z, grad, info, loss):
    grad[:] = 0.
    info[:] = 0.
    loss[:] = 0.
    for i, leaf in enumerate(ids):
        t = f[i]+z[leaf]
        e = exp(-abs(t))
        # Avoid cancellation in the small tail for correct predictions.
        pos, neg = (1., e) if t >= 0. else (e, 1.)
        grad[leaf] += (-neg if y[i] else pos)/(1.+e)
        info[leaf] += e/((1.+e)*(1.+e))
        loss[leaf] += _loss(t, y[i])


@njit(cache=True)
def refine(ids, f, y, raw, rate, iterations, adaptive, ridge=4.):
    """Refine unscaled raw anchors, then keep only gains at the actual rate.

    ids is the dense leaf address for each observation. The caller supplies
    binary labels, finite margins, positive ridge and anchors clipped at four.
    """
    z = raw.copy()
    grad, info, loss = np.empty_like(z), np.empty_like(z), np.empty_like(z)
    occupied = np.zeros(len(z), np.bool_)
    for leaf in ids:
        occupied[leaf] = True
    _stats(ids, f, y, z, grad, info, loss)
    initial = loss.copy()
    for _ in range(iterations):
        for j in range(len(z)):
            d = grad[j] + ridge*(z[j]-raw[j])
            delta = copysign(log1p(abs(d)/(ridge+info[j])), d)
            z[j] = max(-4., min(4., z[j]-delta))
        _stats(ids, f, y, z, grad, info, loss)

    stats = np.zeros(6)
    values = rate*raw
    for j in range(len(z)):
        if not occupied[j]:
            continue
        shift = z[j]-raw[j]
        gain = initial[j] - loss[j] - .5*ridge*shift*shift
        d = grad[j]+ridge*shift
        if (z[j] <= -4. and d > 0.) or (z[j] >= 4. and d < 0.):
            d = 0.
        weight = 1.
        if adaptive:
            a = gain-.5*log1p(info[j]/ridge)
            b = exp(-abs(a))
            weight = (1. if a >= 0. else b)/(1.+b)
        stats[0] += 1.
        stats[2] += weight
        stats[3] += gain
        stats[5] += d*d/(2.*ridge)
        values[j] = rate*(raw[j]+weight*shift)

    diff = np.zeros_like(z)
    for i, leaf in enumerate(ids):
        diff[leaf] += (_loss(f[i]+rate*raw[leaf], y[i])
                       - _loss(f[i]+values[leaf], y[i]))
    for j in range(len(z)):
        if diff[j] > 1.e-12:
            stats[1] += 1.
            stats[4] += diff[j]
        else:
            values[j] = rate*raw[j]
    return values, stats

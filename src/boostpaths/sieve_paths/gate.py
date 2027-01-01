"""Cross-fitted logit corrections for categorical cells and joint support."""
from itertools import combinations
from math import log
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from .bounds import penalties


def _counts(ids, group, size):
    """Count distinct entities for each key, regardless of repeated rows."""
    pairs = np.unique(group.astype(np.int64)*size+ids)
    return np.bincount(pairs % size, minlength=size)


def screen(ids, sizes, group, maximum):
    """A label-free, feature-conditional dictionary shared by all cross-fits."""
    if not maximum:
        return {}
    candidates = []
    for a, b in combinations(sorted(ids), 2):
        limit = max(sizes[a], sizes[b])
        if limit < 3 or min(sizes[a], sizes[b]) < 2:
            continue
        joint = ids[a]*(sizes[b]+1)+ids[b]
        keys, inv = np.unique(joint, return_inverse=True)
        if len(keys) <= limit:
            continue
        support = _counts(inv, group, len(keys))
        repeats = int((support >= 2).sum())
        if repeats:
            candidates.append((-repeats, a, b))
    return {(a, b): np.unique(ids[a]*(sizes[b]+1)+ids[b], return_inverse=True)
            for _, a, b in sorted(candidates)[:maximum]}


def _additive(ids, sizes, fields, y, train):
    """Five damped Newton sweeps for a sum of regularized category effects."""
    labels = y[train]
    prior = log((labels.sum()+.5)/(len(labels)-labels.sum()+.5))
    raw = np.full(len(train), prior)
    tables = {a: np.zeros(sizes[a]+1) for a in fields}
    for _ in range(5):
        for a in fields:
            code, table = ids[a][train], tables[a]
            p = expit(raw)
            g = np.bincount(code, labels-p, minlength=len(table))
            h = np.bincount(code, p*(1.-p), minlength=len(table))
            update = .8*np.clip((g-2.*table)/(h+2.), -1., 1.)
            table += update
            raw += update[code]
        p = expit(raw)
        step = .8*np.clip((labels-p).sum()/(np.sum(p*(1.-p))+.5), -1., 1.)
        prior += step
        raw += step
    return prior, tables, expit(raw)


def _jump(key, size, gradient, hessian):
    g = np.bincount(key, weights=gradient, minlength=size)
    h = np.bincount(key, weights=hessian, minlength=size)
    return np.clip(g/(1.+h), -2., 2.)


def pilot(ids, sizes, fields, pairs, group, y, train):
    """Produce a frozen main logit and two candidate corrections per pair."""
    intercept, tables, p = _additive(ids, sizes, fields, y, train)
    proposals = {}
    grad, hess = y[train]-p, p*(1.-p)
    for pair, (keys, ix) in pairs.items():
        cell = ix[train]
        support = _counts(cell, group[train], len(keys)+1)
        # One column shrinks the residual for a specific cell. The other
        # estimates a shared effect of recurrence using dyadic buckets.
        direct = _jump(cell, len(support), grad, hess)
        old = np.floor(np.log2(support[cell])).astype(np.int64)
        new = np.floor(np.log2(1+support)).astype(np.int64)
        frequency = _jump(old, int(new.max())+1, grad, hess)[new]
        proposals[pair] = np.column_stack((direct, frequency))
    return intercept, tables, proposals


def evaluate(pilot_fit, ids, pairs, test):
    intercept, tables, proposals = pilot_fit
    base = np.full(len(test), intercept)
    for f, table in tables.items():
        base += table[ids[f][test]]
    directions = np.empty((len(test), 2*len(pairs)))
    for i, (pair, matrix) in enumerate(proposals.items()):
        directions[:, 2*i:2*i+2] = matrix[pairs[pair][1][test]]
    return base, directions


def solve(base, matrix, y, charge):
    """Maximize the observed simultaneous lower bound over a nonnegative box."""
    score = matrix.T @ (y-expit(base))-charge
    if not np.any(score > 0):
        return np.zeros(len(charge)), 0., 0.
    init = np.logaddexp(0., base)

    def loss(beta):
        delta = matrix @ beta
        g = np.logaddexp(0., base+delta)-init-y*delta
        return float(g.sum()+charge @ beta), matrix.T @ (expit(base+delta)-y)+charge

    result = minimize(loss, np.zeros(len(charge)), method="L-BFGS-B", jac=True,
                      bounds=[(0., 1.)]*len(charge),
                      options=dict(ftol=1.e-13, gtol=1.e-8, maxiter=600, maxls=50))
    if not np.isfinite(result.fun) or not np.isfinite(result.x).all():
        raise ArithmeticError("Nonfinite gate")
    beta = result.x.copy()
    beta[beta < 1.e-9] = 0.
    value, grad = loss(beta)
    if value >= 0.:
        return np.zeros(len(charge)), 0., float(np.maximum(score, 0.).sum())
    # Convexity yields a rigorous, solver-independent numerical gap.
    gap = np.sum(np.where(grad >= 0., grad*beta, -grad*(1.-beta)))
    return beta, float(-value), float(gap)


def calibrate(ids, sizes, fields, pairs, group, y, rows, seed, alpha, mode):
    """Each half proposes directions for the opposite half, using no scoring labels."""
    m = 2*len(pairs)
    lab, inverse = np.unique(group[rows], return_inverse=True)
    if not m or mode == "main" or len(lab) < 2:
        return np.zeros(m), dict(active=0, gain=0., gap=0., trace=[])
    half = np.random.default_rng(seed).permutation(len(lab))[inverse] % 2
    base = np.empty(len(rows))
    matrix = np.empty((len(rows), m))
    charges = np.zeros((3, m))
    for k in range(2):
        held = half == k
        train, test = rows[~held], rows[held]
        frozen = pilot(ids, sizes, fields, pairs, group, y, train)
        base[held], matrix[held] = evaluate(frozen, ids, pairs, test)
        charges += np.asarray(penalties(base[held], matrix[held], y[test], group[test], alpha/2.))
    charge = charges[0] if mode == "sieve" else np.zeros(m)
    beta, gain, gap = solve(base, matrix, y[rows], charge)
    initial = matrix.T @ (y[rows]-expit(base))
    # Each candidate's observed advantage over dropping it with all
    # other coefficients held fixed, with its own charge subtracted.
    final = base+matrix @ beta
    records = []
    for i in range(m):
        delta = matrix[:, i]*beta[i]
        improvement = (np.logaddexp(0., final-delta)-np.logaddexp(0., final)+y[rows]*delta).sum()
        margin = float(improvement-charge[i]*beta[i])
        if margin < -gap-1.e-7:
            raise ArithmeticError("Coordinate removal exceeds the duality gap")
        records.append([float(initial[i]), *charges[:, i].tolist(), float(beta[i]), margin])
    return beta, dict(active=int(np.count_nonzero(beta)), gain=gain, gap=gap, trace=records)

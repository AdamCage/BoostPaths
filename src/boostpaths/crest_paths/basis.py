"""Path stopping before the first unaffordable split. Compile a mixture in place in value space."""
from copy import copy
from math import isfinite

import numpy as np

from ..direction_kernel import njit


def budgets(p, depth):
    """Deduplicate rectangles that cannot differ on any attainable path."""
    if p < 1 or depth < 1:
        raise ValueError("Positive field count and depth required")
    limits = [1]
    while limits[-1] < p:
        limits.append(min(2*limits[-1], p))
    return np.array([(r, h) for r in limits for h in sorted({1, 2, 3, min(r, depth)})
                     if h <= min(r, depth)], dtype=np.int64)


def priority(models):
    """Energy of retained, learning-rate-scaled jumps, excluding initial history."""
    p = int(models[0].groups_.max())+1
    mass = np.zeros(p)
    for model in models:
        if np.any(model.parents_[:, 0] != model.parents_[:, 1]):
            raise ValueError("Only one-field splits are supported")
        levels = model.levels_[model.levels_[..., 0] > 0]
        ids = model.parents_[levels[:, 1].astype(np.int64), 0]
        mass += model.learning_rate**2*np.bincount(ids, levels[:, 7], minlength=p)
    rank = np.empty(p, dtype=np.int64)
    rank[np.argsort(-mass, kind="stable")] = np.arange(1, p+1)
    return rank, mass


@njit(cache=True)
def expansion(rules, values, fields, rank, limits):
    """Vector of stopped outputs at every heap position, independent of the query."""
    n, m = values.shape
    q = len(limits)
    out = np.zeros((n, m, q))
    worst = np.zeros(m, dtype=np.int64)
    order = np.zeros(m, dtype=np.int64)
    for t in range(n):
        for j in range(q):
            out[t, 0, j] = values[t, 0]
        for k in range(rules.shape[1]):
            col = rules[t, k, 0]
            if col < 0:
                continue
            field = fields[col]
            high = max(worst[k], rank[field])
            ancestor, novel = k, 1
            while ancestor > 0:
                ancestor = (ancestor-1)//2
                if fields[rules[t, ancestor, 0]] == field:
                    novel = 0
                    break
            degree = order[k]+novel
            left = 2*k+1
            for child in range(left, left+2):
                worst[child], order[child] = high, degree
                for j in range(q):
                    if high <= limits[j, 0] and degree <= limits[j, 1]:
                        out[t, child, j] = values[t, child]
                    else:
                        out[t, child, j] = out[t, k, j]
    return out


@njit(cache=True)
def vector_predict(x, intercept, rules, values):
    out = np.full((len(x), values.shape[2]), intercept)
    for t in range(len(rules)):
        for i in range(len(x)):
            k = 0
            while k < rules.shape[1] and rules[t, k, 0] >= 0:
                k = 2*k+1+int(x[i, rules[t, k, 0]] > rules[t, k, 1])
            for j in range(values.shape[2]):
                out[i, j] += values[t, k, j]
    return out


def compile_path(model, values, weights, shift):
    """Reuse the predicates, replacing the response at each reachable leaf."""
    result = copy(model)
    if not isfinite(shift) or not np.isfinite(weights).all() or np.any(weights < 0):
        raise ValueError("Expected finite shift and nonnegative weights")
    result.values_ = values @ weights
    result.intercept_ = float(model.intercept_*weights.sum()+shift)
    return result


def merge(first, second):
    """Collapse two differently corrected prefixes of the same trajectory."""
    if first.n_estimators_ < second.n_estimators_:
        first, second = second, first
    n = second.n_estimators_
    if (not np.array_equal(first.rules_[:n], second.rules_) or
            not np.array_equal(first.parents_, second.parents_) or
            not np.array_equal(first.classes_, second.classes_) or
            any(not np.array_equal(a, b) for a, b in zip(first.thresholds_, second.thresholds_, strict=True))):
        raise ValueError("Incompatible prefix encodings")
    result = copy(first)
    result.values_ = first.values_*.5
    result.values_[:n] += second.values_*.5
    result.intercept_ = (first.intercept_+second.intercept_)*.5
    return result

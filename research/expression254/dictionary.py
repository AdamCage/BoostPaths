"""Train-only alternatives. Scores are out-of-fold stump improvements."""

import itertools

import numpy as np
from numba import njit
from boostpaths.expression_paths.grammar import (
    ARITY,
    OPS,
    Expression,
    column,
    counts,
    evaluate,
    tolerances,
)
from boostpaths.expression_paths.search import route, threshold

LIMITS = (1536, 768, 768)
KEEP = 24


def universe(mask, seed, exhaustive=False):
    """Sample ordered supports directly, never materializing a p^4 table."""
    fields = np.flatnonzero(mask).tolist()
    if exhaustive and len(fields) > 5:
        raise ValueError("Full dictionary is for low-dimensional controls")
    rng = np.random.default_rng([254, seed, 55])
    keys = set()
    for k, size, cap in zip(range(2, 5), counts(len(fields)), LIMITS):
        if not size:
            continue
        ops = [op.name for op in OPS if op.arity == k]
        target = size if exhaustive else min(size if k == 2 else size // 2, cap)
        if exhaustive or (k == 2 and target == size):
            keys.update(
                Expression(op, idx).key
                for idx in itertools.permutations(fields, k)
                for op in ops
            )
        else:
            before = len(keys)
            while len(keys) - before < target:
                idx = tuple(rng.choice(fields, k, replace=False).tolist())
                keys.add(Expression(ops[rng.integers(len(ops))], idx).key)
    return np.array(sorted(keys), dtype=np.int64).reshape(-1, 5)


@njit(cache=True)
def score(X, y, keys, tol, train, valid):
    pi = y[train].mean()
    g = y[train] - pi
    h = np.full(len(train), pi * (1.0 - pi) + 0.05 / np.sqrt(len(train)))
    result = np.zeros(len(keys))
    for j in range(len(keys)):
        a = keys[j]
        key = (a[0], a[1], a[2], a[3], a[4])
        values = column(key, X, X, train, tol, False)
        gain, cut, mr, q, b = threshold(values, g, h, 8, 6.0, 128)
        if gain > 0:
            right = route(column(key, X, X, valid, tol, False), cut, mr)
            step = b * (right - q)
            result[j] = np.mean(2.0 * (y[valid] - pi) * step - h[0] * step * step)
    return result


def select(X, y, eligible, seed):
    keys = universe(eligible, seed)
    rng = np.random.default_rng([254, seed, 121])
    _, groups = np.unique(X.astype(np.float32), axis=0, return_inverse=True)
    folds = [
        rng.permutation(np.flatnonzero(np.isin(groups, ids)))
        for ids in np.array_split(rng.permutation(int(groups.max()) + 1), 3)
    ]
    scores = np.zeros(len(keys))
    for j, valid in enumerate(folds):
        train = rng.permutation(
            np.concatenate([f for i, f in enumerate(folds) if i != j])
        )[:512]
        scores += (
            score(X, y.astype(float), keys, tolerances(X[train]), train, valid[:256])
            / 3.0
        )
    indices = np.argsort(-scores, kind="stable")[:KEEP]
    return (
        [Expression.from_key(keys[i]) for i in indices],
        scores[indices].tolist(),
        [int(sum(ARITY[a[0]] == k for a in keys)) for k in (2, 3, 4)],
    )


def extend(X, dictionary, tol):
    return np.column_stack([X] + [evaluate(expr, X, tol) for expr in dictionary])

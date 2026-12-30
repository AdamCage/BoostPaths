"""Reference Shapley values for the full PulseBoost logit, including recurrence."""
from dataclasses import dataclass
from math import comb
from numbers import Integral

import numpy as np
from sklearn.utils.validation import check_is_fitted, validate_data

from .contrast_kernel import _WEIGHTS
from .direction_kernel import njit
from .pathcontrast import PathContrastBoost


@dataclass(frozen=True)
class Attribution:
    """Monte Carlo standard errors condition on model, rows and background."""
    base: float
    values: np.ndarray
    standard_error: np.ndarray
    exact: np.ndarray
    evaluations: np.ndarray


@njit(cache=True)
def _discrete(out, x, ref, groups, columns, cuts, table):
    """Treat all changed threshold bits from one source field as a single player."""
    start = 0
    for j in range(len(columns)):
        if ref[columns[j]] > cuts[j]:
            start |= 1 << j
    ids = np.empty(len(columns), dtype=np.int64)
    masks = np.empty_like(ids)
    for i in range(len(x)):
        count = 0
        for j in range(len(columns)):
            col = columns[j]
            if (x[i, col] > cuts[j]) != (ref[col] > cuts[j]):
                k = 0
                while k < count and ids[k] != groups[col]:
                    k += 1
                if k == count:
                    ids[k], masks[k] = groups[col], 0
                    count += 1
                masks[k] |= 1 << j
        for subset in range(1 << count):
            leaf, size = start, 0
            for j in range(count):
                if subset & (1 << j):
                    leaf ^= masks[j]
                    size += 1
            for j in range(count):
                if not subset & (1 << j):
                    out[i, ids[j]] += _WEIGHTS[count, size] * (table[leaf ^ masks[j]] - table[leaf])


def _direct(paths, x, ref, groups):
    """Exact grouped Shapley for all tree, linear and parity summands."""
    result = np.zeros((len(x), groups.max()+1))
    for weight, path in paths:
        _, z = path._input(np.vstack((ref, x)))
        linear = np.zeros(x.shape[1])
        for step in path.steps_:
            tree = step.tree
            _discrete(result, x, ref, groups, tree.columns, tree.cuts, weight*tree.values)
            c = step.challenger
            if c is None:
                continue
            if c.kind == "linear":
                linear[c.columns] += weight*c.slope*c.weights
            elif c.kind.startswith("product"):
                k = len(c.columns)
                table = np.array([(-1.)**(k - i.bit_count()) for i in range(1 << k)])
                _discrete(result, x, ref, groups, c.columns, c.weights, weight*c.slope*table)
        for j in np.flatnonzero(linear):
            result[:, groups[j]] += linear[j]*(z[1:, j] - z[0, j])
    return result


def _nonlinear(c):
    return c is not None and c.kind in ("state", "neuron", "spectral")


def _remainder(paths, points):
    """Evaluate only nonlinear summands, retaining their true input logits."""
    out = np.zeros(len(points))
    for weight, path, last_state in paths:
        x, z = path._input(points)
        f = np.full(len(x), path.intercept_)
        for t, step in enumerate(path.steps_):
            c = step.challenger
            if _nonlinear(c) or (c is not None and t < last_state):
                delta = c.predict(x, z, f)
                if _nonlinear(c):
                    out += weight*delta
            if t < last_state:
                increment = step.tree.predict(x)
                if c is not None:
                    increment += delta
                f += increment
    return out


def _exact(value, x, ref, positions, d, batch):
    """Enumerate a reduced game in bounded batches, omitting dummy groups."""
    result = np.zeros(d)
    weights = np.array([1 / (d*comb(d-1, k)) for k in range(d)] + [0.])
    bits = 1 << np.arange(d)
    for start in range(0, 1 << d, batch):
        ids = np.arange(start, min(start + batch, 1 << d))
        masks = (ids[:, None] & bits) != 0
        lens = masks.sum(axis=1)
        coefs = np.where(masks, weights[lens[:, None]-1], -weights[lens[:, None]])
        result += coefs.T @ value(np.where(masks[:, positions], x, ref))
    return result


def _sample(value, x, ref, positions, d, pairs, batch, rng):
    """One independent observation is the mean of a permutation and its reverse."""
    result = np.empty((pairs, d))
    edges = np.arange(1, d)[None, :, None]
    origin, target = value(np.stack([ref, x]))
    chunk = max(1, batch // (2*(d-1)))
    for start in range(0, pairs, chunk):
        m = min(chunk, pairs-start)
        order = rng.permuted(np.broadcast_to(np.arange(d), (m, d)), axis=1)
        ranks = np.concatenate((order, order[:, ::-1])).argsort(axis=1)
        masks = ranks[:, None, positions] < edges
        points = np.where(masks, x, ref).reshape(-1, len(x))
        values = np.concatenate([value(points[j:j+batch]) for j in range(0, len(points), batch)])
        scores = np.empty((2*m, d+1))
        scores[:, 0], scores[:, -1] = origin, target
        scores[:, 1:d] = values.reshape(2*m, d-1)
        changes = np.take_along_axis(np.diff(scores, axis=1), ranks, axis=1)
        result[start:start+m] = (changes[:m] + changes[m:]) / 2
    return result.mean(axis=0), result.var(axis=0, ddof=1)/pairs


def explain_shapley(model, X, *, background, groups=None, pairs=64, exact_until=8,
                    random_state=0, batch=4096, decompose=True):
    """Attribute logits to source fields relative to an equally weighted background.

    Each encoded column has a nonnegative integer group ID, consecutive from
    zero. By default columns are separate. A group moves as one player.
    'pairs' counts independent forward/reverse permutations per row and
    reference. For up to max(2, exact_until) changed groups use exhaustive evaluation.
    With decompose=True the tree, linear and product terms are handled exactly,
    and only the nonlinear remainder needs coalition evaluations. Use False
    for a direct, model-wide permutation estimate or exhaustive cross-check.
    """
    if not isinstance(model, PathContrastBoost):
        raise TypeError("Expected a fitted PulseBoost or PathContrastBoost")
    check_is_fitted(model, "estimators_")
    if not isinstance(decompose, (bool, np.bool_)):
        raise ValueError("decompose must be boolean")
    for v, lo, hi in ((pairs, 2, np.inf), (exact_until, 0, 20), (batch, 2, np.inf)):
        if isinstance(v, bool) or not isinstance(v, Integral) or not lo <= v <= hi:
            raise ValueError("Require pairs >= 2, exact_until in [0,20] and batch >= 2")
    x = validate_data(model, X, reset=False, dtype=float, order="C")
    refs = validate_data(model, background, reset=False, dtype=float, order="C")
    p = x.shape[1]
    groups = np.arange(p) if groups is None else np.asarray(groups)
    if (groups.shape != (p,) or groups.dtype.kind not in "iu" or
            not np.array_equal(np.unique(groups), np.arange(len(np.unique(groups))))):
        raise ValueError("One integer per column, consecutive group IDs starting at zero")
    groups = groups.astype(np.int64)
    rng = np.random.default_rng(random_state)
    paths = [(w, m) for w, m in zip(model.weights_, model.estimators_, strict=True) if w != 0]
    nonlinear = [(w, m, max((t for t, s in enumerate(m.steps_) if s.challenger is not None
                             and s.challenger.kind == "state"), default=-1)) for w, m in paths
                 if any(_nonlinear(s.challenger) for s in m.steps_)]

    def value(points):
        return _remainder(nonlinear, points) if decompose else model.decision_function(points)

    total = np.zeros((len(x), groups.max()+1))
    variance = np.zeros_like(total)
    exact = np.ones(len(x), dtype=bool)
    evaluations = np.zeros(len(x), dtype=np.int64)
    for ref in refs:
        if decompose:
            total += _direct(paths, x, ref, groups)
            if not nonlinear:
                continue
        for i, point in enumerate(x):
            changed = np.unique(groups[point != ref])
            d = len(changed)
            if not d:
                continue
            # Identical columns can use any mask value. They coincide at both endpoints.
            positions = np.zeros(total.shape[1], dtype=int)
            positions[changed] = np.arange(d)
            positions = positions[groups]
            if d <= max(2, exact_until):
                total[i, changed] += _exact(value, point, ref, positions, d, batch)
                evaluations[i] += 1 << d
            else:
                draws, var = _sample(value, point, ref, positions, d, pairs, batch, rng)
                total[i, changed] += draws
                variance[i, changed] += var
                exact[i] = False
                evaluations[i] += 2 + pairs*2*(d-1)
    base = float(model.decision_function(refs).mean())
    return Attribution(base, total/len(refs), np.sqrt(variance)/len(refs), exact, evaluations)

"""Exact raw-field attribution for axis trees on one- and two-field encodings."""

from numbers import Integral

import numpy as np

from ..canopy_paths.explain import _CREDIT, _MAX_DEPTH
from ..direction_kernel import njit


@njit(cache=True, inline="always")
def _one(left, field, assignment, absent, present):
    """Resolve a single remaining dependency, binding it only if necessary."""
    if assignment < 0 or absent == present:
        return -1, left + absent, left + absent
    if assignment > 0:
        return -1, left + present, left + present
    return field, left + absent, left + present


@njit(cache=True, inline="always")
def _step(row, ref, mix01, mix10, parents, state, tree, node):
    """Return a free field (or -1), its absent continuation and its present one."""
    left = 2 * node + 1
    j, cut = tree[node, 0], tree[node, 1]
    u, v = parents[j, 0], parents[j, 1]
    a = state[u]
    if u == v:
        return _one(left, u, a, int(ref[j] > cut), int(row[j] > cut))
    b = state[v]
    if a < 0:
        return _one(left, v, b, int(ref[j] > cut), int(mix01[j] > cut))
    if a > 0:
        return _one(left, v, b, int(mix10[j] > cut), int(row[j] > cut))
    if b < 0:
        return _one(left, u, a, int(ref[j] > cut), int(mix10[j] > cut))
    if b > 0:
        return _one(left, u, a, int(mix01[j] > cut), int(row[j] > cut))

    # Both players are free. Equal endpoint decisions can hide different
    # mixed decisions. Inspect all four before discarding either dependency.
    r00, r11 = int(ref[j] > cut), int(row[j] > cut)
    r01, r10 = int(mix01[j] > cut), int(mix10[j] > cut)
    if r00 == r10 and r01 == r11:
        return _one(left, v, b, r00, r01)
    # Bind u and revisit this node only on branches that still need v.
    return u, (left + r00 if r00 == r01 else node), (left + r10 if r10 == r11 else node)


@njit(cache=True)
def _explain(x, ref, mixed01, mixed10, parents, rules, values, n_fields):
    phi = np.zeros((len(x), n_fields))
    state = np.zeros(n_fields, np.int8)  # -1 absent, 0 free, 1 present
    bound = np.empty(2 * _MAX_DEPTH, np.int64)
    pending = np.empty(2 * _MAX_DEPTH, np.int64)
    base = 0.0
    for t in range(len(rules)):
        tree = rules[t]
        for node in range(len(tree)):
            j, cut = tree[node, 0], tree[node, 1]
            if j == -1:
                continue
            if not (0 <= j < x.shape[1] and 0 <= cut <= 254 and tree[node, 2] == j
                    and tree[node, 3] == cut and tree[node, 4] == 12):
                raise ValueError("Invalid binned axis rule")
        node = 0
        while node < len(tree) and tree[node, 0] >= 0:
            node = 2 * node + 1 + int(ref[tree[node, 0]] > tree[node, 1])
        origin = values[t, node]
        base += origin
        if node == 0:
            continue

        for i in range(len(x)):
            row, mix01, mix10 = x[i], mixed01[i], mixed10[i]
            node, d, k = 0, 0, 0
            while True:
                while node < len(tree) and tree[node, 0] >= 0:
                    u, node, other = _step(row, ref, mix01, mix10, parents, state, tree, node)
                    if u >= 0:
                        bound[d], pending[d] = u, other
                        state[u] = -1
                        d += 1
                # All completions of this partial assignment have the same
                # leaf. Its permutation weights depend only on d and k.
                delta = values[t, node] - origin
                if delta != 0.0:
                    plus, minus = delta * _CREDIT[d, k, 1], delta * _CREDIT[d, k, 0]
                    for j in range(d):
                        u = bound[j]
                        phi[i, u] += plus if state[u] > 0 else minus
                while d > 0 and state[bound[d - 1]] > 0:
                    d -= 1
                    state[bound[d]] = 0
                    k -= 1
                if d == 0:
                    break
                state[bound[d - 1]] = 1
                k += 1
                node = pending[d - 1]
    return base, phi


def explain_bins(x, ref, mixed01, mixed10, parents, rules, values, n_fields):
    """Return the forest value at ref (without intercept) and field Shapley values.

    For parents[j] = (u, v), the four bins come from ref, mixed01 (ref u,
    query v), mixed10 (query u, ref v), and x. A singleton has u == v and
    uses only ref and x. Each field assignment persists across all its uses
    along a path. Fields absent from the model receive exactly zero.
    """
    x, ref, mixed01, mixed10, parents, rules, values = map(
        np.asarray, (x, ref, mixed01, mixed10, parents, rules, values))
    if (x.ndim != 2 or not x.shape[1] or ref.shape != (x.shape[1],)
            or mixed01.shape != x.shape or mixed10.shape != x.shape):
        raise ValueError("Expected aligned binned rows, reference and mixed matrices")
    if (not isinstance(n_fields, Integral) or isinstance(n_fields, bool) or n_fields < 1
            or parents.shape != (x.shape[1], 2) or parents.dtype.kind not in "iu"
            or parents.min() < 0 or parents.max() >= n_fields):
        raise ValueError("Expected two valid original field IDs per encoded column")
    bins = []
    for i, a in enumerate((x, ref, mixed01, mixed10)):
        if a.dtype.kind not in "iu":
            raise ValueError("Expected integer bin indices")
        if a.dtype != np.uint8:
            used = a if i < 2 else a[:, parents[:, 0] != parents[:, 1]]
            if used.size and (used.min() < 0 or used.max() > 255):
                raise ValueError("Bin outside [0, 255]")
        bins.append(np.ascontiguousarray(a, dtype=np.uint8))
    if rules.ndim != 3 or rules.shape[2] != 5 or rules.dtype.kind != "i":
        raise ValueError("Expected signed integer rules with five entries per node")
    trees, slots = rules.shape[:2]
    if not 1 <= slots < 1 << _MAX_DEPTH or slots & (slots + 1):
        raise ValueError("Expected complete heap slots for depth in [1, 10]")
    if values.shape != (trees, 2 * slots + 1) or values.dtype.kind not in "iuf":
        raise ValueError("Expected a numeric value for each tree and heap address")
    return _explain(*bins, np.ascontiguousarray(parents, dtype=np.int64), rules,
                    np.ascontiguousarray(values, dtype=np.float64), int(n_fields))

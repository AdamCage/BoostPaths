"""Exact single-reference field Shapley values for vector-valued axis trees."""

from numbers import Integral

import numpy as np

from ..canopy_paths.explain import _CREDIT, _MAX_DEPTH
from ..direction_kernel import njit


@njit(cache=True)
def _validate(rules, values, width):
    for tree in rules:
        for node in range(len(tree)):
            j, cut = tree[node, 0], tree[node, 1]
            if j != -1 and not (0 <= j < width and 0 <= cut <= 254 and tree[node, 2] == j
                                and tree[node, 3] == cut and tree[node, 4] == 12):
                raise ValueError("Invalid binned axis rule")
    for value in values.flat:
        if not np.isfinite(value):
            raise ValueError("Expected finite leaf vectors")


@njit(cache=True)
def _credits(x, ref, fields, rules, values, n_fields):
    q = values.shape[2]
    base = np.zeros(q)
    phi = np.zeros((len(x), n_fields, q))
    state = np.zeros(n_fields, np.int8)  # -1 reference, 0 free, 1 query
    bound = np.empty(_MAX_DEPTH, np.int64)
    pending = np.empty(_MAX_DEPTH, np.int64)
    minus = np.empty((_MAX_DEPTH+1, q))
    plus = np.empty((_MAX_DEPTH+1, q))
    for t in range(len(rules)):
        tree = rules[t]
        origin = 0
        while origin < len(tree) and tree[origin, 0] >= 0:
            j, cut = tree[origin, 0], tree[origin, 1]
            origin = 2*origin + 1 + int(ref[j] > cut)
        for c in range(q):
            base[c] += values[t, origin, c]
        if origin == 0:
            continue

        for i in range(len(x)):
            node, d, k = 0, 0, 0
            while True:
                # Bind only free fields whose two endpoints take different
                # branches. Every later use of that field obeys the binding.
                while node < len(tree) and tree[node, 0] >= 0:
                    j, cut = tree[node, 0], tree[node, 1]
                    u = fields[j]
                    left = 2*node + 1
                    absent = left + int(ref[j] > cut)
                    present = left + int(x[i, j] > cut)
                    if state[u] == 0 and absent != present:
                        bound[d], pending[d] = u, present
                        state[u] = -1
                        d += 1
                    node = present if state[u] > 0 else absent
                if d == 0:
                    break

                # A leaf assigns only two coefficients, shared by all bound
                # fields of each sign and by every component of its vector.
                # k present bindings mean k completed reference subtrees await
                # their query siblings. Slot k holds the current subtree.
                w0, w1 = _CREDIT[d, k, 0], _CREDIT[d, k, 1]
                for c in range(q):
                    delta = values[t, node, c] - values[t, origin, c]
                    minus[k, c] = w0 * delta
                    plus[k, c] = w1 * delta

                # Credit a field once at the fork that bound it. Propagate
                # both sums for earlier forks, independently of their signs.
                while d > 0 and state[bound[d-1]] > 0:
                    u = bound[d-1]
                    for c in range(q):
                        phi[i, u, c] += minus[k-1, c] + plus[k, c]
                        minus[k-1, c] += minus[k, c]
                        plus[k-1, c] += plus[k, c]
                    state[u] = 0
                    d -= 1
                    k -= 1
                if d == 0:
                    break
                state[bound[d-1]] = 1
                node = pending[d-1]
                k += 1
    return base, phi


def credits(x, ref, fields, rules, values, n_fields):
    """Return base[q] and phi[n, n_fields, q] for the sum of trees, without intercept.

    Switching a field replaces all its encoded columns at once. The traversal
    visits each compatible node once per query and tree. The vector work is
    linear in q times the number of compatible leaves, with scratch space
    O(n_fields + depth * q) independent of the number of trees.
    """
    x, ref, fields, rules, values = map(np.asarray, (x, ref, fields, rules, values))
    if x.ndim != 2 or not x.shape[1] or ref.shape != (x.shape[1],):
        raise ValueError("Expected aligned binned rows and reference")
    for a in (x, ref):
        if a.dtype.kind not in "iu" or (a.dtype != np.uint8 and a.size
                                        and (a.min() < 0 or a.max() > 255)):
            raise ValueError("Expected integer bins in [0, 255]")
    if (not isinstance(n_fields, Integral) or isinstance(n_fields, bool) or n_fields < 1
            or fields.shape != ref.shape or fields.dtype.kind not in "iu"
            or fields.min() < 0 or fields.max() >= n_fields):
        raise ValueError("Expected one valid original field per encoded column")
    if rules.ndim != 3 or rules.shape[2] != 5 or rules.dtype.kind != "i":
        raise ValueError("Expected signed integer rules with five entries per node")
    trees, slots = rules.shape[:2]
    if not 1 <= slots < 1 << _MAX_DEPTH or slots & (slots+1):
        raise ValueError("Expected complete heap slots for depth in [1, 10]")
    if (values.ndim != 3 or values.shape[:2] != (trees, 2*slots+1) or not values.shape[2]
            or values.dtype.kind not in "iuf"):
        raise ValueError("Expected a vector at each tree and heap address")
    rules = np.ascontiguousarray(rules)
    values = np.ascontiguousarray(values, dtype=np.float64)
    _validate(rules, values, x.shape[1])
    return _credits(np.ascontiguousarray(x, dtype=np.uint8), np.ascontiguousarray(ref, dtype=np.uint8),
                    np.ascontiguousarray(fields, dtype=np.int64), rules, values, int(n_fields))

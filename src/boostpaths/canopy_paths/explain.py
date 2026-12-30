"""Exact grouped, single-reference Shapley values for Boolean-split trees."""

from math import comb

import numpy as np

from ..direction_kernel import njit


# A partial assignment with k present and d-k absent players contributes
# positively to each present player and negatively to each absent one.
# In a random permutation the other required players must precede that
# player, and all other excluded players must follow. Unbound players drop out.
_MAX_DEPTH = 10
_CREDIT = np.zeros((2*_MAX_DEPTH + 1, 2*_MAX_DEPTH + 1, 2))
for _d in range(1, 2*_MAX_DEPTH + 1):
    for _k in range(_d):
        _w = 1. / (_d * comb(_d-1, _k))
        _CREDIT[_d, _k+1, 1] = _w
        _CREDIT[_d, _k, 0] = -_w


@njit(cache=True, inline="always")
def _step(row, ref, groups, state, tree, node):
    """Return a free group (or -1) and continuations for absence/presence."""
    left = 2*node + 1
    j, a = tree[node, 0], tree[node, 1]
    mask = tree[node, 4]
    u = groups[j]
    a0, a1 = int(ref[j] > a), int(row[j] > a)
    if state[u] < 0:
        a1 = a0
    elif state[u] > 0:
        a0 = a1
    if mask == 12:
        return (u if a0 != a1 else -1), left+a0, left+a1

    l, b = tree[node, 2], tree[node, 3]
    v = groups[l]
    b0, b1 = int(ref[l] > b), int(row[l] > b)
    if state[v] < 0:
        b1 = b0
    elif state[v] > 0:
        b0 = b1

    # The diagonals alone suffice if both fields move together. Otherwise
    # even equal endpoint decisions can hide different mixed decisions.
    r00 = left + ((mask >> (2*a0+b0)) & 1)
    r11 = left + ((mask >> (2*a1+b1)) & 1)
    if u == v or b0 == b1:
        return (u if r00 != r11 else -1), r00, r11
    if a0 == a1:
        return (v if r00 != r11 else -1), r00, r11

    r01 = left + ((mask >> (2*a0+b1)) & 1)
    r10 = left + ((mask >> (2*a1+b0)) & 1)
    if r00 == r10 and r01 == r11:
        return (v if r00 != r11 else -1), r00, r11
    # Bind u first. Revisit this rule only on sides still depending on v.
    return u, (r00 if r00 == r01 else node), (r10 if r10 == r11 else node)


@njit(cache=True)
def _validate_tree(tree, width, stack):
    """Check all reachable split addresses once. Ignore storage below leaves."""
    node, depth = 0, 0
    while True:
        while node < len(tree) and tree[node, 0] >= 0:
            if tree[node, 0] >= width or not 0 <= tree[node, 2] < width:
                raise ValueError("Split column outside the input matrix")
            if not 0 <= tree[node, 4] < 16:
                raise ValueError("Expected a four-bit truth table")
            stack[depth] = 2*node + 2
            depth += 1
            node = 2*node + 1
        if depth == 0:
            break
        depth -= 1
        node = stack[depth]


@njit(cache=True)
def _explain(x, ref, groups, rules, values, m):
    phi = np.zeros((len(x), m), np.float64)
    state = np.zeros(m, np.int8)  # -1 reference, 0 free, +1 target
    bound = np.empty(2*_MAX_DEPTH, np.int64)
    pending = np.empty(2*_MAX_DEPTH, np.int64)
    base = 0.
    for t in range(len(rules)):
        tree = rules[t]
        _validate_tree(tree, x.shape[1], pending)
        node = 0
        while node < len(tree) and tree[node, 0] >= 0:
            j, a, l, b, mask = tree[node]
            key = 2*int(ref[j] > a) + int(ref[l] > b)
            node = 2*node + 1 + ((mask >> key) & 1)
        origin = values[t, node]
        base += origin
        if node == 0:
            continue

        for i in range(len(x)):
            row = x[i]
            node, d, k = 0, 0, 0
            while True:
                while node < len(tree) and tree[node, 0] >= 0:
                    u, node, other = _step(row, ref, groups, state, tree, node)
                    if u >= 0:
                        bound[d], pending[d] = u, other
                        state[u] = -1
                        d += 1

                # All completions now reach this leaf. Subtract the constant
                # game to avoid cancellation and skip all reference leaves.
                delta = values[t, node] - origin
                if delta != 0.:
                    plus = delta * _CREDIT[d, k, 1]
                    minus = delta * _CREDIT[d, k, 0]
                    for j in range(d):
                        u = bound[j]
                        phi[i, u] += plus if state[u] > 0 else minus

                # Restore the path up to its next unexplored target branch.
                while d > 0 and state[bound[d-1]] > 0:
                    d -= 1
                    state[bound[d]] = 0
                    k -= 1
                if d == 0:
                    break
                state[bound[d-1]] = 1
                k += 1
                node = pending[d-1]
    return base, phi


def explain_bins(x, ref, groups, rules, values):
    """Return the forest value at ref and exact contributions without intercept.

    x and ref contain bin indices. A coalition switches all columns of its
    groups from ref to x simultaneously. Each heap rule stores two column/cut
    pairs and a four-bit truth table indexed by 2*(a > cut_a) + (b > cut_b).
    Negative first columns terminate paths early. Values include the step size.

    Scratch storage is linear in the number of groups plus tree depth. Time
    depends on the number of compatible paths, up to 4**depth per tree-row
    pair, irrespective of how many other groups occur in the forest.
    """
    if x.ndim != 2 or ref.shape != (x.shape[1],) or x.shape[1] == 0:
        raise ValueError("Expected a binned matrix and one aligned reference row")
    if groups.shape != ref.shape or groups.dtype.kind not in "iu":
        raise ValueError("Expected one integer group per column")
    ids = np.unique(groups)
    if not np.array_equal(ids, np.arange(len(ids))):
        raise ValueError("Group IDs must be consecutive from zero")
    if rules.ndim != 3 or rules.shape[2] != 5 or rules.dtype.kind != "i":
        raise ValueError("Expected signed integer rules of shape (trees, nodes, 5)")
    trees, n = rules.shape[:2]
    if not 1 <= n < 1 << _MAX_DEPTH or n & (n+1):
        raise ValueError("Expected 2**depth - 1 internal slots for depth in [1, 10]")
    if values.shape != (trees, 2*n+1):
        raise ValueError("Expected a value for every tree and heap address")
    return _explain(x, ref, groups.astype(np.int64, copy=False), rules, values, len(ids))

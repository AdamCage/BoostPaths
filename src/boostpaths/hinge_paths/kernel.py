"""One axis followed by a threshold that can move across that axis."""
from math import log, sqrt

import numpy as np
from ..direction_kernel import njit
from ..lattice_paths.search import _append, _axis, grow as ordinary


@njit(cache=True)
def _choose(left, right, mode):
    """Max-plus distance transform with an extra atom at zero displacement.

    left and right are indexed by a cut, not by a bin. Use -inf to
    disallow a side/cut combination. Scan the shared cuts first for ties.
    """
    n = len(left)
    best, a, b = -np.inf, -1, -1
    for i in range(n):
        score = left[i]+right[i]
        if score > best+1.e-12:
            best, a, b = score, i, i
    if mode == 0 or n < 2:
        return best, a, b
    origin = slope = 0.
    if mode == 2:
        origin = 2.*log(2.*sqrt(n))
        slope = -2.*log(1.-1./sqrt(n))
    for sign in (1, -1):
        peak, arg = -np.inf, -1
        for p in range(n):
            i = p if sign == 1 else n-1-p
            score = peak+right[i]-origin
            if score > best+1.e-12:
                best, a, b = score, arg, i
            peak -= slope
            if left[i] > peak:
                peak, arg = left[i], i
    return best, a, b


@njit(cache=True)
def _valid(left, right, ok, mode):
    """Require a real split in at least one current parent on either side."""
    score, a, b = _choose(left, right, mode)
    if a >= 0 and (ok[a, 0] or ok[b, 1]):
        return score, a, b
    x, y = left.copy(), right.copy()
    for i in range(len(x)):
        if not ok[i, 0]:
            x[i] = -np.inf
        if not ok[i, 1]:
            y[i] = -np.inf
    first = _choose(x, right, mode)
    second = _choose(left, y, mode)
    if (second[0] > first[0]+1.e-12 or
            (second[0] >= first[0]-1.e-12 and second[1] == second[2] and first[1] != first[2])):
        return second
    return first


@njit(cache=True)
def _second(x, sizes, cols, rows, ids, width, g, h, ridge, first, excluded, mode):
    # The least significant bit of the current address is the new axis.
    total = np.zeros((width, 2))
    for i in range(len(rows)):
        total[ids[i], 0] += g[i]
        total[ids[i], 1] += h[i]
    hist = np.empty((int(sizes.max()), width, 2))
    run = np.empty((width, 2))
    best, col, a, b = -np.inf, -1, -1, -1
    common, excess = -np.inf, 0.
    for j in cols:
        n = sizes[j]-1
        if n < 1:
            continue
        hist[:n+1] = 0.
        run[:] = 0.
        for i in range(len(rows)):
            v, c = x[j, rows[i]], ids[i]
            hist[v, c, 0] += g[i]
            hist[v, c, 1] += h[i]
        left, right = np.zeros(n), np.zeros(n)
        ok = np.zeros((n, 2), np.bool_)
        found = False
        for u in range(n):
            for c in range(width):
                run[c, 0] += hist[u, c, 0]
                run[c, 1] += hist[u, c, 1]
                d, m = run[c, 0], run[c, 1]
                e, w = total[c, 0]-d, max(0., total[c, 1]-m)
                slot = d*d/(ridge+m)+e*e/(ridge+w)
                if c & 1:
                    right[u] += slot
                else:
                    left[u] += slot
                if min(m, w) > 1.e-10:
                    ok[u, c & 1] = True
                    found = True
            if ok[u, 0] or ok[u, 1]:
                common = max(common, left[u]+right[u])
        if not found:
            continue
        rule = 0 if j == first or j == excluded else mode
        score, p, q = _valid(left, right, ok, rule)
        if (score > best+1.e-12 or
                (score >= best-1.e-12 and a != b and p == q)):
            best, col, a, b = score, j, p, q
            excess = left[p]+right[q]-score
    return col, a, b, max(0., best-common) if col >= 0 else 0., max(0., excess)


@njit(cache=True)
def grow(x, sizes, cols, rows, g, h, ridge, mode):
    """Return fields, lower-side cuts, upper-side cuts and six diagnostics."""
    stats = np.zeros(6)
    if mode == 0:
        fields, cuts, _ = ordinary(x, sizes, cols, rows, g, h, ridge, np.zeros((3, 8)), False)
        stats[0] = len(fields)//2
        return fields, cuts, cuts.copy(), stats
    ids = np.zeros(len(rows), np.int64)
    fields, cuts, other = np.empty(6, np.int64), np.empty(6, np.int64), np.empty(6, np.int64)
    depth, excluded = 0, -1
    for block in range(3):
        width = 1 << depth
        _, j, u = _axis(x, sizes, cols, rows, ids, width, g, h, ridge)
        if j < 0:
            break
        ids = _append(x, rows, ids, j, u)
        fields[depth], cuts[depth], other[depth] = j, u, u
        depth += 1
        k, a, b, gain, charge = _second(x, sizes, cols, rows, ids, 2*width, g, h, ridge,
                                        j, excluded if block == 1 else -1, mode)
        if k < 0:
            break
        fields[depth], cuts[depth], other[depth] = k, a, b
        depth += 1
        stats[0] += 1.
        if a != b:
            # At most three grid boundaries per field in the first two pairs.
            if block == 0:
                excluded = k
            stats[1] += 1.
            stats[2] += abs(a-b)
            stats[3] += gain
            stats[4] += charge
            stats[5] += block == 0
        for i in range(len(rows)):
            t = b if ids[i] & 1 else a
            ids[i] = 2*ids[i]+(1 if x[k, rows[i]] > t else 0)
    return fields[:depth].copy(), cuts[:depth].copy(), other[:depth].copy(), stats


@njit(cache=True)
def accumulate(x, fields, cuts, other, g, h):
    """Evaluate the same paired rules on the complete training grid."""
    ids = np.zeros(x.shape[1], np.int64)
    for t in range(len(fields)):
        for i in range(len(ids)):
            u = other[t] if ids[i] & 1 else cuts[t]
            ids[i] = 2*ids[i]+(1 if x[fields[t], i] > u else 0)
    grad, mass = np.zeros(1 << len(fields)), np.zeros(1 << len(fields))
    for i, c in enumerate(ids):
        grad[c] += g[i]
        mass[c] += h[i]
    return ids, grad, mass

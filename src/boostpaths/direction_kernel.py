"""Small, exact leaf-space solver and randomized pilots for direction boosting.

No target outside the current training matrix is passed to these routines.
The accelerated and reference paths use the same float64 arithmetic.
"""
import numpy as np

try:
    from numba import njit
except ImportError:  # small examples also run in the basic boostpaths environment
    def njit(**options):
        return lambda f: f


@njit(cache=True)
def _solve(grad, curvature, sums, size, beta, strength, chol, values):
    """Cholesky of diag(H+beta) + strength * (Z'B)(Z'B)' for <=4 leaves."""
    score = 0.
    if strength == 0. or sums.shape[1] == 0:
        for i in range(size):
            values[i] = -grad[i] / (curvature[i] + beta)
            score -= grad[i] * values[i]
        return .5 * score
    for i in range(size):
        v = -grad[i]
        for j in range(i+1):
            entry = 0.
            for k in range(sums.shape[1]):
                entry += sums[i, k] * sums[j, k]
            entry *= strength
            if i == j:
                entry += curvature[i] + beta
            for k in range(j):
                entry -= chol[i, k] * chol[j, k]
            if j < i:
                chol[i, j] = entry / chol[j, j]
                v -= chol[i, j] * values[j]
            else:
                if entry <= 0.:
                    raise ValueError("Nonpositive pivot in direction solver")
                chol[i, j] = np.sqrt(entry)
        values[i] = v / chol[i, i]
        score += values[i]*values[i]
    for i in range(size-1, -1, -1):
        for j in range(i+1, size):
            values[i] -= chol[j, i] * values[j]
        values[i] /= chol[i, i]
    return .5 * score


@njit(cache=True)
def grow(x, order, g, h, factor, beta, strength, min_leaf, depth):
    """Best-first exhaustive search. Siblings are rescored after every split."""
    n, p = x.shape
    rank = factor.shape[1] if strength > 0 else 0
    member = np.zeros(n, np.int32)
    depths = np.zeros(4, np.int32)
    count = np.empty(4, np.int32)
    grad = np.empty(4)
    curv = np.empty(4)
    sums = np.empty((4, rank))
    partial = np.empty(rank)
    chol = np.empty((4, 4))
    weights = np.empty(4)
    work = np.empty(4)
    cuts = np.empty((3, 3))
    size = 1
    while True:
        count.fill(0)
        grad.fill(0.)
        curv.fill(0.)
        sums.fill(0.)
        for i in range(n):
            l = member[i]
            count[l] += 1
            grad[l] += g[i]
            curv[l] += h[i]
            for k in range(rank):
                sums[l, k] += factor[i, k]
        score = _solve(grad, curv, sums, size, beta, strength, chol, weights)
        if size == 2**depth:
            break
        best = score
        leaf, col, cut = -1, -1, 0.
        for node in range(size):
            if depths[node] >= depth or count[node] < 2*min_leaf:
                continue
            total_g, total_h = grad[node], curv[node]
            parent = sums[node].copy()
            for j in range(p):
                partial.fill(0.)
                left, gl, hl, prev = 0, 0., 0., 0.
                for idx in order[j]:
                    if member[idx] != node:
                        continue
                    curr = x[idx, j]
                    if left >= min_leaf and prev < curr:
                        grad[node], grad[size] = gl, total_g-gl
                        curv[node], curv[size] = hl, total_h-hl
                        for k in range(rank):
                            sums[node, k] = partial[k]
                            sums[size, k] = parent[k]-partial[k]
                        value = _solve(grad, curv, sums, size+1, beta, strength, chol, work)
                        if value > score+1.e-12 and value >= best-1.e-12:
                            threshold = .5*prev + .5*curr
                            if threshold >= curr or threshold < prev:
                                threshold = prev
                            if (value > best+1.e-12 or leaf < 0
                                    or (j, threshold, node) < (col, cut, leaf)):
                                best, leaf, col, cut = value, node, j, threshold
                    left += 1
                    if left > count[node]-min_leaf:
                        break
                    gl += g[idx]
                    hl += h[idx]
                    for k in range(rank):
                        partial[k] += factor[idx, k]
                    prev = curr
            grad[node], curv[node] = total_g, total_h
            for k in range(rank):
                sums[node, k] = parent[k]
        if leaf < 0:
            break
        cuts[size-1, 0] = leaf
        cuts[size-1, 1] = col
        cuts[size-1, 2] = cut
        for i in range(n):
            if member[i] == leaf and x[i, col] > cut:
                member[i] = size
        depths[leaf] += 1
        depths[size] = depths[leaf]
        size += 1
    return cuts[:size-1].copy(), weights[:size].copy(), score, member


@njit(cache=True)
def pilot(x, y, query, draws, regression):
    """Newton pilot with common random fractions indexed by tree, node and feature."""
    n, p = x.shape
    m = len(query)
    if regression:
        base = y.mean()
    else:
        pos = y.sum()
        base = np.log((pos+.5)/(n-pos+.5))
        if pos == 0 or pos == n:
            return np.full(m, base)
    z = np.full(n+m, base)
    ids = np.empty(n, np.int32)
    node = np.empty(n+m, np.int32)
    g, h = np.empty(n), np.empty(n)
    for t in range(len(draws)):
        node.fill(0)
        for i in range(n):
            if regression:
                g[i], h[i] = z[i]-y[i], 1.
            else:
                pr = 1./(1.+np.exp(-z[i]))
                g[i], h[i] = pr-y[i], pr*(1.-pr)
        for l in range(15):
            num, gt, ht = 0, 0., 0.
            for i in range(n):
                if node[i] == l:
                    ids[num] = i
                    num += 1
                    gt += g[i]
                    ht += h[i]
            if num == 0:
                continue
            best, col, cut = gt**2/(ht+3.), -1, 0.
            if l < 7 and num >= 12:
                for j in range(p):
                    lo = hi = x[ids[0], j]
                    for k in range(1, num):
                        val = x[ids[k], j]
                        lo, hi = min(lo, val), max(hi, val)
                    if lo == hi:
                        continue
                    u = draws[t, l, j]
                    threshold = (1.-u)*lo + u*hi
                    count, gl, hl = 0, 0., 0.
                    for k in range(num):
                        i = ids[k]
                        if x[i, j] <= threshold:
                            gl += g[i]
                            hl += h[i]
                            count += 1
                    if min(count, num-count) >= 6:
                        candidate = gl**2/(hl+3.)+(gt-gl)**2/(ht-hl+3.)
                        if candidate > best+1.e-12:
                            best, col, cut = candidate, j, threshold
            if col < 0:
                value = -.07*gt/(ht+3.)
                for k in range(num):
                    z[ids[k]] += value
                for i in range(m):
                    if node[n+i] == l:
                        z[n+i] += value
            else:
                for k in range(num):
                    i = ids[k]
                    node[i] = 2*l+1+int(x[i, col] > cut)
                for i in range(m):
                    if node[n+i] == l:
                        node[n+i] = 2*l+1+int(query[i, col] > cut)
    return z[n:].copy()

"""Small-array numerical kernels for CompactBoost."""
from math import exp, tanh

import numpy as np

from .contrast_kernel import _WEIGHTS
from .direction_kernel import njit


@njit(cache=True)
def _leaves(bins, cols, ids, rows):
    leaf = np.zeros(len(rows), dtype=np.int64)
    for k in range(len(cols)):
        for i in range(len(rows)):
            if bins[cols[k], rows[i]] > ids[k]:
                leaf[i] |= 1 << k
    return leaf


@njit(cache=True)
def pool_depth(bins, cols, ids, a, r, h, b, rb, qb, l2, scale, cost):
    """Fit nested Newton prefixes, score on b, and collapse them to one table.

    The output has the original address bits. No change to prediction cost.
    """
    depth = len(cols)
    width = 1 << depth
    first = _leaves(bins, cols, ids, a)
    other = _leaves(bins, cols, ids, b)
    g, m = np.zeros(width), np.zeros(width)
    gv, mv = np.zeros(width), np.zeros(width)
    for i, leaf in enumerate(first):
        g[leaf] += r[i]
        m[leaf] += h[i]
    for i, leaf in enumerate(other):
        gv[leaf] += rb[i]
        mv[leaf] += qb[i]
    # Store tables in disjoint ranges [2^j, 2^(j+1)).
    tables = np.zeros(2 * width)
    scores = np.zeros(depth + 1)
    for j in range(depth, -1, -1):
        size = 1 << j
        score = 0.
        for cell in range(size):
            w = max(-4., min(4., g[cell] / (m[cell] + l2)))
            tables[size + cell] = w
            score += scale*w*(gv[cell] - 0.5*scale*w*mv[cell])
        scores[j] = score - cost*j
        for cell in range(size // 2):
            k = cell + size // 2
            g[cell] += g[k]
            m[cell] += m[k]
            gv[cell] += gv[k]
            mv[cell] += mv[k]
    weights = np.exp(scores - scores.max())
    weights /= weights.sum()
    # Each leaf inherits the weighted prefix sum of its unique ancestors.
    tables[1] *= weights[0]
    for j in range(1, depth+1):
        size = 1 << j
        for cell in range(size):
            idx = size + cell
            tables[idx] = tables[idx]*weights[j] + tables[(size//2) + cell % (size//2)]
    return tables[width:].copy(), weights, scores


@njit(cache=True)
def smooth_shap(out, z, z0, groups, columns, w, v, spectral, amplitude):
    """Exact grouped Shapley values of a low-dimensional nonlinear projection."""
    k = len(columns)
    players = np.empty(k, dtype=np.int64)
    pos = np.empty(k, dtype=np.int64)
    size = 0
    for j in range(k):
        group = groups[columns[j]]
        at = 0
        while at < size and players[at] != group:
            at += 1
        if at == size:
            players[at] = group
            size += 1
        pos[j] = at
    values = np.empty(1 << size)
    sizes = np.zeros(1 << size, dtype=np.int64)
    for mask in range(1, 1 << size):
        sizes[mask] = sizes[mask >> 1] + (mask & 1)
    for row in range(len(z)):
        for mask in range(1 << size):
            left, right = 0., 0.
            for j in range(k):
                col = columns[j]
                u = z[row, col] if mask & (1 << pos[j]) else z0[col]
                left += u*w[j]
                if spectral:
                    right += u*v[j]
            values[mask] = amplitude*tanh(left*left-right*right if spectral else left)
        for mask in range((1 << size)-1):
            for j in range(size):
                if not (mask & (1 << j)):
                    out[row, players[j]] += _WEIGHTS[size, sizes[mask]] * (
                        values[mask | (1 << j)] - values[mask])


@njit(cache=True)
def forward(gram, score, width):
    """Forward ridge selection using Schur complements of the augmented Gram."""
    k = len(score)
    chosen = np.empty(width, dtype=np.int64)
    used = np.zeros(k, dtype=np.bool_)
    a, b = gram.copy(), score.copy()
    for j in range(width):
        best, col = -1., -1
        for i in range(k):
            if not used[i]:
                gain = b[i]**2 / max(1e-14, a[i, i])
                if gain > best:
                    best, col = gain, i
        used[col] = True
        chosen[j] = col
        for u in range(k):
            if not used[u]:
                mult = a[u, col] / a[col, col]
                b[u] -= mult*b[col]
                for i in range(k):
                    if not used[i]:
                        a[u, i] -= mult*a[col, i]
    return chosen

@njit(cache=True)
def refit_leaves(bins, cols, ids, a, r, h, b, rb, hb, l2, extra):
    """Reuse additional rows for terminal leaf estimates at fixed tree structure."""
    g = np.zeros(1 << len(cols))
    m = np.full(len(g), l2*(1. + extra*len(b)/len(a)))
    for i, leaf in enumerate(_leaves(bins, cols, ids, a)):
        g[leaf] += r[i]
        m[leaf] += h[i]
    for i, leaf in enumerate(_leaves(bins, cols, ids, b)):
        g[leaf] += extra*rb[i]
        m[leaf] += extra*hb[i]
    return np.clip(g/m, -4., 4.)

@njit(cache=True)
def move_cuts(bins, limits, rows, columns, initial, residual, hessian, l2, cycles):
    """Cyclic gain maximization for a single proposed group on construction rows."""
    mass, total = hessian.sum(), residual.sum()
    cuts = initial.copy()
    n = len(rows)
    g = np.zeros(257)
    h = np.zeros(257)
    count = np.zeros(257, dtype=np.int64)
    sign = np.ones(n)
    for j in range(len(columns)):
        for i in range(n):
            if bins[columns[j], rows[i]] <= cuts[j]:
                sign[i] = -sign[i]
    best_g = sign @ residual
    best_h = sign @ hessian
    baseline = (best_g - best_h*total/mass)**2 / (max(0., mass-best_h**2/mass) + l2)
    best = baseline
    for _ in range(cycles):
        before = best
        for j in range(len(columns)):
            col = columns[j]
            past = cuts[j]
            g[:] = 0.
            h[:] = 0.
            count[:] = 0
            sg, sh = 0., 0.
            for i in range(n):
                b = bins[col, rows[i]]
                other = -sign[i] if b <= past else sign[i]
                g[b] += other*residual[i]
                h[b] += other*hessian[i]
                count[b] += 1
                sg += other*residual[i]
                sh += other*hessian[i]
            left = 0
            for b in range(limits[col]):
                left += count[b]
                sg -= 2*g[b]
                sh -= 2*h[b]
                if count[b] == 0 or min(left, n-left) < .1*n:
                    continue
                value = (sg-sh*total/mass)**2 / (max(0., mass-sh**2/mass) + l2)
                if value > best + 1e-10:
                    best, cuts[j] = value, b
            if cuts[j] != past:
                for i in range(n):
                    b = bins[col, rows[i]]
                    if (b <= past) != (b <= cuts[j]):
                        sign[i] = -sign[i]
        if best == before:
            break
    return cuts, baseline, best

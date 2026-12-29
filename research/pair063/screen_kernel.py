"""063: exact joint threshold search and temporal screening on a fixed grid."""

import numpy as np
from numba import njit

FULL, TRIANGLE, SLAB, REFRESH = range(4)
MODES = ("full", "triangle", "slab", "refresh")
WINDOW = 16


def encode(x, query, bins=8):
    """Fixed right-closed empirical quantile bins; ties go to the earlier cut."""
    x = np.asarray(x, dtype=np.float64)
    query = np.asarray(query, dtype=np.float64)
    assert x.ndim == query.ndim == 2 and x.shape[1] == query.shape[1]
    assert len(x) and bins >= 2 and np.isfinite(x).all() and np.isfinite(query).all()
    train = np.empty(x.T.shape, np.int32)
    test = np.empty(query.T.shape, np.int32)
    counts = np.empty(x.shape[1], np.int32)
    wanted = np.arange(1, bins) * len(x) / bins
    for j, col in enumerate(x.T):
        values, freq = np.unique(col, return_counts=True)
        jumps = freq.cumsum()[:-1]
        cut = values[:0]
        if len(jumps):
            idx = np.unique(np.abs(jumps[:, None] - wanted[None, :]).argmin(axis=0))
            cut = values[idx]
        train[j] = np.searchsorted(cut, col, side="left")
        test[j] = np.searchsorted(cut, query[:, j], side="left")
        counts[j] = len(cut) + 1
    active = np.flatnonzero(counts > 1)
    pairs = np.asarray(
        [(a, b) for a in active for b in active if a < b], dtype=np.int32
    )
    return train, test, counts, pairs.reshape(-1, 2)


@njit(cache=True)
def constants(g0, h0, g, h, angular):
    """Old and new derivatives. The leaf penalty is one throughout this module."""
    a2, b2, s, c, d = 1.0, 0.0, 0.0, 0.0, 0.0
    share = 1.0 / len(g)
    for i in range(len(g)):
        q = h[i] + share
        a2 = max(a2, (h0[i] + share) / q)
        b2 += (g[i] - g0[i]) ** 2 / q
        if angular:
            s += g0[i] ** 2 / q
            c += g0[i] * g[i] / q
            d += g[i] ** 2 / q
    residual = 0.0
    if angular and s > 0.0:
        coeff = c / s
        for i in range(len(g)):
            residual += (g[i] - coeff * g0[i]) ** 2 / (h[i] + share)
    return np.sqrt(a2), np.sqrt(b2), s, abs(c), np.sqrt(d), np.sqrt(residual)


@njit(cache=True)
def advance(old, coef, angular):
    a, b, s, c, norm, orth = coef
    r = a * old
    if not angular:
        return r + b
    if s == 0.0 or r * norm >= c:
        return min(r + b, norm)
    return min(r + b, r * c / s + orth * np.sqrt(max(0.0, 1.0 - r * r / s)))


@njit(cache=True)
def scan_pair(a, b, xt, nx, ny, g, h, gs, hs, total, curvature):
    """Accumulate a joint histogram, then scan its lower-left rectangle sums."""
    for u in range(nx):
        for v in range(ny):
            gs[u, v] = 0.0
            hs[u, v] = 0.0
    for i in range(len(g)):
        u, v = xt[a, i], xt[b, i]
        gs[u, v] += g[i]
        hs[u, v] += h[i]
    for u in range(nx):
        agg, weight = 0.0, 0.0
        for v in range(ny):
            agg += gs[u, v]
            weight += hs[u, v]
            gs[u, v] = agg
            hs[u, v] = weight
            if u > 0:
                gs[u, v] += gs[u - 1, v]
                hs[u, v] += hs[u - 1, v]
    best, x0, y0 = -1.0, -1, -1
    vals = (0.0, 0.0, 0.0, 0.0)
    for u in range(nx - 1):
        for v in range(ny - 1):
            g0, h0 = gs[u, v], hs[u, v]
            g1, h1 = gs[nx - 1, v] - g0, hs[nx - 1, v] - h0
            g2, h2 = gs[u, ny - 1] - g0, hs[u, ny - 1] - h0
            g3, h3 = total - g0 - g1 - g2, curvature - h0 - h1 - h2
            c0, c1, c2, c3 = (
                g0 / (h0 + 1.0),
                g1 / (h1 + 1.0),
                g2 / (h2 + 1.0),
                g3 / (h3 + 1.0),
            )
            value = c0 * g0 + c1 * g1 + c2 * g2 + c3 * g3
            if value > best:
                best, x0, y0 = value, u, v
                vals = (-c0, -c1, -c2, -c3)
    return best, x0, y0, vals


@njit(cache=True)
def scan_short(xt, counts, g, h, gs, hs, total, curvature):
    """Root then stumps, in canonical order."""
    best = total**2 / (curvature + 1.0)
    vals = (-total / (curvature + 1.0), 0.0, 0.0, 0.0)
    a, x0 = -1, -1
    for j in range(len(counts)):
        width = counts[j]
        if width < 2:
            continue
        for u in range(width):
            gs[u, 0], hs[u, 0] = 0.0, 0.0
        for i in range(len(g)):
            u = xt[j, i]
            gs[u, 0] += g[i]
            hs[u, 0] += h[i]
        left, weight = 0.0, 0.0
        for u in range(width - 1):
            left += gs[u, 0]
            weight += hs[u, 0]
            right = total - left
            c0 = left / (weight + 1.0)
            c1 = right / (curvature - weight + 1.0)
            score = c0 * left + c1 * right
            if score > best:
                best, a, x0 = score, j, u
                vals = (-c0, -c1, 0.0, 0.0)
    return best, a, x0, vals


@njit(cache=True)
def add(z, xt, rule, vals):
    a, b, x0, y0 = rule
    for i in range(len(z)):
        k = 0
        if a >= 0:
            k = int(xt[a, i] > x0)
        if b >= 0:
            k += 2 * int(xt[b, i] > y0)
        z[i] += 0.04 * vals[k]


@njit(cache=True)
def path(xt, initial, rules, leaves):
    z = np.full(xt.shape[1], initial)
    states = np.empty((len(rules), len(z)))
    for t in range(len(rules)):
        add(z, xt, rules[t], leaves[t])
        states[t] = z
    return states


@njit(cache=True)
def fit(xt, y, counts, pairs, mode, rounds=128, audit=False):
    """Return rules, leaf logits, scores and work per iteration. No fastmath."""
    initial = np.log((y.sum() + 0.5) / (len(y) - y.sum() + 0.5))
    z = np.full(len(y), initial)
    rules = np.empty((rounds, 4), np.int32)
    leaves = np.empty((rounds, 4))
    scores = np.empty(rounds)
    work = np.zeros((rounds, 4), np.int64)
    width = counts.max()
    gs = np.empty((width, width))
    hs = np.empty((width, width))
    ring = WINDOW + 1 if mode == REFRESH else 2
    grad = np.empty((ring, len(y)))
    hess = np.empty((ring, len(y)))
    cache = np.zeros(len(pairs))
    last = np.full(len(pairs), -1, dtype=np.int64)
    bounds = np.zeros((ring, 6))
    have = np.zeros(ring, np.bool_)
    previous = -1
    maximum_violation = 0.0
    minimum_skip = np.inf
    guard = 1.0e-10 * (1.0 + np.sqrt(len(y)))
    for t in range(rounds):
        here = t % ring
        g, h = grad[here], hess[here]
        total, curvature = 0.0, 0.0
        for i in range(len(y)):
            prob = 1.0 / (1.0 + np.exp(-z[i]))
            g[i] = prob - y[i]
            h[i] = prob * (1.0 - prob)
            total += g[i]
            curvature += h[i]
        best, a, x0, vals = scan_short(xt, counts, g, h, gs, hs, total, curvature)
        b, y0, chosen = -1, -1, -1
        hint = previous if mode != FULL else -1
        have.fill(False)
        for k in range(-1 if hint >= 0 else 0, len(pairs)):
            if k == hint:
                continue
            j = hint if k == -1 else k
            can_bound = mode != FULL and t > 0 and k != -1
            upper = np.inf
            if can_bound:
                age = t - last[j] if mode == REFRESH else 1
                if age < ring:
                    if not have[age]:
                        ref = (t - age) % ring
                        bounds[age] = constants(
                            grad[ref], hess[ref], g, h, mode != TRIANGLE
                        )
                        have[age] = True
                        work[t, 1] += 1
                    upper = advance(cache[j], bounds[age], mode != TRIANGLE)
                else:
                    work[t, 2] += 1
            skip = upper + guard < np.sqrt(best)
            if skip:
                if mode != REFRESH:
                    cache[j] = upper
                if not audit:
                    continue
            u, v = pairs[j]
            score, c, d, w = scan_pair(
                u, v, xt, counts[u], counts[v], g, h, gs, hs, total, curvature
            )
            if audit and upper < np.inf:
                work[t, 3] += 1
                maximum_violation = max(maximum_violation, np.sqrt(score) - upper)
                if skip:
                    minimum_skip = min(minimum_skip, np.sqrt(best) - np.sqrt(score))
                    assert score < best
            if skip:
                continue
            work[t, 0] += 1
            if mode != FULL:
                cache[j] = np.sqrt(score)
                last[j] = t
            if score > best or (score == best and j < chosen):
                best, chosen, a, b, x0, y0, vals = score, j, u, v, c, d, w
        rules[t, 0], rules[t, 1], rules[t, 2], rules[t, 3] = a, b, x0, y0
        leaves[t] = vals
        scores[t] = best
        previous = chosen
        add(z, xt, rules[t], leaves[t])
    return initial, rules, leaves, scores, z, work, maximum_violation, minimum_skip

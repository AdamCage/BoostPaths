"""063. Joint binned search, regularized leaf projections and path evaluation."""

import numpy as np

from .direction_kernel import njit
from .symmetric_kernel import _loss


@njit(cache=True)
def components(gradient, curvature):
    """Project the Newton vector onto additive + orthogonal subspaces."""
    inv = 1.0 / (curvature + 1.0)
    w = -gradient * inv
    s = np.array([1.0, -1.0, -1.0, 1.0])
    interaction = s * inv * ((w * s).sum() / inv.sum())
    return w - interaction, interaction


@njit(cache=True, inline="always")
def score(g, h):
    return g * g / (h + 1.0)


@njit(cache=True)
def search(x, bins, g, h, edges, last_a, last_b, extra, remember, greedy):
    """A summed-area table gives the four quadrant sums at each pair of cuts."""
    p, n = x.shape
    total_g, total_h = g.sum(), h.sum()
    best = score(total_g, total_h)
    a, b, u, v = -1, -1, 0, 0
    size = bins.max()
    mg = np.zeros((p, size))
    mh = np.zeros((p, size))
    checked = 0
    for j in range(p):
        for i in range(n):
            key = x[j, i]
            mg[j, key] += g[i]
            mh[j, key] += h[i]
        for k in range(bins[j] - 1):
            if k:
                mg[j, k] += mg[j, k - 1]
                mh[j, k] += mh[j, k - 1]
            left, lh = mg[j, k], mh[j, k]
            gain = score(left, lh) + score(total_g - left, total_h - lh)
            checked += 1
            if gain > best + 1.0e-12:
                best, a, u = gain, j, k
    root, cut = a, u
    gg = np.empty((size, size))
    hh = np.empty((size, size))
    replay = remember and last_b >= 0
    used = 0
    for j in range(p if greedy else len(edges) + 1):
        if greedy:
            if root < 0:
                break
            if j == root:
                continue
            c, d = root, j
        elif j < len(edges):
            c, d = edges[j, 0], edges[j, 1]
            if c == last_a and d == last_b:
                replay = False
        elif replay:
            c, d = last_a, last_b
        elif extra[0] >= 0:
            c, d = extra[0], extra[1]
        else:
            break
        used += 1
        gg.fill(0.0)
        hh.fill(0.0)
        for i in range(n):
            k, l = x[c, i], x[d, i]
            gg[k, l] += g[i]
            hh[k, l] += h[i]
        for k in range(cut + 1 if greedy else bins[c] - 1):
            row_g, row_h = 0.0, 0.0
            for l in range(bins[d] - 1):
                row_g += gg[k, l]
                row_h += hh[k, l]
                g0 = row_g + (gg[k - 1, l] if k else 0.0)
                h0 = row_h + (hh[k - 1, l] if k else 0.0)
                gg[k, l], hh[k, l] = g0, h0
                if greedy and k != cut:
                    continue
                g1, h1 = mg[d, l] - g0, mh[d, l] - h0
                g2, h2 = mg[c, k] - g0, mh[c, k] - h0
                gain = (
                    score(g0, h0)
                    + score(g1, h1)
                    + score(g2, h2)
                    + score(total_g - mg[c, k] - g1, total_h - mh[c, k] - h1)
                )
                checked += 1
                if gain > best + 1.0e-12:
                    best, a, b, u, v = gain, c, d, k, l
    return a, b, u, v, best, checked, used


@njit(cache=True)
def guard_score(ids, y):
    """Squared standardized contrast on original labels, zero for empty cells."""
    counts = np.zeros(4)
    sums = np.zeros(4)
    for i in range(len(y)):
        counts[ids[i]] += 1
        sums[ids[i]] += y[i]
    if counts.min() == 0:
        return 0.0
    means = sums / counts
    u = means[0] - means[1] - means[2] + means[3]
    return 4.0 * u * u / (1.0 / counts).sum()


@njit(cache=True)
def central_cuts(x, bins):
    p, n = x.shape
    result = np.zeros(p, np.int64)
    for j in range(p):
        counts = np.zeros(bins[j], np.int64)
        for i in range(n):
            counts[x[j, i]] += 1
        cumulative = 0
        previous = n + 1
        for k in range(bins[j] - 1):
            cumulative += counts[k]
            gap = abs(2 * cumulative - n)
            if gap < previous:
                previous = gap
                result[j] = k
    return result


@njit(cache=True)
def train(
    x,
    bins,
    y,
    edges,
    extra,
    remember,
    greedy,
    init,
    rate,
    selective=False,
    permissions=None,
    guarded=False,
    median=False,
):
    rounds = len(edges)
    n = len(y)
    z = np.full(n, init)
    splits = np.zeros((rounds, 4), np.int64)
    values = np.zeros((rounds, 2, 4))
    guarded = guarded or median
    selective = selective or guarded
    trace = np.zeros((rounds, 10 if selective else 7))
    dominant = False
    threshold = np.inf
    center = np.empty(0, np.int64)
    ref = np.empty(0, np.int64)
    if guarded:
        widths = bins - 1
        total = widths.sum()
        tests = (total * total - (widths * widths).sum()) // 2
        if median:
            p = len(bins)
            tests = p * (p - 1) // 2
            center = central_cuts(x, bins)
            ref = np.empty(n, np.int64)
        if tests:
            threshold = 2.0 * np.log(2.0 * tests / 0.05)
    last_a, last_b = -1, -1
    old = _loss(z, y)
    ids = np.empty(n, np.int64)
    for t in range(rounds):
        prob = 1.0 / (1.0 + np.exp(-z))
        g, h = prob - y, prob * (1.0 - prob)
        allow = remember
        if selective:
            allow = dominant if permissions is None else permissions[t]
            replay = allow and last_b >= 0
            if replay:
                for j in range(len(edges[t])):
                    if edges[t, j, 0] == last_a and edges[t, j, 1] == last_b:
                        replay = False
                        break
            trace[t, 8] = int(allow)
            trace[t, 9] = int(replay)
        a, b, u, v, gain, checks, used = search(
            x, bins, g, h, edges[t], last_a, last_b, extra[t], allow, greedy
        )
        splits[t, 0], splits[t, 1], splits[t, 2], splits[t, 3] = a, b, u, v
        grad = np.zeros(4)
        hess = np.zeros(4)
        for i in range(n):
            k = int(a >= 0 and x[a, i] > u) + 2 * int(b >= 0 and x[b, i] > v)
            ids[i] = k
            grad[k] += g[i]
            hess[k] += h[i]
        if b >= 0:
            main, pair = components(grad, hess)
        else:
            main, pair = -grad / (hess + 1.0), np.zeros(4)
        if guarded:
            keep = dominant and a == last_a and b == last_b
            if b >= 0 and median and not keep:
                for i in range(n):
                    ref[i] = int(x[a, i] > center[a]) + 2 * int(x[b, i] > center[b])
            dominant = b >= 0 and (
                keep or guard_score(ref if median else ids, y) >= threshold
            )
            trace[t, 7] = int(dominant)
        elif selective:
            d = hess + 1.0
            dominant = (d * pair * pair).sum() > (d * main * main).sum()
            trace[t, 7] = int(dominant)
        direction = (main + pair)[ids]
        eta = rate
        for back in range(41):
            trial = z + eta * direction
            loss = _loss(trial, y)
            if np.isfinite(loss) and loss <= old + 1.0e-14:
                break
            if back == 40:
                raise ValueError("Descent check failed")
            eta *= 0.5
        z, old = trial, loss
        values[t, 0], values[t, 1] = eta * main, eta * pair
        trace[t, 0] = gain
        trace[t, 1] = checks
        trace[t, 2] = used
        trace[t, 3] = eta
        trace[t, 4] = loss
        trace[t, 5] = int(b >= 0 and a == last_a and b == last_b)
        trace[t, 6] = np.sqrt(np.mean((eta * pair[ids]) ** 2))
        last_a, last_b = a, b
    return splits, values, trace


@njit(cache=True)
def predict(x, init, splits, values):
    """x contains bin indices, contiguous within each feature."""
    n = x.shape[1]
    result = np.zeros((n, 2))
    result[:, 0] = init
    for t in range(len(splits)):
        a, b, u, v = splits[t]
        for i in range(n):
            k = int(a >= 0 and x[a, i] > u) + 2 * int(b >= 0 and x[b, i] > v)
            result[i, 0] += values[t, 0, k]
            result[i, 1] += values[t, 1, k]
    return result

"""An all-grid gate, independent of the number of paths on one fixed training set."""

import numpy as np
from local65 import (
    adjacent,
    conditional,
    delay,
    marginal_scores,
    smooth_sign,
    threshold,
)

from boostpaths.direction_kernel import njit
from boostpaths.pair_kernel import _loss, components, search
from boostpaths.pairboost import PairPath, boundaries, encode, schedule


@njit(cache=True)
def mgf_bound(t, r, axis, bins):
    """Bound log E exp(t*Z), allowing a different Bernoulli mean in each bin."""
    first = np.zeros(bins)
    second = np.zeros(bins)
    logcosh = 0.0
    for j in range(len(r)):
        x = t * r[j]
        v = np.tanh(x)
        logcosh += np.log(np.cosh(x))
        first[axis[j]] += v
        second[axis[j]] += v * v
    for j in range(bins):
        if second[j] > 0:
            s = abs(first[j])
            q = second[j]
            # sup_{|mu|<=1} (mu s - mu^2 q/4)
            logcosh += s * s / q if 2 * s <= q else s - q / 4
    return logcosh


@njit(cache=True)
def margin(f, y, axis, bins, cost, refined):
    sums = np.zeros(bins)
    counts = np.zeros(bins)
    for i in range(len(y)):
        sums[axis[i]] += f[i]
        counts[axis[i]] += 1.0
    r = np.empty(len(y))
    for j in range(len(y)):
        r[j] = f[j] - sums[axis[j]] / counts[axis[j]]
    norm = np.sqrt((r * r).sum())
    if norm < 1e-10:
        return -1e9
    r /= norm
    score = abs((r * (2 * y - 1)).sum())
    t0 = np.sqrt(2 * cost)
    cut = t0
    if refined and score <= cut:
        for c in (1.0, 1.3, 1.7):
            t = c * t0
            cut = min(cut, (cost + mgf_bound(t, r, axis, bins)) / t)
    return score - cut


@njit(cache=True)
def certified(x, bins, y, a, b, u, v, refined):
    p = len(bins)
    w = bins - 1
    count = (w.sum() ** 2 - (w * w).sum()) / 2.0
    mid = u == (bins[a] - 2) // 2 and v == (bins[b] - 2) // 2
    weight = 0.5 / count + (1.0 / (p * (p - 1)) if mid else 0.0)
    cost = np.log(2.0 / (0.05 * weight))
    f = np.empty(len(y))
    for i in range(len(y)):
        f[i] = smooth_sign(bins[a], u, x[a, i]) * smooth_sign(bins[b], v, x[b, i])
    if margin(f, y, x[a], bins[a], cost, refined) <= 1e-10:
        return False
    return margin(f, y, x[b], bins[b], cost, refined) > 1e-10


@njit(cache=True)
def train_bound(x, bins, y, edges, extra, init, rate, margins, refined):
    """Train one Joint path with an adaptive decision only for the spare edge."""
    p, n = x.shape
    rounds = len(edges)
    graph = adjacent(edges, p)
    cycle = (p + 1) // 2
    cuts = bins.sum() - p
    z = np.full(n, init)
    splits = np.zeros((rounds, 4), np.int64)
    values = np.zeros((rounds, 2, 4))
    trace = np.zeros((rounds, 10))
    last_a, last_b = -1, -1
    old = _loss(z, y)
    ids = np.empty(n, np.int64)
    allow = False
    for t in range(rounds):
        prob = 1.0 / (1.0 + np.exp(-z))
        g, h = prob - y, prob * (1.0 - prob)
        replay = (
            allow
            and last_b >= 0
            and graph[t, last_a, 0] != last_b
            and graph[t, last_a, 1] != last_b
        )
        trace[t, 8] = int(allow)
        trace[t, 9] = int(replay)
        a, b, u, v, gain, checks, used = search(
            x, bins, g, h, edges[t], last_a, last_b, extra[t], allow, False
        )
        splits[t, 0], splits[t, 1], splits[t, 2], splits[t, 3] = a, b, u, v
        same = b >= 0 and a == last_a and b == last_b
        if b < 0:
            allow = False
        elif not (same and replay):
            wait = delay(graph, t, a, b)
            base = 2.0 * np.log(2.0 * cuts * cycle / wait)
            allow = conditional(x, bins, y, a, b, u, v) > threshold(margins, a, b, base)
            if allow:
                allow = certified(x, bins, y, a, b, u, v, refined)
        trace[t, 7] = int(allow)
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
        direction = (main + pair)[ids]
        eta = rate
        for back in range(41):
            trial = z + eta * direction
            loss = _loss(trial, y)
            if np.isfinite(loss) and loss <= old + 1e-14:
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
        trace[t, 5] = int(same)
        trace[t, 6] = np.sqrt(np.mean((eta * pair[ids]) ** 2))
        last_a, last_b = a, b
    return splits, values, trace


def guarded(x, y, seed, members=2, *, rounds=128, bins=8, rate=0.04, refined=True):
    """Use a family-wise acceptance threshold on each new permission."""
    active, cuts = boundaries(x, bins)
    data = encode(x, active, cuts)
    y = np.ascontiguousarray(y, dtype=np.float64)
    widths = np.array([len(t) + 1 for t in cuts], dtype=np.int64)
    init = float(np.log((y.sum() + 0.5) / (len(y) - y.sum() + 0.5)))
    margins = marginal_scores(data, widths, y)
    out = []
    for m in range(members):
        edges, spare = schedule(len(active), rounds, [seed, 63071, m])
        fit = train_bound(data, widths, y, edges, spare, init, rate, margins, refined)
        out.append(PairPath(active, cuts, init, *fit))
    return out

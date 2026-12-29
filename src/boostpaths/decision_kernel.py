"""Conditional interaction diagnostics for one-slot replay, including planned reuse."""

import numpy as np

from .direction_kernel import njit
from .pair_kernel import _loss, components, search, train
from .pairboost import PairPath, boundaries, encode, schedule


@njit(cache=True)
def marginal_scores(x, bins, y):
    """Largest squared standardized difference in class means on each axis."""
    p, n = x.shape
    total = y.sum()
    result = np.zeros(p)
    for j in range(p):
        counts = np.zeros(bins[j])
        positives = np.zeros(bins[j])
        for i in range(n):
            pos = x[j, i]
            counts[pos] += 1
            positives[pos] += y[i]
        left, success = 0.0, 0.0
        for k in range(bins[j] - 1):
            left += counts[k]
            success += positives[k]
            if 0 < left < n:
                diff = success / left - (total - success) / (n - left)
                result[j] = max(result[j], 4 * diff**2 * left * (n - left) / n)
    return result


@njit(cache=True)
def smooth_sign(bins, cut, value):
    """Average three valid threshold signs, double weight at the selected cut."""
    total = 2 if value > cut else -2
    norm = 2
    if cut > 0:
        total += 1 if value > cut - 1 else -1
        norm += 1
    if cut + 2 < bins:
        total += 1 if value > cut + 1 else -1
        norm += 1
    return total / norm


@njit(cache=True)
def residual_score(axis, bins, f, y):
    """Inner product after removing an arbitrary main effect constant in each bin."""
    sums = np.zeros(bins)
    counts = np.zeros(bins)
    for i in range(len(f)):
        sums[axis[i]] += f[i]
        counts[axis[i]] += 1
    for j in range(bins):
        if counts[j]:
            sums[j] /= counts[j]
    norm, effect = 0.0, 0.0
    for i in range(len(f)):
        r = f[i] - sums[axis[i]]
        norm += r * r
        effect += r * (2 * y[i] - 1)
    return effect / np.sqrt(norm) if norm > 1e-14 else 0.0


@njit(cache=True)
def conditional(x, bins, y, a, b, u, v):
    f = np.empty(len(y))
    for i in range(len(y)):
        f[i] = smooth_sign(bins[a], u, x[a, i]) * smooth_sign(bins[b], v, x[b, i])
    g = residual_score(x[a], bins[a], f, y)
    h = residual_score(x[b], bins[b], f, y)
    return min(g * g, h * h) if g * h > 0 else 0.0


@njit(cache=True)
def adjacent(edges, p):
    """Store at most two neighbors per vertex and time. No all-pairs table."""
    out = np.full((len(edges), p, 2), -1, np.int64)
    for t in range(len(edges)):
        for k in range(len(edges[t])):
            a, b = edges[t, k, 0], edges[t, k, 1]
            out[t, a, int(out[t, a, 0] >= 0)] = b
            out[t, b, int(out[t, b, 0] >= 0)] = a
    return out


@njit(cache=True)
def delay(graph, t, a, b):
    cycle = (graph.shape[1] + 1) // 2
    for j in range(t + 1, min(t + cycle, len(graph))):
        if graph[j, a, 0] == b or graph[j, a, 1] == b:
            return j - t
    return cycle


@njit(cache=True)
def threshold(margins, a, b, base):
    value = base
    for j in range(len(margins)):
        if j != a and j != b:
            value = max(value, margins[j])
    return value


@njit(cache=True)
def train_local(x, bins, y, edges, extra, init, rate, margins, clock):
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
            wait = delay(graph, t, a, b) if clock else cycle
            base = 2.0 * np.log(2.0 * cuts * cycle / wait)
            allow = conditional(x, bins, y, a, b, u, v) > threshold(margins, a, b, base)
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


def paths_local(
    x, y, seed, members=2, *, rounds=128, bins=8, rate=0.04, clock=True, fixed=None
):
    """Conditional paths, or replay prescribed masks for matched controls."""
    active, cuts = boundaries(x, bins)
    data = encode(x, active, cuts)
    y = np.ascontiguousarray(y, dtype=np.float64)
    widths = np.array([len(t) + 1 for t in cuts], dtype=np.int64)
    init = float(np.log((y.sum() + 0.5) / (len(y) - y.sum() + 0.5)))
    if fixed is not None:
        fixed = np.asarray(fixed, dtype=np.bool_)
        if fixed.shape != (members, rounds):
            raise ValueError("Invalid replay mask shape")
    else:
        margins = marginal_scores(data, widths, y)
    out = []
    for m in range(members):
        edges, spare = schedule(len(active), rounds, [seed, 63071, m])
        if fixed is None:
            fit = train_local(data, widths, y, edges, spare, init, rate, margins, clock)
        else:
            fit = train(
                data, widths, y, edges, spare, True, False, init, rate, True, fixed[m]
            )
        out.append(PairPath(active, cuts, init, *fit))
    return out

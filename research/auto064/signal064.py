"""064. Decide the next replay from nearby label contrasts on the current fit."""

import numpy as np

from boostpaths.direction_kernel import njit
from boostpaths.pair_kernel import _loss, components, search
from boostpaths.pairboost import PairPath, boundaries, encode, schedule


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
def neighborhood(x, bins, y, a, b, u, v, radius):
    """Pool row weights, keeping dependence between overlapping cuts exact."""
    low = max(0, u - radius)
    bottom = max(0, v - radius)
    nx = min(bins[a] - 2, u + radius) - low + 2
    ny = min(bins[b] - 2, v + radius) - bottom + 2
    size = nx * ny
    # At most 4 x 4 local cells at radius one. All rows within a cell
    # receive the same contrast weight, including at a clipped boundary.
    counts = np.zeros(size)
    signed = np.zeros(size)
    for i in range(len(y)):
        j = min(nx - 1, max(0, int(x[a, i]) - low))
        k = min(ny - 1, max(0, int(x[b, i]) - bottom))
        counts[j + nx * k] += 1.0
        signed[j + nx * k] += 2.0 * y[i] - 1.0
    weights = np.zeros(size)
    leaf = np.empty(size, np.int64)
    freq = np.empty(4)
    for i in range(nx - 1):
        for j in range(ny - 1):
            freq.fill(0)
            for cell in range(size):
                group = int(cell % nx > i) + 2 * int(cell // nx > j)
                freq[group] += counts[cell]
                leaf[cell] = group
            if freq.min() == 0:
                continue
            precision = 1.0 / (1.0 / freq).sum()
            for cell in range(size):
                group = leaf[cell]
                sign = 1 if group == 0 or group == 3 else -1
                weights[cell] += sign * precision / freq[group]
    norm = (counts * weights * weights).sum()
    return (signed * weights).sum() ** 2 / norm if norm > 0 else 0.0


@njit(cache=True)
def train_signal(x, bins, y, edges, extra, init, rate, margin, radius):
    """A single path on the same grid, schedule and loss as PairBoost."""
    rounds = len(edges)
    n = len(y)
    z = np.full(n, init)
    splits = np.zeros((rounds, 4), np.int64)
    values = np.zeros((rounds, 2, 4))
    trace = np.zeros((rounds, 10))
    penalty = 2.0 * np.log(2.0 * len(bins))
    last_a, last_b = -1, -1
    old = _loss(z, y)
    ids = np.empty(n, np.int64)
    allow = False
    for t in range(rounds):
        prob = 1.0 / (1.0 + np.exp(-z))
        g, h = prob - y, prob * (1.0 - prob)
        trace[t, 8] = int(allow)
        if allow:
            trace[t, 9] = 1
            for j in range(len(edges[t])):
                if edges[t, j, 0] == last_a and edges[t, j, 1] == last_b:
                    trace[t, 9] = 0
                    break
        a, b, u, v, gain, checks, used = search(
            x, bins, g, h, edges[t], last_a, last_b, extra[t], allow, False
        )
        splits[t, 0], splits[t, 1], splits[t, 2], splits[t, 3] = a, b, u, v
        same = b >= 0 and a == last_a and b == last_b
        if b < 0:
            allow = False
        elif not (same and allow):
            score = neighborhood(x, bins, y, a, b, u, v, radius)
            allow = score > penalty + max(margin[a], margin[b])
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
        trace[t, 5] = int(same)
        trace[t, 6] = np.sqrt(np.mean((eta * pair[ids]) ** 2))
        last_a, last_b = a, b
    return splits, values, trace


def fit_paths(
    x, y, seed, rounds, bins, members, rate, radius, use_margin, protect=False
):
    """Common entry point for the planned ablations."""
    active, cuts = boundaries(x, bins)
    data = encode(x, active, cuts)
    y = np.ascontiguousarray(y, dtype=np.float64)
    widths = np.array([len(t) + 1 for t in cuts], dtype=np.int64)
    init = float(np.log((y.sum() + 0.5) / (len(y) - y.sum() + 0.5)))
    margin = marginal_scores(data, widths, y) if use_margin else np.zeros(len(active))
    if protect:
        # A common offset raises the threshold of every pair by the same excess.
        margin += max(0.0, margin.max() - 2.0 * np.log(2.0 * len(active)))
    out = []
    for m in range(members):
        edges, spare = schedule(len(active), rounds, [seed, 63071, m])
        fit = train_signal(data, widths, y, edges, spare, init, rate, margin, radius)
        out.append(PairPath(active, cuts, init, *fit))
    return out


def paths(x, y, seed, rounds=128, bins=8, members=3, rate=0.04):
    """Return one or more PairPath objects. No validation labels are needed."""
    return fit_paths(x, y, seed, rounds, bins, members, rate, 1, True)


def paths_global(x, y, seed, rounds=128, bins=8, members=3, rate=0.04):
    """Protect the entire path when a strong marginal effect is present."""
    return fit_paths(x, y, seed, rounds, bins, members, rate, 1, True, protect=True)

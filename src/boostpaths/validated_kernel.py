"""066. Validation evidence for individual interactions and sparse replay approval."""

from operator import index

import numpy as np
from scipy.special import expit

from .direction_kernel import njit
from .pair_kernel import _loss, components, search
from .pairboost import PairPath, boundaries, encode, schedule


def _proposals(pair):
    """Training-only ranking, with original column indices as the tie-break."""
    energy = {}
    for path in pair:
        columns = path.columns()
        for t in np.flatnonzero((columns[:, 1] >= 0) & (path.trace[:, 6] > 0)):
            a, b = columns[t]
            key = (int(min(a, b)), int(max(a, b)))
            energy[key] = energy.get(key, 0.0) + path.trace[t, 6] ** 2
    return sorted(energy, key=lambda key: (-energy[key], key))[:8]


@njit(cache=True)
def _interactions(data, ids, splits, values, n_pairs):
    """Return one path's pure interactions at the shortlisted pairs only."""
    result = np.zeros((n_pairs, data.shape[1]))
    for t in range(len(splits)):
        key = ids[t]
        if key < 0:
            continue
        a, b, u, v = splits[t]
        for i in range(data.shape[1]):
            k = int(data[a, i] > u) + 2 * int(data[b, i] > v)
            result[key, i] += values[t, 1, k]
    return result


def _contributions(path, x, keys):
    # Encode at most sixteen columns. Paths can have different active sets.
    where = {int(j): k for k, j in enumerate(path.active)}
    keep = sorted({where[j] for key in keys for j in key if j in where})
    if not keep:
        return np.zeros((len(keys), len(x)))
    cols = path.active[keep]
    data = encode(x, cols, [path.cuts[j] for j in keep])
    pos = {int(j): k for k, j in enumerate(cols)}
    columns = path.columns()
    ids = np.full(len(columns), -1, dtype=np.int64)
    splits = path.splits.copy()
    for k, (a, b) in enumerate(keys):
        if a not in pos or b not in pos:
            continue
        for first, second in ((a, b), (b, a)):
            take = (columns[:, 0] == first) & (columns[:, 1] == second)
            ids[take] = k
            splits[take, 0] = pos[first]
            splits[take, 1] = pos[second]
    return _interactions(data, ids, splits, path.values, len(keys))


def evidence(pair, x_val, y_val, reference_logits):
    """Score up to eight training proposals on one untouched validation block.

    The caller supplies logits from a reference fitted without this block.
    Keys are unordered pairs of original feature indices, presented in order.
    """
    x = np.asarray(x_val, dtype=float)
    y = np.asarray(y_val, dtype=float)
    ref = np.asarray(reference_logits, dtype=float)
    if x.ndim != 2 or y.shape != (len(x),) or ref.shape != y.shape:
        raise ValueError("Incompatible validation inputs")
    if not np.isfinite(ref).all() or not np.isin(y, [0, 1]).all():
        raise ValueError("Expected finite reference logits and binary outcomes")
    keys = _proposals(pair)
    if not keys:
        return {}
    d = sum(_contributions(path, x, keys) for path in pair) / len(pair)
    score = d @ (y - expit(ref))
    variance = 0.25 * np.sum(d * d, axis=1)
    return {
        key: (float(s), float(v))
        for key, s, v in zip(keys, score, variance, strict=True)
    }


def _codes(accepted, width):
    keys = set()
    for left, right in accepted:
        a, b = sorted((index(left), index(right)))
        if not 0 <= a < b < width:
            raise ValueError("Expected two distinct original feature indices")
        keys.add(a * width + b)
    return np.array(sorted(keys), dtype=np.int64)


@njit(cache=True)
def _train(x, bins, y, edges, extra, init, active, width, approved):
    """Joint path with an approval decision on each newly selected pair."""
    rounds = len(edges)
    n = len(y)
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
        replay = allow
        if replay:
            for j in range(len(edges[t])):
                if edges[t, j, 0] == last_a and edges[t, j, 1] == last_b:
                    replay = False
                    break
        trace[t, 8] = int(allow)
        trace[t, 9] = int(replay)
        a, b, u, v, gain, checks, used = search(
            x, bins, g, h, edges[t], last_a, last_b, extra[t], allow, False
        )
        splits[t, 0], splits[t, 1], splits[t, 2], splits[t, 3] = a, b, u, v
        allow = False
        if b >= 0:
            key = active[a] * width + active[b]
            pos = np.searchsorted(approved, key)
            allow = pos < len(approved) and approved[pos] == key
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
        eta = 0.04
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
        trace[t, 5] = int(b >= 0 and a == last_a and b == last_b)
        trace[t, 6] = np.sqrt(np.mean((eta * pair[ids]) ** 2))
        last_a, last_b = a, b
    return splits, values, trace


def paths_validated(x, y, seed, accepted, members=2):
    """Fit 128-tree paths, offering the spare slot to approved winners only."""
    active, cuts = boundaries(x, 8)
    data = encode(x, active, cuts)
    y = np.ascontiguousarray(y, dtype=np.float64)
    widths = np.array([len(t) + 1 for t in cuts], dtype=np.int64)
    init = float(np.log((y.sum() + 0.5) / (len(y) - y.sum() + 0.5)))
    approved = _codes(accepted, x.shape[1])
    out = []
    for m in range(members):
        edges, extra = schedule(len(active), 128, [seed, 63071, m])
        fit = _train(data, widths, y, edges, extra, init, active, x.shape[1], approved)
        out.append(PairPath(active, cuts, init, *fit))
    return out

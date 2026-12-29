"""063. Reference all-pairs depth-two search with incremental integer histograms.

Research kernel for the finite, binary inputs in reuse_plan.md. One CPU thread.
"""

from dataclasses import dataclass
from time import perf_counter

import numpy as np
from numba import njit

MODES = ("exact", "fixed", "fixed_delta", "fresh", "fresh_delta", "bound4", "bound12")


@dataclass
class Fit:
    init: float
    columns: np.ndarray
    cuts: np.ndarray
    leaves: np.ndarray
    elapsed: np.ndarray
    changed: np.ndarray
    exact_pairs: np.ndarray
    pairs: int
    scores: np.ndarray
    logits: np.ndarray
    cached_bytes: int

    def predict_path(self, x):
        x = np.asarray(x, dtype=float)
        if x.ndim != 2 or not np.isfinite(x).all():
            raise ValueError("Expected finite test matrix")
        ids = (x[:, self.columns[:, 0]] > self.cuts[:, 0]).astype(int)
        ids += 2 * (x[:, self.columns[:, 1]] > self.cuts[:, 1])
        return self.init + self.leaves[np.arange(len(self.leaves)), ids].cumsum(axis=1)


def prepare(x):
    """Fixed training-grid quantiles. Ties stay together, no empty intervals."""
    n, p = x.shape
    borders = np.zeros((p, 7))
    bins = np.zeros((p, n), np.uint8)
    lengths = np.zeros(p, np.int32)
    for j in range(p):
        col = x[:, j]
        distinct = np.unique(col)
        if len(distinct) <= 8:
            cuts = distinct[:-1]
        else:
            ranks = (np.arange(1, 8) * n + 7) // 8 - 1
            sampled = np.unique(np.partition(col, ranks)[ranks])
            cuts = sampled[sampled < distinct[-1]]
            if not len(cuts):
                cuts = distinct[-2:-1]
        k = len(cuts)
        lengths[j] = k
        borders[j, :k] = cuts
        bins[j] = np.searchsorted(cuts, col, side="left")
    active = np.flatnonzero(lengths)
    if len(active) < 2:
        raise ValueError("All-pairs search requires two nonconstant features")
    pairs = active[np.stack(np.triu_indices(len(active), 1), axis=1)]
    mask = encode(bins, pairs)
    return borders, pairs, lengths[pairs], mask


@njit(cache=True)
def encode(bins, pairs):
    mask = np.empty((len(pairs), bins.shape[1]), np.uint8)
    for k in range(len(pairs)):
        a, b = pairs[k]
        for i in range(bins.shape[1]):
            mask[k, i] = 8 * bins[a, i] + bins[b, i]
    return mask


@njit(cache=True)
def prefix(hist, width, height):
    """In-place cumulative sums of all channels. Stride is eight bins."""
    for r in range(width):
        for c in range(1, height):
            j = 8 * r + c
            for k in range(hist.shape[1]):
                hist[j, k] += hist[j - 1, k]
    for r in range(1, width):
        for c in range(height):
            j = 8 * r + c
            for k in range(hist.shape[1]):
                hist[j, k] += hist[j - 8, k]


@njit(cache=True)
def count_prefix(mask, lens):
    counts = np.zeros((len(mask), 64, 1), np.int32)
    for k in range(len(mask)):
        for cell in mask[k]:
            counts[k, cell, 0] += 1
        prefix(counts[k], lens[k, 0] + 1, lens[k, 1] + 1)
    return counts


@njit(cache=True, inline="always")
def rect(hist, j, u, v, w, channel):
    # Multiplication widens integer channels consistently for Numba tuple indexing.
    a = hist[j, channel] * 1
    b = hist[u, channel] - a
    c = hist[v, channel] - a
    return a, b, c, hist[w, channel] - a - b - c


@njit(cache=True)
def best_split(hist, nr, nc, sg, sh):
    """Summed-area table in counts or double precision, without pruning."""
    prefix(hist, nr + 1, nc + 1)
    best, row, col = -np.inf, -1, -1
    w = 8 * nr + nc
    for r in range(nr):
        for c in range(nc):
            j, u, v = 8 * r + c, 8 * nr + c, 8 * r + nc
            g = rect(hist, j, u, v, w, 0)
            h = rect(hist, j, u, v, w, 1)
            score = 0.0
            for l in range(4):
                t = g[l] * sg
                score += t * t / (1.0 + h[l] * sh)
            if score > best:
                best, row, col = score, r, c
    return best, row, col


@njit(cache=True)
def bounds(hist, count, nr, nc, sg, sh):
    """Enclose the maximum exact score of a whole pair of features."""
    prefix(hist, nr + 1, nc + 1)
    lower = upper = 0.0
    w = 8 * nr + nc
    for r in range(nr):
        for c in range(nc):
            j, u, v = 8 * r + c, 8 * nr + c, 8 * r + nc
            g = rect(hist, j, u, v, w, 0)
            h = rect(hist, j, u, v, w, 1)
            m = rect(count, j, u, v, w, 0)
            lo = hi = 0.0
            for l in range(4):
                a = max(0.0, abs(g[l]) - m[l]) * sg
                b = min(m[l], (abs(g[l]) + m[l]) * sg)
                lo += a * a / (1.0 + min(m[l] * 0.25, (h[l] + m[l]) * sh))
                hi += b * b / (1.0 + max(0.0, (h[l] - m[l]) * sh))
            lower = max(lower, lo)
            upper = max(upper, hi)
    return lower, upper


@njit(cache=True)
def derivatives(z, y, g, h):
    for i in range(len(z)):
        p = 1.0 / (1.0 + np.exp(-z[i]))
        g[i] = p - y[i]
        h[i] = p * (1.0 - p)


@njit(cache=True)
def exact(mask, lens, g, h, upper, lower):
    hist = np.empty((64, 2), np.float64)
    best, win, row, col, scanned = -np.inf, -1, -1, -1, 0
    for k in range(len(mask)):
        if len(upper) > 0 and upper[k] + 1.0e-8 * max(1.0, lower) < lower:
            continue
        scanned += 1
        hist.fill(0.0)
        for i in range(len(g)):
            cell = mask[k, i]
            hist[cell, 0] += g[i]
            hist[cell, 1] += h[i]
        score, r, c = best_split(hist, lens[k, 0], lens[k, 1], 1.0, 1.0)
        if score > best:
            best, win, row, col = score, k, r, c
    return best, win, row, col, scanned


@njit(cache=True)
def codes(g, h, y, q, offset, previous, idx, diff, delta):
    changed = 0
    for i in range(len(g)):
        # Recover probability using the same subtraction convention as g.
        a = (
            min(q, max(0, int(np.floor((g[i] + y[i]) * q + offset[i, 0]))))
            - int(y[i]) * q
        )
        b = min(q, max(0, int(np.floor(h[i] * (4 * q) + offset[i, 1]))))
        if a != previous[i, 0] or b != previous[i, 1]:
            if delta:
                idx[changed] = i
                diff[changed, 0] = a - previous[i, 0]
                diff[changed, 1] = b - previous[i, 1]
            changed += 1
        previous[i, 0] = a
        previous[i, 1] = b
    return changed


@njit(cache=True)
def accumulate(hist, mask, previous, idx, diff, changed, delta):
    for k in range(len(mask)):
        if delta:
            for j in range(changed):
                cell = mask[k, idx[j]]
                hist[k, cell, 0] += diff[j, 0]
                hist[k, cell, 1] += diff[j, 1]
        else:
            hist[k].fill(0)
            for i in range(len(previous)):
                cell = mask[k, i]
                hist[k, cell, 0] += previous[i, 0]
                hist[k, cell, 1] += previous[i, 1]


@njit(cache=True)
def quantized(hist, lens, counts, q, upper):
    sg = 1.0 / q
    sh = 0.25 / q
    best, win, row, col, lower = -np.inf, -1, -1, -1, 0.0
    temp = np.empty((64, 2), np.int32)
    for k in range(len(hist)):
        temp[:, :] = hist[k]
        if len(upper):
            lo, hi = bounds(temp, counts[k], lens[k, 0], lens[k, 1], sg, sh)
            upper[k] = hi
            lower = max(lower, lo)
        else:
            score, r, c = best_split(temp, lens[k, 0], lens[k, 1], sg, sh)
            if score > best:
                best, win, row, col = score, k, r, c
    return best, win, row, col, lower


@njit(cache=True)
def update(z, leaves, g, h, cells, row, col):
    # A full-precision leaf refit for every mode, even after integer search.
    den = np.ones(4)
    for i in range(len(z)):
        cell = cells[i]
        j = int(cell // 8 > row) + 2 * int(cell % 8 > col)
        leaves[j] -= g[i]
        den[j] += h[i]
    for j in range(4):
        leaves[j] *= 0.04 / den[j]
    for i in range(len(z)):
        cell = cells[i]
        z[i] += leaves[int(cell // 8 > row) + 2 * int(cell % 8 > col)]


def fit(x, y, mode="exact", *, seed=0, trees=128):
    """One trajectory. Training-only measurements include setup and every step."""
    start = perf_counter()
    x = np.ascontiguousarray(x, dtype=float)
    y = np.ascontiguousarray(y, dtype=float)
    if (
        mode not in MODES
        or x.ndim != 2
        or len(y) == 0
        or y.shape != (len(x),)
        or not np.isfinite(x).all()
        or not np.isin(y, [0.0, 1.0]).all()
        or trees < 1
    ):
        raise ValueError("Check training data, rounds and search mode")
    n = len(x)
    q = 4095 if mode == "bound12" else 15
    if n * q > np.iinfo(np.int32).max:
        raise ValueError("32-bit histogram capacity exceeded")
    borders, pairs, lens, mask = prepare(x)
    init = float(np.log((y.sum() + 0.5) / (n - y.sum() + 0.5)))
    z = np.full(n, init)
    g, h = np.empty(n), np.empty(n)
    elapsed = np.empty(trees)
    changed = np.zeros(trees, np.int64)
    scanned = np.zeros(trees, np.int64)
    cols = np.empty((trees, 2), np.int64)
    cuts = np.empty((trees, 2))
    leaves = np.zeros((trees, 4))
    scores = np.empty(trees)
    adaptive = mode.startswith("bound")
    fresh = mode.startswith("fresh")
    delta = adaptive or mode.endswith("_delta")
    upper = np.zeros(len(pairs) if adaptive else 0)
    cached = mask.nbytes
    if mode != "exact":
        rng = np.random.default_rng([630702, seed])
        offset = rng.random((n, 2))
        hist = np.zeros((len(pairs), 64, 2), np.int32)
        previous = np.zeros((n, 2), np.int32)
        idx = np.empty(n, np.int64)
        diff = np.empty_like(previous)
        counts = (
            count_prefix(mask, lens) if adaptive else np.empty((0, 64, 1), np.int32)
        )
        cached += hist.nbytes + counts.nbytes
    for t in range(trees):
        derivatives(z, y, g, h)
        lower = 0.0
        if mode != "exact":
            if fresh and t:
                rng.random(out=offset)
            changed[t] = codes(g, h, y, q, offset, previous, idx, diff, delta)
            accumulate(hist, mask, previous, idx, diff, changed[t], delta)
            score, k, r, c, lower = quantized(hist, lens, counts, q, upper)
        if mode == "exact" or adaptive:
            score, k, r, c, scanned[t] = exact(mask, lens, g, h, upper, lower)
        if k < 0:
            raise RuntimeError("All candidate pairs excluded")
        scores[t] = score
        a, b = pairs[k]
        cols[t] = a, b
        cuts[t] = borders[a, r], borders[b, c]
        update(z, leaves[t], g, h, mask[k], r, c)
        elapsed[t] = perf_counter() - start
    return Fit(
        init,
        cols,
        cuts,
        leaves,
        elapsed,
        changed,
        scanned,
        len(pairs),
        scores,
        z,
        cached,
    )

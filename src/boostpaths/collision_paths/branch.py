"""One fixed parity proposal competing with ordinary lattice thresholds."""

import numpy as np

from ..direction_kernel import njit
from ..lattice_paths.search import _append, _axis


@njit(cache=True)
def _score(ids, width, bits, g, h, ridge):
    hist = np.zeros((2 * width, 2))
    for i in range(len(ids)):
        c = 2 * ids[i] + bits[i]
        hist[c, 0] += g[i]
        hist[c, 1] += h[i]
    score = 0.
    feasible = False
    for c in range(0, 2 * width, 2):
        a, u = hist[c, 0], hist[c, 1]
        b, v = hist[c + 1, 0], hist[c + 1, 1]
        score += a * a / (ridge + u) + b * b / (ridge + v)
        if min(u, v) > 1.e-10:
            feasible = True
    return score if feasible else -1.


@njit(cache=True)
def grow(x, sizes, cols, rows, g, h, ridge, fields, cuts, fold):
    """Return up to six raw tests and the zero-based start of the winning block.

    The proposal uses global column indices. Its score always uses two outcomes.
    Only the partition for subsequent axis searches depends on fold.
    """
    k = len(fields)
    if k not in (0, 2, 3, 4) or len(cuts) != k:
        raise ValueError("Expected zero, two, three or four fixed thresholds")
    if len(g) != len(rows) or len(h) != len(rows):
        raise ValueError("Gradients and masses must follow proposal rows")
    bits = np.zeros(len(rows), np.uint8)
    for t in range(k):
        j, a = fields[t], cuts[t]
        if j < 0 or j >= x.shape[0]:
            raise ValueError("Invalid parity column")
        for i in range(len(rows)):
            if x[j, rows[i]] > a:
                bits[i] = 1 - bits[i]

    raw_fields, raw_cuts = np.empty(6, np.int64), np.empty(6, np.int64)
    ids = np.zeros(len(rows), np.int64)
    used, width, depth = 0, 1, -1
    while used < 6:
        base, j, a = _axis(x, sizes, cols, rows, ids, width, g, h, ridge)
        if (k and depth < 0 and used + k <= 6
                and _score(ids, width, bits, g, h, ridge) > base + 1.e-10):
            depth = used
            for t in range(k):
                raw_fields[used + t], raw_cuts[used + t] = fields[t], cuts[t]
            used += k
            if fold:
                for i in range(len(rows)):
                    ids[i] = 2 * ids[i] + bits[i]
                width *= 2
            else:
                for t in range(k):
                    ids = _append(x, rows, ids, fields[t], cuts[t])
                width <<= k
        elif j >= 0:
            raw_fields[used], raw_cuts[used] = j, a
            used += 1
            ids = _append(x, rows, ids, j, a)
            width *= 2
        else:
            break
    return raw_fields[:used].copy(), raw_cuts[:used].copy(), depth


@njit(cache=True)
def _size(raw_depth, depth, k):
    if k not in (2, 3, 4) or depth < 0 or depth + k > raw_depth or raw_depth > 6:
        raise ValueError("Invalid parity block")
    return 1 << (raw_depth - k + 1)


@njit(cache=True, inline="always")
def _address(i, shift, k):
    # shift counts the trailing tests after the block in MSB-first order.
    parity = 0
    for t in range(k):
        parity ^= (i >> (shift + t)) & 1
    prefix = i >> (shift + k)
    suffix = i & ((1 << shift) - 1)
    return ((2 * prefix + parity) << shift) | suffix


@njit(cache=True)
def expand(values, raw_depth, depth, k):
    """Lift folded leaf predictions to the raw address space."""
    if len(values) != _size(raw_depth, depth, k):
        raise ValueError("Wrong number of folded values")
    out = np.empty(1 << raw_depth, dtype=values.dtype)
    for i in range(len(out)):
        out[i] = values[_address(i, raw_depth - depth - k, k)]
    return out


@njit(cache=True)
def collapse(grad, mass, raw_depth, depth, k):
    """Sum raw sufficient statistics by folded address in raw leaf order."""
    n = _size(raw_depth, depth, k)
    if len(grad) != 1 << raw_depth or len(mass) != len(grad):
        raise ValueError("Wrong number of raw statistics")
    g, h = np.zeros(n), np.zeros(n)
    for i in range(len(grad)):
        c = _address(i, raw_depth - depth - k, k)
        g[c] += grad[i]
        h[c] += mass[i]
    return g, h

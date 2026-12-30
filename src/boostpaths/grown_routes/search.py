"""Search across parity orders before inducing the next routing table."""
from math import comb, log
from functools import lru_cache

import numpy as np

from ..bit_screen import packed, scores, subsets
from ..direction_kernel import njit
from ..route_alignment import _gain, refine, shortlist


@njit(cache=True)
def extension(grid, sizes, cols, rows, g, h, ridge, used, cuts, incumbent):
    """Best strictly improving new factor. Other cuts stay fixed during this scan."""
    signs = np.ones(len(rows))
    total_g = total_h = 0.
    for i, row in enumerate(rows):
        total_g += g[row]
        total_h += h[row]
        for c, k in zip(used, cuts):
            if grid[c, row] < k:
                signs[i] = -signs[i]
    best, column, cut = incumbent, -1, -1
    for c in cols:
        if c in used or sizes[c] < 2:
            continue
        n = sizes[c]
        hist = np.zeros((n, 2))
        gs = hs = 0.
        for i, row in enumerate(rows):
            j = grid[c, row]
            v, w = signs[i]*g[row], signs[i]*h[row]
            gs += v
            hs += w
            hist[j, 0] += v
            hist[j, 1] += w
        margin = max(1, n//8)
        for k in range(1, n-margin+1):
            gs -= 2.*hist[k-1, 0]
            hs -= 2.*hist[k-1, 1]
            if k >= margin:
                value = _gain(gs, hs, total_g, total_h, ridge)
                if value > best:
                    best, column, cut = value, c, k
    return best, column, cut


@lru_cache(maxsize=24)
def candidates(d):
    """Reuse the empty-bit sentinel of the packed pair and parity screen."""
    singles = np.full((d, 4), d, np.int32)
    singles[:, 0] = np.arange(d)
    terms = np.vstack((singles, subsets(d)))
    terms.flags.writeable = False
    return terms


def seeds(grid, coords, cols, rows, g, h, ridge):
    """One proposal per order keeps weak low-order signals in the competition."""
    terms = candidates(len(cols))
    values = scores(*packed(grid, coords, cols, rows, g, h), terms, len(rows), ridge)
    start = 0
    for order in range(1, min(4, len(cols))+1):
        stop = start + comb(len(cols), order)
        idx = start + np.argmax(values[start:stop])
        yield cols[terms[idx, :order]], 8
        start = stop


def grow(grid, sizes, cols, rows, g, h, ridge, used, cuts):
    """Refine the seed and reoptimize after each strictly improving addition."""
    value, cuts = refine(grid, sizes, used, rows, g, h, cuts, ridge, 2)
    while len(used) < min(4, len(cols)):
        # Ignore machine precision differences for ties between equivalent signs.
        floor = value + 1.e-12*max(1., abs(value))
        _, col, cut = extension(grid, sizes, cols, rows, g, h, ridge, used, cuts, floor)
        if col < 0:
            break
        used = np.append(used, col)
        value, cuts = refine(grid, sizes, used, rows, g, h, np.append(cuts, cut), ridge, 2)
    return value, used, cuts


def align_step(grid, sizes, coords, cols, rows, g, h, ridge, mode):
    """Return one per-tree coordinate map. Geometry still competes with axis splits."""
    if mode not in ("grow", "hybrid"):
        raise ValueError("Unknown growth policy")
    d = len(cols)
    if d < 2 or len(rows) < 64:
        return coords
    check, pilot = rows[:2048], rows[:512]
    count = sum(comb(d, j) for j in range(1, 5))
    streams = [(True, seeds(grid, coords, cols, pilot, g, h, ridge))]
    if mode == "hybrid":
        count += 2*(comb(d, 3)+comb(d, 4))
        streams.append((False, shortlist(grid, coords, cols, pilot, g, h, ridge)))
    # This charge is heuristic. The adaptive choice of added factors also uses check.
    best = 3.*log(1.+count)
    winner = None
    for expand, stream in streams:
        for used, anchor in stream:
            cuts = np.array([np.searchsorted(coords[c, :sizes[c]], anchor) for c in used])
            if np.any((cuts == 0) | (cuts == sizes[used])):
                continue
            if expand:
                value, used, cuts = grow(grid, sizes, cols, check, g, h, ridge, used, cuts)
            else:
                value, cuts = refine(grid, sizes, used, check, g, h, cuts, ridge, 2)
            if len(used) >= 2 and value > best:
                best = value
                winner = used, cuts
    if winner is None:
        return coords
    result = coords.copy()
    for c, k in zip(*winner, strict=True):
        n = sizes[c]
        if np.searchsorted(coords[c, :n], 8) != k:
            result[c, :k] = (2*np.arange(k)+1)*4//k
            result[c, k:n] = 8+(2*np.arange(n-k)+1)*4//(n-k)
    return coords if np.array_equal(coords, result) else result

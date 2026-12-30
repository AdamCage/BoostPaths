"""Fit a binary context on proposal rows and confirm one challenger on fresh rows."""

import numpy as np

from ..direction_kernel import njit
from ..lattice_paths.search import _axis


@njit(cache=True, inline="always")
def _cell(grid, coords, j, k, row):
    return 4 * (coords[j, grid[j, row]] // 4) + coords[k, grid[k, row]] // 4


@njit(cache=True)
def _winner(grid, coords, cols, rows, g, h, ridge, base, route):
    """Sweep distinct Newton-target gaps against both the axis and no split.

    The constant is a comparison score only. Ordering need not optimize a
    regularized objective constrained to use exactly two nonempty children.
    """
    width = min(8, len(cols))
    coarse = np.empty((width, len(rows)), np.uint8)
    for i in range(width):
        j = cols[i]
        for r in range(len(rows)):
            coarse[i, r] = coords[j, grid[j, rows[r]]] // 4
    total, mass = 0., 0.
    for r in range(len(rows)):
        total += g[r]
        mass += h[r]
    mean = total / mass
    grad, info, rate = np.empty(16), np.empty(16), np.empty(16)
    order = np.empty(16, np.int64)
    best, first, second = max(base, total * total / (mass + ridge)), -1, -1
    for i in range(width):
        for j in range(i + 1, width):
            grad[:] = 0.
            info[:] = 0.
            for r in range(len(rows)):
                c = 4 * coarse[i, r] + coarse[j, r]
                grad[c] += g[r]
                info[c] += h[r]
            count = 0
            for c in range(16):
                if info[c] == 0.:
                    rate[c] = mean
                    continue
                rate[c] = grad[c] / info[c]
                at = count
                while at > 0 and rate[order[at-1]] > rate[c]:
                    order[at] = order[at-1]
                    at -= 1
                order[at] = c
                count += 1
            left, weight = 0., 0.
            for m in range(count - 1):
                c = order[m]
                left += grad[c]
                weight += info[c]
                low, high = rate[c], rate[order[m+1]]
                if low == high:
                    continue
                right, rest = total - left, mass - weight
                if min(weight, rest) <= 1.e-10:
                    continue
                score = left * left / (ridge + weight) + right * right / (ridge + rest)
                if score > best + 1.e-10:
                    best, first, second = score, cols[i], cols[j]
                    threshold = .5 * low + .5 * high
                    if threshold >= high:  # Adjacent representable values.
                        threshold = low
                    for cell in range(16):
                        route[cell] = rate[cell] > threshold
    return first, second


@njit(cache=True)
def _difference(grid, coords, rows, check, g, h, ridge, axis, cut, j, k, route):
    """Score both maps on this round's check rows using predictions frozen on rows."""
    grad, info = np.zeros(4), np.zeros(4)
    for row in rows:
        a = int(grid[axis, row] > cut)
        b = 2 + route[_cell(grid, coords, j, k, row)]
        grad[a] += g[row]
        grad[b] += g[row]
        info[a] += h[row]
        info[b] += h[row]
    pred = grad / (info + ridge)
    delta = 0.
    for row in check:
        a = pred[int(grid[axis, row] > cut)]
        b = pred[2 + route[_cell(grid, coords, j, k, row)]]
        delta += (b - a) * (2. * g[row] - h[row] * (b + a))
    return delta


@njit(cache=True)
def gate(grid, sizes, coords, cols, rows, check, g, h, ridge, allow_pair):
    """Select a constant, an axis or a binary map on a coarse 4-by-4 grid.

    The caller supplies disjoint rows and check indices for this round only.
    Both address full-length g and h, which may depend on all earlier rounds.
    No independence across boosting iterations is assumed. won records whether
    the pair beat both the axis and the constant on rows, even if it then
    failed confirmation. Whenever a pair fails, the feasible axis is retained.
    """
    route = np.zeros(max(int(sizes.max()), 31), np.uint8)
    ids = np.zeros(grid.shape[1], np.int64)
    grad, info = g[rows], h[rows]
    base, axis, cut = _axis(grid, sizes, cols, rows, np.zeros(len(rows), np.int64),
                            1, grad, info, ridge)
    if axis < 0:
        return 0, 0, 0, route, ids, 0, False, 0.
    offered, won, delta = 0, False, 0.
    if allow_pair and len(cols) > 1:
        width = min(8, len(cols))
        offered = width * (width - 1) // 2
        j, k = _winner(grid, coords, cols, rows, grad, info, ridge, base, route)
        if j >= 0:
            won = True
            delta = _difference(grid, coords, rows, check, g, h, ridge, axis, cut, j, k, route)
            if delta > 1.e-10:
                for i in range(len(ids)):
                    ids[i] = route[_cell(grid, coords, j, k, i)]
                return 2, j, k, route, ids, offered, won, delta
            route[:16] = 0
    for a in range(cut + 1, sizes[axis]):
        route[a] = 1
    for i in range(len(ids)):
        ids[i] = route[grid[axis, i]]
    return 1, axis, 0, route, ids, offered, won, delta

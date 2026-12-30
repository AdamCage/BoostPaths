"""Lossless packing of level-wise binary thresholds into ForkTable."""

import numpy as np

from ..fork_table import ForkTable


_CELLS = np.arange(16)
_FIRST, _SECOND = _CELLS // 4, _CELLS % 4


def pack(cols, cuts, values, sizes, coords) -> ForkTable:
    """Pack up to six tests in order, preserving the original leaf array.

    Test t contributes the bit bin[cols[t]] > cuts[t] at position depth-1-t.
    A pair on two different fields uses the 4-by-4 grid. A single physical
    field participates in at most three such pairs, so four ordinal states
    suffice even if a different threshold is used at every level.
    """
    cols, cuts = np.asarray(cols), np.asarray(cuts)
    values = np.asarray(values, dtype=np.float64)
    sizes = np.asarray(sizes)
    if (cols.ndim != 1 or len(cols) > 6 or cuts.shape != cols.shape
            or cols.dtype.kind not in "iu" or cuts.dtype.kind not in "iu"):
        raise ValueError("Expected up to six integer column and cut pairs")
    depth = len(cols)
    if values.shape != (1 << depth,) or not np.isfinite(values).all():
        raise ValueError("Expected one finite value per binary leaf")
    if (sizes.ndim != 1 or not len(sizes) or sizes.dtype.kind not in "iu"
            or sizes.min() < 1 or sizes.max() > 256 or coords.dtype.kind not in "iu"
            or coords.shape != (len(sizes), sizes.max())
            or (cols < 0).any() or (cols >= len(sizes)).any()):
        raise ValueError("Invalid column or bin grid")

    tests = list(zip(cols.tolist(), cuts.tolist(), strict=True))
    joint = {}
    stride = 31
    for i in range(0, depth, 2):
        j, a = tests[i]
        if i+1 == depth or j == tests[i+1][0]:
            stride = max(stride, int(sizes[j]))
        else:
            k, b = tests[i+1]
            joint.setdefault(j, set()).add(a)
            joint.setdefault(k, set()).add(b)

    # Keep the original map whenever it already separates every required cut.
    # Axis nodes read the bin index directly, including on remapped columns.
    grid = coords
    for j, thresholds in joint.items():
        n = int(sizes[j])
        row = coords[j]
        if any(0 <= a < n-1 and row[a] // 4 == row[a+1] // 4 for a in thresholds):
            if grid is coords:
                grid = coords.copy()
            grid[j, :n] = 4 * np.searchsorted(sorted(thresholds), np.arange(n))

    def boundary(j, a):
        if a < 0:
            return -1
        if a >= sizes[j]-1:
            return 3
        return int(grid[j, a]) // 4

    # Every level except possibly the last has exactly four children.
    fanout = np.array([4] * (depth // 2) + [2] * (depth % 2), np.int64)
    count = (4 ** len(fanout) - 1) // 3
    nodes = np.zeros((count, 5), np.int32)
    routes = np.zeros((count, stride), np.uint8)
    offset, width = 0, 1
    for i in range(0, depth, 2):
        j, a = tests[i]
        level = slice(offset, offset + width)
        if i+1 == depth or j == tests[i+1][0]:
            nodes[level, :2] = 1, j
            bins = np.arange(sizes[j])
            bits = bins > a
            if i+1 < depth:
                bits = 2 * bits + (bins > tests[i+1][1])
            routes[level, :sizes[j]] = bits
        else:
            k, b = tests[i+1]
            nodes[level, :3] = 2, j, k
            routes[level, :16] = 2 * (_FIRST > boundary(j, a)) + (_SECOND > boundary(k, b))
        offset += width
        width *= 4
    return ForkTable(nodes, routes, fanout, values, np.unique(cols).astype(np.int64), grid)

"""Pack consecutive pairs of conditional threshold bits into a ForkTable."""

import numpy as np

from ..fork_table import ForkTable
from ..lattice_paths.table import pack as _plain


_FIRST, _SECOND = divmod(np.arange(16), 4)


def _layout(tests, sizes, coords):
    """Reserve shared grid boundaries before emitting any routing codes."""
    borders = {}
    fanout, stride = [], 31
    for i in range(0, len(tests), 2):
        j, a, _ = tests[i]
        if i + 1 == len(tests):
            fanout.append(2)
            stride = max(stride, sizes[j])
            break
        k, b, c = tests[i + 1]
        if j == k:
            stride = max(stride, sizes[j])
        else:
            left = borders.get(j, set()) | {a}
            right = borders.get(k, set()) | {b, c}
            if max(len(left), len(right)) > 3:
                if i != 4:
                    raise ValueError("The first two pairs exceed the shared grid")
                fanout.extend((2, 2))
                stride = max(stride, sizes[j], sizes[k])
                break
            borders[j], borders[k] = left, right
        fanout.append(4)

    grid = coords
    for j, cuts in borders.items():
        row = coords[j]
        if any(row[t] // 4 == row[t+1] // 4 for t in cuts):
            if grid is coords:
                grid = coords.copy()
            grid[j, :sizes[j]] = 4 * np.searchsorted(sorted(cuts), np.arange(sizes[j]))
    return np.asarray(fanout, dtype=np.int64), grid, stride


def pack(fields, cuts, other, values, sizes, coords) -> ForkTable:
    """Keep the original address order, most significant bit first.

    The second bit of each pair uses other instead of cuts when the first
    bit is set. Only the final pair may need two separate binary levels.
    """
    fields, cuts, other = map(np.asarray, (fields, cuts, other))
    values = np.asarray(values, dtype=np.float64)
    sizes, coords = map(np.asarray, (sizes, coords))
    if (fields.ndim != 1 or len(fields) > 6 or
            any(x.shape != fields.shape or x.dtype.kind not in "iu" for x in (fields, cuts, other))):
        raise ValueError("Expected up to six integer tests with matching thresholds")
    if values.shape != (1 << len(fields),) or not np.isfinite(values).all():
        raise ValueError("Expected one finite value per binary leaf")
    if (sizes.ndim != 1 or not sizes.size or sizes.dtype.kind not in "iu" or
            sizes.min() < 1 or sizes.max() > 256 or coords.dtype.kind not in "iu" or
            coords.shape != (len(sizes), sizes.max()) or
            (fields < 0).any() or (fields >= len(sizes)).any()):
        raise ValueError("Invalid column or bin grid")
    tests = list(zip(fields.tolist(), cuts.tolist(), other.tolist(), strict=True))
    for i, (j, a, b) in enumerate(tests):
        if min(a, b) < 0 or max(a, b) >= sizes[j] - 1:
            raise ValueError("Threshold must separate two bins")
        if a != b and (i % 2 == 0 or tests[i-1][0] == j):
            raise ValueError("A conditional test needs a distinct preceding field")
    if np.array_equal(cuts, other):
        return _plain(fields, cuts, values, sizes, coords)

    fanout, grid, stride = _layout(tests, sizes, coords)
    widths = np.cumprod(np.r_[1, fanout[:-1]])
    nodes = np.zeros((widths.sum(), 5), np.int32)
    routes = np.zeros((len(nodes), stride), np.uint8)
    offset = i = 0
    for width, radix in zip(widths, fanout, strict=True):
        level = slice(offset, offset + width)
        j, a, alt = tests[i]
        if radix == 2:
            # At the last binary level the parent index ends in the first bit.
            nodes[level, :2] = 1, j
            bins = np.arange(sizes[j])
            routes[level, :sizes[j]] = bins > a
            if a != alt:
                routes[offset+1:offset+width:2, :sizes[j]] = bins > alt
            i += 1
        else:
            k, b, c = tests[i+1]
            if j == k:
                nodes[level, :2] = 1, j
                bins = np.arange(sizes[j])
                routes[level, :sizes[j]] = 2 * (bins > a) + (bins > b)
            else:
                nodes[level, :3] = 2, j, k
                first = _FIRST > grid[j, a] // 4
                boundary = np.where(first, grid[k, c] // 4, grid[k, b] // 4)
                routes[level, :16] = 2 * first + (_SECOND > boundary)
            i += 2
        offset += width
    return ForkTable(nodes, routes, fanout, values, np.unique(fields).astype(np.int64), grid)

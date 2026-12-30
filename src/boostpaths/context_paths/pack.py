"""Store one side of a binary context split in a standalone ForkTable."""

from numbers import Integral

import numpy as np

from ..fork_table import ForkTable
from ..lattice_paths.table import pack


def pack_branch(kind, j, k, route, side, fields, cuts, values, sizes, coords) -> ForkTable:
    """Return the local leaf value on the selected side and zero elsewhere.

    The root uses the original bin of j (kind 1, k=0) or the original 4x4
    code of j and k (kind 2). A grid's columns are reserved for the root.
    An axis can recur below it, since the axis ignores coordinate remapping.
    """
    if any(isinstance(v, bool) or not isinstance(v, Integral) for v in (kind, j, k, side)):
        raise ValueError("Expected integer kind, root indices and side")
    kind, j, k, side = map(int, (kind, j, k, side))
    sizes, coords, route = np.asarray(sizes), np.asarray(coords), np.asarray(route)
    fields, cuts = np.asarray(fields), np.asarray(cuts)
    if kind not in (1, 2) or side not in (0, 1) or (kind == 1 and k != 0):
        raise ValueError("Expected a binary axis or grid root and side 0 or 1")
    if sizes.ndim != 1 or not 0 <= j < len(sizes) or not 0 <= k < len(sizes):
        raise ValueError("Invalid root column")
    if fields.ndim != 1 or len(fields) > 6-kind or (kind == 2 and (j in fields or k in fields)):
        raise ValueError("Invalid local depth or reuse of a root grid column")
    if not len(fields) and cuts.shape == (0,):
        # Plain empty sequences have floating dtype in NumPy.
        fields = cuts = np.empty(0, dtype=np.int64)
    local = pack(fields, cuts, values, sizes, coords)
    stride = max(31, int(sizes.max()))
    used = int(sizes[j]) if kind == 1 else 16
    if route.dtype != np.uint8 or route.shape != (stride,) or route[:used].max() > 1:
        raise ValueError("Expected a binary uint8 route on the root domain")

    root = [j] if kind == 1 else [j, k]
    active = np.union1d(local.fields, np.asarray(root, dtype=np.int64))
    for col in active:
        codes = coords[col, :sizes[col]]
        if codes[0] < 0 or codes[-1] > 15 or np.any(codes[1:] < codes[:-1]):
            raise ValueError("Expected ordered coordinate codes in 0..15")

    # Each breadth-first level consists of two contiguous blocks. Empty
    # descriptors on the inactive side always advance to child zero.
    fanout = np.r_[2, local.fanout]
    count = 1 + 2*len(local.nodes)
    nodes = np.zeros((count, 5), np.int32)
    routes = np.zeros((count, stride), np.uint8)
    nodes[0, :3] = kind, j, k
    routes[0, :used] = route[:used]
    offset, width = 0, 1
    for radix in local.fanout:
        start = 1 + 2*offset + side*width
        dst, src = slice(start, start+width), slice(offset, offset+width)
        nodes[dst] = local.nodes[src]
        routes[dst, :local.routes.shape[1]] = local.routes[src]
        offset += width
        width *= int(radix)
    leaves = np.zeros(2*width, np.float64)
    leaves[side*width:(side+1)*width] = local.values
    return ForkTable(nodes, routes, fanout, leaves, active, local.coords)

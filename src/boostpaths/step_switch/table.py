"""Represent a Newton update on three signs as an ordinary routing table."""
import numpy as np

from ..fork_table import ForkTable


def make_table(rule, encoded, name, values) -> ForkTable:
    """Convert (A,B,U) cube values to the leaf order of the chosen tree."""
    _, _, sizes, coords = encoded
    a, b = rule.left, rule.right
    values = np.asarray(values, dtype=float)
    if values.shape != (8,) or not np.isfinite(values).all():
        raise ValueError("Expected eight finite increments")
    if name == "pair":
        # A, then B under either branch.
        tests = (a, b, b)
        leaves = values[::2].copy()
        if not np.array_equal(leaves, values[1::2]):
            raise ValueError("Pair increments must be independent of U")
    elif name == "switch":
        # Negative U chooses B, positive U chooses A.
        tests = (None, b, a)
        leaves = values[[0, 2, 1, 5]]
        if not np.array_equal(leaves, values[[4, 6, 3, 7]]):
            raise ValueError("Inconsistent switch increments")
    elif name == "contrast":
        tests = (None, a, a, b, b, b, b)
        leaves = values[[0, 2, 4, 6, 1, 3, 5, 7]]
    else:
        raise ValueError("Unknown switch update")

    nodes = np.zeros((len(tests), 5), np.int32)
    routes = np.zeros((len(tests), max(31, int(sizes.max()))), np.uint8)
    fields = [a.column, b.column]
    for i, test in enumerate(tests):
        if test is None:
            continue
        j = test.column
        nodes[i, :2] = 1, j
        routes[i, :sizes[j]] = (np.arange(sizes[j]) >= test.cut) == (test.direction > 0)

    if name != "pair":
        order = len(rule.columns)
        fields.extend(rule.columns)
        coords = coords.copy()
        nodes[0, 0] = order
        nodes[0, 1:1+order] = rule.columns
        for j, k in zip(rule.columns, rule.cuts, strict=True):
            coords[j, :k] = 0
            coords[j, k:] = 15
        if order == 1:
            n = sizes[rule.columns[0]]
            routes[0, :n] = (np.arange(n) >= rule.cuts[0]) == (rule.orientation > 0)
        else:
            for mask in range(1 << order):
                # The two-coordinate predicate addresses a 4x4 grid at its corners.
                code = (0, 3, 12, 15)[mask] if order == 2 else mask
                routes[0, code] = rule.orientation * (-1)**(order-mask.bit_count()) > 0

    fanout = np.full(len(leaves).bit_length()-1, 2, np.int64)
    return ForkTable(nodes, routes, fanout, leaves, np.array(sorted(fields), np.int64), coords)

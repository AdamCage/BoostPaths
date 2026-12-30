"""Exact single-reference logit contributions before one-hot contraction."""
from math import comb
from numbers import Integral

import numpy as np

from ..consensus_fork import _fields
from ..direction_kernel import njit
from ..fork_kernel import code
from ..partition_table import _encode
from .codec import encode


# A ForkTable uses at most six fields. Each can change at most two indicators.
_MAX_FIELDS = 6
_LIMIT = 2 * _MAX_FIELDS
_WEIGHTS = np.zeros((_LIMIT + 1, 1 << _LIMIT))
for _n in range(1, _LIMIT + 1):
    for _s in range((1 << _n) - 1):
        _WEIGHTS[_n, _s] = 1. / (_n * comb(_n - 1, _s.bit_count()))


@njit(cache=True, inline="always")
def _value(grid, row, coords, nodes, routes, fanout, values):
    leaf, width, offset = 0, 1, 0
    for radix in fanout:
        node = offset + leaf
        branch = 0
        if nodes[node, 0]:
            branch = routes[node, code(grid, coords, nodes[node], row)]
        leaf = leaf * radix + branch
        offset += width
        width *= radix
    return values[leaf]


@njit(cache=True)
def _accumulate(out, grid, owners, coords, nodes, routes, fanout, values, fields, weights):
    """Enumerate a reduced game on just the changed groups read by this table."""
    n = len(out)  # row n is the reference, n+1 encodes the all-zero input
    base = _value(grid, n, coords, nodes, routes, fanout, values)
    k = len(fields)
    if k == 0:
        return base
    bits = np.zeros(out.shape[1], np.int64)
    players = np.empty(2 * k, np.int64)
    flags = np.empty(k, np.int64)
    games = np.empty(1 << (2 * k))
    games[0] = base
    scratch = np.empty((len(grid), 1), np.uint8)

    for i in range(n):
        m = 0
        for t in range(k):
            j = fields[t]
            a, b = owners[j, n], owners[j, i]
            if a < 0:
                a = b
            if b < 0:
                b = a
            flags[t] = 0
            # Two different indicators may have equal endpoint bins but a
            # different intermediate bin. Such players are not generally null.
            if grid[j, n] == grid[j, i] and (a == b or grid[j, n+1] == grid[j, n]):
                continue
            if not bits[a]:
                bits[a] = 1 << m
                players[m] = a
                m += 1
            if not bits[b]:
                bits[b] = 1 << m
                players[m] = b
                m += 1
            flags[t] = bits[a] | bits[b]

        for mask in range(1, 1 << m):
            for t in range(k):
                j = fields[t]
                taken = flags[t] & mask
                # Both endpoint indicators switched -> observed category.
                # Exactly one switched -> no active indicator or two, both code 0.
                if not taken:
                    scratch[j, 0] = grid[j, n]
                elif taken == flags[t]:
                    scratch[j, 0] = grid[j, i]
                else:
                    scratch[j, 0] = grid[j, n+1]
            games[mask] = _value(scratch, 0, coords, nodes, routes, fanout, values)

        for p in range(m):
            bit = 1 << p
            delta = 0.
            for start in range(0, 1 << m, 2 * bit):
                for mask in range(start, start + bit):
                    delta += weights[m, mask] * (games[mask + bit] - games[mask])
            out[i, players[p]] += delta
            bits[players[p]] = 0
    return base


def _inputs(bodies, raw, ref, groups):
    x = np.asarray(raw, dtype=np.float64)
    r = np.asarray(ref, dtype=np.float64)
    if (x.ndim != 2 or not x.shape[1] or r.shape != (x.shape[1],)
            or not np.isfinite(x).all() or not np.isfinite(r).all()):
        raise ValueError("Expected finite input rows and a matching reference vector")
    width = x.shape[1]
    g = _fields(groups, width)
    if not all(isinstance(part, tuple) and len(part) for part in bodies):
        raise ValueError("Expected nonempty tuples of column indices")
    ids = [idx for part in bodies for idx in part]
    if (any(isinstance(i, bool) or not isinstance(i, Integral) for i in ids)
            or sorted(ids) != list(range(width))):
        raise ValueError("Bodies must partition the raw columns")
    z = encode(np.vstack((x, r)), bodies)
    owners = np.empty((len(bodies), len(x) + 1), dtype=np.int64)
    for j, part in enumerate(bodies):
        if len(part) == 1:
            owners[j] = g[part[0]]
        else:
            # At either valid endpoint only the active indicator can matter.
            lookup = np.r_[-1, g[list(part)]]
            owners[j] = lookup[z[:, j].astype(np.int64)]
    return np.vstack((z, np.zeros(len(bodies)))), owners, int(g.max()) + 1


def explain_columns(core, bodies, raw, ref, groups=None):
    """Return reference logit and exact Shapley values for raw columns or groups.

    A one-column body passes through unchanged. Longer bodies contain exclusive
    indicators in category order. Empty or multi-hot *hybrid* states both map
    to code 0. Only single-hot and empty states are permitted at the endpoints.
    Groups are consecutive integer IDs starting at zero and may cross bodies.
    With five active compressed fields a table needs at most 1024 coalitions
    per row, regardless of the total number of raw columns.
    """
    z, owners, n_groups = _inputs(bodies, raw, ref, groups)
    result = np.zeros((len(z) - 2, n_groups))
    base = 0.
    for weight, (bias, cuts, _, tables) in zip(core.weights_, core.estimators_, strict=True):
        if len(cuts) != z.shape[1]:
            raise ValueError("Compressed width does not match the fitted model")
        if not weight:
            continue
        grid = _encode(z, cuts)
        part = np.zeros_like(result)
        value = float(bias)
        for t in tables:
            if len(t.fields) > _MAX_FIELDS:
                raise ValueError("At most six compressed fields per ForkTable")
            value += _accumulate(part, grid, owners, t.coords, t.nodes, t.routes,
                                 t.fanout, t.values, t.fields, _WEIGHTS)
        base += weight * value
        result += weight * part
    return float(base), result

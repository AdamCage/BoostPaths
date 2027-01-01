"""Cross-group U-centering of equality kernels without a row-pair matrix."""
import numpy as np
from threadpoolctl import threadpool_limits

from ..direction_kernel import njit


@njit(cache=True)
def _intersections(labels, sizes, group, w):
    """Weighted ordered pairs with two matching codes and different groups.

    Inputs sorted by group. A hash table or a dense index is shared across
    all intersections. Timestamps reset both the full and local histograms.
    """
    k, n = labels.shape
    cap = 4
    while cap < 4*n:
        cap *= 2
    tick = np.zeros(cap, np.int64)
    keys = np.empty(cap, np.int64)
    last = np.empty(cap, np.int64)
    totals, local = np.empty(cap), np.empty(cap)
    out = np.empty((k, k))
    epoch = 0
    for a in range(k):
        for b in range(a+1):
            epoch += 1
            dense = sizes[a]*sizes[b] <= cap
            total = 0.
            for i in range(n):
                u, v = labels[a, i], labels[b, i]
                key = u*sizes[b]+v
                slot = key
                if not dense:
                    slot = (u*2654435761+v*2246822519) & (cap-1)
                    while tick[slot] == epoch and keys[slot] != key:
                        slot = (slot+1) & (cap-1)
                if tick[slot] != epoch:
                    tick[slot], keys[slot], last[slot] = epoch, key, -1
                    totals[slot] = 0.
                if last[slot] != group[i]:
                    last[slot], local[slot] = group[i], 0.
                total += w[i]*(totals[slot]-local[slot])
                totals[slot] += w[i]
                local[slot] += w[i]
            out[a, b] = out[b, a] = 2.*total
    return out


def _projection(codes, y, g, sizes):
    """Row potentials and cross-products for one unit of mass per group."""
    n, k = codes.shape
    count = len(sizes)
    w = 1./sizes[g]
    wy = w*(y-w @ y/count)
    other = wy.sum()-np.bincount(g, wy)[g]
    ids = np.empty((k, n), dtype=np.int64)
    row, shift, rhs = np.empty((k, n)), np.empty((k, n)), np.empty(k)
    for j in range(k):
        a = np.unique(codes[:, j], return_inverse=True)[1].ravel()
        ids[j] = a
        joint = np.unique(a*count+g, return_inverse=True)[1].ravel()
        u = np.bincount(a, w)[a]-np.bincount(joint, w)[joint]
        by_group = np.bincount(g, w*u)
        overall = by_group.sum()/(2.*(count-1))
        s = (by_group[g]-overall)/(count-2) + (u-by_group[g])/(count-1)
        row[j], shift[j] = u*w, s
        residual = np.bincount(a, wy)[a]-np.bincount(joint, wy)[joint]
        rhs[j] = wy @ (residual-2.*s*other)
    index = g.argsort(kind="stable")
    gram = _intersections(np.ascontiguousarray(ids[:, index]), ids.max(1)+1, g[index], w[index])
    adjustment = shift @ row.T
    return gram-(adjustment+adjustment.T), rhs


def moments(codes, y, groups):
    """Return Gram and response of projected kernels on ordered intergroup pairs.

    Integer columns encode partitions, independently of numbering. Groups
    receive equal mass. The matrices are sums, without division by G(G-1).
    """
    codes, y, groups = map(np.asarray, (codes, y, groups))
    if (codes.ndim != 2 or not min(codes.shape) or codes.dtype.kind not in "biu"
            or y.shape != (len(codes),) or y.dtype.kind not in "biuf" or not np.isfinite(y).all()
            or groups.shape != y.shape or groups.dtype.kind not in "iu"):
        raise ValueError("Expected integer partitions, finite response and integer group IDs")
    _, g, sizes = np.unique(groups, return_inverse=True, return_counts=True)
    if len(sizes) < 3:
        raise ValueError("At least three groups are needed")
    with threadpool_limits(limits=1):
        return _projection(codes, y.astype(float), g.ravel(), sizes)

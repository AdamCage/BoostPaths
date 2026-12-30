"""Grouped version of the exact native-tree reader from 244.

Read a column on a split, but bind and release the entire original field.
"""
import numpy as np
from numba import njit
from research.horizon244 import trees


@njit(cache=True)
def _paths(sample, ref, groups, roots, field, payload, left, right, equal_right, weights):
    """Depth-first traversal of only those leaves reachable by hybrid rows."""
    m = weights.shape[0]-1
    phi = np.zeros((len(sample), m))
    side = np.zeros(m, np.int8)  # 0 free, -1 from reference, +1 from sample
    fixed = np.empty(m, np.int64)
    pending = np.empty(m, np.int64)
    base = 0.
    for root in roots:
        node = root
        while field[node] >= 0:
            v, cut = ref[field[node]], payload[node]
            take_right = v >= cut if equal_right else v > cut
            node = right[node] if take_right else left[node]
        origin = payload[node]
        base += origin
        if node == root:
            continue
        for i in range(len(sample)):
            node, d, k = root, 0, 0
            while True:
                while field[node] >= 0:
                    j, cut = field[node], payload[node]
                    a = ref[j] >= cut if equal_right else ref[j] > cut
                    b = sample[i, j] >= cut if equal_right else sample[i, j] > cut
                    j = groups[j]
                    if a != b and side[j] == 0:
                        # Bind the player once, even if a later cut on the
                        # same field sends it in the opposite direction.
                        fixed[d] = j
                        pending[d] = right[node] if b else left[node]
                        side[j] = -1
                        d += 1
                    take_right = b if side[j] > 0 else a
                    node = right[node] if take_right else left[node]

                delta = payload[node] - origin
                if delta != 0.:
                    pos = delta * weights[d, k, 1]
                    neg = delta * weights[d, k, 0]
                    for r in range(d):
                        j = fixed[r]
                        phi[i, j] += pos if side[j] > 0 else neg
                while d > 0 and side[fixed[d-1]] > 0:
                    d -= 1
                    k -= 1
                    side[fixed[d]] = 0
                if d == 0:
                    break
                side[fixed[d-1]] = 1
                k += 1
                node = pending[d-1]
    return base, phi


def reader(name,native,groups):
    forest = trees.prepare(name,native)
    labels = np.asarray(groups)
    n = len(np.unique(labels))
    if (labels.shape!=(forest.width,) or labels.dtype.kind not in "iu" or
            not np.array_equal(np.unique(labels),np.arange(n))):
        raise ValueError("Invalid group map")
    labels = np.ascontiguousarray(labels,dtype=np.int64)
    def predict(sample,reference):
        dtype = np.float32 if forest.float32_input else np.float64
        x = np.asarray(sample,dtype=dtype,order="C")
        r = np.asarray(reference,dtype=dtype,order="C")
        if (x.ndim!=2 or x.shape[1]!=forest.width or r.shape!=(forest.width,)
                or not np.isfinite(r).all() or not np.isfinite(x).all()):
            raise ValueError("Nonfinite or incompatible inputs")
        base,phi = _paths(x,r,labels,forest.roots,forest.field,forest.payload,forest.left,
                          forest.right,forest.equal_right,trees._weights(n))
        return float(forest.bias+forest.scale*base),forest.scale*phi
    return predict

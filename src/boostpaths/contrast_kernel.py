"""One shared split per depth, sparse sign products and local explanations."""
from math import comb

import numpy as np

from .direction_kernel import njit


def bin_columns(x, max_bins):
    """Empirical quantiles, preserving all gaps on low-cardinality columns."""
    bins = np.empty((x.shape[1], len(x)), dtype=np.uint8)
    cuts = []
    for j, col in enumerate(x.T):
        values, counts = np.unique(col, return_counts=True)
        if len(values) > max_bins:
            targets = np.arange(1, max_bins) * (len(x) / max_bins)
            indices = np.searchsorted(counts.cumsum(), targets)
            indices = np.unique(np.minimum(indices, len(values) - 2))
        else:
            indices = np.arange(len(values) - 1)
        # Compare with the midpoint. Rounding must not move it to the upper value.
        a, b = values[indices], values[indices + 1]
        cut = np.maximum(a, np.minimum(a / 2 + b / 2, np.nextafter(b, a)))
        bins[j] = np.searchsorted(cut, col)
        cuts.append(cut)
    return bins, cuts


@njit(cache=True)
def grow(bins, sizes, features, rows, residual, hessian, depth, l2):
    """Grow on proposal rows. Each histogram is scanned once per level."""
    ids = np.zeros(len(rows), dtype=np.int32)
    cols = np.empty(depth, dtype=np.int64)
    cuts = np.empty(depth, dtype=np.int64)
    width = 1
    used = 0
    total_g = np.zeros(1 << depth)
    total_h = np.zeros(1 << depth)
    left_g = np.empty(1 << depth)
    left_h = np.empty(1 << depth)
    hist = np.empty((int(sizes.max()) + 1, 1 << (depth - 1), 2))
    for level in range(depth):
        total_g[:width] = 0.0
        total_h[:width] = 0.0
        for i in range(len(rows)):
            total_g[ids[i]] += residual[i]
            total_h[ids[i]] += hessian[i]
        best = -1.0
        feature = -1
        threshold = 0
        for j in features:
            size = int(sizes[j])
            hist[:size + 1, :width, :] = 0.0
            for i in range(len(rows)):
                b = bins[j, rows[i]]
                cell = ids[i]
                hist[b, cell, 0] += residual[i]
                hist[b, cell, 1] += hessian[i]
            left_g[:width] = 0.0
            left_h[:width] = 0.0
            for b in range(size):
                gain = 0.0
                refined = False
                for cell in range(width):
                    left_g[cell] += hist[b, cell, 0]
                    left_h[cell] += hist[b, cell, 1]
                    a, u = left_g[cell], left_h[cell]
                    c, v = total_g[cell] - a, max(0.0, total_h[cell] - u)
                    gain += a * a / (u + l2) + c * c / (v + l2)
                    if u > 1e-10 and v > 1e-10:
                        refined = True
                if refined and gain > best:
                    best, feature, threshold = gain, j, b
        if feature == -1:
            break
        cols[level] = feature
        cuts[level] = threshold
        for i in range(len(rows)):
            if bins[feature, rows[i]] > threshold:
                ids[i] += width
        width *= 2
        used += 1
    sums = np.zeros(width)
    mass = np.full(width, float(l2))
    for i, leaf in enumerate(ids):
        sums[leaf] += residual[i]
        mass[leaf] += hessian[i]
    return cols[:used], cuts[:used], np.clip(sums / mass, -4.0, 4.0)


@njit(cache=True)
def eval_tree(x, cols, cuts, values):
    out = np.empty(len(x))
    for i in range(len(x)):
        leaf = 0
        for level in range(len(cols)):
            if x[i, cols[level]] > cuts[level]:
                leaf |= 1 << level
        out[i] = values[leaf]
    return out


@njit(cache=True)
def best_products(signs, subsets, residual, hessian, l2):
    """Find one Newton slope per order on the screening rows, without a design matrix."""
    scores = np.full(3, -1.0)
    indices = np.full(3, -1, dtype=np.int64)
    mass = hessian.sum()
    total = residual.sum()
    for k in range(len(subsets)):
        a, b, c, d = subsets[k]
        g = 0.0
        h = 0.0
        for i in range(len(residual)):
            s = signs[a, i] * signs[b, i]
            if c >= 0:
                s *= signs[c, i]
            if d >= 0:
                s *= signs[d, i]
            g += s * residual[i]
            h += s * hessian[i]
        slot = int(c >= 0) + int(d >= 0)
        # Residualize the sign product against the intercept in the Hessian metric.
        r = h / mass
        gain = (g - r * total)**2 / (max(0.0, mass - r * h) + l2)
        if gain > scores[slot]:
            scores[slot], indices[slot] = gain, k
    return indices


# Reference Shapley weights for up to eight distinct features in an oblivious tree.
_WEIGHTS = np.zeros((9, 9))
for _n in range(1, 9):
    for _k in range(_n):
        _WEIGHTS[_n, _k] = 1 / (_n * comb(_n - 1, _k))


@njit(cache=True)
def add_tree_shap(out, x, ref, cols, cuts, values):
    """Exact single-reference Shapley. Group repeated splits, drop dummy players."""
    base = 0
    for j in range(len(cols)):
        if ref[cols[j]] > cuts[j]:
            base |= 1 << j
    ids = np.empty(len(cols), dtype=np.int64)
    masks = np.empty_like(ids)
    for i in range(len(x)):
        count = 0
        for j in range(len(cols)):
            col = cols[j]
            if (x[i, col] > cuts[j]) != (ref[col] > cuts[j]):
                k = 0
                while k < count and ids[k] != col:
                    k += 1
                if k == count:
                    ids[k], masks[k] = col, 0
                    count += 1
                masks[k] |= 1 << j
        for subset in range(1 << count):
            leaf, size = base, 0
            for j in range(count):
                if subset & (1 << j):
                    leaf ^= masks[j]
                    size += 1
            for j in range(count):
                if not subset & (1 << j):
                    delta = values[leaf ^ masks[j]] - values[leaf]
                    out[i, ids[j]] += _WEIGHTS[count, size] * delta
    return values[base]

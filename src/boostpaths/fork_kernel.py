"""Exact two-proposal selection for a level with a bounded raw input support."""
import numpy as np

from .branch_table import _buckets
from .direction_kernel import njit
from .partition_table import _detail


@njit(cache=True)
def popcount(value):
    count = 0
    while value:
        value &= value-1
        count += 1
    return count


@njit(cache=True)
def select(scores, masks, support, cap, allow_second, charge):
    """Exact maximization of the sum of positive per-parent maxima, less a second-slot charge."""
    n, width = scores.shape
    best, left, right = 0., -1, -1
    valid = np.zeros(n, np.bool_)
    for j in range(n):
        if popcount(support | masks[j]) > cap:
            continue
        total = 0.
        for k in range(width):
            total += max(0., scores[j, k])
        if total > best:
            best, left = total, j
        valid[j] = total > 0.
    if allow_second and width > 1:
        for i in range(n):
            if not valid[i]:
                continue
            for j in range(i+1, n):
                if not valid[j] or popcount(support | masks[i] | masks[j]) > cap:
                    continue
                total = 0.
                for k in range(width):
                    total += max(0., scores[i, k], scores[j, k])
                if total-charge > best:
                    best, left, right = total-charge, i, j
    ids = np.full(width, -1, np.int32)
    for k in range(width):
        if left >= 0 and scores[left, k] > 0.:
            ids[k] = left
        if right >= 0 and scores[right, k] > max(0., scores[left, k]):
            ids[k] = right
    return ids, best


@njit(cache=True, inline="always")
def geometry(kind, a, b, c, d):
    """Input coordinates belong to 0..15. Codes 3 and 4 retain the complete binary cell."""
    if kind == 2:
        return (a//4)*4+b//4
    if kind == 3:
        return (a//8)*4+(b//8)*2+c//8
    if kind == 4:
        return (a//8)*8+(b//8)*4+(c//8)*2+d//8
    if kind == 5:
        return a+b
    if kind == 6:
        return 15+a-b
    x, y = 2*a-15, 2*b-15
    if kind == 7:
        return (x*y+225)//15
    return (x*x+y*y)//15


@njit(cache=True, inline="always")
def code(grid, coords, test, i):
    kind, j = test[0], test[1]
    if kind == 1:
        return int(grid[j, i])
    k = test[2]
    a, b = int(coords[j, grid[j, i]]), int(coords[k, grid[k, i]])
    c, d = 0, 0
    if kind == 3 or kind == 4:
        z = test[3]
        c = int(coords[z, grid[z, i]])
    if kind == 4:
        z = test[4]
        d = int(coords[z, grid[z, i]])
    return geometry(kind, a, b, c, d)


@njit(cache=True)
def features(grid, coords, rows, tests):
    out = np.empty((len(tests), len(rows)), np.uint8)
    for j in range(len(tests)):
        if tests[j, 0] == 1:
            raw = tests[j, 1]
            for i in range(len(rows)):
                out[j, i] = grid[raw, rows[i]]
        else:
            for i in range(len(rows)):
                out[j, i] = code(grid, coords, tests[j], rows[i])
    return out


@njit(cache=True)
def conditional_gain(g, h, ridge):
    """Twice the ridge improvement and the trace for a fixed partition."""
    q, top, bottom, trace, adjust = 0., 0., 0., 0., 0.
    for i in range(len(g)):
        v = 1./(h[i]+ridge)
        w = h[i]*v
        q += g[i]*g[i]*v
        top += w*g[i]
        bottom += w*h[i]
        trace += w
        adjust += w*w*h[i]
    if bottom <= 0.:
        return 0., 0.
    return max(0., q-top*top/bottom), max(0., trace-adjust/bottom)


@njit(cache=True)
def maps_and_scores(probes, sizes, tests, masks, used, cap, ids, width, count,
                    grad, hess, ridge, penalty, global_bins, nominal):
    """One histogram scan per eligible candidate, then only cell-level aggregation."""
    choices = np.zeros((len(probes), width, int(max(31, sizes.max()))), np.uint8)
    scores = np.zeros((len(probes), width))
    for j in range(len(probes)):
        if popcount(used | masks[j]) > cap:
            continue
        size = sizes[j]
        categorical = 2 <= tests[j, 0] <= 4 or (tests[j, 0] == 1 and nominal and size <= 24)
        sg = np.zeros((width, size))
        sh = np.zeros((width, size))
        for i in range(len(ids)):
            k, b = ids[i], probes[j, i]
            sg[k, b] += grad[i]
            sh[k, b] += hess[i]
        shared = np.zeros(size, np.int32)
        if global_bins:
            shared = _buckets(sg.sum(axis=0), sh.sum(axis=0), count, ridge, categorical)
        gg, hh = np.zeros(count), np.zeros(count)
        for k in range(width):
            if sh[k].sum() < 1.:
                continue
            route = shared if global_bins else _buckets(sg[k], sh[k], count, ridge, categorical)
            if route.max() == 0:
                continue
            gg[:] = 0.
            hh[:] = 0.
            for b in range(size):
                choices[j, k, b] = route[b]
                gg[route[b]] += sg[k, b]
                hh[route[b]] += sh[k, b]
            gain, df = conditional_gain(gg, hh, ridge)
            scores[j, k] = .5*(gain-penalty*df)
    return choices, scores


@njit(cache=True)
def grow(probes, sizes, tests, masks, cap, grad, hess, fanout, ridge, penalty,
         global_bins, nominal, second, charge):
    """A compressed tree stores one descriptor and one branch map for each parent."""
    width, length = 1, 0
    for b in fanout:
        length += width
        width *= b
    nodes = np.zeros((length, 5), np.int32)
    routes = np.zeros((length, int(max(31, sizes.max()))), np.uint8)
    ids = np.zeros(len(grad), np.int64)
    used, offset, width, depth = 0, 0, 1, 0
    for count in fanout:
        choices, scores = maps_and_scores(probes, sizes, tests, masks, used, cap, ids, width, count,
                                         grad, hess, ridge, penalty, global_bins, nominal)
        winners, best = select(scores, masks, used, cap, second, charge)
        if best <= 0.:
            break
        for k in range(width):
            j = winners[k]
            if j >= 0:
                used |= masks[j]
                nodes[offset+k, :] = tests[j]
                routes[offset+k, :] = choices[j, k]
        for i in range(len(ids)):
            k = ids[i]
            j = winners[k]
            branch = 0
            if j >= 0:
                branch = routes[offset+k, probes[j, i]]
            ids[i] = k*count+branch
        offset += width
        width *= count
        depth += 1
    return nodes[:offset].copy(), routes[:offset].copy(), fanout[:depth].copy()


@njit(cache=True)
def leaves(grid, coords, nodes, routes, fanout):
    result = np.zeros(grid.shape[1], np.int64)
    width, offset = 1, 0
    for mult in fanout:
        for i in range(len(result)):
            c = result[i]
            node = offset+c
            bit = 0
            if nodes[node, 0]:
                bit = routes[node, code(grid, coords, nodes[node], i)]
            result[i] = c*mult+bit
        offset += width
        width *= mult
    return result


@njit(cache=True)
def refit(ids, fanout, g, h, ridge, lr):
    """One pass over training rows, followed by bottom-up and top-down reductions."""
    width, offset = 1, 0
    for m in fanout:
        offset += width
        width *= m
    a, b = np.zeros(offset+width), np.zeros(offset+width)
    for i in range(len(ids)):
        a[offset+ids[i]] += g[i]
        b[offset+ids[i]] += h[i]
    for j in range(len(fanout)-1, -1, -1):
        m = fanout[j]
        width //= m
        for k in range(width*m):
            a[offset-width+k//m] += a[offset+k]
            b[offset-width+k//m] += b[offset+k]
        offset -= width
    values = np.array([a[0]/(b[0]+ridge)])
    for m in fanout:
        offset += width
        last = offset+width*m
        d = _detail(a[offset:last], b[offset:last], width, m, ridge)
        for j in range(len(d)):
            d[j] += values[j//m]
        values = d
        width *= m
    return lr*np.clip(values, -4., 4.)


@njit(cache=True)
def contributions(out, grid, reference, coords, nodes, routes, fanout, values, fields, groups, weights):
    """Enumerate the exact single-reference game on active fields only."""
    active = np.unique(groups[fields])
    m = len(active)
    if m == 0:
        return
    flags = np.zeros(len(groups), np.int64)
    for j in fields:
        for index in range(m):
            if groups[j] == active[index]:
                flags[j] = 1 << index
                break
    # Only the entries read by tree descriptors need initialization.
    scratch = np.empty((len(groups), 1), np.uint8)
    games = np.empty(1 << m)
    for i in range(grid.shape[1]):
        active_mask = 0
        for j in fields:
            if grid[j, i] != reference[j]:
                active_mask |= flags[j]
        for mask in range(1 << m):
            relevant = mask & active_mask
            if relevant != mask:
                games[mask] = games[relevant]
                continue
            for j in fields:
                scratch[j, 0] = grid[j, i] if mask & flags[j] else reference[j]
            leaf, width, offset = 0, 1, 0
            for mult in fanout:
                parent = offset+leaf
                branch = 0
                if nodes[parent, 0]:
                    branch = routes[parent, code(scratch, coords, nodes[parent], 0)]
                leaf = leaf*mult+branch
                offset += width
                width *= mult
            games[mask] = values[leaf]
        for j in range(m):
            delta = 0.
            bit = 1 << j
            if active_mask & bit:
                for mask in range(1 << m):
                    if not (mask & bit):
                        delta += weights[m, mask]*(games[mask | bit]-games[mask])
                out[i, active[j]] += delta

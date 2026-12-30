"""Node-local Newton search and exact baseline Shapley games for sparse predicates."""
import numpy as np

from .direction_kernel import njit


@njit(cache=True)
def _scalar(kind, z, cols, weights, n):
    if kind == 1:
        return z[cols[0]]
    if kind == 2:
        value = 0.
        for j in range(n):
            value += weights[j]*z[cols[j]]
        return value
    if kind == 3:
        return z[cols[0]]**2+z[cols[1]]**2
    if kind == 4:
        return z[cols[0]]*z[cols[1]]
    value = 1.
    for j in range(n):
        if z[cols[j]] <= 0.:
            value = -value
    return value


@njit(cache=True)
def _best(counts, g, h, size, minimum, penalty):
    total_n = 0
    total_g = 0.
    total_h = 0.
    for i in range(size):
        total_n += counts[i]
        total_g += g[i]
        total_h += h[i]
    best, cut = -1., -1
    n, a, u = 0, 0., 0.
    for b in range(size-1):
        n += counts[b]
        a += g[b]
        u += h[b]
        if n < minimum or total_n-n < minimum or counts[b] == 0:
            continue
        v = a*a/(u+penalty) + (total_g-a)**2/(max(0., total_h-u)+penalty)
        if v > best:
            best, cut = v, b
    return best, cut


@njit(cache=True)
def _offer(best, ids, coef, arity, cuts, family, columns, weights, n, gain, cut):
    if gain <= best[family]:
        return
    best[family] = gain
    cuts[family] = cut
    arity[family] = n
    for j in range(n):
        ids[family, j] = columns[j]
        coef[family, j] = weights[j]


@njit(cache=True)
def _candidate(z, rows, g, h, n, family, cols, w, width, minimum, penalty, count, grad, mass):
    # All projection and product grids contain the split at zero. Radial grids
    # cover positive squared radii. Values outside the grid occupy the two ends.
    size = 2 if family == 5 else 33
    count[:size] = 0
    grad[:size] = 0.
    mass[:size] = 0.
    step = .25 if family == 3 else .1875
    offset = -1 if family == 3 else 15
    for i in range(n):
        r = rows[i]
        v = _scalar(family, z[r], cols, w, width)
        if family == 5:
            b = int(v > 0.)
        else:
            if v <= -offset*step:
                b = 0
            elif v > (31-offset)*step:
                b = 32
            else:
                b = int(np.ceil(v/step))+offset
        count[b] += 1
        grad[b] += g[r]
        mass[b] += h[r]
    gain, cut = _best(count, grad, mass, size, minimum, penalty)
    return gain, (0. if family == 5 else step*(cut-offset))


@njit(cache=True)
def _parity(bits, residual, hessian, sums, cols, width, minimum, penalty):
    a = bits[cols[0]]
    b = bits[cols[1]]
    c = bits[cols[2]] if width >= 3 else bits[-1]
    d = bits[cols[3]] if width == 4 else bits[-1]
    count = 0
    g = 0.
    h = 0.
    for j in range(len(a)):
        v = a[j] ^ b[j] ^ c[j] ^ d[j]
        count += v
        g += v*residual[j]
        h += v*hessian[j]
    if count < minimum or len(a)-count < minimum:
        return -1.
    return g*g/(penalty+h)+(sums[0]-g)**2/(penalty+max(0.,sums[1]-h))


@njit(cache=True)
def _choose(z, bins, thresholds, sizes, candidates, rows, check, g, h, allowed, budget,
            flags, minimum, l2, penalty, guard, screen):
    """Propose one winner per geometry on rows, then compare their transferred gains."""
    best = np.full(6, -1.)
    ids = np.full((6, 4), -1, dtype=np.int64)
    coef = np.zeros((6, 4))
    arity = np.zeros(6, dtype=np.int64)
    cuts = np.zeros(6)
    trials = np.zeros(6, dtype=np.int64)
    features = z.shape[1]
    slope = np.zeros(features)
    count = np.zeros(65, dtype=np.int64)
    grad, mass = np.zeros(65), np.zeros(65)
    cols = np.zeros(4, dtype=np.int64)
    w = np.zeros(4)
    node_g = 0.
    node_h = 0.
    for r in rows:
        node_g += g[r]
        node_h += h[r]
    mu = node_g / (node_h+1e-12)
    for j in range(features):
        size = sizes[j]+1
        if size < 2:
            continue
        count[:size] = 0
        grad[:size] = 0.
        mass[:size] = 0.
        for r in rows:
            b = bins[j, r]
            count[b] += 1
            grad[b] += g[r]
            mass[b] += h[r]
            slope[j] += z[r,j]*(g[r]-mu*h[r])
        gain, cut = _best(count, grad, mass, size, minimum, l2)
        if cut >= 0:
            cols[0] = j
            _offer(best, ids, coef, arity, cuts, 1, cols, w, 1, gain, thresholds[j,cut])
    n = min(len(rows), screen)
    small = max(2, int(np.ceil(minimum*n/len(rows))))
    if n >= 2*small and flags != 0:
        bits = np.zeros((features+1,n), dtype=np.uint8)
        if flags & (1 << 5):
            for f in range(features):
                for r in range(n):
                    bits[f,r] = int(z[rows[r], f] <= 0.)
        residual = g[rows[:n]]
        hessian = h[rows[:n]]
        sums = residual.sum(), hessian.sum()
        for i in range(len(candidates)):
            width = 0
            cost = 0
            for j in range(4):
                c = candidates[i,j]
                if c < 0:
                    break
                cols[j] = c
                cost += int(not allowed[c])
                width += 1
            if cost > budget:
                continue
            for family in range(2,6):
                if not (flags & (1 << family)) or (width > 2 and family != 5):
                    continue
                variants = (2 if flags & (1 << 6) else 3) if family == 2 else 1
                for direction in range(variants):
                    if family == 2:
                        if direction == 2:
                            norm = np.hypot(slope[cols[0]], slope[cols[1]])
                            if norm < 1e-12:
                                continue
                            w[0] = slope[cols[0]]/norm
                            w[1] = slope[cols[1]]/norm
                        else:
                            w[0] = 1./np.sqrt(2.)
                            w[1] = w[0] if direction == 0 else -w[0]
                    trials[family] += 1
                    if family == 5:
                        gain = _parity(bits, residual, hessian, sums, cols, width, small, l2*n/len(rows))
                        cut = 0.
                    else:
                        gain, cut = _candidate(z, rows, g, h, n, family, cols, w, width, small,
                                               l2*n/len(rows), count, grad, mass)
                    _offer(best, ids, coef, arity, cuts, family, cols, w, width, gain, cut)
    use_check = guard and len(check) >= max(minimum, 4)
    other = check if use_check else rows
    # All contenders below use full proposal-row Newton values. The test on
    # disjoint rows is local to this node, conditional on earlier fitted stages.
    selected, score = 0, -np.inf
    for family in range(1,6):
        if best[family] < 0:
            continue
        a, u, left = 0., 0., 0
        for r in rows:
            if _scalar(family, z[r], ids[family], coef[family], arity[family]) <= cuts[family]:
                a += g[r]
                u += h[r]
                left += 1
        if left < minimum or len(rows)-left < minimum:
            continue
        wl = max(-4., min(4., a/(l2+u)))
        wr = max(-4., min(4., (node_g-a)/(l2+max(0.,node_h-u))))
        value = 0.
        for r in other:
            side = _scalar(family, z[r], ids[family], coef[family], arity[family]) > cuts[family]
            step = wr if side else wl
            value += g[r]*step - .5*h[r]*step*step
        value -= .5*l2*(wl*wl+wr*wr)*len(other)/len(rows)
        if family > 1:
            value -= penalty*(arity[family]-1 + np.log1p(trials[family]))
        if value > score:
            selected, score = family, value
    return selected, arity[selected], ids[selected].copy(), coef[selected].copy(), cuts[selected]


@njit(cache=True)
def _partition(z, rows, kind, cols, weights, arity, cut):
    left = np.empty_like(rows)
    right = np.empty_like(rows)
    i = 0
    j = 0
    for r in rows:
        if _scalar(kind, z[r], cols, weights, arity) > cut:
            right[j] = r
            j += 1
        else:
            left[i] = r
            i += 1
    rows[:i] = left[:i]
    rows[i:] = right[:j]
    return i


@njit(cache=True)
def grow(z, bins, thresholds, sizes, candidates, a, b, g, h, depth, min_leaf, l2,
         penalty, flags, terminal, root_only, guard, screen, support):
    nodes = (1 << (depth+1))-1
    kind = np.zeros(nodes, dtype=np.int64)
    arity = np.zeros(nodes, dtype=np.int64)
    ids = np.full((nodes,4), -1, dtype=np.int64)
    weights = np.zeros((nodes,4))
    cut = np.zeros(nodes)
    leaf = np.zeros(nodes)
    limits = np.zeros((nodes,4), dtype=np.int64)
    limits[0,1] = len(a)
    limits[0,3] = len(b)
    used = np.zeros((nodes, z.shape[1]), dtype=np.bool_)
    for node in range(nodes):
        start, end, va, vb = limits[node]
        if start == end:
            continue
        rows, check = a[start:end], b[va:vb]
        level = int(np.floor(np.log2(node+1)))
        parent = (node-1)//2
        if (level < depth and len(rows) >= 2*min_leaf
                and not (terminal and node > 0 and kind[parent] > 1)):
            mode = 0 if root_only and level > 0 else flags
            # Reserve one new field for each remaining level, so that ordinary
            # axis splits always remain available.
            budget = support - used[node].sum() - (depth-level-1)
            k, width, c, w, t = _choose(z, bins, thresholds, sizes, candidates, rows, check,
                                        g, h, used[node], budget, mode, min_leaf, l2,
                                        penalty, guard, screen)
            if k:
                kind[node], arity[node], cut[node] = k, width, t
                ids[node] = c
                weights[node] = w
                m = start + _partition(z, rows, k, c, w, width, t)
                q = va + _partition(z, check, k, c, w, width, t)
                i = 2*node+1
                limits[i,0], limits[i,1], limits[i,2], limits[i,3] = start, m, va, q
                limits[i+1,0], limits[i+1,1], limits[i+1,2], limits[i+1,3] = m, end, q, vb
                used[i] = used[node]
                for j in range(width):
                    used[i,c[j]] = True
                used[i+1] = used[i]
                continue
        total, mass = 0., l2
        for r in rows:
            total += g[r]
            mass += h[r]
        for r in check:
            total += g[r]
            mass += h[r]
        leaf[node] = max(-4., min(4., total/mass))
    return kind, arity, ids, weights, cut, leaf


@njit(cache=True)
def predict(z, kind, arity, ids, weights, cut, leaf):
    out = np.empty(len(z))
    for i in range(len(z)):
        node = 0
        while kind[node]:
            right = _scalar(kind[node], z[i], ids[node], weights[node], arity[node]) > cut[node]
            node = 2*node + 1 + int(right)
        out[i] = leaf[node]
    return out

@njit(cache=True)
def attribute(out, z, ref, groups, kind, arity, ids, weights, cut, leaf, fractions):
    """Sum exact leaf games over distinct players on each root-to-leaf path."""
    scratch = ref.copy()
    route = np.empty(8, dtype=np.int64)
    right = np.empty(8, dtype=np.bool_)
    players = np.empty(8, dtype=np.int64)
    positions = np.zeros(len(groups), dtype=np.int64)
    values = np.empty(256)
    for end in range(len(kind)):
        if kind[end] or leaf[end] == 0.:
            continue
        length, count, child = 0, 0, end
        while child:
            if length >= 8:
                raise ValueError("Exceeded depth eight")
            parent = (child-1)//2
            right[length] = (child % 2 == 0)
            route[length] = parent
            length += 1
            for j in range(arity[parent]):
                col = ids[parent,j]
                k = 0
                while k < count and players[k] != groups[col]:
                    k += 1
                if k == count:
                    if count >= 8:
                        raise ValueError("Exceeded support eight")
                    players[k] = groups[col]
                    count += 1
                positions[col] = k
            child = parent
        for i in range(len(z)):
            for mask in range(1 << count):
                match = True
                for m in range(length):
                    p = route[m]
                    for j in range(arity[p]):
                        c = ids[p,j]
                        scratch[c] = z[i,c] if mask & (1 << positions[c]) else ref[c]
                    if (_scalar(kind[p], scratch, ids[p], weights[p], arity[p]) > cut[p]) != right[m]:
                        match = False
                        break
                values[mask] = leaf[end] if match else 0.
            for mask in range((1 << count)-1):
                size = 0
                for j in range(count):
                    size += int((mask & (1 << j)) != 0)
                for j in range(count):
                    if (mask & (1 << j)) == 0:
                        out[i,players[j]] += fractions[count,size]*(values[mask | (1 << j)]-values[mask])

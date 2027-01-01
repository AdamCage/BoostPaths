"""One parent, one derivative snapshot. No candidate values cached across nodes."""

import math
import numpy as np
from numba import njit
from .grammar import ARITY, canonical, column


@njit(cache=True)
def threshold(values, g, h, minimum, ridge, bins):
    """Prefix search. Each cut is the last observed value on its low side."""
    n = len(g)
    if np.isinf(values).any():
        values = np.where(np.isfinite(values), values, np.nan)
    order = np.argsort(values)
    G, H = g.sum(), h.sum()
    end = n
    gm = hm = 0.0
    while end and not np.isfinite(values[order[end - 1]]):
        end -= 1
        i = order[end]
        gm += g[i]
        hm += h[i]
    best = (0.0, 0.0, 0, 0.0, 0.0)
    gl = hl = 0.0
    # Quantile ranks snapped up to the end of a tie. Last finite vs missing
    # remains eligible even on a constant finite column.
    distinct = 1
    for j in range(1, end):
        distinct += int(values[order[j - 1]] != values[order[j]])
    last = 0
    for j in range(end):
        i = order[j]
        gl += g[i]
        hl += h[i]
        if j + 1 < end and values[i] == values[order[j + 1]]:
            continue
        slot = (j + 1) * bins // end
        if distinct > bins and slot == last:
            continue
        last = slot
        for mr in range(1 + int(end < n)):
            nr = end - j - 1 + mr * (n - end)
            if min(nr, n - nr) < minimum:
                continue
            gr, hr = G - gl - (1 - mr) * gm, H - hl - (1 - mr) * hm
            q = hr / H
            z = gr - q * G
            d = ridge + H * q * (1.0 - q)
            gain = z * z / d
            if gain > best[0] + 1.0e-12:
                best = (gain, values[i], mr, q, z / d)
    return best


@njit(cache=True)
def route(values, t, mr):
    return np.where(np.isfinite(values), values > t, mr == 1)


@njit(cache=True)
def _draw(fields, short, k, trial, prev, ratio):
    # Half of attempts bypass the beam and axis ranking entirely.
    idx = np.full(4, -1, np.int64)
    start = 0
    if trial % 2 == 0:
        if k == 2:
            idx[0] = short[np.random.randint(len(short))]
            start = 1
        elif len(prev):
            leader = prev[np.random.randint(min(len(prev), 3))][1]
            for i in range(k - 1):
                idx[i] = leader[i + 1]
            start = k - 1
    for i in range(start, k):
        pool = short if trial % 4 == 0 and len(short) >= k else fields
        # A beam entry may contain fields outside the short list.
        while True:
            x = pool[np.random.randint(len(pool))]
            if x != idx[0] and x != idx[1] and x != idx[2]:
                idx[i] = x
                break
    if k == 2:
        op = 1 if ratio else np.random.randint(1, 7)
    elif k == 3:
        op = np.random.randint(7, 10)
    else:
        op = np.random.randint(10, 12)
    return canonical(op, idx[0], idx[1], idx[2], idx[3])


@njit(cache=True)
def propose(
    X,
    raw,
    rows,
    g,
    h,
    tol,
    positive,
    fields,
    ranks,
    limits,
    ratio,
    screen,
    minimum,
    ridge,
    finalists,
    seed,
):
    np.random.seed(seed)
    short = (
        fields[np.argsort(-ranks[fields])[:6]] if len(ranks) == raw.shape[1] else fields
    )
    m = min(screen, len(rows))
    frac = m / len(rows)
    child = max(1, int(math.ceil(minimum * frac)))
    dummy = (0.0, (0, -1, -1, -1, -1))
    prev = [dummy for _ in range(0)]
    all_scores = [dummy for _ in range(0)]
    for k in range(2, 5):
        quota = limits[k - 2]
        if not quota:
            continue
        seen = set()
        part = [dummy for _ in range(0)]
        for trial in range(40 * quota):
            key = _draw(fields, short, k, trial, prev, ratio)
            if key in seen:
                continue
            seen.add(key)
            values = column(key, X, raw, rows[:m], tol, positive)
            gain = threshold(values, g[:m], h[:m], child, ridge * frac, 16)[0]
            part.append((-gain, key))
            if len(part) == quota:
                break
        part.sort()
        prev = part
        all_scores.extend(part)
    all_scores.sort()
    candidates = np.empty((len(all_scores), 5), np.int64)
    for i in range(len(all_scores)):
        candidates[i] = all_scores[i][1]
    return candidates, min(len(candidates), finalists)


@njit(cache=True)
def choose(
    X,
    raw,
    rows,
    g,
    h,
    tol,
    positive,
    fields,
    limits,
    ratio,
    screen,
    minimum,
    ridge,
    bins,
    finalists,
    seed,
    budget,
    fee,
    scaled,
    frozen,
    generate,
    force,
):
    best = (0.0, 0.0, 0, 0.0, 0.0)
    winner = (0, -1, -1, -1, -1)
    ranks = np.zeros(X.shape[1])
    for j in range(X.shape[1]):
        key = (0, j, -1, -1, -1)
        values = column(key, X, raw, rows, tol, positive)
        test = threshold(values, g, h, minimum, ridge, bins)
        ranks[j] = test[0]
        if test[0] > best[0] + 1.0e-12:
            best, winner = test, key
    axis, charge = best[0], 0.0
    if force >= 0:
        # Diagnostic for a fully observed binary segment. Even zero gain is allowed.
        key = (0, force, -1, -1, -1)
        r = X[rows, force] > 0.0
        if min(r.sum(), (~r).sum()) < minimum:
            raise ValueError("Forced split violates leaf minimum")
        q = h[r].sum() / h.sum()
        z = g[r].sum() - q * g.sum()
        d = ridge + h.sum() * q * (1 - q)
        return key, (z * z / d, 0.0, 0, q, z / d), axis, charge, frozen[:0], 0, r
    candidates, count = frozen, len(frozen)
    if generate:
        candidates, count = propose(
            X,
            raw,
            rows,
            g,
            h,
            tol,
            positive,
            fields,
            ranks,
            limits,
            ratio,
            screen,
            minimum,
            ridge,
            finalists,
            seed,
        )
    H = h.sum()
    for i in range(count):
        c = candidates[i]
        key = (c[0], c[1], c[2], c[3], c[4])
        values = column(key, X, raw, rows, tol, positive)
        test = threshold(values, g, h, minimum, ridge, bins)
        cost = fee * (ARITY[key[0]] - 1 + math.log1p(budget))
        if scaled:
            v = H * test[3] * (1.0 - test[3])
            cost *= v / (ridge + v)
        diff = (test[0] - cost) - (best[0] - charge)
        if diff > 1.0e-12 or (abs(diff) <= 1.0e-12 and key < winner):
            winner, best, charge = key, test, cost
    right = np.zeros(len(rows), np.bool_)
    if winner[1] >= 0:
        right = route(column(winner, X, raw, rows, tol, positive), best[1], best[2])
    return winner, best, axis, charge, candidates, count, right

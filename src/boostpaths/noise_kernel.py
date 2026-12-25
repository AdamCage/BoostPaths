"""Deterministic, single-node binned split kernel for the noise controls.

No RNG or estimator state is held here. The caller supplies the row vector
once per tree and the candidate priorities once per visited node. A queued
winner is frozen until that node is split. All sums use float64.
"""
import numpy as np
from numba import njit


MODES = ("plain", "shared", "independent", "uniform", "extra", "quadratic",
         "delete", "delete_half")
PLAIN, SHARED, INDEPENDENT, UNIFORM, EXTRA, QUADRATIC, DELETE, DELETE_HALF = range(8)


@njit(cache=True, inline="always")
def _value(g, h, l2):
    # With L2=0 and singleton leaves, deletion leaves an empty child.
    d = h+l2
    return g*g/d if d > 0. else 0.


@njit(cache=True)
def _deletion_score(bins, ids, g, h, j, b, q, gl, hl, gr, hr, l2, parent_without,
                    half, incumbent):
    """Minimum over no deletion and each single-row deletion, with frozen g,h.

    Only used to compare against an earlier candidate. On early rejection
    return the incumbent so a strict comparison always keeps the earlier tie.
    """
    left, right = _value(gl, hl, l2), _value(gr, hr, l2)
    result = q
    for pos in range(len(ids)):
        i = ids[pos]
        if bins[i, j] <= b:
            after = _value(gl-g[i], hl-h[i], l2) + right - parent_without[pos]
        else:
            after = left + _value(gr-g[i], hr-h[i], l2) - parent_without[pos]
        trial = .5*(q+after) if half else after
        if trial <= incumbent:
            return incumbent
        if trial < result:
            result = trial
    return result


@njit(cache=True)
def select(bins, ids, g, h, xi, k, mode, eps, tau, l2, nmin, hmin, draws):
    """Return (feature, cut, chosen_Q, queue, Qmax, admitted, feasible, plain_j, plain_b).

    bins: uint8[n,p] in [0,k), ids: unique int64 row indices in this node.
    Cut b sends bins[i,j] <= b left. Skip empty bins for distinct partitions.
    g,h: float64[n] gradients and nonnegative Hessians, not pre-summed.
    xi: standard normal float64[n] for shared and quadratic, else empty(0).
    draws: float64[p,k] (last column unused) or [p,k-1]. Supply independent
    standard normals for independent, iid continuous priorities for uniform
    and extra. Larger priorities win. Otherwise use empty((0,0)).
    mode: integer index into MODES. eps in [0,1] and tau >= 0.

    feasible counts all structurally eligible cuts before checking Q>0.
    admitted counts the positive Q within eps of Qmax (also for plain),
    all positive Q for deletion, or positive sampled cuts for extra.
    Qmax is the ordinary maximum floored at zero. Missing IDs are -1.
    Queue uses unperturbed chosen_Q even when the noisy winner is negative.
    Deletion modes instead require positive J and queue by J. Unperturbed
    leaf updates must always use the full data in each selected child.
    Strict comparisons prefer the earliest feature and then lowest cut.
    """
    n, p = bins.shape
    size = len(ids)
    if (k < 1 or k > 256 or mode < PLAIN or mode > DELETE_HALF or nmin < 1
            or not 0. <= eps <= 1. or not np.isfinite(tau) or tau < 0.
            or not np.isfinite(l2) or l2 < 0. or not np.isfinite(hmin) or hmin < 0.):
        raise ValueError("Invalid kernel settings")
    noisy = mode == SHARED or mode == INDEPENDENT or mode == QUADRATIC
    stochastic = (noisy and tau > 0. or mode == UNIFORM) and eps > 0.
    use_rows = stochastic and (mode == SHARED or mode == QUADRATIC)
    use_draws = mode == EXTRA or (stochastic and (mode == INDEPENDENT or mode == UNIFORM))
    deleting = mode == DELETE or mode == DELETE_HALF
    if len(g) != n or len(h) != n or (use_rows and len(xi) != n):
        raise ValueError("Row vectors must align with the full table")
    if use_draws and (draws.shape[0] != p or draws.shape[1] < k-1):
        raise ValueError("Expected candidate priorities with shape (p,k) or (p,k-1)")
    if size < 2*nmin or k == 1 or p == 0:
        return -1, -1, 0., 0., 0., 0, 0, -1, -1

    # Store only node-local W to avoid square roots per feature.
    w = np.empty(size if use_rows else 0, dtype=np.float64)
    gp, hp, wp = 0., 0., 0.
    for pos in range(size):
        i = ids[pos]
        if i < 0 or i >= n:
            raise ValueError("Invalid node row index")
        if not np.isfinite(g[i]) or not np.isfinite(h[i]) or h[i] < 0.:
            raise ValueError("Invalid row derivatives")
        gp += g[i]
        hp += h[i]
        if use_rows:
            if not np.isfinite(xi[i]):
                raise ValueError("Invalid row noise")
            w[pos] = np.sqrt(h[i])*xi[i]
            wp += w[pos]
    if hp <= 0. and l2 == 0.:
        return -1, -1, 0., 0., 0., 0, 0, -1, -1
    qp, ap = _value(gp, hp, l2), gp/(hp+l2)
    # Pass 1: the identical ordinary search for every mode. No RNG calls,
    # no fastmath, no tolerance around the fixed acceptance threshold zero.
    hist = np.empty((k, 4), dtype=np.float64)
    cap = p*(k-1) if mode != EXTRA else 0
    qvals = np.empty(cap, dtype=np.float64)
    locs = np.empty(cap if stochastic or deleting else 0, dtype=np.int64)
    sums = np.empty((len(locs), 3), dtype=np.float64)
    plain_j, plain_b, qmax = -1, -1, 0.
    pick_j, pick_b, selected = -1, -1, 0.
    feasible, count, admitted = 0, 0, 0
    for j in range(p):
        hist.fill(0.)
        for pos in range(size):
            i = ids[pos]
            b = bins[i, j]
            if b >= k or b < 0:
                raise ValueError("Bin out of range")
            hist[b, 0] += 1.
            hist[b, 1] += g[i]
            hist[b, 2] += h[i]
            if use_rows:
                hist[b, 3] += w[pos]
        nl, gl, hl, wl = 0., 0., 0., 0.
        sampled, sampled_q, top = -1, 0., -np.inf
        for b in range(k-1):
            if hist[b, 0] == 0.:
                continue
            nl += hist[b, 0]
            gl += hist[b, 1]
            hl += hist[b, 2]
            wl += hist[b, 3]
            if nl < nmin or size-nl < nmin:
                continue
            hr = max(0., hp-hl)
            if hl < hmin or hr < hmin or hl+l2 <= 0. or hr+l2 <= 0.:
                continue
            feasible += 1
            q = _value(gl, hl, l2) + _value(gp-gl, hr, l2) - qp
            if q > qmax:
                plain_j, plain_b, qmax = j, b, q
            if mode == EXTRA:
                # The draw does not depend on q, including its sign.
                if not np.isfinite(draws[j, b]):
                    raise ValueError("Invalid candidate priority")
                if draws[j, b] > top:
                    sampled, sampled_q, top = b, q, draws[j, b]
            elif q > 0.:
                qvals[count] = q
                if stochastic or deleting:
                    locs[count] = j*k+b
                    sums[count, 0] = gl
                    sums[count, 1] = hl
                    sums[count, 2] = wl
                count += 1
        if mode == EXTRA and sampled_q > 0.:
            admitted += 1
            if sampled_q > selected:
                pick_j, pick_b, selected = j, sampled, sampled_q

    if mode == EXTRA:
        return pick_j, pick_b, selected, selected, qmax, admitted, feasible, plain_j, plain_b
    cutoff = (1.-eps)*qmax
    if not stochastic and not deleting:
        for i in range(count):
            if qvals[i] >= cutoff:
                admitted += 1
        return plain_j, plain_b, qmax, qmax, qmax, admitted, feasible, plain_j, plain_b

    # Pass 2. A nonpositive ordinary winner stops *before* perturbation.
    # Deletion never increases gain, so Q bounds J from above even before
    # looking at the first row. Cache the parent cost with each row removed.
    parent_without = np.empty(size if deleting else 0, dtype=np.float64)
    if deleting:
        for pos in range(size):
            i = ids[pos]
            parent_without[pos] = _value(gp-g[i], hp-h[i], l2)
    best = 0. if deleting else -np.inf
    for index in range(count):
        q = qvals[index]
        if not deleting and q < cutoff:
            continue
        admitted += 1
        if deleting and q <= best:
            continue
        j, b = locs[index]//k, locs[index] % k
        gl, hl = sums[index, 0], sums[index, 1]
        gr, hr = gp-gl, max(0., hp-hl)
        if use_draws and not np.isfinite(draws[j, b]):
            raise ValueError("Invalid candidate priority")
        if deleting:
            score = _deletion_score(bins, ids, g, h, j, b, q, gl, hl, gr, hr, l2,
                                    parent_without, mode == DELETE_HALF, best)
        elif mode == UNIFORM:
            score = draws[j, b]
        elif mode == INDEPENDENT:
            dl, dr = gl/(hl+l2)-ap, gr/(hr+l2)-ap
            score = q+2.*tau*np.sqrt(hl*dl*dl+hr*dr*dr)*draws[j, b]
        else:
            wl = sums[index, 2]
            wr = wp-wl
            if mode == SHARED:
                score = q+2.*tau*((gl/(hl+l2)-ap)*wl + (gr/(hr+l2)-ap)*wr)
            else:  # QUADRATIC: exact perturbed gain, Hessians held fixed.
                score = (_value(gl+tau*wl, hl, l2) + _value(gr+tau*wr, hr, l2)
                         - _value(gp+tau*wp, hp, l2))
        if score > best:
            pick_j, pick_b, selected, best = j, b, q, score
    queue = best if deleting else selected
    return pick_j, pick_b, selected, queue, qmax, admitted, feasible, plain_j, plain_b

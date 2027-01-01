"""Newton score with unit-level variance computed by a sweep over ordered bins."""
import math

import numpy as np

from ..canopy_paths.kernel import _add, _totals
from ..direction_kernel import njit
from ..pooled_paths.kernel import _divide, EPS
from ..weave_paths.kernel import contrast, select, eligible


@njit(inline="always")
def information(v, variance, factor):
    # Negative sentinel selects the local rule. Positive values are fixed controls.
    if factor > 0.:
        return factor
    return 1. if variance <= v else v/variance


@njit(cache=True)
def accumulate(hist, sizes, x, rows, lo, hi, g, h, reg, minimum, sums,
               unit, load, scratch, factor, mask, fields):
    """For every threshold, track squared prefix loads and their product with totals.

    Each row enters the prefix once per feature. Empty bins still contribute a
    candidate for the other parents sharing this threshold. Arrays are reused.
    """
    heads, following, totals, left = scratch
    total2 = 0.
    if factor < 0.:
        for i in range(lo, hi):
            totals[unit[rows[i]]] = 0.
        for i in range(lo, hi):
            k = rows[i]
            u, b = unit[k], load[k]
            total2 += b*(2.*totals[u]+b)
            totals[u] += b
    for j in range(len(sizes)):
        if not mask[fields[j]] or sizes[j] == 0:
            continue
        if factor < 0.:
            for t in range(sizes[j]+1):
                heads[t] = -1
            for i in range(lo, hi):
                k = rows[i]
                t = x[k, j]
                following[k] = heads[t]
                heads[t] = k
                left[unit[k]] = 0.
        m, s, r = 0, 0., 0.
        norm, cross = 0., 0.
        for t in range(sizes[j]):
            m += int(hist[j, t, 0])
            if hi-lo-m < minimum:
                break
            s += hist[j, t, 1]
            r += hist[j, t, 2]
            if factor < 0.:
                k = heads[t]
                while k != -1:
                    b, u = load[k], unit[k]
                    norm += b*(2.*left[u]+b)
                    cross += b*totals[u]
                    left[u] += b
                    k = following[k]
            if m < minimum or r <= EPS or h-r <= EPS:
                continue
            q = r/h
            v = r*((h-r)/h)
            a = information(v, norm+q*(q*total2-2.*cross), factor)
            z = (g*q-s)*a
            v *= a
            d = reg+v
            sums[j, t, 0] += z*z/d
            sums[j, t, 1] += z
            sums[j, t, 2] += d
            sums[j, t, 3] += v
            sums[j, t, 4] += v/d


@njit(cache=True)
def chosen(rows, lo, mid, hi, q, unit, load, tmp, v, factor):
    """Reconstruct the selected variance independently from the partition."""
    if factor > 0.:
        return factor
    for i in range(lo, hi):
        tmp[unit[rows[i]]] = 0.
    for i in range(lo, hi):
        k = rows[i]
        tmp[unit[k]] += load[k]*((1. if i >= mid else 0.)-q)
    var = 0.
    for i in range(lo, hi):
        u = unit[rows[i]]
        var += tmp[u]*tmp[u]
        tmp[u] = 0.
    return information(v, var, factor)


@njit(cache=True)
def advance(raw, update, y, weight):
    total = mass = 0.
    for i in range(len(y)):
        raw[i] += update[i]
        z = raw[i]*(1.-2.*y[i])
        total += weight[i]*(max(z, 0.)+math.log1p(math.exp(-abs(z))))
        mass += weight[i]
    return total/mass


@njit(cache=True)
def grow(x, sizes, y, raw, rules, values, reg, minimum, rate, prior, stabilizer,
         fields, energy, tau, masks, workspace, trace, kappa, defer, unit, weight, multiplier, scratch):
    hist, sums, queue, totals = workspace
    n = len(y)
    rows = np.arange(n)
    grad, hess = np.empty(n), np.empty(n)
    load = np.empty(n)
    for i in range(n):
        e = math.exp(-abs(raw[i]))
        p = (1. if raw[i] >= 0. else e)/(1.+e)
        grad[i] = weight[i]*(y[i]-p-stabilizer*(raw[i]-prior))
        curve = e/((1.+e)*(1.+e))+stabilizer
        hess[i] = weight[i]*curve
        load[i] = weight[i]*math.sqrt(curve)
    queue[0, 0] = (0, 0, n, 0)
    active = 1
    for layer in range(len(trace)):
        if not active:
            break
        here, after = layer % 2, 1-layer % 2
        sums.fill(0.)
        for i in range(active):
            k, lo, hi, waited = queue[here, i]
            hist.fill(0.)
            _add(hist, x, grad, hess, rows, lo, hi, 1)
            g, h = _totals(hist)
            totals[i, 0], totals[i, 1] = g, h
            if layer == 0:
                values[0] = rate*g/(h+reg)
            accumulate(hist, sizes, x, rows, lo, hi, g, h, reg, minimum, sums,
                       unit, load, scratch, multiplier, masks[layer], fields)
        a, t, gain, score, scale = select(sums, sizes, fields, energy, tau, masks[layer], kappa)
        mu, fraction, r, noise = 0., 1., 0., 0.
        if score > EPS:
            q0, z0, d0, v0, df0 = sums[a, t]
            _, mu, fraction, r, noise = contrast(q0, z0, d0, v0, df0, kappa)
        used, next_count, added = 0, 0, 0.
        smallest = 1.
        more = layer+1 < len(trace)
        for i in range(active):
            k, lo, hi, waited = queue[here, i]
            g, h = totals[i, 0], totals[i, 1]
            if score <= EPS or not eligible(x, rows, lo, hi, g, h, minimum, a, t, grad, hess, kappa):
                if defer and more and hi-lo >= 2*minimum:
                    queue[after, next_count] = (k, lo, hi, 1)
                    next_count += 1
                    trace[layer, 12] += 1
                else:
                    for j in range(lo, hi):
                        raw[rows[j]] += values[k]
                continue
            mid, gr, hr = _divide(x, rows, lo, hi, a, t, a, t, 12, grad, hess)
            if min(mid-lo, hi-mid) < minimum:
                raise ArithmeticError("Inconsistent partition")
            q = hr/h
            v = hr*(1.-q)
            alpha = chosen(rows, lo, mid, hi, q, unit, load, scratch[3], v, multiplier)
            d = reg+alpha*v
            local = alpha*(gr-q*g)/d
            trace[layer, 14] += alpha
            smallest = min(smallest, alpha)
            trace[layer, 15] = smallest
            trace[layer, 16] += int(alpha < 1.-1.e-10)
            trace[layer, 17] += v
            trace[layer, 18] += alpha*v
            jump = scale*(local if fraction == 1. else mu+fraction*(local-mu))
            added += d*jump*jump
            used += 1
            trace[layer, 13] += waited
            rules[k, 0], rules[k, 1], rules[k, 2] = a, t, a
            rules[k, 3], rules[k, 4] = t, 12
            for side in range(2):
                start, stop = (lo, mid) if side == 0 else (mid, hi)
                child = 2*k+1+side
                values[child] = values[k]+rate*(side-q)*jump
                if more and stop-start >= 2*minimum:
                    queue[after, next_count] = (child, start, stop, 0)
                    next_count += 1
                else:
                    for j in range(start, stop):
                        raw[rows[j]] += values[child]
        if used:
            if not math.isfinite(added) or abs(added-scale*scale*gain) > 1.e-7*(1.+added):
                raise ArithmeticError("Deployed energy disagrees with histogram")
            f = fields[a]
            trace[layer, 0], trace[layer, 1], trace[layer, 2] = used, a, t
            trace[layer, 3], trace[layer, 4], trace[layer, 5] = gain, score, scale
            trace[layer, 6], trace[layer, 7] = energy[f], added
            trace[layer, 8], trace[layer, 9] = mu, fraction
            trace[layer, 10], trace[layer, 11] = r, noise
            energy[f] += added
        active = next_count

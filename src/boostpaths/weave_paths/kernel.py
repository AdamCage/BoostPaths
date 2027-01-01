"""A common threshold, a noise-scaled penalty on heterogeneous slopes and deferred nodes."""
import math

import numpy as np

from ..canopy_paths.kernel import _add, _totals
from ..direction_kernel import njit
from ..energy_paths.kernel import profile
from ..pooled_paths.kernel import _divide, EPS


@njit(inline="always")
def contrast(q, z, d, v, df, kappa):
    """Input sums of z_i^2/d_i, z_i, d_i, v_i and v_i/d_i on supported nodes."""
    if d <= 0.:
        return 0., 0., 1., 0., 0.
    mu = z/d
    common = z*mu
    r = max(0., q-common)
    noise = max(0., df-v/d)
    if kappa == 0. or noise == 0.:
        return q, mu, 1., r, noise
    residual = max(0., math.sqrt(r)-kappa*math.sqrt(noise))
    return common+residual*residual, mu, (residual/math.sqrt(r) if r else 0.), r, noise


@njit(cache=True)
def accumulate(hist, sizes, n, g, h, reg, minimum, sums):
    for j in range(len(sizes)):
        m, s, r = 0, 0., 0.
        for t in range(sizes[j]):
            m += int(hist[j, t, 0])
            s += hist[j, t, 1]
            r += hist[j, t, 2]
            if n-m < minimum:
                break
            if m < minimum or r <= EPS or h-r <= EPS:
                continue
            z = g*(r/h)-s
            v = r*((h-r)/h)
            d = reg+v
            sums[j, t, 0] += z*z/d
            sums[j, t, 1] += z
            sums[j, t, 2] += d
            sums[j, t, 3] += v
            sums[j, t, 4] += v/d


@njit(cache=True)
def select(sums, sizes, fields, energy, tau, mask, kappa):
    best, factor, raw = 0., 0., 0.
    col, cut = -1, -1
    for a in range(len(sizes)):
        f = fields[a]
        if not mask[f]:
            continue
        gain, pos = best, -1
        for t in range(sizes[a]):
            if sums[a, t, 0] <= gain:
                continue
            q, z, d, v, df = sums[a, t]
            trial = contrast(q, z, d, v, df, kappa)[0]
            if trial > gain:
                gain, pos = trial, t
        if pos >= 0:
            score, scale = profile(gain, energy[f], tau)
            if score > best:
                best, factor, raw = score, scale, gain
                col, cut = a, pos
    return col, cut, raw, best, factor


@njit(cache=True)
def eligible(x, rows, lo, hi, g, h, minimum, a, t, grad, hess, kappa):
    count, gr, hr = 0, 0., 0.
    for i in range(lo, hi):
        k = rows[i]
        if x[k, a] > t:
            count += 1
            gr += grad[k]
            hr += hess[k]
    # At zero penalty match the independent solver, which omits exact zero jumps.
    return (min(count, hi-lo-count) >= minimum and min(hr, h-hr) > EPS
            and (kappa > 0. or gr != g*(hr/h)))


@njit(cache=True)
def grow(x, sizes, y, raw, rules, values, reg, minimum, rate, prior, stabilizer,
         fields, energy, tau, masks, workspace, trace, kappa, defer):
    hist, sums, queue, totals = workspace
    n = len(y)
    rows = np.arange(n)
    grad, hess = np.empty(n), np.empty(n)
    for i in range(n):
        e = math.exp(-abs(raw[i]))
        p = (1. if raw[i] >= 0. else e)/(1.+e)
        grad[i] = y[i]-p-stabilizer*(raw[i]-prior)
        hess[i] = e/((1.+e)*(1.+e))+stabilizer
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
            accumulate(hist, sizes, hi-lo, g, h, reg, minimum, sums)
        a, t, gain, score, scale = select(sums, sizes, fields, energy, tau, masks[layer], kappa)
        mu, fraction, r, noise = 0., 1., 0., 0.
        if score > EPS:
            q0, z0, d0, v0, df0 = sums[a, t]
            _, mu, fraction, r, noise = contrast(q0, z0, d0, v0, df0, kappa)
        used, next_count, added = 0, 0, 0.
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
            d = reg+hr*(1.-q)
            local = (gr-q*g)/d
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

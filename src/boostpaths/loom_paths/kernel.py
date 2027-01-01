"""Overlapping group penalty in the diagonal metric of centered Newton jumps."""
import math

import numpy as np

from ..canopy_paths.kernel import _add, _totals
from ..direction_kernel import njit
from ..pooled_paths.kernel import _choice, _divide, EPS
from ..shared_paths.kernel import _axes


from ..energy_paths.kernel import profile


@njit(cache=True)
def overlap(gain, ea, eb, tau):
    """Split squared mass evenly across the two fields and charge both roots."""
    if tau == 0. or gain <= 0.:
        return gain, 1.
    a = math.sqrt(gain)
    lo, hi = max(0., a-tau*math.sqrt(2.)), a
    if ea == 0. and eb == 0.:
        return lo*lo, lo/a
    if (ea == 0. or eb == 0.) and a <= tau/math.sqrt(2.):
        return 0., 0.
    for _ in range(50):
        r = (lo+hi)*.5
        now = .5*r*r
        ca, cb = math.sqrt(ea+now), math.sqrt(eb+now)
        if r*(1.+.5*tau*(1./ca+1./cb)) < a:
            lo = r
        else:
            hi = r
    r = (lo+hi)*.5
    now = .5*r*r
    cost = tau*r*r*(1./(math.sqrt(ea+now)+math.sqrt(ea)) +
                    1./(math.sqrt(eb+now)+math.sqrt(eb)))
    return r*(2.*a-r)-cost, r/a


@njit(cache=True)
def select(scores, parents, charges, energy, tau, mask):
    best, factor, raw = 0., 0., 0.
    col, cut = -1, -1
    for a in range(len(parents)):
        i, j = parents[a]
        if not (mask[i] and mask[j]):
            continue
        t = np.argmax(scores[a])
        gain = scores[a, t]
        if gain <= best:
            continue
        i, j = charges[a]
        if i == j:
            score, scale = profile(gain, energy[i], tau)
        else:
            score, scale = overlap(gain, energy[i], energy[j], tau)
        if score > best:
            best, factor, raw = score, scale, gain
            col, cut = a, t
    return col, cut, raw, best, factor


@njit(cache=True)
def grow(x, sizes, y, raw, rules, values, reg, minimum, rate, prior, stabilizer,
         parents, charges, energy, tau, masks, workspace, trace):
    hist, scores, queue, totals = workspace
    n = len(y)
    rows = np.arange(n)
    grad, hess = np.empty(n), np.empty(n)
    for i in range(n):
        e = math.exp(-abs(raw[i]))
        p = (1. if raw[i] >= 0. else e)/(1.+e)
        grad[i] = y[i]-p-stabilizer*(raw[i]-prior)
        hess[i] = e/((1.+e)*(1.+e))+stabilizer
    queue[0, 0, 0], queue[0, 0, 1], queue[0, 0, 2] = 0, 0, n
    active = 1
    for layer in range(len(trace)):
        if active == 0:
            break
        here, after = layer % 2, 1-layer % 2
        scores.fill(0.)
        for i in range(active):
            k, lo, hi = queue[here, i]
            hist.fill(0.)
            _add(hist, x, grad, hess, rows, lo, hi, 1)
            g, h = _totals(hist)
            totals[i, 0], totals[i, 1] = g, h
            if layer == 0:
                values[0] = rate*g/(h+reg)
            _axes(hist, sizes, hi-lo, g, h, reg, minimum, scores)
        a, t, gain, score, scale = select(scores, parents, charges, energy, tau, masks[layer])
        used, next_count, added = 0, 0, 0.
        for i in range(active):
            k, lo, hi = queue[here, i]
            g, h = totals[i, 0], totals[i, 1]
            if score <= EPS or not _choice(x, rows, lo, hi, g, h, reg, minimum,
                                          0., 0., a, t, 0., grad, hess):
                for j in range(lo, hi):
                    raw[rows[j]] += values[k]
                continue
            mid, gr, hr = _divide(x, rows, lo, hi, a, t, a, t, 12, grad, hess)
            if min(mid-lo, hi-mid) < minimum:
                raise ArithmeticError("Inconsistent partition")
            q = hr/h
            d = reg+hr*(1.-q)
            jump = scale*(gr-q*g)/d
            added += d*jump*jump
            used += 1
            rules[k, 0], rules[k, 1], rules[k, 2] = a, t, a
            rules[k, 3], rules[k, 4] = t, 12
            for side in range(2):
                start, stop = (lo, mid) if side == 0 else (mid, hi)
                child = 2*k+1+side
                values[child] = values[k]+rate*(side-q)*jump
                if layer+1 < len(trace) and stop-start >= 2*minimum:
                    queue[after, next_count, 0] = child
                    queue[after, next_count, 1] = start
                    queue[after, next_count, 2] = stop
                    next_count += 1
                else:
                    for j in range(start, stop):
                        raw[rows[j]] += values[child]
        if used:
            if not math.isfinite(added) or abs(added-scale*scale*gain) > 1.e-7*(1.+added):
                raise ArithmeticError("Deployed energy disagrees with histogram")
            f, other = charges[a]
            trace[layer, 0], trace[layer, 1], trace[layer, 2] = used, a, t
            trace[layer, 3], trace[layer, 4], trace[layer, 5] = gain, score, scale
            trace[layer, 6], trace[layer, 7] = energy[f], added
            trace[layer, 8] = energy[other]
            if f == other:
                energy[f] += added
            else:
                energy[f] += .5*added
                energy[other] += .5*added
        active = next_count

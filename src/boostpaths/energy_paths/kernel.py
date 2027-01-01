"""Group penalty in the diagonal metric of centered Newton jumps."""
import math

import numpy as np

from ..canopy_paths.kernel import _add, _totals
from ..direction_kernel import njit
from ..pooled_paths.kernel import _choice, _divide, EPS
from ..shared_paths.kernel import _axes


@njit(cache=True)
def profile(gain, energy, tau):
    """Return profiled gain and fraction of the ordinary Newton jump."""
    if gain <= 0. or tau == 0.:
        return gain, 1.
    q = math.sqrt(gain)
    if energy == 0.:
        r = max(0., q - tau)
        return r*r, r/q
    # r + tau*r/hypot(sqrt(E), r) = q. The derivative is >= 1.
    lo, hi = max(0., q - tau), q
    for _ in range(50):
        r = .5*(lo+hi)
        if r + tau*r/math.sqrt(energy+r*r) < q:
            lo = r
        else:
            hi = r
    r = .5*(lo+hi)
    toll = 2.*tau*r*r/(math.sqrt(energy+r*r)+math.sqrt(energy))
    return r*(2.*q-r) - toll, r/q


@njit(cache=True)
def select(scores, groups, energy, tau, penalty):
    """Scores increase with raw gain within a field, including across binnings."""
    best, factor, raw = 0., 0., 0.
    col, cut = -1, -1
    for a in range(len(groups)):
        t = np.argmax(scores[a])
        gain = scores[a, t]
        if gain <= best:
            continue
        past = energy[groups[a]]
        if penalty == 1:  # pay once, without scaling the jump
            score, scale = gain - (tau*tau if past == 0. else 0.), 1.
        else:
            score, scale = profile(gain, past if penalty == 0 else 0., tau)
        if score > best:
            best, factor, raw = score, scale, gain
            col, cut = a, t
    return col, cut, raw, best, factor


@njit(cache=True)
def grow(x, sizes, y, raw, rules, values, reg, minimum, rate, prior, stabilizer,
         groups, energy, tau, penalty, masks, workspace, trace):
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
        for a in range(len(groups)):
            if not masks[layer, groups[a]]:
                scores[a].fill(0.)
        a, t, gain, score, scale = select(scores, groups, energy, tau, penalty)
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
            f = groups[a]
            trace[layer, 0], trace[layer, 1], trace[layer, 2] = used, a, t
            trace[layer, 3], trace[layer, 4], trace[layer, 5] = gain, score, scale
            trace[layer, 6], trace[layer, 7] = energy[f], added
            energy[f] += added
        active = next_count

"""Profile one train-only table direction at every candidate cut in a tree level."""
import math

import numpy as np

from ..direction_kernel import njit
from ..energy_paths.kernel import profile as charge
from ..pooled_paths.kernel import _divide, EPS


@njit(cache=True)
def accumulate(hist, sizes, n, g, h, hb, reg, minimum, step, sums):
    """Three sums for the profiled problem and one extra score for the after control."""
    for j in range(len(sizes)):
        m, s, r, w = 0, 0., 0., 0.
        for t in range(sizes[j]):
            m += int(hist[j, t, 0])
            s += hist[j, t, 1]
            r += hist[j, t, 2]
            w += hist[j, t, 3]
            if n-m < minimum:
                break
            if m < minimum or min(r, h-r) <= EPS:
                continue
            q = r/h
            z, c = q*g-s, q*hb-w
            inv = 1./(reg+r*(1.-q))
            ell = z-step*c
            sums[j, t, 0] += ell*ell*inv
            sums[j, t, 1] += c*ell*inv
            sums[j, t, 2] += c*c*inv
            sums[j, t, 3] += z*z*inv


@njit(cache=True, inline="always")
def solve(base, mixed, coupling, after, a, mode):
    if mode == 0:
        return after, 0.
    if mode == 1:
        return base, 0.
    if a <= coupling:
        raise ArithmeticError("Nonpositive Schur complement")
    shift = mixed/(a-coupling)
    return base+mixed*shift, shift


@njit(cache=True)
def select(sums, sizes, fields, energy, tau, mask, a, mode):
    best, factor, raw, adjust = 0., 0., 0., 0.
    col, cut = -1, -1
    for j in range(len(sizes)):
        f = fields[j]
        if not mask[f]:
            continue
        gain, pos, shift = best, -1, 0.
        for t in range(sizes[j]):
            q, r, s, u = sums[j, t]
            trial, move = solve(q, r, s, u, a, mode)
            if trial > gain:
                gain, pos, shift = trial, t, move
        if pos >= 0:
            score, scale = charge(gain, energy[f], tau)
            if score > best:
                best, factor, raw, adjust = score, scale, gain, shift
                col, cut = j, pos
    return col, cut, raw, best, factor, adjust


@njit(cache=True)
def _fill(hist, x, grad, hess, hb, rows, lo, hi):
    hist.fill(0.)
    g, h, k = 0., 0., 0.
    for i in range(lo, hi):
        r = rows[i]
        g += grad[r]
        h += hess[r]
        k += hb[r]
        for j in range(x.shape[1]):
            b = x[r, j]
            hist[j, b, 0] += 1.
            hist[j, b, 1] += grad[r]
            hist[j, b, 2] += hess[r]
            hist[j, b, 3] += hb[r]
    return g, h, k


@njit(cache=True)
def grow(x, sizes, y, raw, signal, rules, values, reg, minimum, rate, prior, stabilizer,
         fields, energy, tau, masks, workspace, trace, mode, ridge):
    """One tree plus one coefficient step. Modes 0/1/2 are after/residual/profile."""
    hist, sums, queue, totals = workspace
    n = len(y)
    rows = np.arange(n)
    grad, hess, hb = np.empty(n), np.empty(n), np.empty(n)
    a, b, total_g, total_h, total_hb = ridge, 0., 0., 0., 0.
    for i in range(n):
        e = math.exp(-abs(raw[i]))
        p = (1. if raw[i] >= 0. else e)/(1.+e)
        grad[i] = y[i]-p-stabilizer*(raw[i]-prior)
        hess[i] = e/((1.+e)*(1.+e))+stabilizer
        hb[i] = hess[i]*signal[i]
        a += hb[i]*signal[i]
        b += grad[i]*signal[i]
        total_g += grad[i]
        total_h += hess[i]
        total_hb += hb[i]
    root = total_g/(total_h+reg)
    b -= root*total_hb
    values[0] = rate*root
    queue[0, 0] = (0, 0, n, 0)
    active = 1
    for layer in range(len(trace)):
        if not active:
            break
        here, after = layer % 2, 1-layer % 2
        step = b/a
        sums.fill(0.)
        for i in range(active):
            k, lo, hi, waited = queue[here, i]
            g, h, t0 = _fill(hist, x, grad, hess, hb, rows, lo, hi)
            totals[i] = (g, h, t0)
            accumulate(hist, sizes, hi-lo, g, h, t0, reg, minimum, step, sums)
        j, t, gain, score, scale, shift = select(
            sums, sizes, fields, energy, tau, masks[layer], a, mode)
        if score > EPS and mode == 2:
            # Counterfactuals at this exact state, before updating any jump or account.
            for alt in range(2):
                f, cut, _, _, _, _ = select(sums, sizes, fields, energy, tau, masks[layer], a, alt)
                trace[layer, 12+alt] = int(j != f or t != cut)
                trace[layer, 14+alt] = int(f < 0 or fields[j] != fields[f])
        used, next_count, added, cross = 0, 0, 0., 0.
        more = layer+1 < len(trace)
        for i in range(active):
            k, lo, hi, waited = queue[here, i]
            g, h, t0 = totals[i]
            count, hr, br = 0, 0., 0.
            if score > EPS:
                for r in range(lo, hi):
                    idx = rows[r]
                    if x[idx, j] > t:
                        count += 1
                        hr += hess[idx]
                        br += hb[idx]
            if min(count, hi-lo-count) < minimum or min(hr, h-hr) <= EPS:
                if more and hi-lo >= 2*minimum:
                    queue[after, next_count] = (k, lo, hi, 1)
                    next_count += 1
                else:
                    for r in range(lo, hi):
                        raw[rows[r]] += values[k]
                continue
            mid, gr, hr = _divide(x, rows, lo, hi, j, t, j, t, 12, grad, hess)
            q = hr/h
            z, c, d = gr-q*g, br-q*t0, reg+hr*(1.-q)
            ell = z-step*c if mode else z
            jump = scale*(ell+c*shift)/d
            added += d*jump*jump
            cross += c*jump
            used += 1
            trace[layer, 11] += waited
            rules[k, 0], rules[k, 1], rules[k, 2] = j, t, j
            rules[k, 3], rules[k, 4] = t, 12
            for side in range(2):
                start, stop = (lo, mid) if side == 0 else (mid, hi)
                child = 2*k+1+side
                values[child] = values[k]+rate*(side-q)*jump
                if more and stop-start >= 2*minimum:
                    queue[after, next_count] = (child, start, stop, 0)
                    next_count += 1
                else:
                    for r in range(start, stop):
                        raw[rows[r]] += values[child]
        if used:
            b -= cross
            if mode == 2:
                added -= cross*cross/a
            if not math.isfinite(added) or abs(added-scale*scale*gain) > 1.e-7*(1.+added):
                raise ArithmeticError("Inconsistent level norm")
            f = fields[j]
            trace[layer, 0], trace[layer, 1], trace[layer, 2] = used, j, t
            trace[layer, 3], trace[layer, 4], trace[layer, 5] = gain, score, scale
            trace[layer, 6], trace[layer, 7] = energy[f], added
            trace[layer, 8], trace[layer, 9] = sums[j, t, 2]/a, shift*sums[j, t, 1]
            trace[layer, 10] = step
            energy[f] += added
        active = next_count
    delta = rate*b/a
    for i in range(n):
        raw[i] += delta*signal[i]
    return delta

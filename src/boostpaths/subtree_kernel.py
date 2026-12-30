"""Integrate sibling contrasts, then average the resulting logits over rooted prunings."""
import math

import numpy as np

from .direction_kernel import njit


@njit(cache=True)
def contrast(g, h, ridge, power):
    """Gaussian integral restricted to h-perp, without constructing its basis."""
    mass, norm, numer, denom, det = 0, 0., 0., 0., 0.
    mu = np.zeros(len(h))
    for j in range(len(h)):
        mass += int(h[j] > 0.)
        den = ridge+power*h[j]
        norm += h[j]**2
        numer += h[j]*power*g[j]/den
        denom += h[j]**2/den
        det += math.log1p(power*h[j]/ridge)
    # A level with a single occupied child is a transparent address step.
    if mass < 2:
        return mu, 0., False
    det += math.log(ridge*denom/norm)
    q = 0.
    for j in range(len(h)):
        mu[j] = (power*g[j]-(numer/denom)*h[j])/(ridge+power*h[j])
        q += power*g[j]*mu[j]
    return mu, .5*(q-det), True


@njit(cache=True)
def messages(fanout, increments, evidence, active, prior, nested):
    """Breadth-first flat tree. The first increment is the common intercept step."""
    total = len(increments)
    logz = np.zeros(total)
    retain = np.ones(total)
    take, stop = math.log(prior), math.log1p(-prior)
    end = total
    size = 1
    for b in fanout:
        size *= b
    for level in range(len(fanout)-1, -1, -1):
        b = fanout[level]
        end -= size
        size //= b
        for parent in range(size):
            j = end-size+parent
            a = 0.
            for c in range(b):
                a += logz[end+b*parent+c]
            if not active[j]:
                logz[j] = a
            else:
                accept = take+evidence[j]
                if nested:
                    accept += a
                s = max(stop, accept)
                z = s+math.log1p(math.exp(-abs(accept-stop)))
                retain[j] = math.exp(accept-z)
                logz[j] = z if nested else z+a
    step = np.empty(total)
    step[0] = increments[0]
    offset, width = 0, 1
    for b in fanout:
        for parent in range(width):
            j = offset+parent
            for c in range(b):
                child = offset+width+b*parent+c
                step[child] = step[j]+retain[j]*increments[child]
                if nested:
                    retain[child] *= retain[j]
        offset += width
        width *= b
    return step[offset:].copy(), retain[:offset].copy(), logz[0]


@njit(cache=True)
def integrate(ids, fanout, g, h, ridge, power, prior, nested):
    """Expected raw step, unconditional gate weights and total log evidence."""
    width, offset = 1, 0
    for b in fanout:
        offset += width
        width *= b
    grad = np.zeros(offset+width)
    mass = np.zeros(len(grad))
    for i in range(len(ids)):
        grad[offset+ids[i]] += g[i]
        mass[offset+ids[i]] += h[i]
    evidence = np.zeros(offset)
    active = np.zeros(offset, np.bool_)
    delta = np.zeros(len(grad))
    for level in range(len(fanout)-1, -1, -1):
        b = fanout[level]
        width //= b
        for parent in range(width):
            j = offset-width+parent
            a = offset+b*parent
            for c in range(a, a+b):
                grad[j] += grad[c]
                mass[j] += mass[c]
            v, score, flag = contrast(grad[a:a+b], mass[a:a+b], ridge, power)
            delta[a:a+b] = v
            evidence[j] = score
            active[j] = flag
        offset -= width
    delta[0] = power*grad[0]/(ridge+power*mass[0])
    step, retain, logz = messages(fanout, delta, evidence, active, prior, nested)
    return step, retain, active, logz

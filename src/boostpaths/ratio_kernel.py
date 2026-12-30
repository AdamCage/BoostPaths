"""Likelihood-ratio weights for prunings of a fixed multiway routing table."""
import math

import numpy as np

from .direction_kernel import njit
from .subtree_kernel import contrast, messages


@njit(cache=True)
def _softplus(a):
    return max(0.,a)+math.log1p(math.exp(-abs(a)))


@njit(cache=True)
def candidate(ids, fanout, g, h, chosen, ridge, power):
    """Fit centered increments using only the supplied rows and fixed addresses."""
    width, offset = 1, 0
    for b in fanout:
        offset += width
        width *= b
    grad = np.zeros(offset+width)
    mass = np.zeros(len(grad))
    for i in chosen:
        index = offset+ids[i]
        grad[index] += g[i]
        mass[index] += h[i]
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
            v, _, flag = contrast(grad[a:a+b], mass[a:a+b], ridge, power)
            delta[a:a+b] = v
            active[j] = flag
        offset -= width
    delta[0] = power*grad[0]/(ridge+power*mass[0])
    return delta, active


@njit(cache=True)
def evidence(ids, fanout, f, y, score, proposed, active, scale):
    """Exact Bernoulli log likelihood *increments* at each internal node.

    The intercept is excluded. Conditioning on a reached node fixes its
    ancestor shifts, regardless of split decisions elsewhere in the tree.
    """
    total = len(proposed)
    shift = np.zeros(total)
    size, offset = 1, 0
    for b in fanout:
        for i in range(size):
            for k in range(b):
                c = offset+size+i*b+k
                shift[c] = shift[offset+i]+scale*proposed[c]
        offset += size
        size *= b
    out = np.zeros(len(active))
    for i in score:
        cell = ids[i]
        old = shift[offset+cell]
        # Softplus of the negative signed margin is stable for both labels.
        sign = 1.-2.*y[i]
        loss = _softplus(sign*(f[i]+old))
        width, start = size, offset
        for level in range(len(fanout)-1,-1,-1):
            b = fanout[level]
            cell //= b
            width //= b
            start -= width
            parent = start+cell
            if active[parent]:
                previous = _softplus(sign*(f[i]+shift[parent]))
                out[parent] += previous-loss
                loss = previous
    return out


@njit(cache=True)
def ratio(ids, fanout, f, y, g, h, discovery, score, fit, ridge, power, prior, scale):
    """Score proposed increments, then optionally refit coefficients on more rows.

    The normalizer pertains to the proposals, never to the refitted values.
    """
    proposal, active = candidate(ids, fanout, g, h, discovery, ridge, 1.)
    ll = evidence(ids, fanout, f, y, score, proposal, active, scale)
    delta, _ = candidate(ids, fanout, g, h, fit, ridge, power)
    # A branch with no candidate on the discovery rows remains transparent.
    width, offset = 1, 0
    for b in fanout:
        for parent in range(width):
            if not active[offset+parent]:
                a = offset+width+b*parent
                delta[a:a+b] = 0.
        offset += width
        width *= b
    step, retain, logz = messages(fanout, delta, ll, active, prior, True)
    return step, retain, active, logz

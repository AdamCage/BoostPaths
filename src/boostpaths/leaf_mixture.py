"""Independent terminal logits averaged over rooted prunings of one fixed map."""
import math

import numpy as np

from .direction_kernel import njit


@njit(cache=True)
def _scalar(g, h, ridge, power):
    if h == 0.0:
        return 0.0, 0.0
    mean = power * g / (ridge + power * h)
    score = 0.5 * (power * g * mean - math.log1p(power * h / ridge))
    return mean, score


@njit(cache=True)
def integrate(ids, fanout, g, h, ridge, power, prior):
    """Return expected leaf logits, marginal split probabilities, gate mask and log Z.

    Nodes are in breadth-first order. Inactive internal nodes pass through their
    reach probability. The log normalizer is relative to the single root fit.
    """
    if len(ids) != len(g) or len(ids) != len(h):
        raise ValueError("Mismatched row statistics")
    if not (ridge > 0.0 and power >= 0.0 and 0.0 <= prior <= 1.0):
        raise ValueError("Invalid mixture parameters")
    offset, width = 0, 1
    for b in fanout:
        if b < 1:
            raise ValueError("Empty level")
        offset += width
        width *= b
    total = offset + width
    grad = np.zeros(total)
    mass = np.zeros(total)
    for i in range(len(ids)):
        if not 0 <= ids[i] < width or h[i] < 0.0:
            raise ValueError("Invalid leaf address or curvature")
        grad[offset + ids[i]] += g[i]
        mass[offset + ids[i]] += h[i]

    # On ascent, step stores the conditional contribution from stopping here.
    step = np.zeros(total)
    evidence = np.zeros(total)
    active = np.zeros(offset, dtype=np.bool_)
    retain = np.ones(total)
    for j in range(offset, total):
        step[j], evidence[j] = _scalar(grad[j], mass[j], ridge, power)
    log_take = math.log(prior) if prior > 0.0 else -math.inf
    log_stop = math.log1p(-prior) if prior < 1.0 else -math.inf
    for level in range(len(fanout) - 1, -1, -1):
        b = fanout[level]
        width //= b
        for parent in range(width):
            j = offset - width + parent
            first = offset + parent * b
            occupied = 0
            for c in range(first, first + b):
                grad[j] += grad[c]
                mass[j] += mass[c]
                evidence[j] += evidence[c]
                occupied += int(mass[c] > 0.0)
            if occupied < 2:
                continue
            active[j] = True
            mean, score = _scalar(grad[j], mass[j], ridge, power)
            take = log_take + evidence[j]
            stop = log_stop + score
            small = math.exp(-abs(take - stop))
            evidence[j] = max(take, stop) + math.log1p(small)
            # Avoid subtracting the normalizer from a large log weight.
            scale = 1.0 / (1.0 + small)
            retain[j] = scale if take >= stop else small * scale
            step[j] = mean * (small * scale if take >= stop else scale)
        offset -= width

    # At descent the parent's contribution covers every leaf below it,
    # even if no estimation row reached that final address.
    for b in fanout:
        for parent in range(width):
            j = offset + parent
            first = offset + width + parent * b
            for c in range(first, first + b):
                step[c] = step[j] + retain[j] * step[c]
                retain[c] *= retain[j]
        offset += width
        width *= b
    _, baseline = _scalar(grad[0], mass[0], ridge, power)
    return step[offset:].copy(), retain[:offset].copy(), active, evidence[0] - baseline

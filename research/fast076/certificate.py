"""Uniform bounds for all linear combinations in K planes of fixed logits."""
from math import log, sqrt
from numbers import Integral

import numpy as np
from scipy.special import expit

from boostpaths.pulse_kernel import select


def penalty(k, alpha=0.05):
    """Chernoff bound for rank at most two, in units of ||delta|| / 2."""
    if not isinstance(k, Integral) or k < 1 or not 0 < alpha < 1:
        raise ValueError("Require k >= 1 and 0 < alpha < 1")
    t = log(k) - log(alpha)
    left, right = 2., 4*(1+t)
    for _ in range(60):
        w = (left + right) / 2
        if w - 2 - 2*log(w/2) < 2*t:
            left = w
        else:
            right = w
    return sqrt(right)


def choose(base, anchor, alternatives, y, alpha=0.05):
    """Apply the conservative rule to fresh labels at one frozen state.

    base already includes the scaled tree increment anchor. Each row of
    alternatives is a scaled challenger increment from the previous state.
    Returns the displacement relative to base and a lower bound in summed nats.
    """
    base, anchor, v, y = [np.asarray(a, dtype=float) for a in (base, anchor, alternatives, y)]
    if (base.ndim != 1 or not base.size or anchor.shape != base.shape or y.shape != base.shape
            or v.ndim != 2 or not len(v) or v.shape[1] != len(base)
            or not np.isin(y, [0, 1]).all() or not all(np.isfinite(a).all() for a in (base, anchor, v))):
        raise ValueError("Need finite, fixed logits, K by n proposals and binary labels")
    j, a, b, bound = select(y - expit(base), np.full_like(base, 0.25), anchor, v,
                             penalty(len(v), alpha), 0)
    return b*v[j] - a*anchor, bound

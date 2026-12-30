"""Two-dimensional risk majorization in coordinates (tree removed, proposal added)."""
from math import sqrt

import numpy as np

from .direction_kernel import njit


@njit(cache=True)
def _gain(a, b, g, h, x, y, z, penalty):
    norm2 = max(0.0, x*a*a + 2*y*a*b + z*b*b)
    return g*a + h*b - 0.5*norm2 - penalty*sqrt(norm2)


@njit(cache=True)
def _axis(g, x, penalty):
    if x <= 0.0:
        return 1.0 if g > 0 else 0.0
    return min(1.0, max(0.0, (g - penalty*sqrt(x)) / x))


@njit(cache=True)
def _edge(h, x, y, z, penalty):
    # First coordinate is fixed at 1. The derivative in the second coordinate
    # decreases, including a possible downward jump at zero displacement.
    left, right = 0.0, 1.0
    for i in range(45):
        b = (left + right) * 0.5
        norm = sqrt(max(1e-300, x + b*(2*y + z*b)))
        if h > (y + b*z)*(1.0 + penalty/norm):
            left = b
        else:
            right = b
    return left


@njit(cache=True)
def optimum(g, h, x, y, z, penalty):
    """Maximize linear score less half squared norm and a norm charge on [0,1]^2.

    [[x, y], [y, z]] is a positive semidefinite Gram matrix. At singularity
    some maximizer touches the boundary, even with a nonzero null-space score.
    """
    a = _axis(g, x, penalty)
    best = (_gain(a, 0.0, g, h, x, y, z, penalty), a, 0.0)
    b = _axis(h, z, penalty)
    score = _gain(0.0, b, g, h, x, y, z, penalty)
    if score > best[0]:
        best = score, 0.0, b
    det = x*z - y*y
    if det > 0.0:
        a, b = (g*z - h*y) / det, (h*x - g*y) / det
        length = sqrt(max(1e-300, g*a + h*b))
        shrink = max(0.0, 1.0 - penalty/length)
        a, b = shrink*a, shrink*b
        if 0.0 <= a <= 1.0 and 0.0 <= b <= 1.0:
            score = _gain(a, b, g, h, x, y, z, penalty)
            if score > best[0]:
                best = score, a, b
    b = _edge(h, x, y, z, penalty)
    score = _gain(1.0, b, g, h, x, y, z, penalty)
    if score > best[0]:
        best = score, 1.0, b
    a = _edge(g, z, y, x, penalty)
    score = _gain(a, 1.0, g, h, x, y, z, penalty)
    if score > best[0]:
        best = score, a, 1.0
    return best


@njit(cache=True)
def select(residual, curvature, anchor, alternatives, penalty, rule):
    """rule 0 is the rectangle, 1 the replacement diagonal, 2 the additive edge."""
    g, x = 0.0, 0.0
    for i in range(len(anchor)):
        g -= anchor[i] * residual[i]
        x += curvature[i] * anchor[i]**2
    best, removed, added, winner = 0.0, 0.0, 0.0, -1
    for j in range(len(alternatives)):
        h, y, z = 0.0, 0.0, 0.0
        for i in range(len(anchor)):
            v = alternatives[j, i]
            h += v * residual[i]
            y -= curvature[i] * v * anchor[i]
            z += curvature[i] * v**2
        if rule == 1:
            a = b = _axis(g + h, x + 2*y + z, penalty)
            score = _gain(a, b, g, h, x, y, z, penalty)
        elif rule == 2:
            a = 0.0
            b = _axis(h, z, penalty)
            score = _gain(a, b, g, h, x, y, z, penalty)
        else:
            score, a, b = optimum(g, h, x, y, z, penalty)
        if score > best:
            best, removed, added, winner = score, a, b, j
    return winner, removed, added, best

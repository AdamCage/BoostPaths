"""Independent finite checks of the two-candidate obstruction in study 251."""
from fractions import Fraction as F
from math import comb, factorial, prod, sqrt

import numpy as np
import pytest

from boostpaths.corner_paths.vote import integrate


def _moments(vertices, alpha=F(1)):
    """Symmetric Dirichlet projection, integrated one coordinate at a time."""
    def rising(x, k):
        return prod((x+i for i in range(k)), start=F(1))

    m = [F(vertices[0])**k for k in range(5)]
    for n, x in enumerate(vertices[1:], 2):
        # A new coordinate t is Beta(alpha, (n-1)*alpha).
        # The projection is t*x + (1-t)*Z for independent old projection Z.
        m = [sum(comb(k, j) * x**(k-j) * m[j] * rising(alpha, k-j)
                 * rising((n-1)*alpha, j) / rising(n*alpha, k)
                 for j in range(k+1)) for k in range(5)]
    return m


@pytest.mark.parametrize("a", [
    (2, -3, 5, 6, -10),
    (1, -1, 0, 0, 0),
    (3, 3, 3, -3, -3, -3),
    (6, -1, -1, -1, -1, -1, -1),
    (2, 0, -6, 0, 1, 4, 3, -1, -3),
    (23,) + (-1,) * 23,
])
def test_centered_fourth_moment_of_class_total_preserving_weights(a):
    assert sum(a) == 0
    n = len(a)
    m = _moments([n*x for x in a])
    p2, p4 = (sum(x**k for x in a) for k in (2, 4))
    assert m[0] == 1 and m[1] == 0
    assert m[2] == F(n*p2, n+1)
    ratio = F(n*(n+1), (n+2)*(n+3)) * (3 + F(6*p4, p2*p2))
    assert m[4] / m[2]**2 == ratio < 9


@pytest.mark.parametrize("size,a", [
    (7, (-1, 1)),
    (8, (2, 1, -3)),
    (30, (4, -1, -1, -1, -1)),
])
def test_class_with_nonunit_concentration(size, a):
    n = len(a)
    alpha = F(3*size-n, n*n)
    assert alpha > 1 and sum(a) == 0
    mass = n*alpha
    m = _moments([n*x for x in a], alpha)
    p2, p4 = (sum(x**k for x in a) for k in (2, 4))
    assert m[1] == 0
    assert m[2] == n*p2/(mass+1)
    ratio = mass*(mass+1)/((mass+2)*(mass+3))*(3+6*p4/(alpha*p2**2))
    assert m[4]/m[2]**2 == ratio < 9


def _beta(n, r):
    """Polynomial terms of the Beta(r,n-r) density, exponent first."""
    norm = (n-1)*comb(n-2, r-1)
    return [(r-1+i, norm*(-1)**i*comb(n-r-1, i)) for i in range(n-r)]


def _triangle(n, r, s, h, k):
    # Integrate u^i v^j (h-u-v)^k over u,v>=0, u+v<h<=1.
    assert 0 < h <= 1
    return sum(a*b*h**(i+j+k+2)*factorial(i)*factorial(j)*factorial(k)
               / factorial(i+j+k+2)
               for i, a in _beta(n, r) for j, b in _beta(n, s))


@pytest.mark.parametrize("n,r,s,h", [
    (5, 1, 1, F(7, 20)),
    (5, 1, 2, F(4, 5)),
    (6, 1, 4, F(1)),
    (7, 3, 2, F(2, 3)),
    (8, 2, 6, F(1, 2)),
    (10, 4, 3, F(3, 4)),
    (16, 1, 1, F(1, 6)),
])
def test_two_candidate_selection_and_variation_bound(n, r, s, h):
    # The loss difference X is 2*I-h per row. The two independent
    # Dirichlet class averages give X = U + V - h for beta variables U,V.
    marks = [int(i < count) for count in (r, s) for i in range(n)]
    y = np.repeat([0, 1], n)
    losses = np.full((2*n, 2), 2.)
    losses[:, 1] += 2*np.array(marks)-float(h)
    logits = (1-2*y[:, None])*np.log(np.expm1(losses))
    vote = integrate(logits, y)

    left = _moments(marks[:n])
    right = _moments([x-h for x in marks[n:]])
    m = [sum(comb(k, i)*left[i]*right[k-i] for i in range(k+1)) for k in range(5)]
    mean = F(r+s, n)-h
    assert m[1] == mean != 0
    centered = sum(comb(4, i)*m[i]*(-mean)**(4-i) for i in range(5))
    assert centered <= 9*(m[2]-mean**2)**2
    assert m[4] <= 16*m[2]**2
    prob_dir = 1-_triangle(n, r, s, h, 0)
    absolute = mean + 2*_triangle(n, r, s, h, 1)
    assert 0 < prob_dir < 1 and absolute**2*m[4] >= m[2]**3
    assert 16*absolute**2 >= m[2]

    # On a random ray, X is uniform on the interval with the two
    # indicated endpoints. This calculation never intersects fitted lines.
    amp2 = F(6, n+1)
    slopes = [int(i < count)-F(count, n) for count in (r, s) for i in range(n)]
    assert sum(slopes) == 0
    assert m[2] == mean**2 + amp2*sum(x*x for x in slopes)/(6*n)

    def positive(slope):
        lo, hi = sorted((float(mean), float(mean)+sqrt(amp2)*float(slope)))
        return (max(hi, 0.)-max(lo, 0.))/(hi-lo)

    prob_ray = sum(map(positive, slopes))/(2*n)
    np.testing.assert_allclose(vote.weights, [prob_ray, 1-prob_ray], atol=2.e-13, rtol=0.)

    # Orient the contrast toward the more likely ray winner relative to
    # Dirichlet, then check every inequality after RMS normalization.
    u, v, center = 1-prob_ray, float(prob_dir), float(mean)
    if prob_ray < prob_dir:
        u, v, center = 1-u, 1-v, -center
    scale = sqrt(m[2])
    assert center/scale >= -sqrt(u)-1.e-13
    assert (float(absolute)+center)/(2*scale) <= sqrt(v)+1.e-13
    assert float(absolute)/scale <= 2*sqrt(v)+sqrt(u)+1.e-13
    assert (2*sqrt(v)+sqrt(u))**2 <= 5*(u+v)+1.e-13
    assert abs(prob_ray-float(prob_dir)) <= 79/80


@pytest.mark.parametrize("n", [5, 6, 32, 256])
def test_ties_on_entire_rays_do_not_give_full_separation(n):
    # Equal nominal losses and X = (W1-W2)/n. All rays except two
    # give an exact tie. The continuous Dirichlet contrast is symmetric.
    y = np.repeat([0, 1], n)
    losses = np.full((2*n, 2), 2.)
    losses[:2] = [[1., 3.], [3., 1.]]
    logits = (1-2*y[:, None])*np.log(np.expm1(losses))
    for f in (logits, logits[:, ::-1]):
        v = integrate(f, y)
        assert v.switches == 0
        assert v.losses[0] == v.losses[1]
        assert v.weights[0] == (2*n-1)/(2*n)
        assert abs(v.weights[0]-.5) == pytest.approx(.5-1/(2*n))
    # Zero second moment. Both procedures keep the first candidate.
    duplicate = integrate(logits[:, [0, 0]], y)
    np.testing.assert_array_equal(duplicate.weights, [1., 0.])

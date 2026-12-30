"""Cross-check the single sign change for a fixed leaf against the 238 kernel."""
import math

import numpy as np
import pytest
from scipy.optimize import brentq
from scipy.special import expit

from boostpaths.refit_paths.kernel import refine


def _check(f, y, h, iterations, adaptive):
    f = np.array(f, dtype=float)
    y = np.array(y, dtype=float)
    ids = np.zeros(len(y), dtype=np.int64)

    def proposal(rate):
        return refine(ids, f, y, np.array([h], float), rate, iterations, adaptive)

    (v,), stats = proposal(1.)
    assert stats[1] == 1
    d = np.sign(h-v)
    a, b = d*h, d*v

    def grad(t):
        return d * math.fsum(expit(f+d*t)-y)

    def loss(w):
        return math.fsum(np.logaddexp(0., (1.-2.*y)*(f+w)))

    def gain(rate):
        return loss(rate*h)-loss(rate*v)

    assert grad(b) >= 4*(a-b)-1e-10
    threshold = 0.
    if b > 0 and grad(0.) < 0:
        m = brentq(grad, 0., b)
        threshold = brentq(gain, m/a, m/b)
        assert 0 < m/a < threshold < m/b < 1
    grid = np.linspace(.001, 1., 51)
    for rate in [*grid, .16, .24, (1+threshold)/2]:
        fit, detail = proposal(float(rate))
        sign = rate > threshold
        assert (gain(rate) > 0) == sign
        assert bool(detail[1]) == sign
        assert fit[0] == pytest.approx(rate*(v if sign else h), abs=1.e-12)
    return threshold, v


@pytest.mark.parametrize("iterations,adaptive", [(1, False), (3, False), (3, True)])
@pytest.mark.parametrize("sign", [1, -1])
def test_one_crossing(sign, iterations, adaptive):
    labels = [1, 1, 1, 0, 0] if sign > 0 else [0, 0, 0, 1, 1]
    threshold, v = _check([0]*5, labels, sign, iterations, adaptive)
    assert .24 < threshold < .50
    if iterations == 3 and not adaptive:
        assert abs(v) == pytest.approx(.869260, abs=1.e-6)


@pytest.mark.parametrize("iterations,adaptive", [(1, False), (3, False), (3, True)])
def test_no_crossing(iterations, adaptive):
    # Moving away from zero, across zero, and towards zero with the optimum beyond it.
    for h, f, y in [(.2, [-.1, .2, 0], [1, 1, 1]),
                    (.1, [1.]*16, [0.]*16),
                    (2., [-1., 2., .1, 0], [0, 0, 0, 1]),
                    (-3.9, [8.]*100, [0.]*100)]:
        threshold, v = _check(f, y, h, iterations, adaptive)
        assert threshold == 0.
        if h == -3.9 and not adaptive:
            assert v == -4.

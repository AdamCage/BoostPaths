from itertools import combinations, product

import numpy as np

from research.proposal162 import run as r


def test_all_cells_directly():
    rng = np.random.default_rng(818)
    x = rng.choice([-1., 1.], size=(9, r.N))
    y = (rng.random(r.N) < .5+.16*x[1]*x[3]).astype(float)
    expected, error = 1., 0.
    for i, j in combinations(range(len(x)), 2):
        for a, b in product((-1, 1), repeat=2):
            rows = (x[i] == a) & (x[j] == b)
            expected = min(expected, rows.mean())
            target = .5+.16*a*b*((i, j) == (1, 3))
            error = max(error, abs(y[rows].mean()-target))
    np.testing.assert_allclose(r.certificate(x, y, (1, 3)), [expected, error], rtol=0, atol=1e-15)
    assert r.nominee(x[:, :r.M], 2*y[:r.M]-1) == (1, 3)
    assert r.bounds(128)["lower"] > .99


def test_margin_at_worst_admissible_mass():
    minimum_group = 2*r.SMALL
    factor = 1/(1+4/(.24*r.N*r.SMALL))
    signal = minimum_group*(1-minimum_group)*(.32-2*r.EPS)**2
    assert factor*signal > r.EPS**2

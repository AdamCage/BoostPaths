"""Independent finite-grid checks of the one-sweep analysis."""
from itertools import product

import numpy as np
import pytest

from research.recovery091 import run


@pytest.mark.parametrize("k", [2, 3, 4])
def test_score_by_exhaustive_enumeration(k):
    rng = np.random.default_rng(k)
    x = np.array(list(product(range(8), repeat=k)))
    for _ in range(12):
        cuts, true = rng.integers(7, size=(2, k))
        sign = np.where(x > cuts, 1, -1).prod(axis=1)
        prob = .5+.4*np.where(x > true, 1, -1).prod(axis=1)
        for rho in [0., .1, 100.]:
            score = abs(np.mean((sign-sign.mean())*prob))/np.sqrt(sign.var()+rho)
            np.testing.assert_allclose(run.population(cuts, true, rho), score, atol=1e-14)
            assert run.population_gaps(true, rho).min() > 0


def test_dependence_traps_coordinate_search_at_a_strict_local_maximum():
    score = run.dependent()
    assert score[0, 0] == score.max() > score[1, 1]
    assert np.all(score[1, 1] > score[1, [0, 2]])
    assert np.all(score[1, 1] > score[[0, 2], 1])
    np.testing.assert_allclose(score[1, 1], .125**2/.76)


def test_one_sweep_certificate_and_empirical_computation():
    a, b = run.trial(4, 512, 0)
    assert a["gain"] <= b["gain"] and a["n"] == b["n"]
    assert run.certificate(8192, 4, .01248, 24/8192) == 0.
    assert run.certificate(10**9, 4, .01248, 24/10**9) > .999

from math import sqrt
from random import Random

import numpy as np
import pytest

from boostpaths.energy_paths.kernel import profile, select
from research.energy255 import proof


def test_bounds_and_certificates():
    result = proof.check()
    assert 0 < result["certified"] < result["perturbations"]
    assert result["endpoints"] == 2*result["paths"]


def test_bisection_matches_independent_newton():
    rng = Random(255014)
    for i in range(1000):
        energy = 10**rng.uniform(-10, 4) if i % 3 else 0.
        tau = rng.uniform(0., 5.) if i % 4 else 0.
        a = rng.choice([0., tau, tau*(1.+1e-8), rng.uniform(0., 10.)])
        r, value = proof.solve(a, energy, tau)
        gain, fraction = profile(a*a, energy, tau)
        assert gain == pytest.approx(value, abs=1e-10, rel=1e-11)
        assert fraction*a == pytest.approx(r, abs=1e-10, rel=1e-11)


def test_screening_against_exhaustive_profiles():
    rng = np.random.default_rng(255015)
    groups = np.array([0, 1, 1, 0, 2, 1])
    for _ in range(100):
        energy = rng.uniform(0., 6., 3)
        energy[rng.integers(3)] = 0.
        scores = rng.uniform(0., 20., (6, 8))
        tau = rng.uniform(0., 3.)
        values = {idx: proof.solve(sqrt(v), energy[groups[idx[0]]], tau)[1]
                  for idx, v in np.ndenumerate(scores)}
        col, cut, raw, gain, _ = select(scores, groups, energy, tau, 0)
        assert (col, cut) == max(values, key=values.get)
        assert raw == scores[col, cut]
        assert gain == pytest.approx(max(values.values()), abs=1e-10, rel=1e-11)

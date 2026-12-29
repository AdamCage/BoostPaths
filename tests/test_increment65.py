"""Verify the correction against independent KKT and per-observation bounds."""

import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.special import expit

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "research" / "decision065")
)
from increment65 import step


@pytest.mark.parametrize("mode", ["Both", "Main", "Interaction"])
@pytest.mark.parametrize("cap", [0.0, 0.1, 0.9])
def test_increment(cap, mode):
    for seed in range(40):
        rng = np.random.default_rng(seed)
        x = rng.normal(size=(64, 2))
        if seed % 3 == 0:
            x[:, 1] = (-1) ** seed * x[:, 0]
        if seed == 0:
            x.fill(0)
        z = rng.normal(size=64)
        y = rng.binomial(1, expit(x @ rng.normal(size=2)))
        eta, b, change = step(x, y, z, cap, mode)
        assert np.all(eta >= 0) and eta[0] <= cap
        if mode == "Main":
            assert eta[1] == 0
        if mode == "Interaction":
            assert eta[0] == 0
        v = x @ eta
        grad = (expit(z) - y + 0.25 * v) @ x + 4 * eta
        hi = np.array(
            [0 if mode == "Interaction" else cap, 0 if mode == "Main" else np.inf]
        )
        np.testing.assert_allclose(np.clip(eta - grad, 0, hi), eta, atol=1e-10)
        before = np.logaddexp(0, (1 - 2 * y) * z)
        after = np.logaddexp(0, (1 - 2 * y) * (z + v))
        assert np.all(after - before <= (expit(z) - y) * v + 0.125 * v**2 + 1e-12)
        assert abs(change - (after - before).sum()) < 1e-11
        assert change + 2 * eta @ eta <= b + 1e-10 and b < 1e-10

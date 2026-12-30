"""One-step guarantees on a hand-checkable finite experiment."""
from itertools import product

import numpy as np
import pytest
from scipy.optimize import minimize_scalar

from research.step075.certificate import certify


def test_regret_vs_exact_continuous_oracle():
    b = np.array([-3.0, -4.0, 0.3, 5.0, -2.0, 6.0])
    p = np.array([0.91, 0.9, 0.65, 0.05, 0.65, 0.32])
    d = np.array([[2, 1, 0, -1, 1, -3], [4, 6, 2, -10, 4, -11], [0, 0, 0, 0, 0, 0]])
    alpha = 0.1
    c = np.linalg.norm(d, axis=1) * np.sqrt(np.log(2 * len(d) / alpha) / 2)
    def gain(v):
        return (np.logaddexp(0, b) - np.logaddexp(0, b + v) + p * v).sum()
    def maximum(row):
        f = lambda s: -gain(s * row)
        return max(0, gain(row), -minimize_scalar(f, bounds=(0, 1), method="bounded").fun)
    oracle = max(map(maximum, d))
    mass, switched = 0.0, 0
    for labels in product([0., 1.], repeat=len(p)):
        y = np.array(labels)
        if np.any(np.abs(d @ (y - p)) > c):
            continue
        mass += np.prod(np.where(y, p, 1 - p))
        res = certify(b, d, y, alpha)
        switched += res.share > 0
        actual = gain(res.share * d[res.index])
        assert 0 <= res.quadratic_lower <= res.gain_lower + 1e-12
        assert res.gain_lower - 1e-12 <= actual <= res.gain_upper + 1e-12
        assert oracle <= res.oracle_upper + 1e-12
        assert oracle - actual <= res.regret_upper + 1e-12
    assert mass >= 1 - alpha and switched > 0


def test_null_dictionary_and_invalid_arguments():
    assert certify([0, 1], [[0, 0]], [0, 1]).regret_upper == 0
    for bad in ([], [[0, np.nan]], [[0, 1, 2]]):
        with pytest.raises(ValueError):
            certify([0, 1], bad, [0, 1])

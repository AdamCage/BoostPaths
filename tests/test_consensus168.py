"""Checks for the field corrections of 168 and the frozen model of 169."""
from itertools import combinations
from math import comb

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.exceptions import NotFittedError

pytest.importorskip("numba")
from boostpaths.calibrated_fork import CalibratedForkBoost
from boostpaths.consensus_fork import ConsensusForkBoost, retention
from boostpaths.fork_table import ForkTableBoost


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(2026)
    x = rng.standard_normal((800, 6))
    y = np.where(x[:, 0]*x[:, 1]+.3*x[:, 2]+rng.normal(size=len(x))*.2 > 0, "yes", "no")
    return x, y, np.array([3, 0, 0, 1, 2, 1]), np.arange(600, 800)


def test_quadratic_retention():
    rng = np.random.default_rng(44)
    effects = rng.standard_normal((3, 60, 6))
    effects[:, :, 0] = 0.
    weights = np.array([.25, .25, .5])
    effects[1:, :, 1] = effects[0, :, 1]
    result, s, v = retention(effects, weights, 1.5, 0.)
    assert result[0] == result[1] == 1.
    total = np.average((effects**2).mean(axis=1), weights=weights, axis=0)
    np.testing.assert_allclose(s+v, total)
    for rho in np.linspace(0, 1, 101):
        optimum = (1-result)**2*s+1.5*result**2*v
        assert np.all(optimum <= (1-rho)**2*s+1.5*rho**2*v+1e-14)
    both = retention(effects, weights, 1.5, .65)[0]
    np.testing.assert_allclose(both, result*np.minimum(1., np.sqrt(s/s.mean())/.65))


@pytest.mark.parametrize("strength,threshold", [(0., 0.), (0., .65), (1., 0.), (1., .65)])
def test_projection_and_oracle(strength, threshold, data):
    x, y, groups, val = data
    base = ForkTableBoost(n_estimators=5, random_state=8).fit(x, y, validation_indices=val)
    m = ConsensusForkBoost(random_state=8, n_estimators=5, strength=strength, threshold=threshold)
    m = clone(m).fit(x, y, groups=groups, validation_indices=val)
    np.testing.assert_array_equal(m.weights_, base.weights_)
    np.testing.assert_array_equal(m.rounds_, base.rounds_)
    ids = np.random.default_rng([8, 168]).choice(len(x), 512, replace=False)
    shift = m.decision_function(x[ids])-base.decision_function(x[ids])
    assert abs(m.mean_drift_) < 1e-12 and abs(shift.mean()) < 1e-12
    np.testing.assert_allclose(np.mean(shift**2)**.5, m.rms_shift_, atol=1e-12)
    if strength == threshold == 0:
        np.testing.assert_array_equal(m.decision_function(x), base.decision_function(x))
    else:
        assert np.max(np.abs(shift)) > 1e-5
    x0, x1 = x[5], x[605]
    bias, actual = m.explain(x1[None], reference=x0, groups=groups)
    masks = np.arange(16)[:, None] & (1 << groups)
    game = m.decision_function(np.where(masks, x1, x0))
    expected = np.zeros(4)
    for j in range(4):
        for k in range(4):
            for cols in combinations(set(range(4))-{j}, k):
                idx = sum(1 << i for i in cols)
                expected[j] += (game[idx+(1 << j)]-game[idx])/(4*comb(3, k))
    np.testing.assert_allclose(actual[0], expected, atol=1e-12)
    assert abs(bias-game[0]) < 1e-12
    assert abs(bias+actual.sum()-game[-1]) < 1e-12


def test_primary_interface(data):
    x, y, groups, val = data
    m = clone(CalibratedForkBoost(n_estimators=3))
    assert m.strength == 0 and m.threshold == .65
    with pytest.raises(NotFittedError):
        m.predict(x[:2])
    m.fit(x, y, validation_indices=val, groups=groups)
    np.testing.assert_array_equal(m.predict(x[:24]), m.classes_[m.predict_proba(x[:24]).argmax(axis=1)])
    with pytest.raises(ValueError):
        m.fit(x, y, groups=groups+1)


@pytest.mark.parametrize("opts", [dict(strength=np.inf), dict(strength=-1), dict(threshold=True),
                                   dict(threshold=np.nan)])
def test_invalid(opts, data):
    with pytest.raises(ValueError):
        ConsensusForkBoost(**opts).fit(*data[:2])

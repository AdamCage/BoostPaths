"""Algebra and fixed-state audits for the 031 controls."""
from itertools import permutations

import numpy as np
import pytest

pytest.importorskip("numba")

from boostpaths import priority
from boostpaths.random_priority import MODES, _center, _noise, delta_moments, fit


def test_every_permutation_of_previous_steps():
    # The last two rows fall outside the candidate node, but still participate
    # in the global random permutation. The weight mean is deliberately nonzero.
    parent = np.array([.03] * 4 + [0., 0.])
    children = np.array([.11, .11, -.02, -.02, 0., 0.])
    previous = np.array([-.12, -.07, .01, .04, .08, .11])
    d = np.array(list(permutations(previous)))
    changes = ((children-d)**2 - (parent-d)**2).sum(axis=1)
    np.testing.assert_allclose(delta_moments(parent, children, previous),
                               (changes.mean(), changes.var()), rtol=0., atol=1e-16)
    # Every pre-standardised direction at fixed mean and variance produces the
    # same two permutation moments, but can change the rectified mean.
    z = _center("moment", previous, np.random.default_rng(23), 6, .1, None)
    e = np.array(list(permutations(z)))
    altered = ((children-e)**2 - (parent-e)**2).sum(axis=1)
    np.testing.assert_allclose((changes.mean(), changes.var()), (altered.mean(), altered.var()),
                               rtol=0., atol=1e-16)
    assert abs(np.maximum(0., changes).mean() - np.maximum(0., altered).mean()) > 1e-7


def test_controls_use_common_standardized_draws():
    previous = np.array([.1, .2, -.3, .7, .8])
    rng = lambda: np.random.default_rng(75)
    z = _noise(5, rng())
    g = _center("gaussian", None, rng(), 5, .2, .5)
    m = _center("moment", previous, rng(), 5, .2, .5)
    np.testing.assert_allclose([g.mean(), g.std()], [0., .1], atol=1e-15)
    np.testing.assert_allclose([m.mean(), m.std()], [previous.mean(), previous.std()])
    np.testing.assert_allclose(g, .1 * z)
    np.testing.assert_allclose(m, previous.mean() + previous.std() * z)
    np.testing.assert_array_equal(_noise(1, rng()), [0.])
    np.testing.assert_array_equal(
        _center("moment", np.full(5, .25), rng(), 5, .2, None), np.full(5, .25))
    assert delta_moments([0.], [1.], [1.]) == (-1., 0.)
    with pytest.raises(ValueError):
        delta_moments([0.], [1., 2.], [1.])


def _sample():
    rng = np.random.default_rng(812)
    return rng.normal(size=(327, 6)), rng.integers(2, size=327)


@pytest.mark.parametrize("mode", MODES[1:])
def test_audit_follows_exact_standard_path(mode):
    X, y = _sample()
    options = dict(seed=63, rounds=10)
    ref = priority.fit(X, y, audit_lam=.5, **options)
    audited = fit(X, y, mode=mode, lam=.5, k=.5, audit=True, **options)
    np.testing.assert_array_equal(ref.margin(X), audited.margin(X))
    np.testing.assert_array_equal(ref.features, audited.features)
    assert not audited.events[0].any()
    np.testing.assert_array_equal((ref.features[1:] >= 0).sum(axis=1),
                                  audited.events[1:, 0].sum(axis=1))
    if mode in priority.MODES:
        np.testing.assert_array_equal(ref.events[:, priority.MODES.index(mode) - 1],
                                      audited.events[:, 0])
    uncharged = fit(X, y, mode=mode, lam=0., k=.5, **options)
    np.testing.assert_array_equal(uncharged.margin(X), ref.margin(X))
    first = fit(X, y, mode=mode, lam=.5, k=.5, **options)
    np.testing.assert_array_equal(first.features[0], ref.features[0])


@pytest.mark.parametrize("mode", ["gaussian", "moment"])
def test_noise_reproducibility_and_prefix(mode):
    X, y = _sample()
    settings = dict(mode=mode, lam=.5, k=.5)
    x = fit(X, y, rounds=12, seed=13, **settings).trace(X)[1]
    same = fit(X, y, rounds=8, seed=13, **settings).trace(X)[1]
    other = fit(X, y, rounds=8, seed=25, **settings).trace(X)[1]
    np.testing.assert_array_equal(x[:, :8], same)
    assert np.any(same[:, 1:] != other[:, 1:])


def test_zero_noise_maps_to_zero_center():
    X, y = _sample()
    zero = priority.fit(X, y, mode="zero", lam=.5)
    model = fit(X, y, mode="gaussian", lam=.5, k=0.)
    np.testing.assert_array_equal(zero.margin(X), model.margin(X))
    with pytest.raises(ValueError):
        fit(X, y, mode="gaussian", k=-1.)
    with pytest.raises(ValueError):
        fit(X, y, mode="standard", audit=True)

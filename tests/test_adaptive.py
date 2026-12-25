"""Small algebraic fixtures for 057. No study seeds or simulated worlds."""
from dataclasses import fields, replace

import numpy as np
import pytest
from scipy.special import expit

pytest.importorskip("numba")

from boostpaths import adaptive, noise_tree


def test_training_label_symmetry_and_range():
    for n in (1, 2, 7, 100):
        for k in range(n+1):
            y = (np.arange(n) < k).astype(int)
            u = 4*(k/n)*(1.-k/n)
            for mode in adaptive.MODES:
                result = adaptive.settings(y, mode)
                assert result == adaptive.settings(1-y, mode)
                assert result == adaptive.settings(y[::-1], mode)
                expected = {"fixed_wide": 1., "fixed_mid": .5}.get(mode, u)
                assert result[1:] == pytest.approx((.1+.75*expected**2, .25+.75*expected))
                assert .1 <= result[1] <= .85 and .25 <= result[2] <= 1.


@pytest.mark.parametrize("mode, kernel, u", [
    ("adaptive", "shared", .75),
    ("adaptive_independent", "independent", .75),
    ("adaptive_uniform", "uniform", .75),
    ("adaptive_quadratic", "quadratic", .75),
    ("fixed_wide", "shared", 1.),
    ("fixed_mid", "shared", .5),
])
def test_same_seed_and_direct_engine_are_identical(mode, kernel, u):
    x = np.arange(96)
    inputs = np.column_stack((x, x % 5, x % 13, (x*23) % 17))
    data = noise_tree.prepare(inputs, inputs[::3])
    y = (x % 4 == 0).astype(int)
    eps, tau = .1+.75*u**2, .25+.75*u
    a = adaptive.fit(data, y, mode, 103, (1, 2, 4))
    b = noise_tree.fit(data, y, kernel, 103, (1, 2, 4), epsilon=eps, tau=tau)
    assert isinstance(a, noise_tree.Fit) and a.splits[0] > 0
    for field in fields(b):
        np.testing.assert_array_equal(getattr(a, field.name), getattr(b, field.name))
    assert np.all(a.q_selected >= (1.-eps)*a.queue_q_best-1e-12)
    assert np.all(a.q_selected <= a.q_best)
    prefix = adaptive.fit(data, y, mode, 103, (2,))
    np.testing.assert_array_equal(a.logits[:, 1], prefix.logits[:, 0])


def test_one_class_and_invariant_checks():
    data = noise_tree.prepare(np.arange(20)[:, None], [[1.], [8.]])
    for label in (0, 1):
        for mode in adaptive.MODES:
            run = adaptive.fit(data, np.full(20, label), mode, 42, (1, 3))
            np.testing.assert_allclose(expit(run.logits), (20*label+.5)/21)
            assert not run.splits.any() and not run.q_selected.any()
    for bad in (dict(queue_q_best=np.ones(2)), dict(q_selected=np.ones(2)),
                dict(q_best=np.ones(2)), dict(q_selected=np.full(2, np.nan))):
        with pytest.raises(ArithmeticError):
            adaptive._check_bound(replace(run, **bad), .1)


def test_bad_inputs():
    for labels in ([], [0, 2], [np.nan, 0], np.ones((3, 1))):
        with pytest.raises(ValueError):
            adaptive.settings(labels, "adaptive")
    with pytest.raises(ValueError):
        adaptive.settings([0, 1], "shared")

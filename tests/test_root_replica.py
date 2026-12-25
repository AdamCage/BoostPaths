"""Hand-built roots and engineering fixtures. No study seeds or trajectories."""

import math

import numpy as np
import pytest

from boostpaths.root_replica import _scores, conditional


def _tied():
    pairs = np.array([[-1, -1], [-1, 1], [1, -1], [1, 1]])
    x = np.vstack([np.repeat(pairs, counts, axis=0) for counts in ([8, 5, 5, 2], [2, 5, 5, 8])])
    y = np.repeat([0, 1], 20)
    a, b = x.T
    xi = np.stack([np.zeros(40), 3 * a, -3 * a, 3 * b, -3 * b, np.ones(40)])
    return x, y, xi


def test_tied_gain_different_noisy_winners_and_original_logits():
    x, y, xi = _tied()
    # G_true=-3, G_false=+3, D_child=8. Last draw shifts both children by
    # +2.5 and the parent by +5. The parent denominator is 13.
    q, linear, quadratic, zt, zf = _scores(x, y, xi, 0.25, 3.0, 0.07)
    np.testing.assert_array_equal(q, [2.25, 2.25])
    np.testing.assert_allclose(zt, [0.02625, 0.02625])
    np.testing.assert_allclose(zf, [-0.02625, -0.02625])
    np.testing.assert_array_equal(linear[:, 0], [2.25, -9.0, 13.5, 2.25, 2.25, 2.25])
    np.testing.assert_allclose(
        quadratic[:, 0], [2.25, 5.0625, 27.5625, 2.25, 2.25, 30.5 / 8 - 25 / 13]
    )
    r = conditional(x, y, xi)
    np.testing.assert_array_equal(r.shared, [0, 1, 0, 0, 1, 0])
    np.testing.assert_array_equal(r.quadratic, [0, 0, 0, 1, 1, 0])
    for actual, expected in ((r.q, q), (r.z_true, zt), (r.z_false, zf)):
        np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("params", [{"epsilon": 0.0}, {"tau": 0.0}])
def test_zero_mode_preserves_first_exact_tie(params):
    r = conditional(*_tied(), **params)
    np.testing.assert_array_equal(r.shared, np.zeros(6))
    np.testing.assert_array_equal(r.quadratic, np.zeros(6))


def test_inclusive_admission_uses_original_gain():
    y = np.repeat([0, 1], 20)
    x = -np.ones((40, 2))
    x[np.r_[0:6, 20:34], 0] = 1
    x[np.r_[6:14, 28:40], 1] = 1
    xi = (-4 * x[:, 1])[None, :]
    r = conditional(x, y, xi, epsilon=0.75)
    np.testing.assert_array_equal(r.q, [4.0, 1.0])
    np.testing.assert_array_equal([r.shared, r.quadratic], [[1], [1]])
    blocked = conditional(x, y, xi, epsilon=np.nextafter(0.75, 0.0))
    np.testing.assert_array_equal([blocked.shared, blocked.quadratic], [[0], [0]])


def test_no_split_and_minimum_child_size():
    y = np.repeat([0, 1], 20)
    x = -np.ones((40, 4))
    x[:9, 1] = 1
    x[::2, 2] = 1
    x[np.r_[0:9, 20], 3] = 1
    xi = np.stack([x[:, 2] * 100.0, -x[:, 2] * 100.0])
    for width in (2, 3):
        r = conditional(x[:, :width], y, xi, l2=0.0)
        np.testing.assert_array_equal(r.q[:2], [-np.inf, -np.inf])
        assert np.isnan(r.z_true[:2]).all() and np.isnan(r.z_false[:2]).all()
        np.testing.assert_array_equal([r.shared, r.quadratic], -np.ones((2, 2)))
    r = conditional(x, y, xi, epsilon=1.0)
    assert r.q[2] == 0.0 and r.q[3] > 0.0
    np.testing.assert_array_equal([r.shared, r.quadratic], np.full((2, 2), 3))


def test_unequal_children_against_scalar_gradient_sums():
    rng = np.random.default_rng(1701)
    x = rng.choice([-1, 1], size=(60, 5))
    y = rng.permutation(np.arange(60) % 2)
    xi = rng.normal(0.5, 2.0, size=(8, 60))
    tau, l2, eta = 0.71, 1.4, 0.11
    q, linear, quadratic, zt, zf = _scores(x, y, xi, tau, l2, eta)
    g = 0.5 - y
    for j in range(5):
        groups = [np.flatnonzero(x[:, j] == sign) for sign in (1, -1)]
        assert min(map(len, groups)) >= 10
        denominators = [0.25 * len(ids) + l2 for ids in groups]
        child = [math.fsum(g[ids]) / d for ids, d in zip(groups, denominators, strict=True)]
        np.testing.assert_allclose([zt[j], zf[j]], -eta * np.array(child))

        def gain(grad, groups=groups, denominators=denominators):
            return sum(
                math.fsum(grad[ids]) ** 2 / d for ids, d in zip(groups, denominators, strict=True)
            ) - math.fsum(grad) ** 2 / (0.25 * len(g) + l2)

        assert q[j] == pytest.approx(gain(g))
        for i, noise in enumerate(xi):
            correction = math.fsum(
                2 * a * 0.5 * noise[k] for a, ids in zip(child, groups, strict=True) for k in ids
            )
            assert linear[i, j] == pytest.approx(gain(g) + tau * correction, abs=1e-13)
            assert quadratic[i, j] == pytest.approx(gain(g + tau * 0.5 * noise), abs=1e-13)


@pytest.mark.parametrize("n", [128, 512, 2048])
def test_exact_duplicate_scores_on_blocks(n):
    rng = np.random.default_rng(8402)
    x = rng.choice([-1, 1], size=(n, 17))
    x[:, 8] = x[:, 16] = x[:, 0]
    y = rng.permutation(np.arange(n) % 2)
    xi = rng.normal(size=(512, n))
    for scores in _scores(x, y, xi, 0.25, 3.0, 0.07):
        for j in (8, 16):
            np.testing.assert_array_equal(scores[..., 0], scores[..., j])
    single = conditional(x[:, :1], y, xi)
    copies = conditional(x[:, [0, 8, 16]], y, xi)
    np.testing.assert_array_equal(single.shared, copies.shared)
    np.testing.assert_array_equal(single.quadratic, copies.quadratic)


def test_input_validation():
    x, y, xi = _tied()
    for args in [
        (x, y, xi.T),
        (x, y, xi[0]),
        (x, y, np.full_like(xi, np.nan)),
        (x, np.ones_like(y), xi),
        (x, 2 * y, xi),
        (2 * x, y, xi),
    ]:
        with pytest.raises(ValueError):
            conditional(*args)
    for params in ({"eta": 0.0}, {"epsilon": 1.1}, {"l2": -1.0}, {"tau": np.nan}):
        with pytest.raises(ValueError):
            conditional(x, y, xi, **params)

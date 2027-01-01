"""Synthetic oracles for weighted path centering and constrained calibration."""
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.special import expit

from boostpaths.cohort_paths.calibration import basis, calibrate, unit_weights
from boostpaths.strand_paths import trees


def test_equal_unit_mass_sparse_signed_ids_and_repeated_units():
    units = np.array([901, -3, 901, 22, -3, 901, 901, 901])
    weights = unit_weights(units)
    assert weights.dtype == np.float64 and weights.shape == units.shape
    expected = [len(units)/(3*list(units).count(u)) for u in units]
    np.testing.assert_array_equal(weights, expected)
    for u in set(units):
        assert weights[units == u].sum() == pytest.approx(len(units)/3)
    np.testing.assert_array_equal(unit_weights(np.array([2**63, 2**64-1], dtype=np.uint64)), 1.)
    np.testing.assert_array_equal(unit_weights([7, 7, 7]), 1.)
    for invalid in ([], 2, [1., 2.], [True, False], ["a"], units[:, None]):
        with pytest.raises(ValueError):
            unit_weights(invalid)


def _sample():
    rng = np.random.default_rng(264029)
    units = np.repeat(np.arange(45), 1+np.arange(45) % 5)
    # Link two units at a time. The last group contains just one unit.
    groups = 19*(units//2)-31
    z = rng.normal(size=(len(units), 5))
    a = rng.normal(size=(len(units), 3))
    y = (a[:, 0]-a[:, 1]+a[:, 2]+z[:, 0]-.6*z[:, 1]+z[:, -1] > .8).astype(float)
    return z, a, y, .35, groups, unit_weights(units)


def test_constant_weights_match_strand_exactly():
    z, a, y, mu, groups, _ = _sample()
    b, w, alpha, stats = trees.calibrate(z, a, y, mu, groups)
    for scale in (1., 8.):
        result = calibrate(z, a, y, mu, groups, np.full(len(y), scale))
        assert result[0] == b and result[3] == stats
        np.testing.assert_array_equal(result[1], w)
        np.testing.assert_array_equal(result[2], alpha)


@pytest.mark.parametrize("off", [(), (0,), (1, 2), (0, 1, 2)])
def test_weighted_objective_group_masses_and_constrained_gap(off):
    z, a, y, mu, groups, rows = _sample()
    a[:, list(off)] = 0.
    b, w, alpha, stats = calibrate(z, a, y, mu, groups, rows)
    assert np.all(w >= 0.) and np.all(alpha >= 0.)
    np.testing.assert_array_equal(alpha[list(off)], 0.)
    size = 45**2/(22*2**2+1)
    assert stats["effective"] == pytest.approx(size)
    assert set(stats) == {"effective", "steps", "start", "gap", "value"}
    assert 0 < stats["steps"] <= 800

    def data_loss(logits):
        return size*np.average(np.logaddexp(0., np.where(y, -logits, logits)), weights=rows)

    f = mu+b+z @ w+a @ alpha
    swap = w[-1]+alpha[0]-1.
    total = w.sum()+alpha[0]-1.
    regularizer = (32*b*b+10*np.sum(w[:-1]**2)+2*np.sum(alpha**2)
                   +32*swap**2+16*total**2)
    assert stats["start"] == pytest.approx(data_loss(mu+z[:, -1]), abs=1.e-11)
    assert stats["value"] == pytest.approx(data_loss(f)+regularizer, abs=1.e-11)
    residual = size*rows*(expit(f)-y)/rows.sum()
    gw = z.T @ residual+np.r_[20*w[:-1], 64*swap]+32*total
    ga = a.T @ residual+4*alpha
    ga[0] += 64*swap+32*total
    ga[list(off)] = 0.
    grad = np.r_[residual.sum()+64*b, gw, ga]
    x = np.r_[b, w, alpha]
    trial = x-grad
    trial[1:] = np.maximum(0., trial[1:])
    delta = x-trial
    np.testing.assert_allclose(delta, 0., atol=3.e-6, rtol=0.)
    assert stats["gap"] == pytest.approx(grad @ delta-.5*(delta @ delta), abs=1.e-16)


def test_native_intercept_and_scale_only_against_explicit_repetition():
    z, a, y, mu, groups, _ = _sample()
    z, a = z[:, -1:], np.zeros_like(a)
    copies = 1+np.arange(len(y)) % 7
    idx = np.repeat(np.arange(len(y)), copies)
    old_b, old_w, _, old_stats = trees.calibrate(z[idx], a[idx], y[idx], mu, groups[idx])
    for scale in (1., 1.e-260, 1.e260):
        b, w, alpha, stats = calibrate(z, a, y, mu, groups, scale*copies)
        np.testing.assert_allclose([b, w[0]], [old_b, old_w[0]], rtol=0., atol=1.e-8)
        np.testing.assert_array_equal(alpha, 0.)
        for key in ("start", "effective", "value"):
            assert stats[key] == pytest.approx(old_stats[key], abs=1.e-11)
        f = mu+b+w[0]*z[:, 0]
        risk = stats["effective"]*np.mean(np.logaddexp(0., (1.-2.*y[idx])*f[idx]))
        assert stats["value"] == pytest.approx(risk+32*b**2+48*(w[0]-1.)**2, abs=1.e-11)


def _model(first):
    rules = np.full((1, 3, 5), -1, dtype=np.int32)
    rules[0, 0] = [first, 0, first, 0, 12]
    other = 1-first
    rules[0, 2] = [other, 0, other, 0, 12]
    levels = np.zeros((1, 2, 14))
    levels[0, :, 0] = 1
    levels[0, :, 1] = first, other
    levels[0, :, 7] = (5., 1.) if first == 0 else (2., 3.)
    return SimpleNamespace(groups_=np.arange(2), levels_=levels, max_depth=2,
                           parents_=np.array([[0, 0], [1, 1]]), learning_rate=.5,
                           encoder_=SimpleNamespace(transform=np.asarray),
                           thresholds_=(np.array([0.]), np.array([0.])),
                           intercept_=1.+first, rules_=rules,
                           values_=np.array([[0., -1., 2., 0., 0., .5, 3.5]]))


def test_basis_centers_training_predictions_only():
    models = [_model(0), _model(1)]
    x = np.array([[-1., -1.], [-1., 1.], [1., -1.], [1., 1.]])
    v = x[[3, 1]]
    weights = np.array([1., 4., 1., 2.])
    # Budget (1,1) leaves model 1 at its root. (2,1) stops both after
    # one split. (2,2) reaches the second field on the right of each root.
    predictions = 1.5+np.array([[-.5, -1., -1.], [-.5, .5, -.25],
                                [1., .5, -.25], [1., 2., 3.5]])
    nodes, center, design, report = basis(models, x, v, weights)
    expected = weights @ predictions/weights.sum()
    assert report["rank"] == [1, 2] and report["budgets"] == [[1, 1], [2, 1], [2, 2]]
    np.testing.assert_allclose(center, expected)
    np.testing.assert_allclose(report["center"], expected)
    np.testing.assert_allclose(design, predictions[[3, 1]]-expected)
    original = trees.basis(models, x, v)
    uniform = basis(models, x, v, np.ones(len(x)))
    assert original[3] == uniform[3]
    for j in (0, 1, 2):
        np.testing.assert_array_equal(original[j], uniform[j])
    np.testing.assert_array_equal(nodes, original[0])


def test_invalid_weights_shapes_and_labels():
    z, a, y, mu, groups, rows = _sample()
    for bad in (rows[:-1], rows[:, None], np.zeros_like(rows), -rows, rows*np.nan, rows*np.inf):
        with pytest.raises(ValueError):
            calibrate(z, a, y, mu, groups, bad)
        with pytest.raises(ValueError):
            basis([], z, z, bad)
    args = [z, a, y, mu, groups, rows]
    for index, value in ((0, z[:, :0]), (1, a[:, :2]), (2, y+1), (3, np.nan),
                         (4, groups[:-1]), (0, z*np.nan)):
        with pytest.raises(ValueError):
            calibrate(*args[:index], value, *args[index+1:])

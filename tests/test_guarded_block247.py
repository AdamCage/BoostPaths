"""Exhaustive relabelings and independent LPs for the first blocking budget."""
from itertools import combinations

import numpy as np
import pytest
from scipy.optimize import linprog
from scipy.special import expit

from boostpaths.guarded_paths.block import block, threshold, witness
from boostpaths.guarded_paths.pool import solve


def _slopes(f, labels):
    """Derivatives at the anchor, first toward column 2, then column 1."""
    directions = f[:, [2, 1]] - f[:, :1]
    return (expit(f[:, 0]) - labels) @ directions / len(f)


def _all_labels(y, k):
    for changed in range(0, 2 * k + 1, 2):
        for ids in combinations(range(len(y)), changed):
            moved = y.copy()
            moved[list(ids)] = 1 - moved[list(ids)]
            if moved.sum() == y.sum():
                yield moved


def _check(f, y, k):
    slopes = _slopes(f, np.stack(list(_all_labels(y, k))))
    # Epigraph, one constraint per labeling, free objective coordinate.
    primal = linprog([0., 1.], A_ub=np.c_[slopes[:, 1] - slopes[:, 0], -np.ones(len(slopes))],
                     b_ub=-slopes[:, 0], bounds=[(0., 1.), (None, None)], method="highs")
    assert primal.success, primal.message
    result = block(f, y, k)
    assert isinstance(result.rays, int) and 2 <= result.rays <= 64
    assert all(type(v) is float for v in (result.left, result.right, result.z,
                                          result.lower, result.upper))
    assert 0. <= result.z <= 1.
    assert 0. <= result.upper - result.lower <= 1.e-10
    assert result.lower <= primal.fun + 1.e-11
    assert result.upper >= primal.fun - 1.e-11
    assert np.allclose([result.left, result.right], slopes.max(axis=0), rtol=0., atol=1.e-13)
    observed = (slopes @ [1. - result.z, result.z]).max()
    assert abs(result.upper - observed) < 1.e-13

    prob, first, second = witness(f, y, k)
    assert 0. <= prob <= 1.
    labels = []
    for ids in (first, second):
        moved = y.copy()
        assert ids.ndim == 1 and np.issubdtype(ids.dtype, np.integer)
        assert len(np.unique(ids)) == len(ids) <= 2 * k
        assert np.all((0 <= ids) & (ids < len(y)))
        moved[ids] = 1 - moved[ids]
        assert moved.sum() == y.sum()
        labels.append(moved)
    dual = _slopes(f, prob * labels[0] + (1. - prob) * labels[1])
    assert abs(dual.min() - result.lower) < 1.e-13
    return primal.fun


@pytest.mark.parametrize("seed", range(12))
def test_against_all_labelings_and_epigraph(seed):
    rng = np.random.default_rng(seed)
    y = rng.permutation([1] * (1 + seed % 4) + [0] * 5)
    f = rng.normal(size=(len(y), 3))
    f[:, 1:] += rng.uniform(0., 2.) * (2 * y - 1)[:, None]
    if seed % 2:
        f = np.rint(f)
    original, labels = f.copy(), y.copy()
    costs = [_check(f, y, k) for k in range(min(y.sum(), len(y) - y.sum()) + 1)]
    assert np.all(np.diff(costs) >= -1.e-12)
    assert threshold(f, y) == next((i for i, t in enumerate(costs) if t >= -1.e-10), None)
    np.testing.assert_array_equal(original, f)
    np.testing.assert_array_equal(labels, y)


def test_mixed_attack_required_even_when_both_axes_are_blocked():
    f = np.zeros((12, 3))
    f[:3, 1] = f[3:6, 2] = [3., 1., 1.]
    y = np.repeat([1, 0], 6)
    a = block(f, y, 1)
    assert a.left == a.right == pytest.approx(1 / 24)
    assert a.z == .5 and a.lower == pytest.approx(-1 / 12)
    assert witness(f, y, 1)[0] == .5
    assert _slopes(f, np.stack(list(_all_labels(y, 1)))).min(axis=1).max() < a.lower
    assert solve(f, y, 1).worst < 0.
    assert block(f, y, 2).lower == pytest.approx(1 / 24)
    assert solve(f, y, 2).worst == 0.
    assert threshold(f, y) == 2
    # The crossing moves off the dyadic grid.
    f[:, 1] *= 2.
    _check(f, y, np.int64(1))
    assert block(f, y, 1).z == pytest.approx(1 / 3, abs=1.e-10)


def test_constants_ties_and_unblockable_intercept():
    f = np.tile([0., -3., 2.], (12, 1))
    y = np.repeat([1, 0], 6)
    for k in (0, 1, 6):
        a = block(f, y, k)
        assert a.left == a.right == a.lower == a.upper == 0.
    assert threshold(f, y) == 0
    y[:3] = 0
    assert threshold(f, y) is None
    assert block(f, y, 3).z == 1.
    assert block(f[:, [0, 2, 1]], y, 3).z == 0.
    assert threshold(f, np.zeros(len(y))) is None
    assert threshold(f * 0. + 800., y) == 0
    assert threshold(f * 1.e-11, y) == 0
    assert threshold(f * 1.e-9, y) is None


@pytest.mark.parametrize("bad", [-1, 2, 1.5, True, None, "1"])
def test_invalid_budgets(bad):
    with pytest.raises(ValueError):
        block(np.zeros((3, 3)), [1, 0, 1], bad)


@pytest.mark.parametrize("f,y", [(np.zeros((2, 2)), [0, 1]), (np.zeros((1, 3)), [0, 1]),
                                  (np.zeros((0, 3)), []), (np.zeros((2, 3)), [0, -1]),
                                  (np.full((2, 3), np.inf), [0, 1])])
def test_invalid_arrays(f, y):
    with pytest.raises(ValueError):
        threshold(f, y)
    with pytest.raises(ValueError):
        block(f, y, 0)

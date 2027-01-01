"""Independent direct loss calculation for small nodes, no prefix sums or tree code."""
from itertools import permutations

import numpy as np
import pytest

from boostpaths.expression_paths.grammar import (
    OPS, Expression, column, counts, evaluate, tolerances,
)
from boostpaths.expression_paths.search import route, threshold


def _direct(x, g, h, minimum, ridge):
    """Interpolate the quadratic at ±1 and 0, checking both missing routes."""
    best = (0., 0., 0, 0., 0.)
    for t in sorted(set(x[np.isfinite(x)])):
        for missing in (0, 1):
            mask = np.array([v > t if np.isfinite(v) else bool(missing) for v in x])
            if mask.sum() < minimum or (~mask).sum() < minimum:
                continue
            q = np.average(mask, weights=h)

            def reduction(step):
                delta = (mask.astype(float)-q)*step
                return np.sum(2*g*delta-h*delta**2)-ridge*step**2

            plus, minus = reduction(1.), reduction(-1.)
            jump = (minus-plus)/(2*(plus+minus))
            gain = reduction(jump)
            if gain > best[0]+1e-12:
                best = (gain, t, missing, q, jump)
    return best


@pytest.mark.parametrize("minimum", (1, 2, 4, 6))
def test_direct_all_observed_cuts(minimum):
    rng = np.random.default_rng(254812)
    x = np.array([1., 3., 1., 2., np.nan, 4., 3., np.nan, 1., 5.])
    infinities = x.copy()
    infinities[[1, 3]] = [-np.inf, np.inf]
    for v in [x, infinities, np.ones(10), np.full(10, np.nan), np.minimum(x, 1.), np.nan_to_num(x)]:
        for _ in range(10):
            g, h = rng.normal(size=len(v)), rng.uniform(.03, .31, len(v))
            actual = threshold(v, g, h, minimum, 6., 128)
            expected = _direct(v, g, h, minimum, 6.)
            np.testing.assert_allclose(actual, expected, rtol=2e-13, atol=1e-13)
            if actual[0]:
                mask = route(v, *actual[1:3])
                assert min(mask.sum(), (~mask).sum()) >= minimum
                assert not mask[v == actual[1]].any()
                assert (mask[~np.isfinite(v)] == expected[2]).all()


def test_tie_break_and_stopping():
    v = np.array([1., 1., 2., 2., 3., 3.])
    h = np.ones(6)
    assert threshold(v, np.array([1., 1., 0., 0., -1., -1.]), h, 2, 6., 128)[1:3] == (1., 0)
    assert threshold(v, np.zeros(6), h, 2, 6., 128)[0] == 0.
    assert threshold(v, np.ones(6), h, 2, 6., 128)[0] == 0.


@pytest.mark.parametrize("missing", (False, True))
def test_precomputed_ros_and_live_expression(missing):
    # This array is the by-hand division. Negative revenue is undefined here.
    raw = np.array([[0, 1], [1, 4], [2, 8], [1, 2], [4, 4], [6, 3],
                    [1, 0], [1, -2], [np.nan, 1], [2, 1e-18]], dtype=float)
    ros = np.array([0., .25, .25, .5, 1., 2., np.nan, np.nan, np.nan, np.nan])
    select = np.where(np.isnan(ros), missing, ros > .25)
    g, h = select.astype(float)-.5, np.full(len(raw), .25)
    # Deliberately unrelated axis codes. The ratio must use the raw table.
    encoded = np.column_stack((np.zeros_like(raw), ros))
    idx = np.array([6, 0, 3, 5, 1, 9, 8, 2, 4, 7])
    tol = tolerances(raw)
    axis = column(Expression("axis", (2,)).key, encoded, raw, idx, tol, True)
    live = column(Expression("ratio", (0, 1)).key, encoded, raw, idx, tol, True)
    np.testing.assert_array_equal(live, axis)
    expected = _direct(ros, g, h, 2, 6.)
    for values in (axis, live):
        state = threshold(values, g[idx], h[idx], 2, 6., 128)
        np.testing.assert_allclose(state, expected, atol=1e-14)
        assert state[1:3] == (.25, int(missing))
        np.testing.assert_array_equal(route(values, *state[1:3]), select[idx])


def test_sign_tolerance_transfer_and_invalid_values():
    expr = Expression("ratio", (0, 1))
    train = np.array([[.4, 2.], [-.3, -1.], [1., 4.]])
    x = np.array([[1., -2.], [-1., -2.], [-1., -4.], [1., 4.], [1., 2.],
                  [1., 0.], [1., -0.], [1., 1e-15], [1., 4e-12], [1., -4e-12],
                  [1., np.nan], [np.inf, 2.], [1., -np.inf], [1., 1e20]])
    for unit in (1., 1e6, 1e-6):
        tol = tolerances(train*unit)
        y = evaluate(expr, x*unit, tol)
        np.testing.assert_allclose(y[:5], [-.5, .5, .25, .25, .5])
        assert np.isnan(y[5:13]).all()
        assert y[-1] == pytest.approx(1e-20, abs=1e-30)
        np.testing.assert_array_equal(route(y[:5], .25, 1), [0, 1, 0, 0, 1])
        positive = evaluate(expr, x*unit, tol, positive=True)
        assert np.isnan(positive[:3]).all()
        np.testing.assert_array_equal(positive[3:], y[3:])
    # A reciprocal tests a different predicate on this signed support.
    reciprocal = evaluate(Expression("ratio", (1, 0)), x, tolerances(train))
    assert reciprocal[5] == 0. and np.isnan(evaluate(expr, x, tolerances(train))[5])


def test_overflow_and_cancellation():
    z = np.zeros(4)
    big = np.array([[1e308, 1e308, 1e308, 1e308]])
    for op, idx in [("sum", (0, 1)), ("prod", (0, 1)), ("radius", (0, 1)),
                    ("prod_div", (0, 1, 2)), ("diff_sum", (0, 1, 2, 3))]:
        assert np.isnan(evaluate(Expression(op, idx), big, z)[0])
    x = np.array([[2., 1., 4., -4.], [2., 1., 4., -4.+1e-14], [2., 1., -4., 2.]])
    val = evaluate(Expression("diff_sum", (0, 1, 2, 3)), x, tolerances(x))
    np.testing.assert_array_equal(val, [np.nan, np.nan, -.5])
    assert np.isnan(evaluate(Expression("ratio", (0, 1)), [[1e308, .01]], [0., 0.])[0])


def test_registry_values_and_symmetries():
    x = np.array([[2., -3., 7., -4.]])
    expected = {"axis": 2., "ratio": -2/3, "sum": -1., "diff": 5., "prod": -6.,
                "absdiff": 5., "radius": 13., "diff_div": 5/7, "sum_div": -1/7,
                "prod_div": -6/7, "diff_sum": 5/3, "sum_sum": -1/3}
    assert set(expected) == {op.name for op in OPS}
    for op in OPS:
        expr = Expression(op.name, tuple(range(op.arity)))
        assert evaluate(expr, x, tolerances(x))[0] == pytest.approx(expected[op.name])
        assert Expression.from_key(expr.key) == expr
    for p in (1, 2, 3, 4, 5):
        for k, count in zip(range(2, 5), counts(p), strict=True):
            exprs = {Expression(op.name, cols) for op in OPS if op.arity == k
                     for cols in permutations(range(p), k)}
            assert len(exprs) == count == len(set(map(str, exprs)))
    assert Expression("diff", (0, 1)) != Expression("diff", (1, 0))
    assert Expression("ratio", (0, 1)) != Expression("ratio", (1, 0))
    assert Expression("sum_sum", (0, 1, 2, 3)) == Expression("sum_sum", (1, 0, 3, 2))
    assert Expression("sum_sum", (0, 1, 2, 3)) != Expression("sum_sum", (2, 3, 0, 1))
    for bad in ((0,), (0, 0), (0, -1), (0., 1)):
        with pytest.raises(ValueError):
            Expression("ratio", bad)

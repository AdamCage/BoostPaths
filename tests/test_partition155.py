from math import comb

import numpy as np
import pytest
from sklearn.base import clone

from boostpaths.partition_table import _detail, _xscore, PartitionTableBoost


def test_ridge_constrained_optimum_by_kkt():
    rng = np.random.default_rng(42)
    g, h = rng.normal(size=15), rng.uniform(.2, 3., 15)
    g[4] = h[4] = 0.
    h[10:] = g[10:] = 0.
    slopes = _detail(g, h, 3, 5, 1.5)
    np.testing.assert_allclose(slopes[10:], 0.)
    for k in range(2):
        j = slice(5*k, 5*k+5)
        matrix = np.zeros((6, 6))
        matrix[:5, :5] = np.diag(h[j]+1.5)
        matrix[5, :5] = matrix[:5, 5] = h[j]
        expected = np.linalg.solve(matrix, np.r_[g[j], 0.])
        np.testing.assert_allclose(slopes[j], expected[:5], atol=1e-14)
        assert abs(h[j] @ slopes[j]) < 1e-12
    assert slopes[4] == 0.


def test_score_invariant_to_parent_offsets():
    rng = np.random.default_rng(2)
    g, h, d = rng.normal(size=12), rng.uniform(.1, 1., 12), rng.normal(size=12)
    a = _xscore(g, h, d, 3, 4)
    shift = np.repeat([2., .45, -.8], 4)
    b = _xscore(g+h*shift, h, d+shift, 3, 4)
    np.testing.assert_allclose(a, b, atol=1e-13)


def test_xor_at_the_root():
    x = np.tile([[-1., -1.], [-1., 1.], [1., -1.], [1., 1.]], (100, 1))
    y = (x[:, 0]*x[:, 1] > 0).astype(int)
    m = PartitionTableBoost(n_estimators=1).fit(x, y, validation_indices=np.arange(80))
    assert m.estimators_[0][-1][0].widths == (2,)
    np.testing.assert_array_equal(m.predict(x), y)


@pytest.mark.parametrize("selection", ("mixed", "single", "pooled"))
def test_grouped_game(selection):
    rng = np.random.default_rng(71)
    x = rng.integers(0, 5, size=(500, 7)).astype(float)
    y = np.where((x[:, 1] == x[:, 2]) | (x[:, 0] > x[:, 3]), "b", "a")
    m = clone(PartitionTableBoost(n_estimators=6, selection=selection)).fit(x, y)
    groups = np.array([3, 1, 2, 0, 0, 2, 1])
    r = x[7]
    bias, phi = m.explain(x[:11], reference=r, groups=groups)
    np.testing.assert_allclose(phi.sum(1)+bias, m.decision_function(x[:11]), atol=1e-12)
    for i in range(4):
        samples = np.where((np.arange(16)[:, None] >> groups) & 1, x[i], r)
        raw = m.decision_function(samples)
        for j in range(4):
            expected = sum((raw[k | (1 << j)]-raw[k])/(4*comb(3, k.bit_count()))
                           for k in range(16) if not k & (1 << j))
            assert phi[i, j] == pytest.approx(expected, abs=1e-12)
    for _, _, _, tables in m.estimators_:
        for t in tables:
            assert len(set(t.columns)) == len(t.columns) == sum(t.widths) <= 4
            assert len(t.values) <= m.max_cells
            if selection == "single":
                assert 2 not in t.widths
    np.testing.assert_allclose(m.predict_proba(x).sum(1), 1.)


def test_constant_fields_and_options():
    x, y = np.ones((100, 3)), np.arange(100) % 2
    m = PartitionTableBoost(n_estimators=3).fit(x, y)
    np.testing.assert_allclose(m.predict_proba(x), .5)
    np.testing.assert_array_equal(m.explain(x)[1], np.zeros_like(x))
    for options in ({"max_cells": -1}, {"selection": "x"}, {"sample": 4}, {"patience": True}):
        with pytest.raises(ValueError):
            PartitionTableBoost(**options).fit(x, y)
    with pytest.raises(ValueError):
        m.explain(x, groups=np.array([-1, 0, 1]))

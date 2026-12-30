"""Verify exact grouped inference under mixed parent descriptors and idle nodes."""
from math import comb
import pickle

import numpy as np
import pytest
from sklearn.exceptions import NotFittedError

from boostpaths.compiled_fork import CompiledFork
from boostpaths.fork_table import ARITY, ForkTable, ForkTableBoost, coordinates


def _equal(left, right):
    a, b = np.asarray(left), np.asarray(right)
    assert a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes()


def _compare(m, c, x, ref, groups):
    for key in ("decision_function", "predict_proba", "predict"):
        _equal(getattr(c, key)(x), getattr(m, key)(x))
    for g in (groups, None, np.zeros(x.shape[1], dtype=int)):
        base, phi = c.explain(x, reference=ref, groups=g)
        expected, original = m.explain(x, reference=ref, groups=g)
        _equal(base, expected)
        _equal(phi, original)
        np.testing.assert_allclose(base+phi.sum(1), m.decision_function(x), atol=1e-12, rtol=0.)


@pytest.mark.parametrize("cap", range(1, 7))
@pytest.mark.parametrize("switch", (False, True))
def test_fitted_paths_and_cut_ties(cap, switch):
    rng = np.random.default_rng(42)
    x = rng.standard_normal((400, 8))
    y = np.where(x[:, 0]*x[:, 1]+x[:, 2]+x[:, 3] > 0, "yes", "no")
    geometry = ("axis", "grid", "surface")[(cap-1) % 3]
    m = ForkTableBoost(n_estimators=3, geometry=geometry, switch=switch, max_fields=cap,
                       max_bins=256, slack=None if switch else 0.).fit(x, y)
    c = CompiledFork().capture(m)
    z = np.column_stack(m.estimators_[0][1])[:9]
    rows = np.vstack((z, np.nextafter(z, np.inf), np.nextafter(z, -np.inf), x.max(0)))
    g = np.array([3, 0, 1, 1, 2, 0, 3, 2], np.uint8)
    _compare(m, c, rows[::-1], x[0], g)
    _compare(m, pickle.loads(pickle.dumps(c)), rows[:1], None, g)


def _all_kinds():
    # Force a switch in the second level and idle parents in the third.
    # The first column always routes left or right by its most significant bit.
    m = ForkTableBoost(max_fields=6)
    m.classes_, m.center_, m.n_features_in_ = np.arange(2), np.zeros(6), 6
    m.weights_ = np.array([.1, .2, .3, 0., 1e-300, .4])
    m.estimators_ = []
    cuts, size = [np.arange(255, dtype=float)+.5 for _ in range(6)], np.full(6, 256)
    rng = np.random.default_rng(161)
    for path in range(6):
        trees = []
        for kind in range(2, 9):
            desc = np.array([[1, 0, 0, 0, 0], [kind, 1, 2, 3, 4], [1, 5, 0, 0, 0],
                             [0, 0, 0, 0, 0], [3, 2, 3, 4, 0], [1, 1, 0, 0, 0], [0, 0, 0, 0, 0]],
                            dtype=np.int32)
            routes = rng.integers(0, 2, size=(7, 256), dtype=np.uint8)
            routes[0] = np.arange(256) >> 7
            routes[[3, 6]] = 0
            fields = np.unique([j for node in desc for j in node[1:1+ARITY[node[0]]]]).astype(np.int64)
            trees.append(ForkTable(desc, routes, np.array([2, 2, 2]), rng.normal(size=8),
                                   fields, coordinates(size)))
        m.estimators_.append((path/7, cuts, size, trees))
    return m


def test_all_descriptors_against_complete_coalitions_and_multiple_batches():
    m = _all_kinds()
    c = CompiledFork().capture(m)
    x = np.random.default_rng(7).integers(0, 256, (4200, 6))
    x[0], x[1] = 0, 255
    ref, groups = x[51], np.array([1, 3, 3, 2, 0, 2])
    _equal(c.decision_function(x), m.decision_function(x))
    _compare(m, c, x[:64], ref, groups)
    _, phi = c.explain(x[:9], reference=ref, groups=groups)
    for point, attrs in zip(x, phi):
        probe = np.where((np.arange(16)[:, None] >> groups) & 1, point, ref)
        f = m.decision_function(probe)
        for j in range(4):
            target = sum((f[k | 1 << j]-f[k])/(4*comb(3, k.bit_count()))
                         for k in range(16) if not k & (1 << j))
            assert abs(attrs[j]-target) < 1e-12


def test_constant_inputs_and_frozen_copy():
    x = np.ones((100, 4))
    model = ForkTableBoost(n_estimators=2).fit(x, np.arange(100) % 2)
    c = CompiledFork().capture(model)
    _compare(model, c, x[:8], None, [0, 1, 1, 0])
    m = _all_kinds()
    c.capture(m)
    rows = np.full((2, 6), 42.)
    expected = c.decision_function(rows)
    for _, _, _, trees in m.estimators_:
        for tree in trees:
            tree.values[:] = 0.
    m.weights_[:] = 0.
    _equal(c.decision_function(rows), expected)


def test_input_limits_and_unsafe_indices():
    c, x = CompiledFork(), np.ones((4, 6))
    with pytest.raises(NotFittedError):
        c.predict(x)
    with pytest.raises(TypeError):
        c.capture(None)
    with pytest.raises(NotFittedError):
        c.capture(ForkTableBoost())
    m = _all_kinds()
    c.capture(m)
    for bad in (x[:0], x[0], x[:, :-1], np.full_like(x, np.nan)):
        with pytest.raises(ValueError):
            c.decision_function(bad)
    for g in ([1]*6, [-1]*6, [0, 1], np.zeros(6)):
        with pytest.raises(ValueError):
            c.explain(x, groups=g)
    with pytest.raises(ValueError):
        c.explain(x, reference=np.full(6, np.inf))
    tree = m.estimators_[0][-1][0]
    for array, key, value in ((tree.nodes, (0, 0), 9), (tree.routes, (0, 0), 2),
                              (tree.nodes, (0, 1), -1), (tree.fields, 0, 7), (tree.fanout, 0, 19)):
        before = array[key]
        array[key] = value
        with pytest.raises(ValueError):
            c.capture(m)
        array[key] = before
    _equal(c.decision_function(x), m.decision_function(x))

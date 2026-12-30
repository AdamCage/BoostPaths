"""Numerical parity, coalition semantics and snapshot safety for Duo inference."""
from math import comb
import pickle

import numpy as np
import pytest
from sklearn.exceptions import NotFittedError

from boostpaths.compiled_duo import CompiledDuo
from boostpaths.duo_table import DuoTableBoost
from boostpaths.stable_duo import StableDuoBoost


def _equal(left, right):
    a, b = np.asarray(left), np.asarray(right)
    assert a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes()


def _compare(m, c, x, ref, groups):
    for name in ("predict", "predict_proba", "decision_function"):
        _equal(getattr(m, name)(x), getattr(c, name)(x))
    for g in (None, groups, np.zeros(x.shape[1], dtype=int)):
        base, phi = c.explain(x, reference=ref, groups=g)
        other, target = m.explain(x, reference=ref, groups=g)
        _equal(base, other)
        _equal(phi, target)
        np.testing.assert_allclose(base+phi.sum(1), m.decision_function(x), atol=1e-12, rtol=0.)


@pytest.mark.parametrize("mode", ["duo", "grid", "screened"])
@pytest.mark.parametrize("stable", [False, True])
def test_original_and_calibrated_with_cut_ties(mode, stable):
    rng = np.random.default_rng(42)
    x = rng.normal(size=(520, 6))
    y = np.where(x[:, 0]*x[:, 1]+.3*x[:, 3] > 0, "yes", "no")
    groups = np.array([3, 0, 1, 0, 2, 1], np.uint8)
    cls = StableDuoBoost if stable else DuoTableBoost
    kwargs = {"groups": groups} if stable else {}
    m = cls(mode=mode, n_estimators=5, max_bins=256).fit(x, y, **kwargs)
    if stable:
        assert np.any(m.field_retention_ < 1)
    c = CompiledDuo().capture(m)
    cuts = m.estimators_[0][1]
    points = np.column_stack(cuts)
    z = np.vstack([np.nextafter(points[:8], -np.inf), points[:8],
                   np.nextafter(points[:8], np.inf), x.max(axis=0), x.min(axis=0)])
    _compare(m, c, z[::-1], x[50], groups)
    _compare(m, pickle.loads(pickle.dumps(c)), z[:1], None, groups)


@pytest.mark.parametrize("g", [[0, 0, 2, 3, 1, 1], [3, 2, 1, 0, 2, 2]])
def test_joint_gate_original_groups_against_all_coalitions(g):
    rng = np.random.default_rng(42)
    x = rng.integers(0, 2, (3000, 6))
    y = (x[:, 0] ^ x[:, 1]) | (x[:, 2] & x[:, 3] & x[:, 4])
    m = DuoTableBoost(n_estimators=5, mode="grid").fit(x, y)
    c = CompiledDuo().capture(m)
    assert np.any(c._packed.second >= 0)
    ref = x[92]
    _compare(m, c, x[:16], ref, g)
    base, phi = c.explain(x[:4], reference=ref, groups=g)
    for point, values in zip(x, phi):
        cases = np.where((np.arange(16)[:, None] >> g) & 1, point, ref)
        f = m.decision_function(cases)
        assert base == f[0]
        for j in range(4):
            expected = sum((f[k | 1 << j]-f[k])/(4*comb(3, k.bit_count()))
                           for k in range(16) if not k & (1 << j))
            assert abs(expected-values[j]) < 1e-12


def test_empty_gates_stable_zero_weights_and_recapture():
    x = np.ones((100, 4))
    y = np.arange(100) % 2
    m = DuoTableBoost(n_estimators=2).fit(x, y)
    c = CompiledDuo().capture(m)
    _compare(m, c, x, None, [0, 1, 1, 0])
    x = np.random.default_rng(36).normal(size=(100, 4))
    m = StableDuoBoost(n_estimators=3, slack=0.).fit(x, y)
    assert (m.weights_ == 0).any()
    c.capture(m)
    _compare(m, c, x, None, [0, 0, 1, 2])
    base, phi = c.explain(x)
    f = c.decision_function(x)
    for _, grid, _, seq in m.estimators_:
        grid[0][:] = -1.
        for t in seq:
            t.values[:] = 0.
    m.center_[:] = 3.
    m.weights_[:] = 0.
    _equal(c.decision_function(x), f)
    _equal(c.explain(x)[0], base)
    _equal(c.explain(x)[1], phi)


def test_validation_and_malformed_routes():
    x = np.random.default_rng(377).normal(size=(180, 5))
    c = CompiledDuo()
    with pytest.raises(TypeError):
        c.capture(None)
    with pytest.raises(NotFittedError):
        c.capture(DuoTableBoost())
    with pytest.raises(NotFittedError):
        c.decision_function(x)
    m = DuoTableBoost(n_estimators=3).fit(x, np.arange(len(x)) % 2)
    c.capture(m)
    for bad in (x[:, :4], x[:0], x[0], np.full_like(x, np.nan)):
        with pytest.raises(ValueError):
            c.decision_function(bad)
    for bad in ([1]*5, [-1, 0, 1, 2, 3], [0, 1], np.zeros(5)):
        with pytest.raises(ValueError):
            c.explain(x, groups=bad)
    with pytest.raises(ValueError):
        c.explain(x, reference=np.full(5, np.inf))
    expected = c.decision_function(x)
    m.estimators_[0][-1][0].gates[0][1][0, 0] = 900
    with pytest.raises(ValueError):
        c.capture(m)
    _equal(expected, c.decision_function(x))

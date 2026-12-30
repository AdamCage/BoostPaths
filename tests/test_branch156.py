from math import comb

import numpy as np
import pytest
from sklearn.base import clone

from boostpaths.branch_table import BranchTableBoost, _buckets


@pytest.mark.parametrize("local", [True, False])
def test_local_grouped_shapley_and_inspection(local):
    rng = np.random.default_rng(413)
    x = rng.standard_normal((400, 6))
    x[:, 2] = rng.integers(0, 4, len(x))
    y = (x[:, 1]*x[:, 3]+x[:, 4]/2 > 0).astype(int)
    m = clone(BranchTableBoost(n_estimators=5, local=local))
    m.fit(x, y, validation_indices=np.arange(100))
    groups = np.array([3, 0, 1, 2, 1, 3])
    base, phi = m.explain(x[:10], reference=x[20], groups=groups)
    np.testing.assert_allclose(base+phi.sum(1), m.decision_function(x[:10]), atol=1e-12)
    for i in range(5):
        cases = np.where((np.arange(16)[:, None] >> groups) & 1, x[i], x[20])
        f = m.decision_function(cases)
        for j in range(4):
            expected = sum((f[k | 1 << j]-f[k])/(4*comb(3, k.bit_count())) for k in range(16)
                           if not k & (1 << j))
            assert phi[i, j] == pytest.approx(expected, abs=1e-12)
    differences = []
    for _, _, sizes, trees in m.estimators_:
        for t in trees:
            width = 1
            assert len(t.gates) <= 5
            for j, route, count in t.gates:
                assert route.shape == (width, sizes[j])
                assert 0 <= route.min() <= route.max() < count
                differences.append(bool((route != route[0]).any()))
                width *= count
            assert len(t.values) == width <= 512
    assert any(differences) == local
    assert np.isfinite(m.predict_proba(x)).all()


def test_nominal_reordering_and_zero_histograms():
    g = np.array([2., -2., 2., -2.])
    h = np.ones(4)
    nom = _buckets(g, h, 2, 1., True)
    ordered = _buckets(g, h, 2, 1., False)
    assert nom[0] == nom[2] != nom[1] == nom[3]
    assert (np.diff(ordered) >= 0).all()
    assert not _buckets(np.zeros(4), np.zeros(4), 8, 1., False).any()


def test_constant_fields():
    x, y = np.ones((100, 4)), np.arange(100) % 2
    m = BranchTableBoost(n_estimators=3).fit(x, y)
    np.testing.assert_allclose(m.predict_proba(x), .5)
    np.testing.assert_array_equal(m.explain(x)[1], np.zeros_like(x))
    for options in (dict(max_bins=257), dict(local=1), dict(sample=0), dict(random_state=-1)):
        with pytest.raises(ValueError):
            BranchTableBoost(**options).fit(x, y)

from math import comb

import numpy as np
import pytest
from sklearn.base import clone

from boostpaths.branch_table import BranchTableBoost
from boostpaths.duo_table import DuoTableBoost, GridTree, PAIRS, _product, _utility


def test_product_at_uint8_boundaries():
    a = np.arange(256, dtype=np.uint8)
    np.testing.assert_array_equal(_product(a, a[::-1], 256, 256),
                                  4*(a // 64)+(a[::-1] // 64))
    np.testing.assert_array_equal(_product(a[:2], a[:2], 2, 2), [0, 10])


def test_transferred_utility_profiles_the_recipient_offset():
    # Pilot slopes (+1, -1) with ridge 1. Recipient mass ratio 3:1 shifts them by 1/2.
    code = np.array([0, 1, 0, 1])
    g, h = np.array([2., -2., 2., -1.]), np.array([1., 1., 3., 1.])
    rows = np.zeros(4, np.int64)
    route = np.array([[0, 1]], np.int32)
    result = _utility(code, rows, route, 2, g, h, 2, 1.)
    np.testing.assert_allclose(result, [1.-.5*3*.25, 1.5-.5*2.25])


@pytest.mark.parametrize("mode", ["duo", "grid", "screened"])
def test_joint_route_and_exact_original_groups(mode):
    rng = np.random.default_rng(42)
    x = rng.integers(0, 2, (3000, 6))
    y = (x[:, 0] ^ x[:, 1]) | (x[:, 2] & x[:, 3] & x[:, 4])
    m = clone(DuoTableBoost(n_estimators=5, mode=mode)).fit(x, y)
    if mode != "duo":
        assert (y == m.predict(x)).mean() > .99
    joint, continued = 0, 0
    for i, (_, _, sizes, trees) in enumerate(m.estimators_):
        for tree in trees:
            if not isinstance(tree, GridTree):
                continue
            assert i in (1, 5)
            assert sum(k >= 0 for j, k, route, count in tree.gates) <= 1
            width = 1
            for pos, (j, k, route, count) in enumerate(tree.gates):
                assert route.shape == (width, sizes[j] if k < 0 else 16)
                assert 0 <= route.min() <= route.max() < count
                width *= count
                joint += int(k >= 0)
                continued += int(k >= 0 and pos+1 < len(tree.gates))
            assert width == len(tree.values) <= 512
    assert (joint > 0) == (continued > 0) == (mode != "duo")
    for groups in (np.array([3, 0, 1, 2, 1, 3]), np.array([1, 1, 2, 0, 2, 3])):
        base, phi = m.explain(x[:4], reference=x[20], groups=groups)
        np.testing.assert_allclose(base+phi.sum(1), m.decision_function(x[:4]), atol=1e-12)
        for i in range(4):
            cases = np.where((np.arange(16)[:, None] >> groups) & 1, x[i], x[20])
            f = m.decision_function(cases)
            for j in range(4):
                expected = sum((f[k | 1 << j]-f[k])/(4*comb(3, k.bit_count())) for k in range(16)
                               if not k & (1 << j))
                assert phi[i, j] == pytest.approx(expected, abs=1e-12)


def test_duo_preserves_paired_parent_curves():
    x = np.random.default_rng(5).normal(size=(450, 8))
    y = x[:, 2]*x[:, 4] > 0
    m = DuoTableBoost(n_estimators=4, mode="duo").fit(x, y)
    controls = {local: BranchTableBoost(n_estimators=4, local=local).fit(x, y) for local in (True, False)}
    for i, (path, local) in enumerate(PAIRS):
        np.testing.assert_array_equal(m.validation_curves_[i], controls[local].validation_curves_[path])


def test_input_limits_and_constants():
    x, y = np.ones((100, 4)), np.arange(100) % 2
    m = DuoTableBoost(n_estimators=3).fit(x, y)
    np.testing.assert_allclose(m.predict_proba(x), .5)
    np.testing.assert_array_equal(m.explain(x)[1], np.zeros_like(x))
    for options in (dict(max_bins=257), dict(mode="bad"), dict(sample=0), dict(random_state=-1)):
        with pytest.raises(ValueError):
            DuoTableBoost(**options).fit(x, y)

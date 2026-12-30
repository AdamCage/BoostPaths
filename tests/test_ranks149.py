from itertools import product
from math import comb

import numpy as np
import pytest

from boostpaths.concentrated import ConcentratedTableBoost
from boostpaths.rank_certificate import RankedTableSnapshot, _test, sum_norm
from boostpaths.streamed import StreamedTableBoost


def shapley_matrix(d):
    m = np.zeros((d, 1 << d))
    for j in range(d):
        for i in range(1 << d):
            if (i >> j) & 1:
                continue
            weight = 1/(d*comb(d-1, i.bit_count()))
            m[j, i] = -weight
            m[j, i | 1 << j] = weight
    return m


@pytest.mark.parametrize("d", list(range(2, 13)))
def test_sharp_constants(d):
    a = shapley_matrix(d)
    for sign, expected in ((-1, 2.), (1, sum_norm(d))):
        c = a[0]+sign*a[1]
        assert np.sum(abs(c)) == pytest.approx(expected)
        shap = a @ np.sign(c)
        assert shap[0]+sign*shap[1] == pytest.approx(expected)
    if d <= 4:
        games = np.array(list(product([-1., 1.], repeat=1 << d)))
        assert np.max(abs(games @ c)) == pytest.approx(sum_norm(d))


def test_pair_can_certify_when_field_bounds_cannot():
    phi = np.array([[3., .5], [2., .1], [-3., .5], [-2., 0.]])
    fields = np.full(2, 2.)
    _, basic, _ = _test(phi, 1, fields, {}, 0.)
    _, sharper, _ = _test(phi, 1, fields, {(0, 1): (2., 2.)}, 0.)
    assert not basic.any()
    np.testing.assert_array_equal(sharper, [True, False, True, False])


@pytest.mark.parametrize("model", [StreamedTableBoost, ConcentratedTableBoost])
def test_certificate_applies_to_original(model):
    rng = np.random.default_rng(42)
    x = rng.normal(size=(365, 6))
    y = (x[:, 0]*x[:, 1]+x[:, 3]-.4*x[:, 5] > 0).astype(int)
    m = model(random_state=7, n_estimators=18).fit(x, y)
    groups = np.array([3, 0, 0, 2, 1, 4])
    for budget in (0., .02, 1., 100.):
        small = RankedTableSnapshot(budget=budget).capture(m, groups=groups)
        for k in (1, 3, 4):
            ref = x[101+k]
            _, phi = m.explain(x[:30], groups=groups, reference=ref)
            _, values, ids, passed, margin = small.top_set(x[:30], reference=ref, k=k)
            assert np.all(abs(phi-values) <= small.field_bounds_+1e-10)
            assert np.all(margin[passed] > 0)
            full = np.argsort(-abs(phi), axis=1, kind="stable")[:, :k]
            np.testing.assert_array_equal(np.sort(ids[passed]), np.sort(full[passed]))
            for i in range(5):
                for j in range(i+1, 5):
                    both = small._common.get((i, j), (0., 0.))
                    d = phi-values
                    for idx, sign in enumerate((-1, 1)):
                        b = small.field_bounds_[i]+small.field_bounds_[j]-both[idx]
                        assert np.max(abs(d[:, i]+sign*d[:, j])) <= b+1e-10


def test_reject_unknown_summaries():
    phi = np.ones((3, 4))
    for k in [0, 4, 1.5, True]:
        with pytest.raises(ValueError):
            _test(phi, k, np.ones(4), {}, 0.)
    with pytest.raises(ValueError):
        sum_norm(1)
    with pytest.raises(ValueError):
        _test(phi, 2, np.ones(4), {}, -1e-6)
    with pytest.raises(ValueError):
        _test(phi*np.nan, 2, np.ones(4), {}, 0.)

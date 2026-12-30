from math import comb

import numpy as np
import pytest
from scipy.special import entr
from sklearn.base import clone

from boostpaths.duo_table import DuoTableBoost
from boostpaths.stable_duo import StableDuoBoost, _indices, _update, entropy_weights
from boostpaths.partition_table import _encode


def test_unique_exponential_tilt():
    v = np.array([.41, .32, .32, .37, .39, .53])
    p = entropy_weights(v, .021)
    assert np.min(p) > 0
    assert np.dot(v, p) == pytest.approx(.341, abs=1e-14)
    np.testing.assert_allclose(np.log(p), np.polyval(np.polyfit(v, np.log(p), 1), v), atol=1e-12)
    assert entr(p).sum() > np.log(2)
    np.testing.assert_allclose(entropy_weights(v, 0), [0., .5, .5, 0., 0., 0.])
    np.testing.assert_allclose(entropy_weights(v, 1.), np.full(6, 1./6))
    np.testing.assert_allclose(entropy_weights(np.ones(6), 0), np.full(6, 1./6))
    for bad in ([], [np.nan], [1., -1], [[1.]]):
        with pytest.raises(ValueError):
            entropy_weights(bad, .01)


def test_kkt_dense_reference_and_empty_leaf():
    ids = np.array([0, 0, 0, 1, 1, 3])
    target = np.array([.3, .1, -.4, .6, .2, -.8])
    a = np.eye(4)[ids]
    h = a.sum(0)
    kkt = np.block([[a.T @ a+2*np.eye(4), h[:, None]], [h[None, :], np.zeros((1, 1))]])
    ref = np.linalg.solve(kkt, np.r_[a.T @ target, 0.])[:-1]
    result = _update(ids, target, 4)
    np.testing.assert_allclose(ref, result, rtol=0, atol=1e-14)
    assert result[2] == 0.
    assert result[ids].sum() == pytest.approx(0., abs=1e-14)


def test_projection_preserves_mean_and_grouped_game():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(500, 7))
    y = (x[:, 0]*x[:, 2]+.3*x[:, 1] > 0).astype(int)
    g = np.array([0, 1, 2, 0, 2, 3, 4])
    params = dict(n_estimators=5, random_state=8)
    base = DuoTableBoost(mode="grid", **params).fit(x, y)
    off = StableDuoBoost(**params, slack=None, threshold=0.).fit(x, y)
    np.testing.assert_array_equal(base.decision_function(x), off.decision_function(x))
    ent = StableDuoBoost(**params, threshold=0.).fit(x, y)
    m = clone(StableDuoBoost(**params)).fit(x, y, groups=g)
    np.testing.assert_array_equal(ent.weights_, m.weights_)
    np.testing.assert_array_equal(base.rounds_, m.rounds_)
    assert m.validation_excess_ <= .0005+1e-12 and min(m.field_retention_) < 1.
    diff = m.decision_function(x)-ent.decision_function(x)
    assert abs(diff.mean()) < 1e-13 and np.max(abs(diff)) > 1e-6
    assert abs(m.mean_drift_) < 1e-13
    for _, cuts, sizes, trees in m.estimators_:
        bins = _encode(x, cuts)
        for t in trees:
            np.testing.assert_array_equal(t.values[_indices(t, bins, sizes)], t.predict(bins, sizes))
    a, phi = m.explain(x[:3], groups=g, reference=x[18])
    masks = (np.arange(32)[:, None] >> g) & 1
    for i in range(3):
        logits = m.decision_function(np.where(masks, x[i], x[18]))
        assert a == pytest.approx(logits[0], abs=1e-12)
        for j in range(5):
            direct = sum((logits[k | 1 << j]-logits[k])/(5*comb(4, k.bit_count()))
                         for k in range(32) if not k & (1 << j))
            assert phi[i, j] == pytest.approx(direct, abs=1e-12)
    for kw in (dict(slack=-1), dict(threshold=True), dict(slack=np.inf)):
        with pytest.raises(ValueError):
            StableDuoBoost(**kw).fit(x, y)

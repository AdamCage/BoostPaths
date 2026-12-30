import numpy as np
import pytest
from sklearn.base import clone

from boostpaths.adaptive_paths import perturbations
from boostpaths.clustered import ClusterTableBoost, cluster_split, multipliers
from boostpaths.concentrated import ConcentratedTableBoost


@pytest.mark.parametrize("sizes", [[1]*5, [3, 5, 6, 8], [1, 1, 20, 1, 3], [2]*17])
def test_cluster_multipliers(sizes):
    ids = np.repeat(np.arange(len(sizes)), sizes)
    u = multipliers(ids, 8, 77)
    np.testing.assert_allclose(u[::2]+u[1::2], 0., atol=1e-14)
    np.testing.assert_allclose(u.sum(1), 0., atol=1e-14)
    assert abs(u).max() <= 1.
    for i in np.unique(ids):
        assert (np.ptp(u[:, ids == i], axis=1) == 0.).all()
    if max(sizes) == 1:
        np.testing.assert_array_equal(u, perturbations(len(ids), 8, 77))


def sample():
    x = np.random.default_rng(42).standard_normal((300, 6))
    return x, (x[:, 0]*x[:, 1]+x[:, 3] > 0).astype(int)


def test_connected_components_and_reproducibility():
    x, y = sample()
    ids = np.arange(len(y))//7
    a, b = cluster_split(y, ids, 51)
    assert np.intersect1d(ids[a], ids[b]).size == 0
    np.testing.assert_array_equal(np.sort(np.r_[a, b]), np.arange(len(y)))
    g = np.array([3, 0, 0, 2, 1, 4])
    m = ClusterTableBoost(random_state=7, n_estimators=16)
    n = clone(m)
    for model in (m, n):
        model.fit(x, y, units=ids, groups=g)
        assert not any(hasattr(p, "_comparison") for p in model.components_)
        assert model.validation_sizes_.shape == (3, 3)
        base, phi = model.explain(x[:20], groups=g)
        np.testing.assert_allclose(base+phi.sum(1), model.decision_function(x[:20]), atol=1e-12)
    np.testing.assert_array_equal(m.decision_function(x), n.decision_function(x))


def test_unique_ordered_units_reduce_to_original_given_split():
    x, y = sample()
    ids = np.arange(len(y))
    m = ClusterTableBoost(n_estimators=10).fit(x, y, units=ids)
    splits = [cluster_split(y, ids, s)[1] for s in m.seeds()]
    ref = ConcentratedTableBoost(n_estimators=10).fit(x, y, validation_splits=splits)
    np.testing.assert_allclose(m.weights_, ref.weights_, atol=1e-13)
    np.testing.assert_allclose(m.decision_function(x), ref.decision_function(x), atol=1e-12)


def test_invalid_clusters():
    x, y = sample()
    for ids in (np.ones(len(y), int), np.ones(len(y)), np.arange(len(y)-1), np.arange(len(y))[:, None]):
        with pytest.raises(ValueError):
            ClusterTableBoost(n_estimators=4).fit(x, y, units=ids)
    with pytest.raises(ValueError):
        cluster_split(np.zeros(20), np.arange(20), 11)

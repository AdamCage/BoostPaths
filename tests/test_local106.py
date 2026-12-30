"""Audit the local model on synthetic data without downloading source tables."""
from itertools import permutations

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.exceptions import NotFittedError

from boostpaths.local_pair import LocalPairBoost, Neighborhood, pairs, line_search, SIZES


def toy(n=4000):
    x = np.random.default_rng(42).random((n, 3))
    x[:, 2] = (x[:, 2] < .25)
    y = (np.sin(55*x[:, 0])*np.sin(55*x[:, 1]) > 0).astype(int)
    return x, y


def test_pair_filter_order_and_ties():
    x, y = toy()
    assert pairs(x[:1999]) == []
    assert pairs(x[:2000]) == [(0, 1)]
    assert pairs(np.tile(x[:, -1:], (1, 4))) == []
    assert pairs(np.tile(x[:, :1], (1, 5))) == [(0,1),(0,2),(0,3),(1,2),(1,3),(2,3)]


def test_neighbor_index_and_diagonal_scaling():
    x, y = toy(700)
    f = x[:, 0]-x[:, 1]
    obs = x[500:, :2]
    train = x[:500, :2]
    values = Neighborhood(train, y[:500], f[:500]).evaluate(obs, SIZES)
    d = ((obs[:, None] - train[None])/train.std(axis=0))**2
    ids = np.argsort(d.sum(axis=2), axis=1)
    p = 1/(1+np.exp(-f[:500]))
    for col, k in enumerate(SIZES):
        r = (y[:500]-p)[ids[:, :k]].sum(axis=1)
        h = (p*(1-p))[ids[:, :k]].sum(axis=1)
        np.testing.assert_allclose(values[:, col], np.clip(r/(1+h), -3, 3), atol=1e-14)
    scaled = Neighborhood(2+train*[12, .3], y[:500], f[:500])
    np.testing.assert_allclose(scaled.evaluate(2+obs*[12, .3], SIZES), values, atol=1e-14)


@pytest.mark.parametrize("scale", [0., .1, 1., 30., 1000.])
def test_certificate(scale):
    rng = np.random.default_rng(7)
    f = scale*rng.normal(size=300)
    y = rng.integers(2, size=len(f))
    loss = lambda z: (np.logaddexp(0., z)-y*z).sum()
    for _ in range(10):
        d = rng.normal(size=len(f))
        step, bound = line_search(f, y, d)
        assert 0. <= step <= 1.
        assert 0. <= bound <= loss(f)-loss(f+step*d)+1e-9
    assert line_search(f, y, np.zeros_like(f)) == (0., 0.)


@pytest.mark.parametrize("groups", [np.array([0,1,2]), np.array([0,0,1]), np.array([1,0,0])])
def test_local_shapley_and_labels(groups):
    x, y = toy()
    labels = np.where(y, "yes", "no")
    model = LocalPairBoost(random_state=7, n_estimators=2)
    with pytest.raises(NotFittedError):
        model.predict(x[:3])
    model.fit(x, labels)
    assert model.index_ is not None
    assert model.choice_["pair"] == (0, 1)
    assert model.choice_["before"] - model.choice_["after"] >= model.choice_["bound"]
    ref, sample = x[7], x[8:21]
    base, phi = model.explain(sample, reference=ref, groups=groups)
    draws = []
    for order in permutations(range(groups.max()+1)):
        z = np.tile(ref, (len(sample),1))
        score = model.decision_function(z)
        row = np.zeros_like(phi)
        for j in order:
            z[:,groups==j] = sample[:,groups==j]
            nxt = model.decision_function(z)
            row[:,j] = nxt-score
            score = nxt
        draws.append(row)
    np.testing.assert_allclose(phi, np.mean(draws, axis=0), atol=1e-12)
    np.testing.assert_allclose(base+phi.sum(1), model.decision_function(sample), atol=1e-12)
    assert set(model.predict(sample)) == {"yes", "no"}
    assert clone(model).fit(x[:100], labels[:100]).index_ is None
    model.fit(x[:100], labels[:100])
    assert model.choice_ is None and model.index_ is None
    np.testing.assert_array_equal(model.predict_proba(sample), model.base_.predict_proba(sample))


def test_uninformative_neighbors_abstain():
    x, y = toy()
    y = np.random.default_rng(94).integers(2, size=len(y))
    model = LocalPairBoost(random_state=7, n_estimators=3).fit(x,y)
    assert model.n_pairs_ == 1 and model.index_ is None
    assert model.choice_["bound"] <= model.choice_["threshold"]
    np.testing.assert_array_equal(model.decision_function(x), model.base_.decision_function(x))

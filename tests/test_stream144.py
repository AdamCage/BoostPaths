from math import comb
import pickle

import numpy as np
import pytest
from scipy.special import expit
from sklearn.base import clone
from sklearn.exceptions import NotFittedError

from boostpaths.adaptive_paths import perturbations
from boostpaths.adaptive_table import AdaptiveTableBoost
from boostpaths.concentrated import ConcentratedTableBoost
from boostpaths.streamed import StreamedTableBoost, _reduce
from boostpaths.table_snapshot import TableSnapshot, envelope


def data():
    x = np.random.default_rng(42).standard_normal((234, 7))
    y = (x[:, 0]*x[:, 1]+.5*x[:, 3]-.2*x[:, 2] > 0).astype(int)
    return x, y


@pytest.mark.parametrize("n,b", [(11, 3), (64, 32), (500, 101), (1, 1)])
def test_streaming_reduction(n, b):
    rng = np.random.default_rng(11)
    moves = rng.standard_normal((65, n))
    target = rng.integers(2, size=n)
    trace = moves.cumsum(axis=0)
    l = np.logaddexp(0., trace)-target*trace
    full = perturbations(n, 4, 17) @ l.T
    result = _reduce(l.mean(1), (lambda f, a=a: a for a in moves), 0., target, 4, 17, b)
    np.testing.assert_allclose(full, result, atol=1e-11)
    with pytest.raises(ValueError):
        _reduce(l.mean(1), iter([]), 0., target, 4, 17, b)


@pytest.mark.parametrize("options", [{}, {"mode": "axis", "pairs": 0}, {"mode": "adaptive", "coverage": .9},
                                      {"amplitude": 0., "coverage": 1.}, {"temperature": .25}])
def test_streamed_path_equivalence(options):
    x, y = data()
    expected = AdaptiveTableBoost(n_estimators=34, patience=8, random_state=7, **options)
    streamed = clone(StreamedTableBoost(**expected.get_params()))
    for model in (expected, streamed):
        model.fit(x, y, validation_indices=np.arange(35))
    np.testing.assert_array_equal(streamed.rounds_, expected.rounds_)
    np.testing.assert_allclose(streamed.weights_, expected.weights_, atol=1e-12)
    np.testing.assert_allclose(streamed.decision_function(x), expected.decision_function(x), atol=1e-12)
    for a, b in zip(streamed.validation_curves_, expected.validation_curves_, strict=True):
        np.testing.assert_array_equal(a, b)
    for a, b in zip(streamed.conditional_, expected.conditional_, strict=True):
        np.testing.assert_allclose(a, b, atol=1e-12)


def coalition(model, x, r, groups):
    d = groups.max()+1
    ids = np.arange(2**d)
    obs = np.where((ids[:, None] >> groups) & 1, x, r)
    f = model.decision_function(obs)
    phi = np.zeros(d)
    for i in range(d):
        for j in range(2**d):
            if not (j & (1 << i)):
                phi[i] += (f[j | (1 << i)]-f[j])/(d*comb(d-1, j.bit_count()))
    return f, phi


@pytest.mark.parametrize("method", [AdaptiveTableBoost, ConcentratedTableBoost])
@pytest.mark.parametrize("budget", [0., 1e-6, .05, 1000.])
def test_certificate_and_exact_explanation(method, budget):
    x, y = data()
    model = method(n_estimators=12).fit(x, y)
    groups = np.array([3, 0, 0, 1, 2, 1, 4])
    snap = TableSnapshot(budget=budget).capture(model)
    raw = model.decision_function(x)
    f = snap.decision_function(x)
    assert 0. <= snap.radius_ <= budget
    assert len(snap.estimators_) >= 1
    if budget == 0:
        assert len(snap.estimators_) == len(model.estimators_)
    elif budget == 1000:
        assert len(snap.estimators_) == 1
    assert np.max(abs(f-raw)) <= snap.radius_+1e-12
    assert np.max(abs(snap.predict_proba(x)[:, 1]-expit(raw))) <= snap.radius_/4+1e-12
    for p in model.estimators_:
        c, r = envelope(p)
        assert np.max(abs(p.decision_function(x*1e8)-c)) <= r+1e-12
    before, phi0 = coalition(model, x[20], x[17], groups)
    after, phi1 = coalition(snap, x[20], x[17], groups)
    assert np.max(abs(before-after)) <= snap.radius_+1e-12
    assert np.max(abs(phi0-phi1)) <= 2*snap.radius_+1e-12
    base, phi = snap.explain(x[:30], reference=x[17], groups=groups)
    np.testing.assert_allclose(phi[20], phi1, atol=1e-11)
    np.testing.assert_allclose(base+phi.sum(1), f[:30], atol=1e-11)
    orig = model.explain(x[:4])
    actual = snap.explain(x[:4])
    assert abs(orig[0]-actual[0]) <= snap.radius_+1e-12
    assert np.max(abs(orig[1]-actual[1])) <= 2*snap.radius_+1e-12
    model.estimators_[0].intercept_ += 5.
    np.testing.assert_allclose(snap.decision_function(x), f, atol=1e-14)
    np.testing.assert_allclose(pickle.loads(pickle.dumps(snap)).decision_function(x), f, atol=1e-14)


def test_errors_and_constant_features():
    x, y = data()
    x[:] = 1.
    m = StreamedTableBoost(n_estimators=3).fit(x, y)
    snap = TableSnapshot().capture(m)
    np.testing.assert_allclose(snap.decision_function(x), m.decision_function(x), atol=1e-12)
    with pytest.raises(NotFittedError):
        clone(snap).predict(x)
    for b in (-1, True, np.inf, np.nan, "a"):
        with pytest.raises(ValueError):
            TableSnapshot(budget=b).capture(m)
    for bad in (x[:, 1:], x*np.nan):
        with pytest.raises(ValueError):
            snap.decision_function(bad)


def test_exhaustive_shapley_weights_in_experiment():
    from research.stream144.run import GROUPS, coalitions, validate

    x = np.arange(8, dtype=float)[None, :]
    hybrids, matrix = coalitions(x, np.zeros_like(x))
    np.testing.assert_allclose(hybrids.sum(axis=1) @ matrix, np.bincount(GROUPS, weights=x[0]),
                               atol=1e-14, rtol=0.)
    target = np.zeros(len(matrix))
    target[0], target[-1] = -1., 1.
    np.testing.assert_allclose(matrix.sum(axis=1), target, atol=1e-14)
    case = dict(radius=.05, budget=.1, error=0., delta=.03, delta_p=.01, delta_phi=.09)
    validate(case)
    for k in ("error", "delta", "delta_p", "delta_phi", "radius"):
        with pytest.raises(ValueError):
            validate(dict(case, **{k: .2}))

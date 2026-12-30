"""072. Weighting, separation of data and logit composition."""
import numpy as np
import pytest
from sklearn.base import clone
from sklearn.exceptions import NotFittedError

from boostpaths.contrast import ContrastBoost
from boostpaths.pathcontrast import PathContrastBoost, path_weights


def test_path_prior_and_weighted_median():
    curves = [np.array([0.6, 0.4, 0.45, 0.5]), np.array([0.44, 0.41])]
    rounds, weights = path_weights(curves, 20)
    mass = []
    for c in curves:
        prior = 1 / (21 + np.arange(len(c)))
        mass.append(np.exp(-20 * c) * prior / prior.sum())
    sums = np.array([q.sum() for q in mass])
    np.testing.assert_allclose(weights, sums / sums.sum())
    np.testing.assert_array_equal(rounds, [1 + np.argmax(q.cumsum() >= q.sum() / 2) for q in mass])
    for n in (10, 100000):
        _, w = path_weights([np.full(30, 0.5), np.full(120, 0.5)], n)
        np.testing.assert_allclose(w, [0.5, 0.5])
    rounds, weights = path_weights([[0.7, 0.8], [0.42, 0.2]], 1000000)
    np.testing.assert_array_equal(rounds, [1, 2])
    np.testing.assert_allclose(weights, [0, 1])


@pytest.mark.parametrize("policy", ["split", "tree"])
def test_tuning_excludes_val_and_replays_both_paths(policy):
    rng = np.random.default_rng(42)
    x = rng.normal(size=(150, 6))
    y = (x[:, 0] + x[:, 1] + x[:, 2] * x[:, 3] > 0) * 1
    val, train = np.arange(30), np.arange(30, len(x))
    m = PathContrastBoost(n_estimators=20, random_state=1, policy=policy)
    with pytest.raises(NotFittedError):
        m.explain(x)
    m.fit(x, y, validation_indices=val)
    logits = []
    for i, sub in enumerate(m.estimators_):
        inner = clone(sub).set_params(n_estimators=20).fit(x[train], y[train])
        losses = [np.mean(np.logaddexp(0, z) - y[val] * z)
                  for z in inner.staged_decision_function(x[val])]
        np.testing.assert_allclose(losses, m.validation_curves_[i])
        params = dict(depth=(6, 4)[i], l2=(3., 6.)[i], policy=("tree", policy)[i],
                      penalty=m.penalty, random_state=1, n_estimators=m.rounds_[i])
        logits.append(ContrastBoost(**params).fit(x, y).decision_function(x))
    np.testing.assert_allclose(m.decision_function(x), m.weights_ @ np.array(logits))
    a, d = m.explain(x, reference=x[20])
    np.testing.assert_allclose(a + d.sum(axis=1), m.decision_function(x), atol=1e-12)
    np.testing.assert_array_equal(m.predict(x), m.predict_proba(x).argmax(axis=1))


def test_api_on_strings_and_duplicate_indices():
    x = np.arange(120).reshape(40, 3)
    y = np.where(x[:, 1] > 48, "yes", "no")
    m = PathContrastBoost(n_estimators=5)
    assert set(m.fit(x, y).predict(x)) <= {"yes", "no"}
    for val in ([1, 1], [1, 45], [-1], [True], [], np.arange(20)):
        with pytest.raises(ValueError):
            clone(m).fit(x, y, validation_indices=val)
    for curve in ([], [0.1, np.nan]):
        with pytest.raises(ValueError):
            path_weights([curve], 102)

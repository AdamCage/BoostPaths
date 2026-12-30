"""Verify the public six-path estimator against experiment 090 and full-logit games."""
from itertools import permutations
import pickle

import numpy as np
import pytest
from scipy.special import expit
from sklearn.base import clone, is_classifier
from sklearn.exceptions import NotFittedError

from boostpaths.compact import CompactBoost
from boostpaths.compact_six import CompactBoostSix
from boostpaths.compiled import compile_predictor
from boostpaths.pathcontrast import path_weights


def data():
    rng = np.random.default_rng(952)
    x = rng.normal(size=(191, 6))
    y = (x[:, 0]*x[:, 1] + x[:, 2] - .8*x[:, 3] + rng.normal(size=len(x)) > .2)
    return x[:160], y[:160].astype(np.int8), x[160:]


def test_default_settings_and_scores_match_original_candidate():
    from research.search090.run import candidate, compact_paths

    seed = 12
    x, y, test = data()
    val = np.arange(4, len(y), 5)[::-1]
    train = np.setdiff1d(np.arange(len(y)), val)
    predict, meta = candidate("compact", x, y, train, val, seed)
    base, full = predict(test)
    model = CompactBoostSix(random_state=seed).fit(x, y, validation_indices=val)
    for i, original in enumerate(compact_paths(seed)):
        assert model._path(i, model.n_estimators).get_params() == original.get_params()
    assert model.rounds_.tolist() == meta["rounds"]
    assert model.weights_.tolist() == meta["weights"]
    assert [len(c) for c in model.validation_curves_] == meta["evaluated"]
    assert [len(path.steps_) for path in model.estimators_] == meta["rounds"]
    np.testing.assert_array_equal(model.decision_function(test), full)
    np.testing.assert_array_equal(model.predict_proba(test)[:, 1], expit(full))
    np.testing.assert_array_equal(model.predict(test), (full > 0).astype(np.int8))
    _, prior_weights = path_weights(model.validation_curves_[:2], len(val))
    np.testing.assert_array_equal(prior_weights, meta["prior_weights"])
    first = sum(w*p.decision_function(test) for w, p in zip(prior_weights, model.estimators_[:2]))
    np.testing.assert_array_equal(first, base)


def test_default_stratification_replays_compact_and_explicit_fit():
    x, y, test = data()
    labels = np.where(y, "yes", "no")
    args = dict(n_estimators=17, patience=6, random_state=8)
    original = CompactBoost(**args).fit(x, labels)
    model = CompactBoostSix(**args)
    assert is_classifier(model)
    assert model.get_params() == args == clone(model).get_params()
    assert model.fit(x, labels) is model
    np.testing.assert_array_equal(model.classes_, ["no", "yes"])
    np.testing.assert_array_equal(model.rounds_[:2], original.rounds_)
    for a, b in zip(model.validation_curves_[:2], original.validation_curves_, strict=True):
        np.testing.assert_array_equal(a, b)
    rng = np.random.default_rng(8)
    ids = [rng.permutation(np.flatnonzero(y == label)) for label in (0, 1)]
    val = np.sort(np.concatenate([v[:int(np.ceil(len(v)*.2))] for v in ids]))
    other = clone(model).fit(x, labels, validation_indices=val)
    np.testing.assert_array_equal(other.decision_function(test), model.decision_function(test))
    np.testing.assert_array_equal(model.predict(test), model.classes_[model.predict_proba(test).argmax(1)])
    saved = pickle.loads(pickle.dumps(model))
    np.testing.assert_array_equal(saved.predict_proba(test), model.predict_proba(test))
    assert model.weights_.sum() == pytest.approx(1.)
    assert all(1 <= len(c) <= 17 for c in model.validation_curves_)
    for path in model.estimators_:
        np.testing.assert_allclose(path.center_, x.mean(axis=0))


def test_compiled_snapshot_and_grouped_explanation_match_all_orders():
    x, y, test = data()
    model = CompactBoostSix(n_estimators=25, random_state=5).fit(x, y)
    assert any(step.challenger is not None for path in model.estimators_ for step in path.steps_)
    compiled = compile_predictor(model)
    np.testing.assert_allclose(compiled.decision_function(test), model.decision_function(test),
                               atol=1e-11, rtol=0)
    np.testing.assert_allclose(compiled.predict_proba(test), model.predict_proba(test), atol=1e-11)
    np.testing.assert_array_equal(compiled.predict(test), model.predict(test))
    ref = x[3]
    points = np.vstack((ref, test[:3], test[4]*25))
    groups = np.array([3, 0, 1, 3, 2, 0])
    start, phi = model.explain(points, reference=ref, groups=groups)
    orders = list(permutations(range(4)))
    rows = []
    for order in orders:
        z = np.tile(ref, (len(points), 1))
        rows.append(z.copy())
        for field in order:
            z[:, groups == field] = points[:, groups == field]
            rows.append(z.copy())
    paths = model.decision_function(np.vstack(rows)).reshape(len(orders), 5, len(points))
    expected = np.zeros((len(points), 4))
    for i, order in enumerate(orders):
        expected[:, order] += np.diff(paths[i], axis=0).T / len(orders)
    assert start == pytest.approx(model.decision_function(ref[None])[0], abs=1e-12)
    np.testing.assert_allclose(phi, expected, atol=1e-11, rtol=0)
    np.testing.assert_array_equal(phi[0], 0.)
    baseline, ungrouped = model.explain(points)
    np.testing.assert_allclose(baseline + ungrouped.sum(axis=1), model.decision_function(points),
                               atol=1e-11, rtol=0)


def test_invalid_fit_and_unfitted_prediction():
    x, y, test = data()
    model = CompactBoostSix(n_estimators=2)
    for method in (model.predict, model.predict_proba, model.decision_function, model.explain):
        with pytest.raises(NotFittedError):
            method(test)
    for val in ([], 1, [1, 1], [-1], [len(y)], [2.], [True], [[0]], np.arange(len(y)-3),
                np.flatnonzero(y)):
        with pytest.raises(ValueError):
            model.fit(x, y, validation_indices=val)
    for name in ("patience", "n_estimators"):
        for bad in (0, -1, 3.5, True):
            with pytest.raises(ValueError, match=name):
                clone(model).set_params(**{name: bad}).fit(x, y)
    for target in (np.zeros(len(y)), np.arange(len(y)) % 3):
        with pytest.raises(ValueError, match="binary"):
            model.fit(x, target)
    model.fit(x, y)
    with pytest.raises(ValueError):
        model.predict(test[:, :-1])
    with pytest.raises(ValueError):
        model.explain(test, groups=np.zeros(x.shape[1]-1))

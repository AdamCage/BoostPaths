"""Verify split averaging against independent six-path fits and coalition games."""
from itertools import combinations
import pickle

import numpy as np
import pytest
from scipy.special import expit
from sklearn.base import clone
from sklearn.exceptions import NotFittedError

from boostpaths.averaged import SplitAveragedBoost
from boostpaths.paired import PairedTableBoost


def sample():
    rng = np.random.default_rng(123)
    x = rng.normal(size=(192, 8))
    y = x[:, 0]*x[:, 3] + x[:, 2] - .8*x[:, 6] + rng.normal(size=len(x)) > .2
    return x[:176], np.where(y[:176], "yes", "no"), x[176:]


def test_components_match_explicit_fits_and_average_logits():
    x, y, test = sample()
    splits = [np.arange(2, len(x), 5)[::-1], np.arange(0, len(x), 7)]
    opts = dict(n_estimators=12, patience=5)
    model = SplitAveragedBoost(repeats=2, random_state=27, **opts)
    assert model.seeds() == (27, 1027)
    assert model.fit(x, y, validation_splits=iter(splits)) is model
    controls = [PairedTableBoost(random_state=seed, **opts).fit(x, y, validation_indices=val)
                for seed, val in zip((27, 1027), splits, strict=True)]
    for member, control in zip(model.components_, controls, strict=True):
        assert member.get_params() == control.get_params()
        for a, b in zip(member.validation_curves_, control.validation_curves_, strict=True):
            np.testing.assert_array_equal(a, b)
        for attr in ("rounds_", "weights_", "retention_"):
            np.testing.assert_array_equal(getattr(member, attr), getattr(control, attr))
        np.testing.assert_array_equal(member.decision_function(test), control.decision_function(test))

    logits = np.array([c.decision_function(test) for c in controls])
    expected = logits.mean(axis=0)
    assert np.max(abs(expit(expected)-expit(logits).mean(axis=0))) > 1e-8
    np.testing.assert_allclose(model.decision_function(test), expected, atol=1e-12, rtol=0)
    np.testing.assert_allclose(model.predict_proba(test),
                               np.column_stack((expit(-expected), expit(expected))), atol=1e-12, rtol=0)
    np.testing.assert_array_equal(model.classes_, ["no", "yes"])
    np.testing.assert_array_equal(model.predict(test), np.where(expected > 0, "yes", "no"))
    np.testing.assert_array_equal(model.rounds_, np.concatenate([c.rounds_ for c in controls]))
    np.testing.assert_array_equal(model.weights_, np.concatenate([c.weights_ for c in controls])/2)
    assert model.weights_.sum() == pytest.approx(1.)
    saved = pickle.loads(pickle.dumps(model))
    np.testing.assert_array_equal(saved.decision_function(test), model.decision_function(test))


def test_default_splits_replay_separate_stratified_draws():
    x, y, test = sample()
    model = SplitAveragedBoost(repeats=3, n_estimators=7, random_state=0).fit(x, y)
    splits = []
    for seed in (0, 1000, 2000):
        rng = np.random.default_rng(seed)
        parts = [rng.permutation(np.flatnonzero(y == label)) for label in ("no", "yes")]
        splits.append(np.sort(np.concatenate([v[:int(np.ceil(len(v)/5))] for v in parts])))
    assert len({tuple(v) for v in splits}) == 3
    explicit = clone(model).fit(x, y, validation_splits=splits)
    for a, b, seed in zip(model.components_, explicit.components_, (0, 1000, 2000), strict=True):
        assert a.random_state == b.random_state == seed
        for c, d in zip(a.validation_curves_, b.validation_curves_, strict=True):
            np.testing.assert_array_equal(c, d)
    np.testing.assert_array_equal(model.decision_function(test), explicit.decision_function(test))
    assert len({id(p) for p in model.estimators_}) == 18
    # The flattened view contains the fitted paths. Metadata and different fits
    # must own separate arrays, including leaf values changed by regularization.
    for member in model.components_:
        assert not np.shares_memory(model.weights_, member.weights_)
        assert not np.shares_memory(model.rounds_, member.rounds_)
    for a, b in combinations(model.components_, 2):
        for attr in ("rounds_", "weights_", "retention_"):
            assert not np.shares_memory(getattr(a, attr), getattr(b, attr))
        for p, q in zip(a.estimators_, b.estimators_, strict=True):
            assert not np.shares_memory(p.center_, q.center_)
            if hasattr(p, "steps_"):
                assert not np.shares_memory(p.steps_[0].tree.values, q.steps_[0].tree.values)
            else:
                assert not np.shares_memory(p.estimators_[0].leaves, q.estimators_[0].leaves)


def test_grouped_explanations_on_nonadjacent_columns():
    from test_joint115 import brute

    x, y, test = sample()
    model = SplitAveragedBoost(repeats=2, n_estimators=10, random_state=53).fit(x, y)
    ref = x[7]
    points = np.vstack((ref, test[:3]))
    groups = np.array([2, 0, 3, 1, 0, 2, 1, 3])
    base, phi = model.explain(points, reference=ref, groups=groups)
    assert base == pytest.approx(model.decision_function(ref[None])[0], abs=1e-12, rel=0)
    np.testing.assert_allclose(phi, [brute(model, row, ref, groups) for row in points],
                               atol=1e-11, rtol=0)
    np.testing.assert_allclose(phi[0], 0., atol=1e-12)
    np.testing.assert_allclose(base+phi.sum(1), model.decision_function(points), atol=1e-11, rtol=0)
    default, columns = model.explain(points)
    separate = [m.explain(points, reference=model.estimators_[0].center_) for m in model.components_]
    assert default == pytest.approx(np.mean([b for b, _ in separate]), abs=1e-12, rel=0)
    np.testing.assert_allclose(columns, np.mean([v for _, v in separate], axis=0), atol=1e-11, rtol=0)
    with pytest.raises(ValueError):
        model.explain(test, groups=groups+1)
    with pytest.raises(ValueError):
        model.explain(test, reference=ref[:-1])


def test_refit_with_one_repeat_replaces_all_paths():
    x, y, test = sample()
    model = SplitAveragedBoost(repeats=2, n_estimators=6, random_state=4).fit(x, y)
    previous = model.components_[0]
    original = previous.decision_function(test)
    val = np.arange(19)
    model.set_params(repeats=1).fit(x, y, validation_splits=[val])
    paired = PairedTableBoost(n_estimators=6, random_state=4).fit(x, y, validation_indices=val)
    assert len(model.components_) == 1 and len(model.estimators_) == 6
    assert model.components_[0] is not previous
    np.testing.assert_array_equal(model.decision_function(test), paired.decision_function(test))
    np.testing.assert_array_equal(previous.decision_function(test), original)


def test_unfitted_and_invalid_options():
    x, y, test = sample()
    model = SplitAveragedBoost(repeats=2, n_estimators=2)
    for method in (model.predict, model.predict_proba, model.decision_function, model.explain):
        with pytest.raises(NotFittedError):
            method(test)
    for key in ("repeats", "n_estimators", "patience", "random_state"):
        for value in (True, 1.5, -1 if key == "random_state" else 0):
            with pytest.raises(ValueError, match=key):
                clone(model).set_params(**{key: value}).fit(x, y)
    for labels in (np.zeros(len(y)), np.arange(len(y)) % 3):
        with pytest.raises(ValueError, match="binary"):
            model.fit(x, labels)
    for splits in ([], [[0]], [[0], [1], [2]]):
        with pytest.raises(ValueError, match="one validation"):
            model.fit(x, y, validation_splits=splits)
    for bad in ([], [3, 3], [len(y)], [-1], [0.5], np.flatnonzero(y == "yes")):
        with pytest.raises(ValueError):
            model.fit(x, y, validation_splits=[np.arange(12), bad])

"""Independent checks for centered refinements and multivariate table games."""
from copy import copy
from itertools import product
import pickle

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.exceptions import NotFittedError

from boostpaths import adaptive_kernel as kernel
from boostpaths.adaptive_split import AdaptiveSplitBoost


def cube(p):
    x = np.tile(list(product([-1., 1.], repeat=p)), (2048//(2**p), 1))
    if p == 3:
        prob = .5 + .30*x[:, 0] + .16*x[:, 1]*x[:, 2]
    else:
        prob = .5 + .13*x[:, 0] + .34*x.prod(axis=1)
    return x, (np.random.default_rng(140).random(len(x)) < prob).astype(int)


@pytest.mark.parametrize("guard,shrink", [(True, .65), (False, 1.), (True, 0.)])
def test_pooled_refit_and_score_by_explicit_contrast_vectors(guard, shrink):
    # Each block has different conditional frequencies. One parent cannot
    # split on B, one cannot split at all and one is empty in both blocks.
    rng = np.random.default_rng(18)
    n = 80
    a, b = np.arange(48), np.arange(48, n)
    ids = np.arange(n) % 4
    right = (rng.random(n) < np.where(np.arange(n) < 48, .3, .7))
    right[(ids == 2) & (np.arange(n) >= 48)] = False
    right[ids == 3] = True
    h = rng.uniform(.03, .25, n)
    g = (2.*right-1)*rng.uniform(.1, .9, n)
    g[ids == 1] *= 20
    ridge = .7
    gain, factor, delta = kernel._check(right[None].astype("u1"), ids, 5, 0, 0,
                                        a, b, g, h, ridge, guard, shrink)
    def vector(rows):
        mean = np.average(right[rows], weights=h[rows])
        z = right[rows]-mean
        return z @ g[rows], z**2 @ h[rows], mean
    alignment = energy = 0.
    expected = np.zeros(10)
    for k in range(4):
        first = a[ids[a] == k]
        second = b[ids[b] == k] if guard else first
        rows = np.flatnonzero(ids == k)
        u, v, _ = vector(first)
        c = np.clip(u/(v+ridge), -8, 8)
        u, v, _ = vector(second)
        alignment += u*c
        energy += v*c*c
        u, v, mean = vector(rows)
        left, positive = rows[~right[rows]], rows[right[rows]]
        moments = kernel.moments(g[left].sum(), h[left].sum(), g[positive].sum(), h[positive].sum())
        np.testing.assert_allclose(moments, (u, v), atol=1e-12)
        expected[2*k:2*k+2] = np.clip(u/(v+ridge), -8, 8)*np.array([-mean, 1-mean])
        assert abs(h[rows] @ delta[2*k+right[rows].astype(int)]) < 1e-11
    scale = 1-shrink+shrink*np.clip(alignment/(1+energy), 0, 1)
    assert gain == pytest.approx(alignment-.5*energy)
    assert factor == pytest.approx(scale)
    np.testing.assert_allclose(delta, expected*scale, atol=1e-11, rtol=0)


def test_screen_maximizes_sum_over_parents_under_feature_budget():
    rng = np.random.default_rng(127)
    x = rng.integers(0, 4, (5, 150), dtype=np.uint8)
    counts = np.full(5, 3)
    ids = np.arange(150) % 3
    rows = np.arange(121)
    g, h = rng.normal(size=150), rng.uniform(.02, .25, 150)
    cols = np.array([[0, -1], [1, -1], [0, 2], [1, 3], [0, 1]])
    used = np.array([True, False, False, False, False])
    arity = (cols >= 0).sum(axis=1)
    found = kernel._leaders(x, counts, ids, 3, np.arange(5), rows, g, h, .8, used, 1, cols, arity)
    def score(j, t):
        total = 0.
        for parent in range(3):
            part = rows[ids[rows] == parent]
            indicator = (x[j, part] > t).astype(float)
            indicator -= np.average(indicator, weights=h[part])
            total += (g[part] @ indicator)**2/(.8+h[part] @ indicator**2)
        return total
    for leader, allowed in zip(found, ([0, 1], [2, 4]), strict=True):
        expected = max(product(allowed, range(3)), key=lambda p: score(*p))
        np.testing.assert_array_equal(leader, expected)


def test_paired_opening_continues_and_full_coalition_games():
    from test_joint115 import brute

    x, y = cube(8)
    model = AdaptiveSplitBoost(n_estimators=3, depth=4, random_state=17).fit(x, y)
    first = model.estimators_[0]
    assert first.paired and list(first.kind[:3]) == [5, 5, 1]
    assert set(first.columns[:2].ravel()) == set(range(8))
    assert list(map(tuple, first.columns[:2])) == model.proposals_
    assert first.scores[2, 2] > 0
    ref = x[0]
    query = x[[0, 17, 127, 255]]
    parts = []
    for tree in model.estimators_:
        part = copy(model)
        part.estimators_ = [tree]
        part.intercept_ = 0.
        parts.append(part)
    for groups in (np.arange(8), np.array([2, 3, 0, 1, 0, 3, 2, 1])):
        base, phi = model.explain(query, reference=ref, groups=groups)
        expected = np.zeros_like(phi)
        for part in parts:
            local = part.explain(query, reference=ref, groups=groups)[1]
            direct = [brute(part, row, ref, groups) for row in query]
            np.testing.assert_allclose(local, direct, atol=1e-11, rtol=0)
            expected += direct
        assert base == pytest.approx(model.decision_function(ref[None])[0], abs=1e-12)
        np.testing.assert_allclose(phi, expected, atol=1e-11, rtol=0)
        np.testing.assert_allclose(phi[0], 0., atol=1e-12)
        np.testing.assert_allclose(base+phi.sum(1), model.decision_function(query), atol=1e-11)
    for t in model.estimators_:
        assert len(t.values) == 1 << len(t.kind)
        assert len(set(t.columns[t.columns >= 0])) <= 8
        assert np.all((0 <= t.scores[:, 3]) & (t.scores[:, 3] <= 1))


def test_axis_then_multivariate_and_restricted_modes():
    x, y = cube(3)
    single = AdaptiveSplitBoost(mode="single", n_estimators=2, random_state=17).fit(x, y)
    first = single.estimators_[0]
    assert first.arity[0] == 1 and first.arity[1] > 1 and first.scores[1, 2] > 0
    assert not single.proposals_ and not any(t.paired for t in single.estimators_)
    axis = clone(single).set_params(mode="axis").fit(x, y)
    assert all(np.all(t.arity == 1) for t in axis.estimators_)
    shallow = clone(single).set_params(mode="adaptive", depth=1).fit(x, y)
    assert not shallow.proposals_ and all(len(t.kind) == 1 for t in shallow.estimators_)


def test_validation_replays_then_refits_reproducibly_without_shared_state():
    rng = np.random.default_rng(86)
    x = rng.normal(size=(192, 9))
    x[:, 1] = 3.
    x[:, 2] = (x[:, 2] < 1.).astype(float)
    y = (x[:, 0] + x[:, 2]*x[:, 3] + rng.normal(size=len(x)) > .2).astype(int)
    labels = np.where(y, "yes", "no")
    val = np.arange(2, len(x), 5)[::-1]
    tr = np.setdiff1d(np.arange(len(y)), val)
    model = AdaptiveSplitBoost(n_estimators=10, patience=3, random_state=33)
    tune = clone(model).fit(x[tr], y[tr])
    model.fit(x, labels, validation_indices=val)
    z = (x[val]-tune.center_)/tune.scale_
    raw = np.full(len(z), tune.intercept_)
    for step, loss in enumerate(model.validation_loss_):
        raw += tune.estimators_[step].predict_standardized(z)
        assert loss == pytest.approx(np.mean(np.logaddexp(0., raw)-y[val]*raw), abs=1e-12)
    assert model.rounds_ == int(model.validation_loss_.argmin())+1
    replay = clone(model).set_params(n_estimators=model.rounds_).fit(x.copy(), labels.copy())
    np.testing.assert_array_equal(model.decision_function(x), replay.decision_function(x))
    np.testing.assert_array_equal(model.classes_, ["no", "yes"])
    assert model.center_[2] == .5
    for t, u in zip(model.estimators_, replay.estimators_, strict=True):
        for a, b in zip(t.arrays(), u.arrays(), strict=True):
            np.testing.assert_array_equal(a, b)
            assert not np.shares_memory(a, b) and not np.shares_memory(a, x)
    snapshot = pickle.loads(pickle.dumps(model))
    test = x[:32].copy()
    expected = model.predict_proba(test)
    x[:] = 0.
    np.testing.assert_array_equal(model.predict_proba(test), expected)
    np.testing.assert_array_equal(snapshot.predict_proba(test), expected)
    assert np.isfinite(expected).all()


def test_validation_and_input_errors():
    x, y = cube(3)
    model = AdaptiveSplitBoost(n_estimators=2)
    with pytest.raises(NotFittedError):
        model.explain(x[:2])
    for args in (dict(depth=0), dict(depth=9), dict(patience=True), dict(n_estimators=1.5),
                 dict(mode="bad"), dict(guard=1), dict(replay=1), dict(l2=0.), dict(shrink=1.2),
                 dict(learning_rate=0.), dict(penalty=-.1), dict(shrink=np.nan)):
        with pytest.raises(ValueError):
            clone(model).set_params(**args).fit(x, y)
    for val in ([], [1, 1], [len(y)], np.flatnonzero(y), [True], [-1], [1.5]):
        with pytest.raises(ValueError):
            model.fit(x, y, validation_indices=val)
    with pytest.raises(ValueError):
        model.fit(x, np.arange(len(y)) % 3)
    model.fit(x, y)
    for args in (dict(groups=[1, 1, 2]), dict(groups=[0, 1]),
                 dict(reference=[0., np.nan, 0.]), dict(reference=x[:1])):
        with pytest.raises(ValueError):
            model.explain(x[:1], **args)

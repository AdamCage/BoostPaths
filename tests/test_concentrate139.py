"""Independent integration of the nested partitions and fixed-reference games."""
from itertools import product
from math import comb
from types import SimpleNamespace

import numpy as np
import pytest
from sklearn.base import clone

from boostpaths.adaptive_split import AdaptiveSplitBoost, AdaptiveTree
from boostpaths.adaptive_table import AdaptiveTableBoost
from boostpaths.concentrated import ConcentratedTableBoost, concentrate, concentration
from boostpaths.contrast import Tree


def integral(values, row_bits, reliability):
    """Enumerate all subsets of tests in level order, including empty cells."""
    d = len(reliability)
    addresses = np.array(list(product([0, 1], repeat=d)))
    scores = values[row_bits @ (2**np.arange(d-1, -1, -1))]
    result = np.zeros_like(values)
    mass = 0.
    for selected in product([False, True], repeat=d):
        used = np.asarray(selected)
        upper = min(reliability[used], default=1.)
        lower = max(reliability[~used], default=0.)
        width = max(0., upper-lower)
        if not width:
            continue
        mass += width
        if all(selected):
            result += width*values
            continue
        for i, pattern in enumerate(addresses):
            mask = used.copy()
            while True:
                match = (row_bits[:, mask] == pattern[mask]).all(axis=1)
                if match.any():
                    result[i] += width*scores[match].mean()
                    break
                # Back off by deleting the entire weakest tied block.
                mask &= reliability > reliability[mask].min()
    assert mass == pytest.approx(1.)
    return result


def check_game(model, rows, ref, groups):
    """Use every coalition of the whole fitted predictor on each query."""
    base, phi = model.explain(rows, reference=ref, groups=groups)
    ids = np.arange(len(ref)) if groups is None else groups
    n = int(ids.max()+1)
    masks = np.arange(2**n)
    selected = ((masks[:, None] >> ids) & 1).astype(bool)
    expected = []
    for x in rows:
        f = model.decision_function(np.where(selected, x, ref))
        assert base == pytest.approx(f[0], abs=2e-12, rel=0.)
        expected.append([sum((f[s | (1 << j)]-f[s])/(n*comb(n-1, s.bit_count()))
                             for s in range(2**n) if not s & (1 << j)) for j in range(n)])
    np.testing.assert_allclose(phi, expected, atol=2e-12, rtol=0.)
    np.testing.assert_allclose(base+phi.sum(1), model.decision_function(rows), atol=2e-12, rtol=0.)


def adaptive(tree, center, scale):
    path = AdaptiveSplitBoost()
    path.center_, path.scale_ = center, scale
    path.n_features_in_, path.intercept_ = len(center), .25
    path.estimators_ = [tree]
    return path


@pytest.mark.parametrize("retention", [
    [.95, .6, .45, .8, .7, .35, .15],
    [1., .25, 1., .25, .6, .6, 0.],
    [.4]*7, [0.]*7, [1.]*7,
])
def test_adaptive_projection_all_maps_and_reverse_addresses(retention):
    # The first and last tests use different columns, gates and cuts.
    rng = np.random.default_rng(139)
    z = rng.integers(-4, 5, size=(24, 7))/2
    z[:4] = [[0, 0, 0, 0, 0, 0, 0], [1, 1, 0, 1, .5, -.5, -1],
             [0, 2, 1, -1, .5, 0, 0], [1, 1, 0, 1, .5, -.5, -1]]
    center = np.arange(7, dtype=float)-3.
    scale = np.array([4., .5, 1., 2., 4., 1., .25])
    rows = center+scale*z
    cols = np.array([[1, 3, -1, -1], [2, 0, -1, -1], [4, -1, -1, -1],
                     [5, 1, -1, -1], [0, 2, 4, 6]])
    weights = np.zeros((5, 4))
    weights[0, :2] = [.75, -.5]
    values = rng.normal(size=32)
    tree = AdaptiveTree(np.array([2, 3, 1, 4, 5]), np.array([2, 2, 1, 2, 4]),
                        cols, weights, np.array([.25, 1., .5, -.5, 0.]),
                        values.copy(), np.empty((5, 4)), False)
    path = adaptive(tree, center, scale)
    bits = np.column_stack((.75*z[:, 1]-.5*z[:, 3] > .25,
                            z[:, 2]**2+z[:, 0]**2 > 1., z[:, 4] > .5,
                            z[:, 5]*z[:, 1] > -.5,
                            (z[:, [0, 2, 4, 6]] <= 0.).sum(axis=1) % 2 == 0))
    indices = bits @ np.array([16, 8, 4, 2, 1])
    before = values[indices]
    np.testing.assert_array_equal(tree.predict_standardized(z), before)
    r = np.array(retention)
    gates = np.array([min(r[1], r[3]), min(r[2], r[0]), r[4], min(r[5], r[1]),
                      min(r[0], r[2], r[4], r[6])])
    expected = integral(values, bits, gates)
    concentrate([path], rows, r)
    np.testing.assert_allclose(tree.values, expected, rtol=0., atol=2e-14)
    after = tree.predict_standardized(z)
    assert after.mean() == pytest.approx(before.mean(), abs=2e-14, rel=0.)
    assert after.var() <= gates.max()**2*before.var()+2e-14
    # Even absent addresses differing only in tests involving j can differ
    # by at most the strongest such gate times the original table range.
    masks = np.array(list(product([0, 1], repeat=5)))
    for j in range(len(r)):
        touched = (cols == j).any(axis=1)
        same = (masks[:, None, ~touched] == masks[None, :, ~touched]).all(axis=2)
        diff = np.abs(tree.values[:, None]-tree.values[None, :])
        assert diff[same].max() <= gates[touched].max()*np.ptp(values)+2e-14
    if not any(r):
        np.testing.assert_allclose(tree.values, before.mean(), atol=2e-14, rtol=0.)
    if min(r) == 1.:
        np.testing.assert_array_equal(tree.values, values)
    if min(r) == .15:
        check_game(path, rows[:3], rows[7], np.array([1, 3, 2, 0, 1, 3, 2]))
        check_game(path, rows[:3], rows[7], None)


def test_zero_gate_and_tied_bits_remove_only_their_details():
    rows = np.array(list(product([-1., 1.], repeat=4)))
    a, b, c, d = rows.T
    values = 2+a+2*b-4*c+3*b*c+5*d-7*a*d
    tree = AdaptiveTree(np.ones(4, int), np.ones(4, int), np.arange(4)[:, None],
                        np.zeros((4, 1)), np.zeros(4), values.copy(), np.empty((4, 4)), False)
    path = adaptive(tree, np.zeros(4), np.ones(4))
    # Columns 1 and 2 form a single field. The product receives .3, not .3**2.
    groups = np.array([1, 2, 2, 0])
    concentrate([path], rows, np.array([0., .8, .3])[groups])
    np.testing.assert_allclose(tree.values, 2+.8*a+.3*(2*b-4*c+3*b*c), atol=2e-14, rtol=0.)
    check_game(path, rows[[1, 9]], rows[0], groups)


def test_axis_addresses_repeated_columns_absent_cells_and_empty_table():
    rows = np.array([[-1., -1.], [1., 1.], [1., 1.], [0., -1.]])
    values = np.array([1., 2., 7., -4., -1., 5., 8., 4.])
    tree = Tree(np.array([0, 1, 0]), np.array([-.5, 0., .5]), values.copy())
    axis = SimpleNamespace(steps_=[SimpleNamespace(tree=tree)])
    empty = AdaptiveTree(np.array([], int), np.array([], int), np.empty((0, 4), int),
                         np.empty((0, 4)), np.empty(0), np.array([.125]), np.empty((0, 4)), False)
    path = adaptive(empty, np.zeros(2), np.ones(2))
    bits = np.column_stack([rows[:, 0] > .5, rows[:, 1] > 0., rows[:, 0] > -.5])
    before = tree.predict(rows)
    concentrate([axis, path], rows, np.array([.7, .2]))
    expected = integral(values, bits, np.array([.7, .2, .7]))
    np.testing.assert_allclose(tree.values, expected, atol=2e-14, rtol=0.)
    # Impossible column-0 pattern. Partial observation backs off to the mean.
    assert tree.values[4] == pytest.approx(.8*before.mean()+.2*values[4])
    np.testing.assert_array_equal(empty.values, [.125])


def test_correlated_bits_can_activate_a_formerly_null_player():
    rows = np.array([[-1., -1.], [1., 1.]]*3+[[-1., 1.], [1., -1.]])
    first = Tree(np.array([0, 1]), np.zeros(2), np.array([-1., -1., 1., 1.]))
    second = Tree(np.array([1]), np.zeros(1), np.array([1., -1.]))
    axis = SimpleNamespace(steps_=[SimpleNamespace(tree=t) for t in (first, second)])
    np.testing.assert_array_equal(first.predict(rows)+second.predict(rows), np.zeros(len(rows)))
    concentrate([axis], rows, np.array([.9, .3]))
    np.testing.assert_allclose(first.predict(rows)+second.predict(rows), .3*rows[:, 0], atol=1e-14)


def fake_component(phi):
    return SimpleNamespace(estimators_=[SimpleNamespace(center_=np.zeros(phi.shape[1]))],
                           explain=lambda *a, **k: (0., phi.copy()))


def test_consensus_centers_per_fit_and_cancels_opposite_effects():
    rows, groups = np.zeros((2, 3)), np.arange(3)
    phi = np.array([[-4., -2., -1.], [4., 2., 1.]])
    other = phi*np.array([1., -1., 1.])+[100., -50., 9.]
    pair = [fake_component(phi), fake_component(other)]
    expected = np.array([1., 0., np.sqrt(3/17)])
    np.testing.assert_allclose(concentration(pair, rows, groups, 1.), expected, atol=1e-14)
    tiny = np.nextafter(0., 1.)
    with np.errstate(divide="raise", invalid="raise", over="raise", under="raise"):
        small = [fake_component(phi*.01), fake_component(phi*[.01, -.01, .01])]
        np.testing.assert_array_equal(concentration(small, rows, groups, tiny), [1., 0., 1.])
    for controls, threshold in ((pair, 0.), ([fake_component(phi), fake_component(-phi)], .65),
                                ([fake_component(phi*1e-17)], .65)):
        np.testing.assert_array_equal(concentration(controls, rows, groups, threshold), np.ones(3))


def sample():
    rng = np.random.default_rng(139011)
    x = rng.normal(size=(310, 6))
    x[:, [0, 4]] = np.eye(2)[(x[:, 0] > 0.).astype(int)]
    y = np.where(x[:, 1]*x[:, 2]+x[:, 0]-.6*x[:, 3]+.25*rng.normal(size=len(x)) > .2, "p", "n")
    return x[:280], y[:280], x[280:], np.array([2, 0, 3, 1, 2, 1])


def test_zero_threshold_matches_public_fits_and_positive_threshold_replays():
    x, y, test, groups = sample()
    splits = [np.arange(2, len(x), 5)[::-1], np.arange(3, len(x), 7)]
    options = dict(n_estimators=8, patience=5)
    plain = ConcentratedTableBoost(repeats=2, threshold=0., random_state=38, **options)
    plain.fit(x, y, validation_splits=splits, groups=groups)
    controls = [AdaptiveTableBoost(random_state=seed, **options).fit(x, y, validation_indices=val)
                for seed, val in zip((38, 1038), splits, strict=True)]
    np.testing.assert_array_equal(plain.field_retention_, np.ones(4))
    for model, original in zip(plain.components_, controls, strict=True):
        np.testing.assert_array_equal(model.decision_function(test), original.decision_function(test))
    expected = np.mean([m.decision_function(test) for m in controls], axis=0)
    np.testing.assert_allclose(plain.decision_function(test), expected, atol=2e-14, rtol=0.)
    rows = x[np.random.default_rng(97041).choice(len(x), 256, replace=False)]
    effects = []
    for m in controls:
        _, phi = m.explain(rows, reference=m.estimators_[0].center_, groups=groups)
        effects.append(phi-phi.mean(0))
    amplitude = np.linalg.norm(np.mean(effects, axis=0), axis=0)
    threshold = 1.35
    keep = np.minimum(1., amplitude/(threshold*np.linalg.norm(amplitude)/2))
    active = clone(plain).set_params(threshold=threshold)
    original_groups = groups.copy()
    active.fit(x, y, validation_splits=iter(splits), groups=original_groups)
    original_groups[:] = 0
    np.testing.assert_array_equal(active.groups_, groups)
    np.testing.assert_allclose(active.field_retention_, keep, rtol=1e-13)
    np.testing.assert_array_equal(active.rounds_, plain.rounds_)
    np.testing.assert_array_equal(active.weights_, plain.weights_)
    assert len({id(p) for p in active.estimators_}) == 12
    assert np.max(abs(active.decision_function(test)-expected)) > 1e-5
    assert active.decision_function(rows).mean() == pytest.approx(
        plain.decision_function(rows).mean(), abs=2e-13, rel=0.)
    for ids in (groups, None):
        check_game(active, np.vstack((x[2], test[:3])), x[2], ids)
    replay = clone(active).fit(x, y, validation_splits=splits, groups=groups)
    np.testing.assert_array_equal(active.field_retention_, replay.field_retention_)
    np.testing.assert_array_equal(active.decision_function(test), replay.decision_function(test))
    np.testing.assert_array_equal(active.predict(test), np.where(active.decision_function(test)>0., "p", "n"))


def test_single_fit_defaults_and_invalid_arguments():
    x, y, test, _ = sample()
    model = ConcentratedTableBoost(repeats=1, n_estimators=3, random_state=9)
    for t in (True, -1., np.nan, np.inf, "1"):
        with pytest.raises(ValueError, match="threshold"):
            clone(model).set_params(threshold=t).fit(x, y)
    for groups in ([1]*6, [-1]*6, [0]*5, [0., 1.]*3, [0, 2]*3, np.arange(6)[:, None]):
        with pytest.raises(ValueError, match="group"):
            model.fit(x, y, groups=groups)
    with pytest.raises(ValueError, match="one validation"):
        model.fit(x, y, validation_splits=[])
    with pytest.raises(ValueError, match="binary"):
        model.fit(x, np.arange(len(y)) % 3)
    with pytest.raises(ValueError, match="repeats"):
        clone(model).set_params(repeats=0).fit(x, y)
    model.fit(x, y)
    explicit = clone(model).fit(x, y, groups=np.arange(x.shape[1]))
    np.testing.assert_array_equal(model.groups_, np.arange(x.shape[1]))
    np.testing.assert_array_equal(model.decision_function(test), explicit.decision_function(test))

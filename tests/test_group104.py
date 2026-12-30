"""Synthetic oracle checks for field-wise transport of fitted tree tables."""
from itertools import product

import numpy as np
import pytest
from sklearn.base import clone

from boostpaths.compact import CompactPath, CompactStep
from boostpaths.contrast import Tree
from boostpaths.group_tail import GroupTailBoost, group_agreement, grouped_table, smooth_groups
from boostpaths.retention import agreement, marginal_table, retention, select_rows, smooth
from boostpaths.tail import TailBoost


def _literal_redraw(values, columns, cuts, rows, groups, keep):
    """Enumerate one empirical draw or keep per source, even at impossible inputs."""
    n = len(rows)
    bits = 1 << np.arange(len(columns))
    incoming = (np.arange(len(values))[:, None] & bits) > 0
    expected = np.zeros_like(values)
    for action in product(range(-1, n), repeat=len(keep)):
        target = incoming.copy()
        probability = 1.
        for field, selected in enumerate(action):
            change = groups[columns] == field
            if selected == -1:
                probability *= keep[field]
            else:
                probability *= (1-keep[field])/n
                target[:, change] = rows[selected, columns[change]] > cuts[change]
        expected += probability*values[target @ bits]
    return expected


@pytest.mark.parametrize("retained", [[1., .25, 0.], [.7, .35, .9], [0., 0., 0.], [1., 1., 1.]])
def test_joint_assignments_on_all_addresses_and_semigroup(retained):
    rng = np.random.default_rng(719)
    groups = np.array([2, 1, 0, 1, 2, 0])
    columns = np.array([3, 0, 4, 3, 1, 2, 5, 4])
    cuts = np.array([.5, 0., .1, -.4, .5, 0., -.2, .9])
    reference = rng.normal(size=(3, len(groups)))
    reference[0, 0] = 0.  # equality with a cut
    reference[:, 1] = [1., 1., 0.]
    reference[:, 3] = 1.-reference[:, 1]
    keep = np.array(retained)
    values = rng.normal(size=256)
    expected = _literal_redraw(values, columns, cuts, reference, groups, keep)
    before = values.copy()
    result = grouped_table(values, columns, cuts, reference, groups, keep)
    np.testing.assert_array_equal(values, before)
    np.testing.assert_allclose(result, expected, atol=1e-13)
    q = rng.uniform(size=3)
    twice = grouped_table(result, columns, cuts, reference, groups, q)
    np.testing.assert_allclose(twice, _literal_redraw(values, columns, cuts, reference, groups,
                                                    q*keep), atol=1e-13)


def _path(x, values, columns=None):
    """Single exact tree with manually assigned leaves, no fitting."""
    if columns is None:
        columns = np.arange(x.shape[1])
    path = CompactPath(hybrid=False, n_estimators=1)
    path.n_features_in_ = x.shape[1]
    path.center_ = x.mean(axis=0)
    path.scale_ = np.ones(x.shape[1])
    path.intercept_ = .0
    tree = Tree(columns, np.full(len(columns), .5), np.array(values, dtype=float))
    path.steps_ = [CompactStep(tree, None, 0., 0., 0., False, np.ones(1))]
    return path


def test_invalid_dummy_cell_can_create_dependence_after_recentering():
    rows = np.array([[0., 0.], [1., 0.], [0., 1.]])
    a = _path(rows, [1., 1., 1., 0.])
    b = _path(rows, [1., 1., 1., 0.])
    smooth([a], rows, np.array([.5, .5]))
    smooth_groups([b], rows, np.array([0, 0]), np.array([.5]))
    np.testing.assert_allclose(a.decision_function(rows), [19/18, 35/36, 35/36], atol=1e-14)
    np.testing.assert_allclose(b.decision_function(rows), 1., atol=1e-14)


def test_singletons_with_unused_columns_and_constant_tree():
    rng = np.random.default_rng(4321)
    rows = rng.normal(size=(8, 6))
    keep = rng.uniform(size=6)
    ids = np.array([5, 0, 3, 4, 1, 2])
    for columns in (np.empty(0, dtype=np.int64), np.array([1, 0, 1, 3, 4])):
        cuts = rng.normal(size=len(columns))
        values = rng.normal(size=1 << len(cuts))
        marginal = marginal_table(values, columns, cuts, rows, keep[ids])
        joint = grouped_table(values, columns, cuts, rows, ids, keep)
        np.testing.assert_allclose(marginal, joint, atol=1e-12)


def _representation(full):
    """Encode the same two fields in two ways. Arbitrary invalid-cell values."""
    fields = np.array(list(product(range(3), range(2))))
    a, b = fields.T
    if full:
        x = np.column_stack((a == 2, b, a == 0, a == 1)).astype(float)
        groups = np.array([0, 1, 0, 0])
    else:
        x = np.column_stack((a == 0, b, a == 1)).astype(float)
        groups = np.array([0, 1, 0])
    addresses = (x > .5) @ (1 << np.arange(x.shape[1]))
    # The empirical joint support omits the (2,1) pair.
    rows = x[[3, 0, 1, 2, 4, 4, 0]]
    paths = []
    for raw in ([0., 1., .2, -.8, -.3, 2.], [1., -3., .4, 2., 2., 1.], [3.]*6):
        table = np.full(1 << x.shape[1], -42. if full else 100.)
        table[addresses] = raw
        paths.append(_path(rows, table))
    return x, rows, groups, paths


def _energy(paths, rows, groups):
    """Two-player Shapley by direct subset evaluation with four real origins."""
    data = []
    for path in paths:
        f = path.decision_function
        effects = np.zeros((len(rows), 2))
        for ref in rows[:4]:
            base = f(ref[None])[0]
            a, b = [f(np.where(groups == j, rows, ref)) for j in (0, 1)]
            effects += np.column_stack((a-base+f(rows)-b, b-base+f(rows)-a))/8
        effects -= effects.mean(axis=0)
        rms = np.linalg.norm(effects)/np.sqrt(len(rows))
        if rms > 1e-12:
            data.append(effects/rms)
    if not data:
        return np.ones(2), np.zeros(2)
    signal = np.mean(np.mean(data, axis=0)**2, axis=0)
    return signal/np.mean(np.square(data), axis=(0, 1)), signal


def test_agreement_and_centered_smoothing_are_invariant_on_product_support():
    observed = []
    for full in (False, True):
        x, rows, groups, paths = _representation(full)
        stats = group_agreement(paths, rows, groups)
        np.testing.assert_allclose(stats, _energy(paths, rows, groups), atol=1e-13)
        np.testing.assert_allclose(group_agreement(paths[-1:], rows, groups),
                                   [np.ones(2), np.zeros(2)], atol=1e-13)
        keep = retention(*stats, .2, .3)
        means = [path.decision_function(rows).mean() for path in paths]
        smooth_groups(paths, rows, groups, keep)
        np.testing.assert_allclose([path.decision_function(rows).mean() for path in paths],
                                   means, atol=1e-13)
        observed.append((stats, keep, [path.decision_function(x) for path in paths]))
    for first, second in zip(*observed, strict=True):
        np.testing.assert_allclose(first, second, atol=1e-13)


def test_joint_support_alone_does_not_determine_centered_output():
    rows = np.array([[0., 0.], [1., 1.]])
    path = _path(rows, [0., 1., 0., 0.])
    np.testing.assert_array_equal(path.decision_function(rows), [0., 0.])
    smooth_groups([path], rows, np.array([0, 1]), np.array([1., 0.]))
    np.testing.assert_array_equal(path.decision_function(rows), [-.25, .25])


def test_product_background_contraction_for_each_player():
    x, _, groups, paths = _representation(True)
    keep = np.array([.88, .18])
    for path in paths[:2]:
        def explained():
            return np.mean([path.explain(x, reference=r, groups=groups)[1] for r in x], axis=0)

        before = explained()
        smooth_groups([path], x, groups, keep)
        after = explained()
        assert np.all(np.mean(after**2, axis=0) <= keep**2 * np.mean(before**2, axis=0)+1e-14)


def _toy():
    rng = np.random.default_rng(314)
    x = rng.normal(size=(280, 5))
    x[:, 0] = x[:, 0] > 0
    x[:, 3] = 1.-x[:, 0]
    y = (rng.normal(size=len(x)) < x[:, 1]*x[:, 4] + x[:, 0]-.5).astype(int)
    return x, y, np.arange(60)


@pytest.mark.parametrize("explicit", [True, False])
def test_estimator_singleton_compatibility(explicit):
    x, y, val = _toy()
    kwargs = dict(n_estimators=8, random_state=23, disagreement=.2, shrink=.1)
    ids = np.arange(x.shape[1])
    model = GroupTailBoost(**kwargs).fit(x, y, validation_indices=val,
                                        groups=ids if explicit else None)
    base = TailBoost(**kwargs).fit(x, y, validation_indices=val)
    np.testing.assert_array_equal(model.groups_, ids)
    np.testing.assert_allclose(model.retention_, base.retention_, atol=1e-13)
    np.testing.assert_allclose(model.decision_function(x), base.decision_function(x), atol=1e-13)
    np.testing.assert_array_equal(model.rounds_, base.rounds_)
    np.testing.assert_array_equal(model.weights_, base.weights_)
    rows = select_rows(x)
    np.testing.assert_allclose(group_agreement(model.estimators_, rows, ids),
                               agreement(model.estimators_, rows), atol=1e-13)


def test_group_fit_matches_postprocessing_and_preserves_group_explanations():
    x, y, val = _toy()
    groups = np.array([2, 0, 1, 2, 3])
    model = clone(GroupTailBoost(n_estimators=10, shrink=.15, disagreement=.2, random_state=9))
    model.fit(x, y, validation_indices=val, groups=groups)
    raw = TailBoost(n_estimators=10, shrink=0., random_state=9).fit(x, y, validation_indices=val)
    rows = select_rows(x)
    expected = retention(*group_agreement(raw.estimators_, rows, groups), .2, .15)
    smooth_groups(raw.estimators_, rows, groups, expected)
    np.testing.assert_array_equal(model.groups_, groups)
    np.testing.assert_allclose(model.retention_, expected, atol=1e-13)
    np.testing.assert_allclose(model.decision_function(x), raw.decision_function(x), atol=1e-12)
    for mapping, width in ((None, 5), (groups, 4)):
        origin, phi = model.explain(x[:11], reference=x[22], groups=mapping)
        assert phi.shape == (11, width)
        np.testing.assert_allclose(origin+phi.sum(axis=1), raw.decision_function(x[:11]), atol=1e-12)
    unsmoothed = clone(model).set_params(shrink=0., disagreement=0.)
    unsmoothed.fit(x, y, groups=groups, validation_indices=val)
    np.testing.assert_array_equal(unsmoothed.retention_, np.ones(4))


@pytest.mark.parametrize("groups", [[0, 1], [1, 2, 2, 3, 4], [0, 1, 1, 3, 3],
                                    [-1, 0, 1, 2, 3], [0., 1., 1., 1., 2.]])
def test_reject_malformed_group_map(groups):
    x, y, val = _toy()
    with pytest.raises(ValueError):
        GroupTailBoost(n_estimators=2).fit(x, y, groups=groups, validation_indices=val)

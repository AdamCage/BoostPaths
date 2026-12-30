"""Column games checked against exhaustive raw masks, including invalid hybrids."""
from math import comb

import numpy as np
import pytest

from boostpaths.field_routes.effects import explain_columns
from boostpaths.fork_table import ARITY, ForkTable, ForkTableBoost


def _model(paths, weights):
    model = ForkTableBoost()
    model.estimators_ = paths
    model.weights_ = np.array(weights, dtype=float)
    model.n_features_in_ = len(paths[0][1])
    model.center_ = np.zeros(model.n_features_in_)
    return model


def _manual_encode(raw, bodies):
    # Independent reference, including hybrids with two active indicators.
    columns = []
    for part in bodies:
        if len(part) == 1:
            columns.append(raw[:, part[0]])
        else:
            block = raw[:, part]
            labels = block @ np.arange(1, len(part) + 1)
            columns.append(np.where(block.sum(axis=1) == 1., labels, 0.))
    return np.column_stack(columns)


def _exhaustive(model, bodies, raw, ref, groups):
    groups = np.arange(len(ref)) if groups is None else np.asarray(groups, dtype=int)
    n = int(groups.max()) + 1
    masks = np.arange(1 << n)
    switched = (masks[:, None] & (1 << groups)) != 0
    hybrids = np.where(switched[:, None, :], raw[None, :, :], ref)
    margins = model.decision_function(_manual_encode(hybrids.reshape(-1, len(ref)), bodies))
    game = margins.reshape(len(masks), len(raw))
    result = np.zeros((len(raw), n))
    for j in range(n):
        chosen = masks[(masks & (1 << j)) == 0]
        rates = np.array([1. / (n * comb(n - 1, int(i).bit_count())) for i in chosen])
        result[:, j] = rates @ (game[chosen + (1 << j)] - game[chosen])
    return game[0, 0], result, game[-1]


def _check(model, bodies, rows, ref, groups=None):
    raw = np.asarray(rows, dtype=float)
    ref = np.asarray(ref, dtype=float)
    expected, effects, logits = _exhaustive(model, bodies, raw, ref, groups)
    base, phi = explain_columns(model, bodies, raw, ref, groups)
    assert type(base) is float
    assert phi.shape == effects.shape and phi.dtype == np.float64
    np.testing.assert_allclose(base, expected, rtol=0., atol=1e-13)
    np.testing.assert_allclose(phi, effects, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(base + phi.sum(axis=1), logits, rtol=1e-12, atol=1e-12)
    return phi


def _gate():
    # The first field is present iff its code is nonzero. Its two categories
    # occupy the same bin. The second field is read only if the first is present.
    nodes = np.zeros((3, 5), np.int32)
    nodes[0, :2] = 1, 0
    nodes[2, :2] = 1, 1
    routes = np.zeros((3, 31), np.uint8)
    routes[[0, 2], 1] = 1
    tree = ForkTable(nodes, routes, np.array([2, 2]), np.array([0., 0., 0., 1.]),
                     np.array([0, 1]), np.zeros((2, 2), np.int32))
    return _model([(0., [np.array([.5])] * 2, np.array([2, 2]), [tree])], [1.])


def test_same_endpoint_bins_with_interacting_midpoint():
    bodies = ((2, 0), (1,))
    rows = [[1, 1, 0], [0, 0, 1], [0, 1, 0], [0, 1, 1]]
    model = _gate()
    phi = _check(model, bodies, rows, [0, 0, 1])
    np.testing.assert_allclose(phi[0], [1/6, 2/3, 1/6])
    np.testing.assert_array_equal(phi[1], 0.)
    field = _check(model, bodies, rows, [0, 0, 1], [0, 1, 0])
    np.testing.assert_array_equal(field[0], [0., 1.])
    _check(model, bodies, rows, [0, 0, 1], [0, 0, 1])
    _check(model, bodies, rows, [0, 1, 0], [0, 0, 0])


def _tree(sizes, seed, root=4):
    rng = np.random.default_rng(seed)
    fanout = np.array([2, 3, 2], np.int64)
    coords = np.array([rng.permutation(16) for _ in sizes], dtype=np.int32)
    # Force nonmonotone coordinate maps, an idle node and repeated fields.
    coords[:, :3] = [14, 1, 9]
    nodes = np.zeros((9, 5), np.int32)
    routes = np.zeros((9, 31), np.uint8)
    for i, kind in enumerate([root, 1, 5, 0, 6, 7, 8, 2, 3]):
        nodes[i, 0] = kind
        used = ARITY[kind]
        if i == 0:
            cols = np.arange(used)
        elif i == 1:
            cols = [len(sizes) - 1]
        else:
            cols = rng.choice(len(sizes), used, replace=False)
        nodes[i, 1:1+used] = cols
        routes[i] = rng.integers(0, 3 if i in (1, 2) else 2, size=31)
    fields = sorted({int(col) for t in nodes for col in t[1:1 + ARITY[t[0]]]})
    return ForkTable(nodes, routes, fanout, rng.normal(size=12), np.array(fields), coords)


def _ensemble(width):
    paths = []
    for j, weight in enumerate([.19, .81, 0.]):
        cuts = [np.array([.5, 1.5, 2.5]) if j != 1 else np.array([.5, 2.]) for _ in range(width)]
        sizes = np.array([len(c) + 1 for c in cuts])
        trees = [_tree(sizes, 205000 + j*10 + k, k) for k in range(1, 9)]
        paths.append((float(j) - weight, cuts, sizes, trees))
    return _model(paths, [.19, .81, 0.])


@pytest.mark.parametrize("groups", [
    None,
    np.array([2, 1, 0, 2, 3, 0, 1, 3, 4], dtype=np.uint8),
    [2, 1, 0, 2, 2, 3, 1, 4, 1],
    [0] * 9,
])
def test_unordered_bodies_splits_crossings_and_path_specific_codes(groups):
    model = _ensemble(5)
    bodies = ((4, 0, 3), (6, 8, 1), (2,), (5,), (7,))
    ref = np.array([1, 0, .5, 0, 0, 1.5, 1, -8., 0])
    rows = np.array([
        [0, 0, .50001, 1, 0, 1.51, 0, 3., 1],
        [0, 1, -2., 0, 1, .9, 0, 1.8, 0],
        [0, 0, .5, 0, 0, 1.5, 0, 1.5, 0],
        ref,
        [1, 1, .5, 0, 0, 2., 0, -7., 0],
    ])
    phi = _check(model, bodies, rows, ref, groups)
    np.testing.assert_array_equal(phi[3], 0.)
    if groups is None:
        assert np.all(phi[rows == ref] == 0.)
    if isinstance(groups, list) and groups[0] == 2:
        base, reduced = model.explain(_manual_encode(rows, bodies),
                                      reference=_manual_encode(ref[None, :], bodies)[0],
                                      groups=[2, 1, 0, 3, 4])
        np.testing.assert_allclose(phi, reduced, atol=1e-12)
        assert np.isfinite(base)


@pytest.mark.parametrize("width", [5, 6])
def test_every_indicator_changes_up_to_twelve_players(width):
    model = _ensemble(width)
    bodies = tuple((j + width, j) for j in range(width))
    ref = np.r_[np.ones(width), np.zeros(width)]
    row = 1. - ref
    # Include every field in one tree even for the optional six-field cap.
    tree = model.estimators_[0][-1][3]
    tree.nodes[4, 1:3] = 0, 4
    tree.fields = np.arange(width, dtype=np.int64)
    phi = _check(model, bodies, [row], ref)
    assert np.max(np.abs(phi)) > 1e-4


def test_large_block_uses_only_changed_indicator_owners():
    model = _gate()
    bodies = (tuple(range(94, -1, -1)), (95,))
    ref = np.zeros(96)
    ref[27] = 1.
    raw = np.zeros((3, 96))
    raw[0, [54, 95]] = 1.
    raw[1] = ref
    base, phi = explain_columns(model, bodies, raw, ref)
    expected = np.zeros_like(raw)
    expected[0, [54, 95, 27]] = 1/6, 2/3, 1/6
    np.testing.assert_allclose(phi, expected, atol=1e-14)
    assert base == 0.
    np.testing.assert_array_equal(raw[1], ref)


def test_empty_tree_only_paths_and_zero_weight():
    model = _gate()
    constant = ForkTable(np.empty((0, 5), np.int32), np.empty((0, 31), np.uint8),
                         np.empty(0, np.int64), np.array([2.]), np.empty(0, np.int64),
                         np.zeros((2, 2), np.int32))
    _, cuts, sizes, trees = model.estimators_[0]
    model.estimators_ = [(.5, cuts, sizes, [constant]), (-.7, cuts, sizes, []),
                         (.4, cuts, sizes, trees)]
    model.weights_ = [.75, .25, 0.]
    phi = _check(model, ((2, 1), (0,)), [[0, 1, 0], [1, 0, 1]], [1, 0, 0])
    assert not phi.any()


def test_numeric_singletons_preserve_column_order_and_cut_ties():
    model = _ensemble(5)
    bodies = ((4,), (0,), (2,), (1,), (3,))
    raw = [[1., .5, 1.5, 2.5, -.8], [-1., 2., 1.5, 1.5, 1.3]]
    _check(model, bodies, raw, [0., 1.5, .5, 2.5, -12.])
    _check(model, bodies, raw, [0., 1.5, .5, 2.5, -12.], [1, 0, 1, 2, 1])


def test_reject_invalid_partition_group_or_endpoints():
    bodies = ((2, 0), (1,))
    raw = [[1., 1., 0.]]
    ref = [0., 0., 1.]
    for bad in (((0, 1), (1,)), ((0,), (1,)), ((0, 1), (3,)), ((1, 0, 2), ()),
                ((0., 2), (1,)), ((0,), (1,), (2,))):
        with pytest.raises(ValueError):
            explain_columns(_gate(), bad, raw, ref)
    for bad in ([1, 2, 3], [0, 0., 0], [0, 1], [0, 0, -1]):
        with pytest.raises(ValueError):
            explain_columns(_gate(), bodies, raw, ref, bad)
    for bad in ([1., 0., 1.], [0., np.inf, 1.], [.7, .3, 0.], [0., 1.]):
        with pytest.raises(ValueError):
            explain_columns(_gate(), bodies, [bad], ref)
        with pytest.raises(ValueError):
            explain_columns(_gate(), bodies, raw, bad)

"""Independent exact controls for ForkTableBoost. Synthetic inputs only."""

from itertools import combinations, permutations
from math import prod

import numpy as np
import pytest
from scipy.special import expit
from sklearn.base import clone
from sklearn.exceptions import NotFittedError

from boostpaths import fork_kernel as kernel
from boostpaths.fork_table import ARITY, NAMES, ForkTable, ForkTableBoost, coordinates, dictionary


def _brute(scores, masks, support, cap, allow_second, charge):
    """Enumerate menus in tie order, including the empty menu and idle assignments."""
    n, width = scores.shape
    result = np.full(width, -1, dtype=int)
    best = 0.
    for length in range(1, 2 + int(allow_second)):
        for menu in combinations(range(n), length):
            fields = support
            for index in menu:
                fields |= int(masks[index])
            if fields.bit_count() > cap:
                continue
            candidates = np.vstack([np.zeros(width), scores[list(menu)]])
            total = candidates.max(axis=0).sum() - charge * (length - 1)
            if total > best:
                best = total
                result = np.asarray((-1, *menu))[candidates.argmax(axis=0)]
    return result, best


def test_select_exhaustive_menus_and_parent_ties():
    rng = np.random.default_rng(165011)
    for n, width in ((0, 3), (1, 1), (12, 1), (9, 7), (15, 21)):
        for _ in range(15):
            scores = rng.integers(-4, 6, (n, width)).astype(float) / 2
            masks = rng.integers(1, 64, n, dtype=np.int64)
            for cap, used in ((1, 1), (4, 3), (6, 0), (6, 1 << 23)):
                for second, penalty in ((False, 0.), (True, 0.), (True, .5), (True, 10.)):
                    args = scores, masks, used, cap, second, penalty
                    ids, best = kernel.select(*args)
                    expected, score = _brute(*args)
                    np.testing.assert_array_equal(ids, expected)
                    assert best == score


def test_select_disallows_pair_exceeding_union_even_when_each_is_feasible():
    scores = np.array([[4., 0., 2., -2.], [1., 5., 2., 0.], [1., 5., 2., 0.]])
    masks = np.array([3, 5, 5], np.int64)
    def solve(cap, charge):
        ids, best = kernel.select(scores, masks, 1, cap, True, charge)
        return ids.tolist(), best
    assert solve(3, .25) == ([0, 1, 0, -1], 10.75)
    assert solve(2, 0.) == ([1, 1, 1, -1], 8.)
    assert solve(3, 3.) == ([1, 1, 1, -1], 8.)
    assert solve(1, 0.) == ([-1] * 4, 0.)


def _dense_operator(h, ridge):
    """Top left block of the inverse KKT system with curvature centering."""
    if not np.any(h):
        return np.zeros((len(h), len(h)))
    constraint = h[:, None] / np.linalg.norm(h)
    system = np.block([[np.diag(h + ridge), constraint],
                       [constraint.T, np.zeros((1, 1))]])
    return np.linalg.inv(system)[:-1, :-1]


@pytest.mark.parametrize("ridge", [.125, 4., 80.])
def test_gain_and_trace_against_dense_constrained_fit(ridge):
    rng = np.random.default_rng(296)
    for width in (1, 2, 4, 8, 31):
        g = rng.normal(size=width)
        h = rng.lognormal(size=width)
        for mass in (h, h * 1e-6, h * (np.arange(width) % 2), np.zeros(width)):
            grad = np.where(mass > 0., g, 0.)
            operator = _dense_operator(mass, ridge)
            step = operator @ grad
            gain = 2 * grad @ step - step @ np.diag(mass + ridge) @ step
            df = np.trace(np.diag(mass) @ operator)
            np.testing.assert_allclose(kernel.conditional_gain(grad, mass, ridge),
                                       [gain, df], rtol=2e-12, atol=1e-12)
            np.testing.assert_allclose(kernel.conditional_gain(2.5 * mass, mass, ridge)[0],
                                       0., atol=1e-12)


def _refit_from_rows(ids, fanout, g, h, ridge, rate):
    """Rebuild each parent by selecting original rows, with no pyramid of totals."""
    values = np.array([g.sum() / (h.sum() + ridge)])
    for depth, arity in enumerate(fanout):
        children = ids // prod(fanout[depth+1:])
        updated = []
        for parent, value in enumerate(values):
            cells = [children == (parent * arity + j) for j in range(arity)]
            grad = np.array([g[part].sum() for part in cells])
            mass = np.array([h[part].sum() for part in cells])
            updated.extend(value + _dense_operator(mass, ridge) @ grad)
        values = np.asarray(updated)
    return rate * np.clip(values, -4., 4.)


@pytest.mark.parametrize("fanout", [(), (2,), (3, 4, 2), (8, 4, 4, 4)])
def test_refit_empty_children_and_clipping(fanout):
    rng = np.random.default_rng(3712)
    ids = rng.integers(0, max(1, prod(fanout) // 2), 137, dtype=np.int64)
    g, h = rng.standard_normal(len(ids)), rng.random(len(ids)) / 4
    for scale in (1., 1e4):
        expected = _refit_from_rows(ids, fanout, g * scale, h, 2., .17)
        actual = kernel.refit(ids, np.array(fanout, np.int64), g * scale, h, 2., .17)
        np.testing.assert_allclose(actual, expected, rtol=2e-12, atol=1e-12)
        assert np.max(np.abs(actual)) <= .68
        if scale > 1:
            assert np.max(np.abs(actual)) == .68


def _codes(grid, sizes, test):
    kind, *cols = map(int, test)
    raw = grid.astype(np.int64)
    if kind == 1:
        return raw[cols[0]]
    coords = np.floor(16 * (raw + .5) / sizes[:, None]).astype(np.int64)
    a, b, c, d = coords[cols]
    if kind == 2:
        return (a // 4) * 4 + b // 4
    if kind in (3, 4):
        return sum((v >= 8).astype(int) << (kind - k - 1)
                   for k, v in enumerate([a, b, c, d][:kind]))
    if kind == 5:
        return a + b
    if kind == 6:
        return a - b + 15
    x, y = 2 * a - 15, 2 * b - 15
    if kind == 7:
        return 15 + np.floor_divide(x * y, 15)
    assert kind == 8
    return (x ** 2 + y ** 2) // 15


def test_all_geometries_exhaustive_coordinates_and_uint8_boundary():
    grid = np.indices((16, 16, 2, 2)).reshape(4, -1) * np.array([1, 1, 8, 8])[:, None]
    grid = np.vstack((grid, np.arange(grid.shape[1]) % 256)).astype(np.uint8)
    sizes = np.array([16, 16, 16, 16, 256])
    tests = np.array([[1, 4, 0, 0, 0]] + [[kind, 0, 1, 2, 3] for kind in range(2, 9)], np.int32)
    rows = np.arange(grid.shape[1] - 1, -1, -1, dtype=np.int64)
    actual = kernel.features(grid, coordinates(sizes), rows, tests)
    expected = [_codes(grid, sizes, test)[rows] for test in tests]
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(actual.max(axis=1), [255, 15, 7, 15, 30, 30, 30, 30])


@pytest.mark.parametrize("mode, kinds", [("axis", {1}), ("grid", {1, 2}), ("surface", set(range(1, 9)))])
def test_dictionary_local_masks_and_dimensions(mode, kinds):
    rng = np.random.default_rng(413)
    sizes = rng.integers(2, 257, 32)
    active = rng.permutation(32)[:24]
    data = rng.integers(0, sizes[:, None], size=(32, 500)).astype(np.uint8)
    tests, masks, bins = dictionary(active, sizes, 17, mode)
    assert set(tests[:, 0]) == kinds
    for actual, expected in zip(dictionary(active, sizes, 17, mode), (tests, masks, bins)):
        np.testing.assert_array_equal(actual, expected)
    probes = kernel.features(data, coordinates(sizes), np.arange(500), tests)
    for test, mask, width, probe in zip(tests, masks, bins, probes):
        fields = test[1:1+ARITY[test[0]]]
        assert len(set(fields)) == len(fields)
        assert mask == sum(1 << list(active).index(j) for j in fields)
        assert probe.max() < width
        np.testing.assert_array_equal(probe, _codes(data, sizes, test))


def _manual_tree(kind):
    sizes = np.array([256, 2, 18, 7, 23, 9, 5])
    fanout = np.array([2, 3, 2, 2], np.int64)
    tests = [[kind, 0, 1, 2, 3], [4, 0, 1, 2, 3], [2, 5, 4, 0, 0]]
    tests += [[6, 5, 2, 0, 0], [1, 1, 0, 0, 0], [0] * 5] * 2
    tests += [[7, 1, 4, 0, 0], [8, 2, 0, 0, 0], [0] * 5] * 4
    rng = np.random.default_rng(165011 + kind)
    routes = np.vstack([rng.integers(0, k, (prod(fanout[:d]), 256), dtype=np.uint8)
                        for d, k in enumerate(fanout)])
    nodes = np.array(tests, np.int32)
    tree = ForkTable(nodes, routes, fanout, rng.normal(size=24), np.arange(6), coordinates(sizes))
    return tree, sizes


def _manual_ids(tree, sizes, grid):
    codes = [_codes(grid, sizes, node) if node[0] else None for node in tree.nodes]
    result = []
    for i in range(grid.shape[1]):
        leaf = 0
        for depth, radix in enumerate(tree.fanout):
            # Independently find the breadth-first offset from prefix products.
            index = sum(prod(tree.fanout[:j]) for j in range(depth)) + leaf
            cell = codes[index]
            dest = 0 if cell is None else int(tree.routes[index, cell[i]])
            leaf = leaf * int(radix) + dest
        result.append(leaf)
    return np.array(result)


def _permutation_shapley(x, reference, groups, predict):
    """Average increments over ALL orders, including unused and unchanged groups."""
    count = int(max(groups)) + 1
    mask = np.arange(1 << count)[:, None] & (1 << groups.astype(int))
    cases = np.where(mask[:, None, :] != 0, x[None, :, :], reference)
    values = predict(cases.reshape(-1, x.shape[1])).reshape(len(mask), len(x))
    order = np.array(list(permutations(range(count))))
    after = np.cumsum(1 << order, axis=1)
    before = after - (1 << order)
    increments = values[after] - values[before]
    restored = np.take_along_axis(increments, order.argsort(axis=1)[:, :, None], axis=1)
    return values[0], restored.mean(axis=0).T


@pytest.mark.parametrize("kind", range(1, 9))
def test_handmade_routes_with_reused_fields_idle_nodes_and_grouped_contributions(kind):
    tree, sizes = _manual_tree(kind)
    rng = np.random.default_rng(37)
    raw = rng.integers(0, sizes, size=(20, len(sizes))).astype(np.uint8)
    raw[0] = 0
    raw[1] = sizes - 1
    raw[2, :3] = 0
    expected = _manual_ids(tree, sizes, raw.T)
    np.testing.assert_array_equal(tree.indices(raw.T), expected)
    np.testing.assert_array_equal(tree.predict(raw.T, sizes), tree.values[expected])
    assert next(tree.describe()) == dict(level=0, parent=0, family=NAMES[kind],
                                         columns=tuple(range(ARITY[kind])), branches=2)
    assert len(list(tree.describe())) == np.count_nonzero(tree.nodes[:, 0])
    groups = np.array([1, 0, 1, 2, 3, 2, 4])
    if kind == 4:
        groups = np.arange(7)
    pred = lambda z: tree.values[_manual_ids(tree, sizes, z.T)]
    base, phi = _permutation_shapley(raw[:5], raw[0], groups, pred)
    out = np.full(phi.shape, .25)
    tree.contribute(out, raw[:5].T, raw[0], groups)
    np.testing.assert_allclose(out - .25, phi, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(base + (out - .25).sum(1), tree.values[expected[:5]], atol=1e-12)
    assert np.all(out[:, -1] == .25)
    assert np.all(out[0] == .25)


@pytest.mark.parametrize("shared", [False, True])
def test_local_and_shared_maps_score_the_actual_routed_cells(shared):
    rng = np.random.default_rng(167120)
    sizes = np.array([4, 9, 6, 3])
    grid = rng.integers(0, sizes[:, None], size=(4, 200)).astype(np.uint8)
    tests, masks, dims = dictionary(np.arange(4), sizes, 44, "surface")
    probes = kernel.features(grid, coordinates(sizes), np.arange(200), tests)
    ids = np.repeat(np.arange(3, dtype=np.int64), [98, 99, 3])
    g, h = rng.normal(size=200), np.full(200, .25)
    choices, scores = kernel.maps_and_scores(probes, dims, tests, masks, 1, 3, ids, 4,
                                              4, g, h, 3., .75, shared, True)
    assert np.any(scores > 0) and np.all(scores[:, 2:] == 0)
    for j in range(len(tests)):
        if (1 | int(masks[j])).bit_count() > 3:
            assert not np.any(scores[j]) and not np.any(choices[j])
        if shared:
            np.testing.assert_array_equal(choices[j, 0], choices[j, 1])
        for parent in range(2):
            rows = ids == parent
            child = choices[j, parent, probes[j, rows]]
            assert child.max() < 4
            mass = np.bincount(child, h[rows], minlength=4)
            grad = np.bincount(child, g[rows], minlength=4)
            op = _dense_operator(mass, 3.)
            df = np.trace(np.diag(mass) @ op)
            expected = (grad @ op @ grad - .75 * df) / 2
            assert scores[j, parent] == pytest.approx(expected, abs=1e-12)


@pytest.mark.parametrize("geometry,switch,cap,slack",
                         [("axis", False, 1, None), ("grid", True, 4, 0.), ("surface", True, 6, .0005)])
def test_clone_estimator_path_structure_and_exact_logits(geometry, switch, cap, slack):
    rng = np.random.default_rng(901)
    x = rng.normal(size=(380, 7))
    x[:, 2] = rng.integers(0, 3, len(x))
    x[:, 6] = 4.
    y = np.where(np.where(x[:, 0] > 0., x[:, 1]*x[:, 2], x[:, 3]-x[:, 4]) > 0., "yes", "no")
    m = ForkTableBoost(n_estimators=4, random_state=81, geometry=geometry, switch=switch,
                       max_fields=cap, slack=slack, sample=180, max_bins=256)
    copy = clone(m)
    with pytest.raises(NotFittedError):
        copy.predict_proba(x)
    # Inherited predict currently looks up classes_ before check_is_fitted.
    # A future NotFittedError also satisfies this AttributeError contract.
    with pytest.raises(AttributeError):
        copy.predict(x)
    va = np.arange(89)
    m.fit(x, y, validation_indices=va)
    copy.fit(x, y, validation_indices=va)
    np.testing.assert_array_equal(copy.decision_function(x), m.decision_function(x))
    np.testing.assert_array_equal(m.classes_, ["no", "yes"])
    assert np.all(m.weights_ >= 0.) and np.isclose(m.weights_.sum(), 1.)
    assert len(m.estimators_) == len(m.rounds_) == 6
    if slack is not None:
        assert m.weights_ @ m.validation_loss_ <= np.min(m.validation_loss_) + slack + 1e-12
    logit = np.zeros(7)
    for j, (bias, cuts, sizes, trees) in enumerate(m.estimators_):
        assert len(trees) == m.rounds_[j]
        assert m.validation_loss_[j] == m.validation_curves_[j][len(trees)-1]
        raw = np.array([np.searchsorted(c, x[:7, i]) for i, c in enumerate(cuts)])
        part = np.full(7, bias)
        for t in trees:
            for depth in range(len(t.fanout)):
                signatures = {(rule["family"], rule["columns"]) for rule in t.describe()
                              if rule["level"] == depth}
                assert 1 <= len(signatures) <= 1 + switch
            assert len(t.fields) <= cap
            assert set(t.fields) == {col for rule in t.describe() for col in rule["columns"]}
            assert 6 not in t.fields
            assert all(rule["family"] == "axis" or geometry != "axis" for rule in t.describe())
            assert all(rule["family"] in {"grid", "axis"} or geometry == "surface"
                       for rule in t.describe())
            part += t.values[_manual_ids(t, sizes, raw)]
        logit += m.weights_[j] * part
    np.testing.assert_allclose(m.decision_function(x[:7]), logit, atol=1e-12)
    np.testing.assert_allclose(m.predict_proba(x[:7]), np.column_stack((expit(-logit), expit(logit))))
    np.testing.assert_array_equal(m.predict(x[:7]), np.where(logit > 0., "yes", "no"))
    groups = np.array([2, 1, 0, 3, 0, 1, 4], np.uint8)
    ref = x[7]
    base, phi = m.explain(x[:7], reference=ref, groups=groups)
    expected, contributions = _permutation_shapley(x[:7], ref, groups, m.decision_function)
    np.testing.assert_allclose(expected, base, atol=1e-12)
    np.testing.assert_allclose(phi, contributions, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(base + phi.sum(1), logit, atol=1e-12)


def test_constants_and_input_checks():
    x = np.ones((32, 4))
    y = np.arange(32) % 2
    m = ForkTableBoost(n_estimators=2, max_bins=2, sample=8).fit(x, y)
    np.testing.assert_allclose(m.predict_proba(x), .5)
    base, phi = m.explain(x)
    assert base == 0. and not np.any(phi)
    assert all(not len(t.fields) and not len(t.fanout) and len(t.values) == 1
               for *_, tables in m.estimators_ for t in tables)
    for params in ({"n_estimators": False}, {"n_estimators": 0}, {"patience": 0},
                   {"random_state": -1}, {"sample": 7}, {"sample": 8.5},
                   {"max_bins": 1}, {"max_bins": 257}, {"max_fields": 0},
                   {"max_fields": 7}, {"max_fields": True}, {"geometry": "unknown"},
                   {"switch": 1}, {"slack": False}, {"slack": -1.}, {"slack": np.inf},
                   {"slack": np.nan}):
        with pytest.raises(ValueError):
            ForkTableBoost(**params).fit(x, y)
    for val in ([], [0, 0], [32], np.arange(0, 32, 2)):
        with pytest.raises(ValueError):
            m.fit(x, y, validation_indices=val)
    for labels in (np.ones(32), np.arange(32) % 3, np.arange(32) / 32.):
        with pytest.raises(ValueError):
            m.fit(x, labels)
    for options in ({"groups": [0, 2, 2, 2]}, {"reference": [0., np.nan, 0., 0.]}):
        with pytest.raises(ValueError):
            m.explain(x, **options)

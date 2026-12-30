"""Check all signs, unseen addresses and exported games of the three updates."""
from itertools import product
from math import comb

import numpy as np
import pytest

from boostpaths.fast_routes import CompiledAligned
from boostpaths.fork_table import ForkTable, ForkTableBoost, coordinates
from boostpaths.step_switch.candidates import alternatives
from boostpaths.step_switch.table import make_table
from boostpaths.switch_paths.screen import Rule, Sign


def fixture(order, orientation, left, right):
    sizes = np.array([4, 17, 7, 96, 48, 9])
    middle = np.array([1, 16, 5, 68, 34, 3])
    cols = (3, 0, 5, 2)[:order]
    rule = Rule(Sign(4, 34, left), Sign(1, 16, right), cols,
                tuple(middle[j] for j in cols), orientation)
    bits = np.array(list(product((0, 1), repeat=6)))
    corners = middle-1+bits
    rng = np.random.default_rng(227)
    x = np.vstack((corners, rng.integers(sizes, size=(128, 6))))
    a = left*np.where(x[:, 4] >= 34, 1, -1)
    b = right*np.where(x[:, 1] >= 16, 1, -1)
    u = orientation*np.prod(np.where(x[:, cols] >= middle[list(cols)], 1, -1), axis=1)
    cuts = [np.arange(n-1)+.5 for n in sizes]
    encoded = x.T.astype(np.uint8, order="C"), cuts, sizes, coordinates(sizes)
    p = rng.uniform(.03, .97, len(x))
    y = rng.integers(2, size=len(x))
    updates = alternatives(y-p, p*(1.-p), a, b, u)
    return rule, encoded, updates, (a > 0)*1, (b > 0)*1, (u > 0)*1


@pytest.mark.parametrize("order", range(1, 5))
@pytest.mark.parametrize("orientation,left,right", list(product((-1, 1), repeat=3)))
def test_indices_all_orientations(order, orientation, left, right):
    rule, encoded, updates, a, b, u = fixture(order, orientation, left, right)
    grid, _, sizes, coords = encoded
    initial = coords.copy()
    expected = dict(pair=2*a+b, switch=2*u+np.where(u, a, b), contrast=4*u+2*a+b)
    for name, ids in expected.items():
        values = updates[name].copy()
        tree = make_table(rule, encoded, name, values)
        assert isinstance(tree, ForkTable)
        assert not np.shares_memory(tree.values, values)
        np.testing.assert_array_equal(tree.indices(grid), ids)
        np.testing.assert_array_equal(tree.predict(grid, sizes), updates[name][4*a+2*b+u])
        np.testing.assert_array_equal(coords, initial)
        np.testing.assert_array_equal(tree.fanout, [2]*(3 if name == "contrast" else 2))
        if name == "pair":
            np.testing.assert_array_equal(tree.fields, [1, 4])
            np.testing.assert_array_equal(tree.coords, initial)
        else:
            np.testing.assert_array_equal(tree.fields, sorted([1, 4, *rule.columns]))
            if order == 2:
                np.testing.assert_array_equal(tree.routes[0, [0, 3, 12, 15]],
                                              [orientation > 0, orientation < 0,
                                               orientation < 0, orientation > 0])


@pytest.mark.parametrize("order", range(1, 5))
def test_mixed_export_and_exact_group_games(order):
    rule, encoded, updates, a, b, u = fixture(order, -1, 1, -1)
    grid, cuts, sizes, _ = encoded
    x = grid.T.astype(float)
    paths = [make_table(rule, encoded, name, values) for name, values in updates.items()]
    model = ForkTableBoost(max_fields=6)
    model.n_features_in_, model.center_, model.classes_ = 6, x[0], np.array([0, 1])
    model.weights_ = np.arange(1., 7.)/21
    model.estimators_ = [(0., cuts, sizes, [tree]) for tree in paths*2]
    compiled = CompiledAligned().capture(model)
    ix = 4*a+2*b+u
    truth = sum(w*v[ix] for w, v in zip(model.weights_, list(updates.values())*2, strict=True))
    np.testing.assert_allclose(compiled.decision_function(x), truth, atol=1e-14)
    # First 64 rows enumerate the cube of raw signs, so each hybrid row
    # has a known index without using any of the tree routing code.
    rows = np.array([0, 9, 19, 38, 63])
    for groups in (np.arange(6), np.array([1, 0, 2, 1, 2, 0])):
        d = len(np.unique(groups))
        direct = np.zeros((len(rows), d))
        for mask in range(1 << d):
            bits = sum(1 << (5-i) for i in range(6) if mask & (1 << groups[i]))
            for j in range(d):
                if mask & (1 << j):
                    continue
                extra = sum(1 << (5-i) for i in range(6) if groups[i] == j)
                delta = truth[rows & (bits | extra)] - truth[rows & bits]
                direct[:, j] += delta/(d*comb(d-1, mask.bit_count()))
        for obj in (model, compiled):
            base, effects = obj.explain(x[rows], reference=x[0], groups=groups)
            assert base == pytest.approx(truth[0], abs=1e-14)
            np.testing.assert_allclose(effects, direct, atol=1e-14)


def test_unseen_addresses_and_unrepresentable_updates():
    rule, encoded, _, a, b, u = fixture(4, 1, -1, -1)
    grid, cuts, sizes, coords = encoded
    # Only one row in the supplied grid. All unseen addresses must still work.
    single = grid[:, :1], cuts, sizes, coords
    cube = np.arange(8.)
    tree = make_table(rule, single, "contrast", cube)
    np.testing.assert_array_equal(tree.predict(grid, sizes), cube[4*a+2*b+u])
    for name, values in (("bad", cube), ("pair", cube), ("switch", cube),
                         ("contrast", cube[:-1]), ("contrast", np.full(8, np.nan))):
        with pytest.raises(ValueError):
            make_table(rule, single, name, values)

"""Direct partition scores and public API checks on synthetic examples for 231."""
from itertools import combinations, product
from math import comb
import pickle

import numpy as np
import pytest
from sklearn.base import clone, is_classifier

from boostpaths.fast_routes import CompiledAligned
from boostpaths.lattice_paths import LatticePathBoost
from boostpaths.lattice_paths.search import accumulate, grow
from boostpaths.main_effects import MainEffectBoost


RIDGE = 3.


def _groups(x, tests):
    """Partition a small sample by tuples of answers, without a histogram."""
    groups = {}
    for i, row in enumerate(x):
        key = tuple(row[j] > threshold for j, threshold in tests)
        groups.setdefault(key, []).append(i)
    return groups


def _score(x, tests, g, h):
    return sum(g[ix].sum()**2 / (RIDGE + h[ix].sum())
               for ix in _groups(x, tests).values())


def _best_single(x, sizes, candidates, g, h, prefix):
    best, rule = -np.inf, None
    parents = list(_groups(x, prefix).values())
    for col in candidates:
        for cut in range(sizes[col] - 1):
            high = x[:, col] > cut
            if not any(min(h[ix][high[ix]].sum(), h[ix][~high[ix]].sum()) > 1e-10
                       for ix in parents):
                continue
            value = _score(x, [*prefix, (col, cut)], g, h)
            if value > best + 1e-12:
                best, rule = value, (col, cut)
    return best, rule


def _greedy(x, sizes, cols, g, h):
    seq = []
    for _ in range(6):
        _, rule = _best_single(x, sizes, cols, g, h, seq)
        if rule is None:
            break
        seq.append(rule)
    return seq


def _first_block(x, sizes, cols, g, h, anchors, greedy):
    # Score the complete coarse grid against both greedy tests, even when
    # the greedy thresholds belong to the same physical column.
    best = _score(x, greedy, g, h)
    pair = None
    axes = [(col, int(np.clip(np.floor(sizes[col]*q)-1, 0, sizes[col]-2)))
            for col, q in zip(cols[:8], anchors)]
    for test in combinations(axes, 2):
        cells = _groups(x, test)
        if len(cells) != 4 or any(h[ix].sum() <= 0. for ix in cells.values()):
            continue
        score = _score(x, test, g, h)
        if score > best + 1e-10:
            best, pair = score, list(test)
    if pair is None:
        return greedy
    for j in (0, 1):
        score, rule = _best_single(x, sizes, [pair[j][0]], g, h, [pair[1-j]])
        if score > best + 1e-10:
            best, pair[j] = score, rule
    return pair


def _grow(x, sizes, cols, rows, g, h, anchors, joint):
    fields, cuts, changed = grow(x.T.copy(), sizes, cols, rows, g, h, RIDGE, anchors, joint)
    return list(zip(fields.tolist(), cuts.tolist(), strict=True)), changed


@pytest.mark.parametrize("seed", [231001, 231002, 231003, 231004, 231005])
def test_greedy_direct_groups_and_first_joint_score(seed):
    rng = np.random.default_rng(seed)
    sizes = np.array([4, 8, 3, 2, 5, 6, 3, 7, 2, 5])
    x = rng.integers(sizes, size=(61, len(sizes)), dtype=np.uint8)
    rows = rng.permutation(len(x))[:37]
    cols = rng.permutation(len(sizes))
    anchors = rng.uniform(.2, .8, size=(3, 8))
    all_g = rng.normal(size=len(x))
    all_h = rng.uniform(.1, .9, size=len(x))
    xx, g, h = x[rows], all_g[rows], all_h[rows]
    expected = _greedy(xx, sizes, cols, g, h)
    greedy, changes = _grow(x, sizes, cols, rows, g, h, anchors, False)
    assert greedy == expected and changes == 0
    joint, changes = _grow(x, sizes, cols, rows, g, h, anchors, True)
    assert joint[:2] == _first_block(xx, sizes, cols, g, h, anchors[0], expected[:2])
    assert _score(xx, joint[:2], g, h) >= _score(xx, expected[:2], g, h) - 1e-10
    assert int(joint[:2] != expected[:2]) <= changes <= 3

    # Refit over all rows. The first chosen bit is the most significant.
    fields, cuts = np.array(joint).T
    ids, grad, mass = accumulate(x.T.copy(), fields, cuts, all_g, all_h)
    expected_ids = np.zeros(len(x), np.int64)
    for key, ix in _groups(x, joint).items():
        expected_ids[ix] = int("".join(str(int(bit)) for bit in key), 2)
    np.testing.assert_array_equal(ids, expected_ids)
    for sums, values in ((grad, all_g), (mass, all_h)):
        grouped = [values[expected_ids == k].sum() for k in range(1 << len(joint))]
        np.testing.assert_allclose(sums, grouped, rtol=0., atol=1e-14)


def test_greedy_repeated_axis_competes_as_two_tests():
    x = np.tile(np.array(list(product(range(5), range(2))), np.uint8), (8, 1))
    sizes, cols, rows = np.array([5, 2]), np.arange(2), np.arange(len(x))
    g, h = x[:, 0].astype(float) - 2., np.full(len(x), .25)
    anchors = np.full((3, 8), .5)
    greedy, _ = _grow(x, sizes, cols, rows, g, h, anchors, False)
    assert greedy == _greedy(x, sizes, cols, g, h)
    assert greedy[0][0] == greedy[1][0] == 0 and greedy[0][1] != greedy[1][1]
    joint, _ = _grow(x, sizes, cols, rows, g, h, anchors, True)
    assert _first_block(x, sizes, cols, g, h, anchors[0], greedy[:2]) == greedy[:2]
    assert joint[:2] == greedy[:2]


def test_joint_pair_refines_both_cuts():
    first = [0, 0, 1, 1, 1, 2, 3, 4, 5, 5]
    second = [5-v for v in first]
    x = np.array(list(product(first, second, range(2), range(2))), np.uint8)
    g = np.where((x[:, 0] > 1) == (x[:, 1] > 3), .25, -.25)
    g += .01 * (x[:, 2:].sum(axis=1) - 1.)
    h = np.full(len(x), .25)
    sizes, cols, rows = np.array([6, 6, 2, 2]), np.arange(4), np.arange(len(x))
    anchors = np.full((3, 8), .5)
    greedy, _ = _grow(x, sizes, cols, rows, g, h, anchors, False)
    joint, changes = _grow(x, sizes, cols, rows, g, h, anchors, True)
    assert changes >= 1
    assert joint[:2] == _first_block(x, sizes, cols, g, h, anchors[0], greedy[:2])
    assert joint[:2] == [(0, 1), (1, 3)]
    assert _score(x, joint[:2], g, h) > _score(x, [(0, 2), (1, 2)], g, h)


def test_complete_eight_bit_xor_missed_by_six_greedy_splits():
    x = np.tile(np.array(list(product((0, 1), repeat=8)), np.uint8), (4, 1))
    assert x.shape == (1024, 8)
    s = 2*x.astype(float) - 1
    g = .25*s[:, 0]*s[:, 1] + .02*s[:, 2:].sum(axis=1)
    h = np.full(1024, .25)
    sizes, cols, rows = np.full(8, 2), np.arange(8), np.arange(1024)
    anchors = np.full((3, 8), .5)
    greedy, _ = _grow(x, sizes, cols, rows, g, h, anchors, False)
    joint, changes = _grow(x, sizes, cols, rows, g, h, anchors, True)
    assert greedy == [(j, 0) for j in range(2, 8)]
    assert joint[:2] == [(0, 0), (1, 0)] and changes >= 1
    # In the four equal-sized cells, the two nonzero greedy sums are ±10.24
    # and all four parity sums have magnitude 64. Each mass is exactly 64.
    assert _score(x, greedy[:2], g, h) == pytest.approx(2*10.24**2 / (64 + RIDGE))
    assert _score(x, joint[:2], g, h) == pytest.approx(4*64.**2 / (64 + RIDGE))


@pytest.fixture(scope="module")
def panel():
    rng = np.random.default_rng(231027)
    x = rng.normal(size=(380, 7))
    y = np.where(x[:, 0]*x[:, 1] - .4*x[:, 3] + .2*rng.normal(size=len(x)) > 0., "yes", "no")
    groups = np.array([0, 1, 2, 1, 3, 0, 4])
    kwargs = dict(validation_indices=np.arange(304, len(x)), groups=groups)
    params = dict(n_estimators=6, random_state=231011)
    control = MainEffectBoost(**params).fit(x, y, **kwargs)
    return x, y, kwargs, params, control, rng.normal(size=(6, 7))


@pytest.mark.parametrize("mode", ["chain", "order", "pure", "joint"])
def test_public_api_grouped_game_and_snapshot(panel, mode):
    x, y, kwargs, params, control, query = panel
    model = clone(LatticePathBoost(mode=mode, **params))
    assert is_classifier(model) and model.get_params() == dict(params, mode=mode)
    assert model.fit(x, y, **kwargs) is model
    assert model.start_ == control.start_
    for j in (0, 1, 2, 4, 5):
        assert model.rounds_[j] == control.rounds_[j]
        np.testing.assert_array_equal(model.validation_curves_[j], control.validation_curves_[j])
    assert model.lattice_["inner"]["n"] == len(model.validation_curves_[3])
    assert model.lattice_["full"]["n"] == model.rounds_[3] == len(model.estimators_[3][3])
    assert (model.weights_ >= 0).all() and model.weights_.sum() == pytest.approx(1.)
    for trace in model.lattice_.values():
        assert 0 <= trace["bits"] <= 6 * trace["n"]
        if mode != "joint":
            assert trace["proposals"] == 0
        if mode in ("chain", "order"):
            assert trace["pairs"] == trace["root_pair"] == 0.
    groups, ref = kwargs["groups"], x[1]
    d = int(groups.max()) + 1
    game = np.array([model.decision_function(np.where(mask & (1 << groups), query, ref))
                     for mask in range(1 << d)])
    exact = np.zeros((len(query), d))
    for j in range(d):
        for mask in range(1 << d):
            if not mask & (1 << j):
                exact[:, j] += (game[mask | (1 << j)] - game[mask]) / (d * comb(d-1, mask.bit_count()))
    for est in (model, pickle.loads(pickle.dumps(model)), CompiledAligned().capture(model)):
        np.testing.assert_array_equal(est.decision_function(query), game[-1])
        np.testing.assert_array_equal(est.predict_proba(query), model.predict_proba(query))
        np.testing.assert_array_equal(est.predict(query), model.predict(query))
        base, phi = est.explain(query, reference=ref, groups=groups)
        np.testing.assert_allclose(base, game[0], rtol=0., atol=1e-12)
        np.testing.assert_allclose(phi, exact, rtol=0., atol=1e-12)
        np.testing.assert_allclose(base + phi.sum(axis=1), game[-1], rtol=0., atol=1e-12)


@pytest.mark.parametrize("mode", [None, "smooth", "other", ["joint"]])
def test_reject_unknown_hierarchy(panel, mode):
    x, y, kwargs, _, _, _ = panel
    with pytest.raises(ValueError, match="Invalid hierarchy"):
        LatticePathBoost(n_estimators=5, mode=mode).fit(x, y, **kwargs)

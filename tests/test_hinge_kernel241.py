"""Independent finite controls for conditional thresholds and address packing."""
from itertools import product
from math import log, log1p, sqrt
import numpy as np
import pytest

from boostpaths.hinge_paths.kernel import _choose, _valid, accumulate, grow
from boostpaths.lattice_paths import search as original


def _penalty(b, i, j, mode):
    if i == j:
        return 0.
    if mode == 0:
        return np.inf
    if mode == 1:
        return 0.
    return log(4*b) - 2*(abs(i-j)-1)*log1p(-1/sqrt(b))


def _options(x, sizes, cols, ids, g, h, ridge, mode, forbidden):
    """Enumerate all admissible tests by recomputing child totals from scratch."""
    size = int(ids.max()+1)
    for j in cols:
        b = int(sizes[j])-1
        for c in range(b):
            levels = (c,) if mode == 0 or j in forbidden else range(b)
            for u in levels:
                threshold = np.where(ids % 2, u, c)
                children = 2*ids + (x[j] > threshold)
                mass = np.bincount(children, weights=h, minlength=2*size)
                if not np.any((mass[::2] > 1.e-10) & (mass[1::2] > 1.e-10)):
                    continue
                sums = np.bincount(children, weights=g, minlength=2*size)
                score = np.sum(sums*sums/(mass+ridge)) - _penalty(b, c, u, mode)
                yield score, j, c, u, children


def _check_choice(left, right, mode):
    b = len(left)
    left, right = np.array(left, dtype=float), np.array(right, dtype=float)
    a, c = left.copy(), right.copy()
    expected = max(a[i]+c[j]-_penalty(b, i, j, mode) for i in range(b) for j in range(b))
    score, i, j = _choose(left, right, mode)
    np.testing.assert_array_equal(left, a)
    np.testing.assert_array_equal(right, c)
    assert 0 <= i < b and 0 <= j < b
    assert score == pytest.approx(expected, rel=1.e-12, abs=1.e-11)
    assert a[i]+c[j]-_penalty(b, i, j, mode) == pytest.approx(expected, rel=1.e-12, abs=1.e-11)
    if mode == 0 or max(a+c) == expected:
        assert i == j
    return i, j


@pytest.mark.parametrize("mode", [0, 1, 2])
def test_choose_against_all_pairs(mode):
    rng = np.random.default_rng(241)
    for b in (1, 2, 3, 5, 9, 17, 47, 95, 255):
        for scale in (.01, 1., 20.):
            a, c = rng.normal(size=(2, b))*scale - 10.
            _check_choice(a, c, mode)
            _check_choice(c, a, mode)
        _check_choice(np.zeros(b), np.zeros(b), mode)
        # Repeated values generate many ties. Any attaining pair is valid
        # unless a common threshold attains the same optimum.
        a, c = rng.integers(-3, 4, size=(2, b))
        _check_choice(a, c, mode)


def test_ties_prefer_common_threshold_even_if_not_first_maximum():
    assert _check_choice([4., 4., 1.], [1., 4., 4.], 1) == (1, 1)
    # The adjacent shift pays exactly the gain over either common cut.
    fee = log(16.)
    i, j = _check_choice([fee, 0., -8., -8.], [0., fee, -8., -8.], 2)
    assert i == j and i in (0, 1)


def test_penalty_charges_both_distance_and_number_of_available_cuts():
    left, right = [5., 0., 0., 0.], [0., 0., 0., 5.]
    assert _check_choice(left, right, 1) == (0, 3)
    i, j = _check_choice(left, right, 2)
    assert i == j
    assert _check_choice(left, [0., 5., 0., 0.], 2) == (0, 1)
    assert _check_choice([0., 5., 0., 0.], left, 2) == (1, 0)
    # Same adjacent shift in a longer vocabulary now costs more than five.
    i, j = _check_choice(left+[0.]*60, [0., 5.] + [0.]*62, 2)
    assert i == j


@pytest.mark.parametrize("mode", [0, 1, 2])
def test_at_least_one_real_split_with_arbitrary_feasibility_masks(mode):
    rng = np.random.default_rng(241012)
    for b in (1, 2, 5, 9):
        for _ in range(24):
            left, right = rng.integers(-5, 6, size=(2, b)).astype(float)
            ok = rng.random((b, 2)) < .25
            ok[rng.integers(b), rng.integers(2)] = True
            score, i, j = _valid(left, right, ok, mode)
            expected = max(left[p]+right[q]-_penalty(b, p, q, mode)
                           for p, q in product(range(b), repeat=2) if ok[p, 0] or ok[q, 1])
            assert 0 <= i < b and 0 <= j < b and (ok[i, 0] or ok[j, 1])
            assert score == pytest.approx(expected, abs=1.e-11)
            assert left[i]+right[j]-_penalty(b, i, j, mode) == pytest.approx(expected, abs=1.e-11)
            if max((left+right)[ok.any(axis=1)]) == expected:
                assert i == j


def _check_growth(inputs, mode):
    x, sizes, cols, rows, g, h, ridge = inputs
    fields, cuts, other, stats = grow(*inputs, mode)
    d = len(fields)
    assert d == len(cuts) == len(other) and d <= 6
    selected = x[:, rows]
    ids = np.zeros(len(rows), dtype=np.int64)
    diagnostics = np.zeros(6)
    diagnostics[0] = d//2
    for level in range(6):
        forbidden = {fields[level-1]} if level % 2 else set()
        if level == 3 and cuts[1] != other[1]:
            forbidden.add(fields[1])
        kind = mode if level % 2 else 0
        options = list(_options(selected, sizes, cols, ids, g, h, ridge, kind, forbidden))
        if not options:
            assert d == level
            break
        assert d > level
        j, c, u = fields[level], cuts[level], other[level]
        chosen = [z for z in options if z[1:4] == (j, c, u)]
        assert len(chosen) == 1, (level, j, c, u)
        score, *_, ids = chosen[0]
        optimum = max(z[0] for z in options)
        assert score == pytest.approx(optimum, rel=1.e-10, abs=1.e-10), (level, j, c, u)
        if c != u:
            best_static = max(z[0] for z in options if z[2] == z[3])
            diagnostics[1:] += [1, abs(c-u), score-best_static,
                                _penalty(int(sizes[j])-1, c, u, mode), level == 1]
    np.testing.assert_allclose(stats, diagnostics, atol=1.e-9, rtol=1.e-11)
    return fields, cuts, other, stats


@pytest.mark.parametrize("mode", [0, 1, 2])
def test_subsampled_growth_against_every_feasible_threshold(mode):
    rng = np.random.default_rng(241011)
    sizes = np.array([3, 7, 5, 2, 4, 6, 3], dtype=np.int64)
    for i in range(8):
        x = np.array([rng.integers(k, size=249) for k in sizes], dtype=np.uint8)
        cols = rng.permutation(len(sizes))[:5]
        rows = rng.permutation(x.shape[1])[:148]
        # Only the selected rows have derivative entries, in proposal order.
        g = rng.normal(size=len(rows))*(4. if i % 2 else .3)
        h = rng.uniform(.01, .25, len(rows))
        inputs = x, sizes, cols, rows, g, h, .5+i
        fields, cuts, other, _ = _check_growth(inputs, mode)
        if mode == 0:
            f0, t0, _ = original.grow(*inputs, np.full((3, 8), .5), False)
            np.testing.assert_array_equal(fields, f0)
            np.testing.assert_array_equal(cuts, t0)
            np.testing.assert_array_equal(other, t0)
        # Out-of-proposal observations cannot affect the chosen structure.
        copy = x.copy()
        copy[:, np.setdiff1d(np.arange(x.shape[1]), rows)] = 0
        result = grow(copy, *inputs[1:], mode)
        for actual, expected in zip(result[:3], (fields, cuts, other), strict=True):
            np.testing.assert_array_equal(actual, expected)


def _problem(x, g, ridge=.01):
    x = np.ascontiguousarray(x, dtype=np.uint8)
    sizes = x.max(axis=1).astype(np.int64)+1
    return (x, sizes, np.arange(len(x), dtype=np.int64), np.arange(x.shape[1], dtype=np.int64),
            np.array(g, dtype=float), np.ones(x.shape[1]), ridge)


@pytest.mark.parametrize("mode", [1, 2])
def test_shift_on_a_strong_parent_then_reuse_only_as_a_static_cut(mode):
    x = np.array(list(product(range(2), range(7), range(2)))).T.repeat(12, axis=1)
    gate, z, branch = x
    g = (2.*(2*gate-1) + 1.2*(2*(z > np.where(gate, 5, 0))-1)
         + .7*(2*branch-1) + .5*(2*(z > np.where(branch, 4, 2))-1))
    inputs = _problem(x, g)
    fields, cuts, other, _ = _check_growth(inputs, mode)
    assert fields[:4].tolist() == [0, 1, 2, 1]
    assert (cuts[1], other[1]) == (0, 5)
    assert cuts[3] == other[3]
    # The restriction is binding. A second conditional split on z would
    # win outright over every static cut at this depth.
    _, sizes, cols, _, grad, h, ridge = inputs
    ids = 4*gate + 2*(z > np.where(gate, 5, 0)) + branch
    free = list(_options(x, sizes, cols, ids, grad, h, ridge, mode, {2}))
    best = max(free, key=lambda a: a[0])
    assert best[1:4] == (1, 2, 4)
    assert best[0] > max(a[0] for a in free if a[2] == a[3]) + 1.


@pytest.mark.parametrize("mode", [1, 2])
def test_same_field_as_parent_cannot_take_two_different_thresholds(mode):
    x = np.repeat(np.arange(4), 16)
    fields, cuts, other, _ = _check_growth(_problem([x], 2*x-3), mode)
    assert fields.tolist() == [0, 0, 0]
    assert cuts[0] == 1
    np.testing.assert_array_equal(cuts, other)


def test_first_shifted_field_can_shift_again_in_the_last_pair():
    x = np.array(list(product(range(2), range(7), range(2), range(2), range(2)))).T.repeat(4, axis=1)
    gate, z, a, b, parent = x
    g = (2.*(2*gate-1) + 1.2*(2*(z > np.where(gate, 5, 0))-1)
         + .7*(2*a-1) + .5*(2*b-1) + .4*(2*parent-1) + .25*(2*(z > np.where(parent, 4, 2))-1))
    fields, cuts, other, _ = _check_growth(_problem(x, g), 2)
    assert fields.tolist() == [0, 1, 2, 3, 4, 1]
    assert (cuts[1], other[1], cuts[5], other[5]) == (0, 5, 2, 4)


def test_two_empty_splits_cannot_win_but_one_empty_side_is_allowed():
    # The unconstrained choice (0,1) leaves both children unsplit.
    # Either static cut is feasible, but divides just one parent.
    x = np.array([[0, 0, 1, 1], [1, 2, 0, 1]]).repeat(12, axis=1)
    fields, cuts, other, _ = _check_growth(_problem(x, 2*x[0]-1, 2.), 1)
    assert fields[:2].tolist() == [0, 1]
    assert (cuts[1], other[1]) != (0, 1)


@pytest.mark.parametrize("mode", [0, 1, 2])
def test_no_test_or_no_second_test(mode):
    for x, depth in ((np.zeros((2, 12)), 0), (np.arange(12)[None, :] % 2, 1)):
        f, _, _, _ = _check_growth(_problem(x, np.arange(12.)), mode)
        assert len(f) == depth


@pytest.mark.parametrize("depth", range(7))
def test_leaf_addresses_and_full_sums_with_repeated_fields(depth):
    # The controlling bit resets at the beginning of every pair.
    x = np.array(list(product(range(3), range(5), range(4))), dtype=np.uint8).T.copy()
    fields = np.array([0, 1, 2, 0, 1, 2], dtype=np.int64)[:depth]
    cuts = np.array([1, 0, 0, 0, 1, 2], dtype=np.int64)[:depth]
    other = np.array([1, 3, 0, 1, 1, 0], dtype=np.int64)[:depth]
    g = np.linspace(-1., 1., x.shape[1])
    h = np.linspace(.25, .01, x.shape[1])
    ids, sums, mass = accumulate(x, fields, cuts, other, g, h)
    expected = []
    for row in x.T:
        bits = []
        for i, j in enumerate(fields):
            threshold = other[i] if i % 2 and bits[-1] else cuts[i]
            bits.append(int(row[j] > threshold))
        expected.append(sum(b << k for k, b in enumerate(reversed(bits))))
    np.testing.assert_array_equal(ids, expected)
    expected = np.asarray(expected)
    np.testing.assert_allclose(sums, [g[expected == j].sum() for j in range(2**depth)], atol=1.e-14)
    np.testing.assert_allclose(mass, [h[expected == j].sum() for j in range(2**depth)], atol=1.e-14)

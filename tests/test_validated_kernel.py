"""Independent validation of the 066 interaction scoring and sparse replay rule."""

from itertools import combinations

import numpy as np
import pytest
from scipy.special import expit

from boostpaths.decision_kernel import paths_local
from boostpaths.pairboost import PairPath, paths, schedule
from boostpaths.validated_kernel import evidence, paths_validated


def sample(width):
    rng = np.random.default_rng(66031 + width)
    x = rng.standard_normal((96, width))
    if width > 4:
        x[:, 0] = 3.0
        x[:, 3] = 1.0
    y = (rng.random(len(x)) < expit(2.0 * x[:, 1 % width] * x[:, 2 % width])).astype(
        float
    )
    return x, y


def reference(pair, x, y, ref):
    """Use raw feature thresholds, independently of encode and columns()."""
    contributions = {}
    power = {}
    for path in pair:
        for i, (a, b, u, v) in enumerate(path.splits):
            if b < 0:
                continue
            j, k = path.active[a], path.active[b]
            key = tuple(sorted((int(j), int(k))))
            slots = (x[:, j] > path.cuts[a][u]).astype(int) + 2 * (
                x[:, k] > path.cuts[b][v]
            )
            power[key] = power.get(key, 0) + path.trace[i, 6] ** 2
            contributions[key] = contributions.get(key, 0) + path.values[
                i, 1, slots
            ] / len(pair)
    expected = {}
    for key in sorted(power, key=lambda a: (-power[a], a))[:8]:
        if power[key]:
            d = contributions[key]
            expected[key] = ((y - expit(ref)) @ d, d @ d / 4)
    return expected


def check_scores(got, expected):
    assert list(got) == list(expected)
    for key in expected:
        np.testing.assert_allclose(got[key], expected[key], rtol=2e-13, atol=2e-14)


@pytest.mark.parametrize("width", [1, 2, 5, 15, 128])
def test_scores_and_training_only_shortlist(width):
    x, y = sample(width)
    pair = paths_local(x[:64], y[:64], 550)
    if width > 4:
        assert 0 not in pair[0].active and 3 not in pair[0].active
    z = np.linspace(-900, 900, 32)
    expected = reference(pair, x[64:], y[64:], z)
    got = evidence(pair, x[64:], y[64:], z)
    check_scores(got, expected)
    changed = evidence(pair, -x[64:], 1 - y[64:], -z)
    assert list(got) == list(changed)
    if width == 128:
        assert len(got) == 8
    if width == 1:
        assert got == {}


def fake(active, axes, powers, effects):
    splits = np.column_stack((axes, np.zeros((len(axes), 2), dtype=int)))
    values = np.full((len(axes), 2, 4), 123.0)
    values[:, 1, :] = effects
    trace = np.zeros((len(axes), 10))
    trace[:, 6] = powers
    return PairPath(
        np.array(active),
        tuple(np.array([0.0]) for _ in active),
        -500.0,
        splits,
        values,
        trace,
    )


def test_order_ties_cancellation_and_different_active_sets():
    a = fake(
        [1, 3, 5],
        [(0, 1), (2, 0), (1, 2), (0, 1), (1, -1)],
        [3, 5, 0, 4, 999],
        [[1, 2, 3, 4], [2, 4, 6, 8], [90] * 4, [-1, -2, -3, -4], [9] * 4],
    )
    b = fake([0, 5], [(0, 1)], [1], [[-1, 2, 4, 0]])
    x = np.array([[0, 0, 1, 1, 2, 1], [1, 1, 0, 0, 2, -1.0]])
    y = np.array([0, 1])
    z = np.zeros(2)
    got = evidence([a, b], x, y, z)
    # First key has energy 3²+4², tied with 5². Its two trees cancel.
    assert list(got) == [(1, 3), (1, 5), (0, 5)]
    assert got[(1, 3)] == (0.0, 0.0)
    # Pair (1,5) appears on one path only, with the opposite split order.
    np.testing.assert_allclose(got[(1, 5)], [0.5, 3.25])
    check_scores(got, reference([a, b], x, y, z))


def test_top_eight_combines_paths_before_selection():
    active = range(7)
    axes = list(combinations(active, 2))
    first = fake(active, axes[::-1], [1] * len(axes), np.ones((len(axes), 4)))
    second = fake(active, [axes[-1]], [1], [[1] * 4])
    result = evidence([first, second], np.ones((3, 7)), np.ones(3), np.zeros(3))
    assert list(result) == [axes[-1], *axes[:7]]
    assert result[axes[-1]] == (1.5, 0.75)
    assert result[axes[0]] == (0.75, 0.1875)


def identical(actual, expected):
    assert len(actual) == len(expected)
    for a, b in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(a.active, b.active)
        np.testing.assert_array_equal(a.splits, b.splits)
        np.testing.assert_array_equal(a.values, b.values)
        np.testing.assert_array_equal(a.trace[:, :7], b.trace[:, :7])


@pytest.mark.parametrize("width", [1, 2, 4, 13, 64])
@pytest.mark.parametrize("full", [False, True])
def test_exact_limits(width, full):
    x, y = sample(width)
    approved = set(combinations(range(width), 2)) if full else set()
    got = paths_validated(x, y, 622, approved)
    expected = paths(x, y, 622, "coverage" if full else "fresh", members=2)
    identical(got, expected)
    for path in got:
        assert path.trace[0, 8] == path.trace[0, 9] == 0
        if not full:
            assert not path.trace[:, 7:].any()
        if width == 2:
            assert not path.trace[:, 9].any()


def test_dynamic_mask_uses_original_columns_and_resets_after_switches():
    x, y = sample(13)
    accepted = {(1, 2), (1, 4), (0, 3)}
    got = paths_validated(x, y, 34, {(b, a) for a, b in accepted})
    fixed = np.zeros((2, 128), dtype=bool)
    executed = np.zeros_like(fixed)
    for m, f in enumerate(got):
        edges, _ = schedule(len(f.active), 128, [34, 63071, m])
        assert 0 not in f.active and 3 not in f.active
        for t, (a, b, _, _) in enumerate(f.splits):
            approved = b >= 0 and (f.active[a], f.active[b]) in accepted
            assert f.trace[t, 7] == approved
            if t < 127 and approved:
                fixed[m, t + 1] = True
                executed[m, t + 1] = not np.any((edges[t + 1] == [a, b]).all(axis=1))
        np.testing.assert_array_equal(f.trace[:, 8], fixed[m])
        np.testing.assert_array_equal(f.trace[:, 9], executed[m])
    assert np.any(executed) and np.any(fixed & ~executed)
    assert np.any(fixed[:, :-1] & ~fixed[:, 1:])
    identical(got, paths_local(x, y, 34, fixed=fixed))


@pytest.mark.parametrize("bad", [{(-1, 0)}, {(1, 1)}, {(0, 5)}])
def test_invalid_original_indices(bad):
    x, y = sample(5)
    with pytest.raises(ValueError):
        paths_validated(x, y, 5, bad)

import numpy as np
import pytest

from boostpaths.worlds import WORLDS, generate, scenario


@pytest.mark.parametrize("world", WORLDS)
def test_generation_is_repeatable_without_global_rng(world):
    a = generate(world, 512, 81)
    b = generate(world, 512, 82)
    repeated = generate(world, 512, 81)
    assert a.X.shape == (512, 10)
    assert a.y.shape == a.p.shape == (512,)
    assert np.isfinite(a.X).all()
    assert ((0 < a.p) & (a.p < 1)).all()
    assert set(a.y) == {0, 1}
    for key in vars(a):
        np.testing.assert_array_equal(getattr(a, key), getattr(repeated, key))
    assert not np.array_equal(a.X, b.X)
    assert not np.array_equal(a.y, b.y)
    if world != "credit":
        assert a.amount is a.revenue is a.debt is None


@pytest.mark.parametrize("world, segment", [(w, "standard") for w in WORLDS] + [("credit", "high")])
def test_labels_consistent_with_probability_across_risk_groups(world, segment):
    data = generate(world, 20000, 7519, segment=segment)
    assert 0.1 < np.mean(data.p) < 0.31
    for group in np.array_split(np.argsort(data.p), 5):
        p = data.p[group]
        assert abs(sum(data.y[group] - p)) < 5 * np.sqrt((p * (1 - p)).sum())


def test_credit_segments_are_nested_and_extreme_ranges_overlap_in_ratio_space():
    base = generate("credit", 3000, 197)
    nine = generate("credit", 3000, 197, n_high=9)
    more = generate("credit", 3000, 197, n_high=20)
    high = generate("credit", 3000, 197, segment="high")
    assert (base.amount < 12.5).any()
    assert np.all((base.amount > 1) & (base.amount <= 25))
    assert np.all((high.amount > 25) & (high.amount <= 50))
    assert high.X[:, 0].min() < base.X[:, 0].max()
    selected = nine.amount > 25
    assert selected.sum() == 9
    assert (more.amount > 25).sum() == 20
    np.testing.assert_array_equal(nine.X[selected], more.X[selected])
    np.testing.assert_array_equal(nine.X[~selected], base.X[~selected])
    np.testing.assert_array_equal(nine.y[~selected], base.y[~selected])
    np.testing.assert_array_equal(high.X, generate("credit", 3000, 197, n_high=3000).X)
    assert np.all(high.y >= base.y)


def test_credit_scenarios_recompute_ratios_and_probability_without_mutation():
    data = generate("credit", 120, 194)
    original = data.X.copy()
    left = scenario(data, 25)
    right = scenario(data, 50)
    for s, amount in ((left, 25), (right, 50)):
        assert s.y is None
        np.testing.assert_array_equal(s.amount, np.full(len(data.X), amount))
        np.testing.assert_allclose(s.X[:, 0], amount / data.revenue)
        np.testing.assert_allclose(s.X[:, 1], (data.debt + amount) / data.revenue)
        np.testing.assert_array_equal(s.X[:, 2:], original[:, 2:])
    np.testing.assert_array_equal(original, data.X)
    assert np.all(left.p < right.p)
    delta = np.log(right.p / (1 - right.p)) - np.log(left.p / (1 - left.p))
    expected = 25 * (2.55 + 4 * np.maximum(0.1 - data.X[:, 3], 0)) / data.revenue
    np.testing.assert_allclose(delta, expected)


@pytest.mark.parametrize("args,kwargs", [
    (("other", 2, 0), {}),
    (("credit", 0, 1), {}),
    (("credit", 3, 0), {"n_high": 4}),
    (("credit", 3, 0), {"segment": "high", "n_high": 1}),
    (("credit", 3, 0), {"segment": "unknown"}),
    (("linear", 3, 0), {"segment": "high"}),
    (("interaction", 3, 0), {"n_high": 2}),
    (("linear", 2, -1), {}),
])
def test_invalid_world_settings(args, kwargs):
    with pytest.raises(ValueError):
        generate(*args, **kwargs)


def test_invalid_scenarios():
    with pytest.raises(ValueError):
        scenario(generate("linear", 40, 4), 25)
    data = generate("credit", 40, 4)
    for amount in (float("nan"), 0, -20, 51, True, [25]):
        with pytest.raises(ValueError):
            scenario(data, amount)

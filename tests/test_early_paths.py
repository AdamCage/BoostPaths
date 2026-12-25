"""Toy checks for the local order diagnostic in 045."""
from itertools import permutations

import numpy as np
import pytest

lgb = pytest.importorskip("lightgbm")
from boostpaths import early_paths as ep


@pytest.fixture(scope="module")
def toy():
    rng = np.random.default_rng(42)
    X = rng.normal(size=(192, 4))
    y = (X[:, 0] + X[:, 1] + .6 * rng.normal(size=len(X)) > .7).astype(int)
    params = dict(objective="binary", num_threads=1, force_col_wise=True, verbosity=-1,
                  num_leaves=6, min_data_in_leaf=5, learning_rate=.25, seed=2)
    model = lgb.train(params, lgb.Dataset(X[:160], y[:160]), num_boost_round=13)
    return model, X[:160], X[160:]


def test_selected_prefix_against_native_predictions_and_training_counts(toy):
    model, train, X = toy
    t = 10
    base, order, shuffled = ep.describe(model, X, t, 19)
    assert base.shape == (len(X), len(set(ep.BASE_NAMES)))
    assert order.shape == (len(X), 1)
    assert shuffled.shape == (len(X), 8)
    columns = dict(zip(ep.BASE_NAMES, base.T, strict=True))
    leaves = model.predict(train, pred_leaf=True, num_iteration=t, num_threads=1)
    ids = model.predict(X, pred_leaf=True, num_iteration=t, num_threads=1)
    counts = np.column_stack([np.bincount(leaves[:, j])[ids[:, j]] for j in range(1, t)])
    np.testing.assert_array_equal(columns["first_single"], 0)
    np.testing.assert_array_equal(columns["first_leaves"], len(np.unique(leaves[:, 0])))
    np.testing.assert_array_equal(columns["trees"], t)
    np.testing.assert_array_equal(columns["leaf_min"], counts.min(axis=1))
    np.testing.assert_array_equal(columns["leaf_mean"], counts.mean(axis=1))
    np.testing.assert_allclose(columns["leaf_inv"], (1 / (1 + counts)).mean(axis=1))
    np.testing.assert_array_equal(columns["leaf_missing"], 0)

    v = np.column_stack([model.predict(X, raw_score=True, start_iteration=j,
                                       num_iteration=1, num_threads=1) for j in range(1, t)])
    total = v.sum(axis=1)
    length = np.abs(v).sum(axis=1)
    energy = np.square(v).sum(axis=1)
    expected = 2 * (energy - total**2 / (t - 1))
    assert np.all(expected > 1e-12)
    np.testing.assert_allclose(columns["net"], total)
    np.testing.assert_allclose(columns["length"], length)
    np.testing.assert_allclose(columns["energy"], energy)
    np.testing.assert_allclose(columns["A"], length - np.abs(total), atol=1e-14)
    np.testing.assert_allclose(columns["relative"], 1 - np.abs(total) / length, atol=1e-14)
    np.testing.assert_allclose(columns["positive"], (v > 0).mean(axis=1))
    np.testing.assert_allclose(columns["max_abs"], np.abs(v).max(axis=1))
    np.testing.assert_allclose(columns["Cpi"], expected)
    np.testing.assert_array_equal(columns["Cpi_zero"], 0)

    def ratio(steps):
        return np.square(np.diff(steps, axis=1)).sum(axis=1) / expected - 1

    np.testing.assert_allclose(order[:, 0], ratio(v), atol=1e-13)
    # Nine tail trees split into four early and five late trees.
    rng = np.random.default_rng(19)
    for draw in shuffled.T:
        perm = np.r_[rng.permutation(np.arange(4)), rng.permutation(np.arange(4, 9))]
        np.testing.assert_allclose(draw, ratio(v[:, perm]), atol=1e-13)


def test_batch_row_order_and_seed_independence(toy):
    model, _, X = toy
    full = ep.describe(model, X, 13, 17)
    perm = np.random.default_rng(18).permutation(len(X))
    parts = [ep.describe(model, Xi, 13, 17) for Xi in np.split(X[perm], [1, 7])]
    other = ep.describe(model, X, 13, 18)
    for j in range(3):
        np.testing.assert_array_equal(full[j][perm], np.vstack([part[j] for part in parts]))
    for j in (0, 1):
        np.testing.assert_array_equal(full[j], other[j])
    assert not np.allclose(full[2], other[2])


def test_exact_permutation_expectation_and_unordered_controls():
    v = np.array([[1., 1., -2., 0.], [1.1, 2.2, 3.3, 4.4]])
    controls, order, _ = ep._shape(v, seed=11)
    cpi = controls[-2]
    curvatures = []
    for perm in permutations(range(v.shape[1])):
        permuted = v[:, perm]
        curvatures.append(np.square(np.diff(permuted, axis=1)).sum(axis=1))
        np.testing.assert_array_equal(ep._shape(permuted, seed=11)[0], controls)
    np.testing.assert_allclose(cpi, np.mean(curvatures, axis=0))
    np.testing.assert_allclose(cpi, [12., 12.1])
    np.testing.assert_allclose(order[:, 0], curvatures[0] / cpi - 1.)


@pytest.mark.parametrize("trees", [1, 2])
def test_short_selected_prefix(toy, trees):
    model, _, X = toy
    base, order, shuffled = ep.describe(model, X, trees, 19)
    cols = dict(zip(ep.BASE_NAMES, base.T, strict=True))
    assert np.isfinite(base).all()
    np.testing.assert_array_equal(cols["trees"], trees)
    np.testing.assert_array_equal(cols["Cpi"], 0)
    np.testing.assert_array_equal(cols["Cpi_zero"], 1)
    np.testing.assert_array_equal(order, 0)
    np.testing.assert_array_equal(shuffled, 0)
    if trees == 1:
        np.testing.assert_array_equal(base[:, 3:-1], 0)
    else:
        assert np.any(cols["energy"] > 0)


def test_zero_and_near_zero_denominators():
    v = np.array([[0.] * 4, [2.] * 4, [0., 0., 1e-7, 0.], [0., 0., 1e-6, 0.]])
    controls, order, shuffled = ep._shape(v, seed=3)
    np.testing.assert_array_equal(controls[-1], [1, 1, 1, 0])
    np.testing.assert_array_equal(order[:3], 0)
    np.testing.assert_array_equal(shuffled[:3], 0)
    assert order[3, 0] == pytest.approx(1/3)
    assert np.isfinite(controls).all()


def test_stopped_model_and_missing_legacy_counts():
    X = np.ones((24, 2))
    params = dict(objective="binary", num_threads=1, verbosity=-1)
    model = lgb.train(params, lgb.Dataset(X, np.arange(24) < 6), num_boost_round=10)
    base, order, shuffled = ep.describe(model, X[:1], 10, 4)
    np.testing.assert_array_equal(base[0, :3], [1, 1, 1])
    np.testing.assert_array_equal(order, 0)
    np.testing.assert_array_equal(shuffled, 0)
    tree = dict(num_leaves=1, tree_structure=dict(leaf_value=1.))
    values, counts = ep._leaves(tree)
    np.testing.assert_array_equal(values, [1.])
    np.testing.assert_array_equal(counts, [0])
    support = ep._support(np.array([[0, 3, 5], [0, 0, 0]]))
    np.testing.assert_allclose(np.column_stack(support), [[3, 4, 5/24, 1/3], [0, 0, 0, 1]])


def test_mismatched_raw_score_fails_closed(toy, monkeypatch):
    model, _, X = toy
    predict = model.predict

    def shifted(*args, **kwargs):
        raw = predict(*args, **kwargs)
        return raw + 1 if kwargs.get("raw_score") else raw

    monkeypatch.setattr(model, "predict", shifted)
    with pytest.raises(ValueError, match="raw score"):
        ep.describe(model, X, 5, 0)

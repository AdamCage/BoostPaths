import numpy as np
import pytest

from boostpaths import engines
from boostpaths.features import build_features


@pytest.fixture(scope="module", params=engines.ALGORITHMS)
def example(request):
    name = request.param
    pytest.importorskip(name)
    rng = np.random.default_rng(108)
    x = rng.normal(size=(192, 7))
    # A skewed label distribution distinguishes zero and prior-based initial logits.
    y = (x[:, 0] + .7 * x[:, 1] + x[:, 2] * x[:, 3] > 1.1).astype(int)
    q = rng.normal(size=(29, 7))
    m = engines.fit(name, x, y, 42, iterations=12)
    return name, m, x, y, q


def test_native_prefixes_and_terminal_margin(example):
    name, model, _, _, q = example
    path = engines.prediction_path(name, model, q)
    assert path.bias == 0
    assert path.raw.shape == path.leaf.shape == path.increments.shape == (len(q), 12)
    assert np.issubdtype(path.leaf.dtype, np.integer)
    if name == "catboost":
        native = np.array(list(model.staged_predict(
            q, prediction_type="RawFormulaVal", thread_count=1
        ))).T
    elif name == "xgboost":
        native = np.column_stack([model.inplace_predict(
            q, iteration_range=(0, t), predict_type="margin"
        ) for t in range(1, 13)])
    else:
        native = np.column_stack([model.predict(
            q, raw_score=True, num_iteration=t, num_threads=1
        ) for t in range(1, 13)])
    tol = 1e-6 if name == "xgboost" else 1e-12
    np.testing.assert_allclose(path.raw, native, atol=tol, rtol=0)
    np.testing.assert_allclose(path.increments.cumsum(axis=1), native, atol=tol, rtol=0)
    np.testing.assert_allclose(engines.margin(name, model, q), native[:, -1], atol=tol, rtol=0)


def test_shap_and_common_block_shapes(example):
    name, model, x, _, q = example
    blocks = engines.blocks(name, model, x, q, seed=43)
    widths = dict(score=4, tail=4, bag=8, order=14, shuffle=14, leaves=7, distance=2, shap=5)
    assert {k: a.shape for k, a in blocks.items()} == {k: (len(q), d) for k, d in widths.items()}
    assert all(np.isfinite(a).all() for a in blocks.values())
    shap = engines._shap(name, model, q)
    assert shap.shape == (len(q), q.shape[1] + 1)
    np.testing.assert_allclose(shap.sum(axis=1), blocks["score"][:, 0],
                               atol=1e-6 if name == "xgboost" else 1e-12, rtol=0)
    np.testing.assert_allclose(blocks["shap"][:, 0], np.abs(shap[:, :-1]).sum(axis=1))
    if name == "catboost":
        for key, values in build_features(model, x, q, seed=43).items():
            np.testing.assert_array_equal(values, blocks[key])


def test_leaf_support_uses_per_tree_ids(example):
    name, model, x, _, q = example
    train = engines._leaf(name, model, x)
    query = engines._leaf(name, model, q)
    matched = train[None, :, :] == query[:, None, :]
    support = matched.sum(axis=1)
    blocks = engines.blocks(name, model, x, q, seed=9)
    np.testing.assert_allclose(blocks["leaves"][:, 2], np.median(support, axis=1))
    np.testing.assert_allclose(blocks["leaves"][:, 5], matched.mean(axis=2).max(axis=1))


def test_random_seed_changes_only_fit_randomness(example):
    name, model, x, y, q = example
    actual = engines.margin(name, model, q)
    same = engines.fit(name, x, y, 42, iterations=12)
    other = engines.fit(name, x, y, 43, iterations=12)
    np.testing.assert_array_equal(actual, engines.margin(name, same, q))
    assert not np.allclose(actual, engines.margin(name, other, q))


def test_single_tree_and_single_row(example):
    name, _, x, y, q = example
    model = engines.fit(name, x, y, 2**32-1, iterations=1)
    assert engines.margin(name, model, q[:1]).shape == (1,)
    assert engines.prediction_path(name, model, q[:1]).raw.shape == (1, 1)
    assert engines.blocks(name, model, x, q[:1], seed=2)["shap"].shape == (1, 5)

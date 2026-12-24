import numpy as np
import pytest
from catboost import CatBoostClassifier, Pool

from boostpaths.features import _bag, _distance, _leaves, _ordered, build_features
from boostpaths.paths import extract_path


@pytest.fixture(scope="module")
def binary():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(640, 5))
    y = (x[:, 0] + x[:, 1] + .6 * x[:, 2] > 0).astype(int)
    model = CatBoostClassifier(
        iterations=25, depth=4, thread_count=1, allow_writing_files=False,
        random_seed=42, verbose=False,
    ).fit(x[:600], y[:600])
    model.set_scale_and_bias(1.7, -.35)
    return model, x[:600], x[600:]


def test_prefixes_match_native_with_scale_and_bias(binary):
    model, _, query = binary
    pool = Pool(query, thread_count=1)
    path = extract_path(model, pool)
    native = np.array(list(model.staged_predict(
        pool, prediction_type="RawFormulaVal", thread_count=1
    ))).T
    assert path.bias == -.35
    assert path.leaf.shape == native.shape == path.increments.shape
    np.testing.assert_array_equal(path.leaf, model.calc_leaf_indexes(pool, thread_count=1))
    np.testing.assert_allclose(path.raw, native, atol=1e-12)
    np.testing.assert_allclose(path.bias + path.increments.cumsum(axis=1), native, atol=1e-12)


def test_reject_unsupported_baseline_and_multiclass(binary):
    model, train, query = binary
    with pytest.raises(ValueError, match="baseline"):
        extract_path(model, Pool(query, baseline=np.ones(len(query)), thread_count=1))
    multi = CatBoostClassifier(
        iterations=3, thread_count=1, verbose=False, allow_writing_files=False
    ).fit(train, np.arange(len(train)) % 3)
    with pytest.raises(ValueError, match="binary"):
        extract_path(multi, query)
    with pytest.raises(ValueError, match="finite"):
        build_features(model, train, np.full_like(query, np.nan), seed=1)


def test_permutation_preserves_margins_and_bag_changes_shape(binary):
    model, train, query = binary
    path = extract_path(model, query)
    v = path.increments
    perm = np.random.default_rng(43).permutation(v.shape[1])
    shuffled = v[:, perm]
    np.testing.assert_allclose(shuffled.sum(axis=1) + path.bias, path.raw[:, -1], atol=1e-12)
    np.testing.assert_array_equal(_bag(v), _bag(shuffled))
    blocks = build_features(model, train, query, seed=43)
    assert set(blocks) == {"score", "tail", "order", "shuffle", "leaves", "distance", "bag"}
    for arr in blocks.values():
        assert arr.ndim == 2 and arr.shape[0] == len(query)
        assert np.isfinite(arr).all()
    np.testing.assert_allclose(blocks["score"][:, 0], path.raw[:, -1])
    np.testing.assert_allclose(blocks["score"][:, 2], model.predict_proba(query, thread_count=1)[:, 1])
    np.testing.assert_array_equal(blocks["tail"], blocks["order"][:, :4])
    _, expected = _ordered(shuffled, path.bias, path.raw[:, -1])
    np.testing.assert_allclose(blocks["shuffle"], expected)
    assert not np.allclose(blocks["order"], blocks["shuffle"])
    other_seed = build_features(model, train, query, seed=44)
    for key in blocks.keys() - {"shuffle"}:
        np.testing.assert_array_equal(blocks[key], other_seed[key])
    assert not np.allclose(blocks["shuffle"], other_seed["shuffle"])


def test_diagnostics_do_not_use_other_query_rows(binary):
    model, train, query = binary
    single = build_features(model, train, query[:1], seed=7)
    batch = build_features(model, train, query, seed=7)
    for name in batch:
        np.testing.assert_allclose(batch[name][:1], single[name], atol=1e-12)


def test_support_uses_per_tree_train_counts_and_hamming_distance():
    train = np.array([[0, 0], [1, 0], [1, 2]])
    query = np.array([[1, 0], [0, 3]])
    counts = np.array([2, 4], dtype=np.uint32)
    result = _leaves(train, query, counts)
    np.testing.assert_allclose(result[0], [2, 2, 2, 1/3, 0, 1, 2/3])
    np.testing.assert_allclose(result[1], [0, .1, .5, .75, .5, .5, 1/6])
    np.testing.assert_allclose(_leaves(train[:, ::-1], query[:, ::-1], counts[::-1]), result)


def test_train_standardization_and_constant_columns():
    train = np.array([[0., 1.], [2., 1.]])
    query = np.array([[2., 1.], [1., 1.]])
    np.testing.assert_allclose(_distance(train, query), [[0, 1], [1, 1]])


def test_zero_increments_and_short_paths():
    values = np.array([[0.], [2.]])
    tail, order = _ordered(values, 0., values[:, 0])
    assert np.isfinite(order).all()
    np.testing.assert_allclose(tail[:, 0], 0)
    np.testing.assert_allclose(_bag(values)[0, -2:], 0)
    np.testing.assert_allclose(_bag(np.array([[.8, -.7, .6, -.5]]))[0, 1], 2.4)

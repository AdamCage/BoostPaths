"""Check the synthetic laws without fitting or scoring predictors."""

from itertools import product

import numpy as np
import pytest

from research.geometry110 import panel as p


_ARITY = dict(noise=0, axis=1, oblique=2, circle=2, ring=2, hyperbola=2, xor2=2, xor4=4,
              nested_xor=4, branches=5, mixture=5)


def test_registry_and_invalid_task():
    assert p.tasks() == list(_ARITY)
    assert p.SEEDS == (110011, 110012, 110013, 110014)
    with pytest.raises(ValueError, match="Unknown synthetic"):
        p.load_split("other", p.SEEDS[0])


@pytest.mark.parametrize("task", _ARITY)
def test_splits_and_column_order(task):
    observed = set()
    for seed in p.SEEDS:
        cols = p.active_columns(task, seed)
        assert len(cols) == len(set(cols)) == _ARITY[task]
        assert set(cols) <= set(range(12))
        observed.add(cols)
        arrays = p.load_split(task, seed)
        for value, repeat in zip(arrays, p.load_split(task, seed), strict=True):
            np.testing.assert_array_equal(value, repeat)
        x, y, test, yt, prob = arrays
        assert x.shape == (3072, 12) and test.shape == (8192, 12)
        assert y.shape == (3072,) and yt.shape == prob.shape == (8192,)
        assert x.dtype == test.dtype == prob.dtype == np.float64
        assert y.dtype == yt.dtype == np.int8
        assert np.all(np.abs(x) <= 1) and np.all(np.abs(test) <= 1)
        assert not np.isin(x[:, 0], test[:, 0]).any()
        assert set(y) == set(yt) == {0, 1}
        assert abs(y.mean() - .5) < .05 and abs(yt.mean() - .5) < .05
        np.testing.assert_array_equal(prob, p._probability(task, test[:, cols]))
        if task == "noise":
            assert np.all(prob == .5)
        elif task == "mixture":
            assert np.all((prob > .1) & (prob < .9))
        else:
            assert set(prob) == {.1, .9}
            assert .08 < np.mean((prob > .5) != yt) < .12
    if _ARITY[task]:
        assert len(observed) > 1
        assert any(max(cols) >= _ARITY[task] for cols in observed)


def test_tasks_use_distinct_streams():
    starts = set()
    for task, seed in product(p.tasks(), p.SEEDS):
        x, _, test, _, _ = p.load_split(task, seed)
        starts.update((x[0].tobytes(), test[0].tobytes()))
    assert len(starts) == 2*len(p.tasks())*len(p.SEEDS)


@pytest.mark.parametrize("task, points, labels", [
    ("axis", [[-.2], [0.], [.2]], [0, 0, 1]),
    ("oblique", [[-.5, .8], [.5, -.8], [.7, -.8]], [1, 0, 1]),
    ("circle", [[0, 0], [.7, 0], [.7, .7]], [1, 1, 0]),
    ("ring", [[0, 0], [.5, 0], [.9, 0], [.8, .8]], [0, 1, 1, 0]),
    ("hyperbola", [[.3, .5], [.4, .5], [.4, -.5], [-.4, -.5]], [0, 1, 1, 1]),
    ("nested_xor", [[1, -1, .6, -.9], [-1, 1, .4, .9],
                    [-1, -1, .9, -.6], [1, 1, -.9, -.4]], [1, 0, 0, 1]),
    ("branches", [[1, 0, 0, -1, -1], [1, .5, .5, 0, 0],
                  [-1, 1, 1, -.2, -.3], [-1, 0, 0, -.2, -.4]], [1, 0, 1, 0]),
])
def test_signal_examples(task, points, labels):
    prob = p._probability(task, np.asarray(points, dtype=float))
    np.testing.assert_array_equal(prob, np.where(labels, .9, .1))


@pytest.mark.parametrize("k", [2, 4])
def test_xor_truth_table_and_omitted_coordinates(k):
    points = np.array(list(product([-.5, .5], repeat=k)))
    prob = p._probability(f"xor{k}", points)
    np.testing.assert_array_equal(prob > .5, (points > 0).sum(axis=1) % 2)
    for j in range(k):
        # Each fixed pattern of k-1 signs admits exactly two complementary signals.
        flipped = points.copy()
        flipped[:, j] *= -1
        np.testing.assert_allclose(prob + p._probability(f"xor{k}", flipped), 1)


def test_product_threshold_and_smooth_symmetry():
    t = p._PRODUCT_MEDIAN
    assert 0 < t < 1 and abs(t*(1 - np.log(t)) - .5) < 1e-14
    z = np.random.default_rng(42).uniform(-1, 1, size=(100, 5))
    opposite = z * [-1, -1, -1, 1, -1]
    np.testing.assert_allclose(p._probability("mixture", z)
                               + p._probability("mixture", opposite), 1)

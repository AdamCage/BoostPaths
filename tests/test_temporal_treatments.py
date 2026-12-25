import numpy as np
import pytest

pytest.importorskip("lightgbm")
pytest.importorskip("numba")
from boostpaths import temporal_treatments as t


@pytest.mark.parametrize("method", ("standard","history","zero"))
def test_validation_only_selection_and_reconstructed_logits(method):
    train = t.c.draw("consumer",400,131)
    val = t.c.draw("consumer",217,199)
    model, length, grid = t.tune(train,val,method,11)
    assert len(grid) == 30
    best, = [r for r in grid if r["selected"]]
    assert best is min(grid,key=lambda r:r["loss"])
    assert best["trees"] == length
    path, _ = t.c.trace(model,val.X,length)
    np.testing.assert_allclose(t.lgb.loss(val.y,path.sum(axis=1)),best["loss"],atol=1e-12)


def test_one_is_original_and_expected_is_deterministic():
    train = t.c.draw("business",401,704)
    a = t.split_model(train,"one",41)
    b = t.split_model(train,"shuffle",41)
    np.testing.assert_array_equal(a.margin(train.X),b.margin(train.X))
    x, y = [t.split_model(train,"expected",seed) for seed in (41,42)]
    np.testing.assert_array_equal(x.margin(train.X),y.margin(train.X))

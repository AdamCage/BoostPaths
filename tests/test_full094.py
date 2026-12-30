"""The sixth path is the original booster until the sample cap is active."""
import numpy as np
import pytest
from scipy.special import expit

from research.full094 import run


@pytest.mark.parametrize("size", [360, 17000])
def test_sixth_path_control(size):
    rng = np.random.default_rng(42)
    x = rng.normal(size=(size, 9))
    y = (x[:, 0]-x[:, 2]+x[:, 4]*x[:, 6] > rng.normal(size=size)).astype(int)
    v = rng.normal(size=(50, 9))
    target = np.arange(50)%2
    reference = run.large.wider.compact_paths(91)[-1].set_params(n_estimators=5)
    reference.fit(x, y, eval_set=(v, target))
    versions = run.VARIANTS if size < 16384 else ("base",)
    for name in versions:
        curve, raw = run.tree_path(x, y, v, 91, name, 5, target)
        np.testing.assert_array_equal(curve, reference.validation_loss_)
        fitted = run.large.wider.compact_paths(91)[-1].set_params(n_estimators=5).fit(x, y)
        np.testing.assert_array_equal(raw, fitted.decision_function(v))


def test_full_leaf_uses_every_row_with_the_original_leaf_penalty():
    rng = np.random.default_rng(5)
    x = rng.normal(size=(17777, 3))
    y = (x[:, 0] > rng.normal(size=len(x))).astype(int)
    baseline = run.large.wider.compact_paths(94)[-1].set_params(n_estimators=1).fit(x, y)
    tree = baseline.steps_[0].tree
    ids = (x[:, tree.columns] > tree.cuts) @ (1 << np.arange(len(tree.cuts)))
    prob = expit(baseline.intercept_)
    m = 16384
    values = np.bincount(ids, weights=y-prob) / (
        np.bincount(ids)*prob*(1-prob) + 3*m/int(.7*m))
    _, result = run.tree_path(x, y, x[:300], 94, "full", 1)
    np.testing.assert_allclose(result, baseline.intercept_+.12*np.clip(values[ids[:300]], -4, 4),
                               rtol=0., atol=1e-12)

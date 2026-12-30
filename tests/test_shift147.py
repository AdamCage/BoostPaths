import numpy as np
import pytest
from sklearn.base import clone

from boostpaths.adaptive_kernel import _check
from boostpaths.adaptive_split import AdaptiveSplitBoost
from boostpaths.split_transfer import TransferSplitBoost, offset_gain
from research.shift147.run import ARMS, design, estimator


@pytest.mark.parametrize("seed", [1, 21, 33, 47, 105])
def test_offset_difference_against_independent_direct_scores(seed):
    rng = np.random.default_rng(seed)
    n = 67
    x = rng.integers(2, size=(1, n), dtype=np.uint8)
    ids = rng.integers(5, size=n, dtype=np.int32)
    a, b = np.arange(30), np.arange(30, n)
    g, h = rng.normal(size=n), rng.uniform(.01, .5, n)
    x[0, a[ids[a] == 2]] = 0
    x[0, b[ids[b] == 3]] = 1
    centered = _check(x, ids, 5, 0, 0, a, b, g, h, 2., True, .65)[0]
    offset = offset_gain(x, ids, 5, 0, 0, a, b, g, h, 2.)
    fixed = 0.
    for j in range(5):
        ta, tb = a[ids[a] == j], b[ids[b] == j]
        if len(ta) and len(tb):
            pi = np.average(x[0, ta], weights=h[ta])
            u = x[0, ta]-pi
            c = np.clip(g[ta] @ u/(2+h[ta] @ (u**2)), -8., 8.)
            f = c*(x[0, tb]-pi)
            fixed += g[tb] @ f-.5*h[tb] @ (f**2)
    assert centered+offset == pytest.approx(fixed, abs=1e-12)


def test_current_rule_reproduces_127_even_after_early_stopping():
    x = np.random.default_rng(42).standard_normal((314, 6))
    y = (x[:, 0]*x[:, 1]+.5*x[:, 4] > .1).astype(int)
    opts = dict(n_estimators=25, depth=4, random_state=21)
    a = AdaptiveSplitBoost(mode="single", replay=False, **opts)
    b = TransferSplitBoost(**opts)
    for m in (a, b):
        m.fit(x, y, validation_indices=np.arange(75))
    np.testing.assert_array_equal(a.decision_function(x), b.decision_function(x))
    np.testing.assert_array_equal(a.validation_loss_, b.validation_loss_)
    for p, q in zip(a.estimators_, b.estimators_, strict=True):
        np.testing.assert_array_equal(p.scores, q.scores)


def test_common_pilot_and_identical_cell_probabilities():
    x, y, test, w, p = design(.5, -.2, 1)
    np.testing.assert_allclose(p, .5+.08*test[:, 0]+.2*test[:, 1]*test[:, 2]-.2*1024/1424)
    np.testing.assert_allclose(w, np.full(8, .125))
    a, b = [estimator(m, 1).set_params(n_estimators=1).fit(x, y) for m in ("profile", "fixed")]
    np.testing.assert_allclose(a.decision_function(test), b.decision_function(test), atol=1e-14)
    np.testing.assert_allclose(a.estimators_[0].scores, b.estimators_[0].scores, atol=1e-12)


def test_invalid_specification():
    x, y, *_ = design(.125, .2, 2)
    for opts in (dict(selection="bad"), dict(mode="adaptive"), dict(pilot_size=2),
                 dict(stop=1), dict(pilot_size=len(x)-2)):
        with pytest.raises(ValueError):
            TransferSplitBoost(**opts).fit(x, y)
    with pytest.raises(ValueError):
        estimator("fixed", 1).fit(x, y, validation_indices=[0, 1])


@pytest.mark.parametrize("arm", ARMS)
def test_all_modes_explain(arm):
    x, y, test, *_ = design(.875, -.2, 11)
    model = clone(estimator(arm, 1)).fit(x, y)
    intercept, phi = model.explain(test, groups=np.array([0, 1, 1]))
    np.testing.assert_allclose(intercept+phi.sum(1), model.decision_function(test), atol=1e-12)
    if arm == "stop":
        assert all((t.scores[:, 2] > 0).all() for t in model.estimators_)
    if arm == "axis":
        assert all((t.kind == 1).all() for t in model.estimators_)

"""Independently check the perturbation design and full histogram paths."""
import numpy as np
import pytest
from sklearn.base import clone

pytest.importorskip("numba")
from boostpaths.anchored_fork import AnchoredForkBoost
from boostpaths.compiled_fork import CompiledFork
from boostpaths.ladder_fork import LadderForkBoost


@pytest.mark.parametrize("p", [4, 25])
def test_anchor_and_compilation(p):
    rng = np.random.default_rng(108)
    x = rng.normal(size=(800, p))
    y = (x[:, 0]*x[:, 1]+x[:, 3] > 0).astype(int)
    valid = np.arange(100)
    kwargs = dict(n_estimators=5, random_state=23)
    m = clone(AnchoredForkBoost(**kwargs)).fit(x, y, validation_indices=valid)
    control = LadderForkBoost(**kwargs).fit(x, y, validation_indices=valid)
    for i in (1, 3, 5):
        np.testing.assert_array_equal(m.validation_curves_[i], control.validation_curves_[i])
    if p == 4:
        variant = AnchoredForkBoost(n_estimators=5, random_state=5).fit(x, y, validation_indices=valid)
        for i in (0, 2, 4):
            np.testing.assert_array_equal(m.validation_curves_[i], variant.validation_curves_[i])
    for candidate in (m, control):
        c = CompiledFork().capture(candidate)
        np.testing.assert_array_equal(c.decision_function(x), candidate.decision_function(x))
        groups = np.arange(p) % 4
        baseline, native = candidate.explain(x[:20], reference=x[20], groups=groups)
        bias, fast = c.explain(x[:20], reference=x[20], groups=groups)
        np.testing.assert_array_equal(baseline, bias)
        np.testing.assert_array_equal(native, fast)
        np.testing.assert_allclose(bias+fast.sum(axis=1), c.decision_function(x[:20]), atol=1e-12)


def test_same_validation_and_reference_profiles():
    for name in ("catboost", "lightgbm", "xgboost"):
        pytest.importorskip(name)
    from research.anchor175.run import perturb, suite
    x = np.repeat(np.arange(1000.).reshape(250, 4), 2, axis=0)
    y = np.arange(len(x)) % 2
    test = x[:32]-1.
    tr, val = np.arange(400), np.arange(400, 500)
    g = np.arange(4)
    data = x, y, test, y[:32], tr, val, g
    d = suite.match.design("fixture", x, test, g)
    draws = []
    for seed in suite.SEEDS:
        reduced, ids = perturb(data, "fixture", seed)
        draws.append(ids)
        assert np.isin(np.r_[d.background, d.reserve], ids).all()
        assert 458 <= len(ids) <= 468
        np.testing.assert_array_equal(reduced[0][reduced[5]], x[val])
        np.testing.assert_array_equal(ids[::2]+1, ids[1::2])
        np.testing.assert_array_equal(reduced[0], x[ids])
        np.testing.assert_array_equal(ids, perturb(data, "fixture", seed)[1])
    assert not np.array_equal(*draws)

"""Tests for fixed-partition and refitted Newton/jump comparisons."""
import numpy as np
import pytest

from research.consolidation import leaves as study


def test_unbalanced_tree_and_matching_penalties():
    # left-right, right, left-left. Unequal curvatures, nonzero total gradient.
    nodes, g, h = [4, 2, 3], np.array([4., -2., 1.]), np.array([3., 1., 6.])
    t = study.basis(nodes, h)
    np.testing.assert_allclose(t, [[1., -.1, 2./3], [1., .9, 0.], [1., -.1, -1./3]])
    np.testing.assert_allclose(t.T @ np.diag(h) @ t, np.diag([10., .9, 2.]), atol=1e-14)
    unpenalised = study.solve(nodes, g, h, 0.)
    for v in unpenalised[:4]:
        np.testing.assert_allclose(v, g/h, atol=1e-14)
    leaf, jump, same_leaf, same_jump, _ = study.solve(nodes, g, h, 2.)
    np.testing.assert_allclose(leaf, g/(h+2.))
    np.testing.assert_allclose(leaf, same_leaf, atol=1e-14)
    np.testing.assert_allclose(jump, same_jump, atol=1e-14)
    assert np.abs(leaf-jump).max() > .1
    # Changing row order does not change the function.
    perm = np.array([1, 2, 0])
    alt = study.solve(np.asarray(nodes)[perm], g[perm], h[perm], 2.)
    for original, permuted in zip((leaf, jump, same_leaf, same_jump), alt[:4]):
        np.testing.assert_allclose(original[perm], permuted, atol=1e-14)


def test_one_leaf_and_invalid_partitions():
    for value in study.solve([0], [1.], [2.], 2.)[:4]:
        np.testing.assert_allclose(value, [.25])
    for nodes, h in (([0, 1], [1., 2.]), ([1], [1.]), ([0], [0.]), ([2, 2], [1., 1.])):
        with pytest.raises(ValueError):
            study.basis(nodes, h)
    with pytest.raises(ValueError):
        study.solve([0], [1.], [2.], -1.)


def test_reproduces_native_updates_and_is_scale_invariant():
    base, fixed = study.audit("threshold", 266701)
    scaled, check = study.audit("rescale", 266701)
    for left, right in zip([base] + fixed, [scaled] + check, strict=True):
        assert {k: v for k, v in left.items() if k != "case"} == {
            k: v for k, v in right.items() if k != "case"}
    assert len(fixed) == 4
    for row in fixed:
        assert row["native_update"] < 1.e-10
        assert row["max_weight_gap"] > .001


@pytest.mark.parametrize("cls,mode", [(study.CanopyBoost,"axis"), (study.AnglePath,"jump")])
def test_uniform_duplication_requires_scaling_count_and_penalty(cls, mode):
    x, y, q, prob = study.sample("threshold", 266708)
    xx, yy, qq, pp = study.sample("copies", 266708)
    np.testing.assert_array_equal(q, qq)
    np.testing.assert_array_equal(prob, pp)
    params = dict(study.PARAMS, n_estimators=4, mode=mode)
    ref = cls(**params).fit(x, y)
    params.update(min_leaf=2*params["min_leaf"], l2=2*params["l2"])
    repeated = cls(**params).fit(xx, yy)
    np.testing.assert_array_equal(ref.rules_, repeated.rules_)
    np.testing.assert_allclose(ref.decision_function(q), repeated.decision_function(qq),
                               rtol=0., atol=study.TOL)

"""Small explicit ordered-pair problems for the weighted kernel moments."""
from collections import Counter
from itertools import product

import numpy as np
import pytest

from boostpaths.strand_paths.moments import moments


def _project(codes, groups):
    """Fit one additive coefficient per row by weighted least squares."""
    i, j = np.nonzero(groups[:, None] != groups[None, :])
    sizes = Counter(groups)
    w = np.array([1./sizes[g] for g in groups])
    root = np.sqrt(w[i]*w[j])
    eye = np.eye(len(groups))
    design = (eye[i]+eye[j])*root[:, None]
    target = (codes[i] == codes[j])*root[:, None]
    coef, _, rank, _ = np.linalg.lstsq(design, target, rcond=None)
    assert rank == len(groups)
    residual = target - design @ coef
    np.testing.assert_allclose(design.T @ residual, 0., atol=1.e-13)
    return i, j, root, residual


def _check(codes, y, groups):
    i, j, root, residual = _project(codes, groups)
    gram, rhs = moments(codes, y, groups)
    np.testing.assert_allclose(gram, residual.T @ residual, rtol=1.e-12, atol=1.e-12)
    np.testing.assert_allclose(rhs, residual.T @ (root*y[i]*y[j]), rtol=1.e-12, atol=1.e-12)
    np.testing.assert_allclose(gram, gram.T, atol=1.e-13)
    assert np.linalg.eigvalsh(gram).min() >= -1.e-12
    return gram, rhs


@pytest.mark.parametrize("sizes", [(1, 1, 1), (2, 1, 7), (1, 2, 3, 5, 1, 9), (1,)*12])
def test_nonbinary_labels_unequal_groups_and_large_integer_keys(sizes):
    rng = np.random.default_rng(261011)
    groups = np.repeat(np.arange(len(sizes), dtype=np.int64)-3, sizes)
    n = len(groups)
    y = rng.normal(size=n)
    # Adjacent IDs above 2**53 must stay distinct. Include constant, identity
    # and group partitions, all of which project to zero on cross-group pairs.
    codes = np.column_stack((rng.integers(2, size=n), 2**60+rng.integers(4, size=n),
                             -rng.integers(5, size=n), np.ones(n, dtype=np.int64),
                             np.arange(n), groups))
    gram, rhs = _check(codes, y, groups)
    np.testing.assert_allclose(gram[-3:], 0., atol=1.e-12)
    np.testing.assert_allclose(rhs[-3:], 0., atol=1.e-12)
    if sizes == (1, 1, 1):
        np.testing.assert_allclose(gram, 0., atol=1.e-12)


def test_replication_inside_one_group_relabeling_permutations_and_affine_response():
    rng = np.random.default_rng(261)
    groups = np.repeat(np.array([-12, 0, 3, 99, 14], np.int64), [2, 5, 1, 4, 3])
    codes = rng.integers(-2, 3, size=(len(groups), 6), dtype=np.int64)
    y = rng.normal(size=len(groups))
    gram, rhs = _check(codes, y, groups)
    assert np.linalg.norm(rhs) > .01
    # Repeat the complete two-row empirical distribution of just one group.
    ix = np.repeat(np.arange(len(y)), np.where(groups == -12, 4, 1))
    duplicate = _check(codes[ix], y[ix], groups[ix])
    np.testing.assert_allclose(duplicate[0], gram, atol=1.e-12)
    np.testing.assert_allclose(duplicate[1], rhs, atol=1.e-12)

    rows, cols = rng.permutation(len(y)), rng.permutation(codes.shape[1])
    c = 17 - 11*codes[rows][:, cols]
    g = 2**60 + groups[rows]
    a, b = _check(c, 4.-2.*y[rows], g)
    np.testing.assert_allclose(a, gram[np.ix_(cols, cols)], atol=1.e-12)
    np.testing.assert_allclose(b, 4.*rhs[cols], atol=1.e-12)
    np.testing.assert_allclose(moments(codes, y+1.25, groups)[1], rhs, atol=1.e-12)


def test_singular_matchings_and_ordered_pair_scale():
    # The first three disjoint perfect matchings sum to the constant kernel.
    # The fourth repeats the first with different keys.
    codes = np.array([[0, 0, 0, -9], [0, 1, 1, -9], [1, 0, 1, 8], [1, 1, 0, 8]], np.int64)
    gram, rhs = _check(codes, np.array([0., 0., 1., 1.]), np.arange(4))
    np.testing.assert_allclose(gram[:3, :3], 4*np.eye(3)-4/3, atol=1.e-13)
    np.testing.assert_allclose(gram[3], gram[0], atol=1.e-13)
    np.testing.assert_allclose(rhs, np.array([4., -2., -2., 4.])/3, atol=1.e-13)
    assert np.linalg.matrix_rank(gram, tol=1.e-12) == 2


def test_sparse_intersections_repeated_keys_and_dense_partitions_together():
    # 40 x 40 distinct potential cells for just 64 rows. Several cells repeat
    # within and across groups. Mix them with a dense binary partition.
    rng = np.random.default_rng(42)
    a = np.r_[np.arange(40), np.arange(12), np.arange(28, 40)]
    b = a.copy()
    b[40:52] = b[40:52][::-1]
    codes = np.column_stack((a, b, a % 2, 300-a, rng.permutation(b)))
    groups = np.arange(len(a)) % 10
    y = rng.normal(size=len(a))
    gram, rhs = _check(codes, y, groups)
    assert 0 < gram[0, 1] < np.sqrt(gram[0, 0]*gram[1, 1])
    np.testing.assert_allclose(gram[0], gram[3], atol=1.e-13)
    np.testing.assert_allclose(rhs[0], rhs[3], atol=1.e-13)


@pytest.mark.parametrize("sizes", [(1,)*5, (1, 2, 4, 1, 3)])
def test_exact_covariance_for_independent_fair_group_labels(sizes):
    # All rows within a group share one Bernoulli(1/2) variable. In centered
    # products only identical and reversed group pairs contribute covariance.
    g = len(sizes)
    groups = np.repeat(np.arange(g), sizes)
    codes = np.random.default_rng(11).integers(3, size=(len(groups), 4), dtype=np.int64)
    i, j, root, residual = _project(codes, groups)
    means = np.zeros((g*g, codes.shape[1]))
    np.add.at(means, g*groups[i]+groups[j], root[:, None]*residual)
    labels = np.array(list(product((0., 1.), repeat=g)))
    scores = np.stack([moments(codes, z[groups], groups)[1] for z in labels])
    np.testing.assert_allclose(scores.mean(axis=0), 0., atol=1.e-13)
    covariance = scores.T @ scores / len(labels)
    np.testing.assert_allclose(covariance, means.T @ means / 8, atol=1.e-13)
    bound = residual.T @ residual / 8
    assert np.linalg.eigvalsh(bound-covariance).min() > -1.e-12
    if max(sizes) == 1:
        np.testing.assert_allclose(covariance, bound, atol=1.e-13)
    else:
        assert np.trace(bound-covariance) > 0.

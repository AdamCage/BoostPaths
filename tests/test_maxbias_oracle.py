"""Numerical oracles for the frozen split search and prefix mixture of study 061.

The reference implementation uses dense quadratic forms, a permutation of row
indices, and the closed-form coefficients of all prefixes. It does not call
split, blend, null_term or the learner to compute the expected values.
"""
import numpy as np
import pytest
from scipy.special import expit

from boostpaths.maxbias_kernel import correction, train
from boostpaths.symmetric import prepare


def _operators(parent, cells, g):
    """Return each score matrix and its expectation on the parent orbit."""
    m = np.zeros((len(g), len(g)))
    for label in np.unique(parent):
        idx = np.flatnonzero(parent == label)
        gram = np.outer(g[idx], g[idx])
        block = np.eye(len(idx)) * gram.diagonal().mean()
        cross = ~np.eye(len(idx), dtype=bool)
        if cross.any():
            block[cross] = gram[cross].mean()
        m[np.ix_(idx, idx)] = block
    # Cross-parent entries never occur in a within-child quadratic form.
    matrices = []
    for ids in cells:
        z = (ids[:, None] == np.unique(ids)).astype(float)
        matrices.append(z @ np.linalg.solve(z.T @ z + 2 * np.eye(z.shape[1]), z.T))
    mats = np.stack(matrices)
    return mats, np.einsum("kij,ij->k", mats, m)


def _estimate(parent, g, mats, means, repeats, rng):
    """Independent forward shuffle in row space, matching the kernel's draws."""
    if len(mats) <= 1:
        return 0., 0.
    groups = [np.flatnonzero(parent == c) for c in np.unique(parent)]
    index = np.arange(len(g))
    values = []
    for _ in range(repeats):
        for rows in groups:
            for start in range(len(rows) - 1):
                # The kernel stores each group's positions in reverse order.
                a = rows[start]
                b = rows[-1 - rng.integers(len(rows) - start)]
                index[[a, b]] = index[[b, a]]
        np.testing.assert_array_equal(parent[index], parent)
        v = g[index]
        t = (mats @ v) @ v - means
        values.append(t.max() - t.mean())
    return np.mean(values), np.std(values, ddof=1) / np.sqrt(repeats)


@pytest.mark.parametrize("repeats", [2, 8, 23])
def test_joint_shuffle_matches_index_stream_with_gaps(repeats):
    # Interleaved groups, two empty parents, a singleton and a duplicate split.
    parent = np.array([4, 1, 4, 0, 0, 1, 4, 5, 1, 0, 4, 0], np.int32)
    g = np.array([.1, -.4, .9, -.8, -.3, .4, .6, .2, -.8, -.2, .5, .3])
    bits = np.array([[0, 0, 1, 0, 1, 0, 0, 1, 0, 1, 0, 1],
                     [1, 1, 1, 1, 0, 1, 0, 1, 0, 1, 1, 1],
                     [0, 0, 0, 0, 1, 0, 1, 0, 1, 1, 1, 0]], dtype=np.int32)
    cells = parent + 8 * bits[[0, 1, 1, 2]]
    mats, means = _operators(parent, cells, g)
    left = np.random.default_rng(945)
    right = np.random.default_rng(945)
    expected = _estimate(parent, g, mats, means, repeats, left)
    actual = correction(parent, g, cells, means, 8, repeats, right)
    assert min(expected) > 0.
    np.testing.assert_allclose(actual, expected, rtol=0., atol=2e-15)
    np.testing.assert_array_equal(left.integers(10**8, size=6), right.integers(10**8, size=6))


def _newton(ids, width, g, h):
    z = np.eye(width)[ids]
    return np.linalg.solve(z.T @ np.diag(h) @ z + np.eye(width), -z.T @ g)


def _tree(x, g, h, draws, mode, assigned, rng):
    """One tree using all admissible dense scores and a nonrecursive mixture."""
    ids = np.zeros(len(x), dtype=int)
    width = 1
    estimates = [_newton(ids, width, g, h)]
    alphas = [1.]
    splits = np.full(len(draws), -1)
    cuts = np.zeros(len(draws))
    attempted = np.zeros(len(draws), dtype=int)
    trace = np.zeros((len(draws), 5))
    for depth, choices in enumerate(draws):
        attempted[depth] = len(choices)
        accepted = []
        for col, jump in choices:
            vals = np.unique(x[:, col])
            if len(vals) < 2:
                continue
            i = int((jump / 2**30) * (len(vals) - 1))
            cut = vals[i:i + 2].mean()
            candidate = ids + width * (x[:, col] > cut)
            if len(np.unique(candidate)) > len(np.unique(ids)):
                accepted.append((col, cut, candidate))
        if not accepted:
            break
        mats, means = _operators(ids, [item[2] for item in accepted], g)
        scores = (mats @ g) @ g - means
        best = scores.max()
        j = np.flatnonzero(scores >= best - 1.e-12)[0]
        price, se = 0., 0.
        if mode == 2:
            price, se = _estimate(ids, g, mats, means, 8, rng)
        if mode == 0:
            alpha = 1.
        elif mode == 3:
            alpha = assigned[depth]
        else:
            alpha = (best - price) / best if best > max(price, 1.e-12) else 0.
        trace[depth] = [best, price, alpha, len(accepted), se]
        splits[depth], cuts[depth], ids = accepted[j]
        width *= 2
        estimates.append(_newton(ids, width, g, h))
        alphas.append(alpha)
    # Every descendant, including an empty one, inherits its ancestor value.
    coeff = [a * np.prod(1. - np.array(alphas[i+1:])) for i, a in enumerate(alphas)]
    assert sum(coeff) == pytest.approx(1.)
    weights = sum(c * np.tile(w, width // len(w)) for c, w in zip(coeff, estimates))
    return ids, weights, splits, cuts, attempted, trace


@pytest.mark.parametrize("mode", [0, 1, 2, 3], ids=["fb", "gate", "max", "assigned"])
def test_dense_replay_of_maximum_prefix_weights_and_losses(mode):
    rng = np.random.default_rng(612)
    x = rng.integers(0, 5, size=(23, 6)).astype(float)
    x[:, 5] = 0.
    y = (x[:, 0] + x[:, 2] > x[:, 4] + 1).astype(float)
    init = float(np.log((y.sum()+.5) / (len(y)-y.sum()+.5)))
    draws = rng.integers(2**30, size=(9, 4, 6, 2), dtype=np.int64)
    draws[..., 0] %= 5
    draws[:, :, 0, 0] = 5  # A constant, hence inadmissible.
    draws[:, :, -1] = draws[:, :, 1]  # A repeated proposal still counts.
    draws[1, 2:, :, 0] = 5  # A failed level also skips later attempts.
    schedule = rng.uniform(size=draws.shape[:2])
    schedule[0] = [0., .3, 1., .7]
    ref_rng = np.random.default_rng(923)
    stream = np.random.default_rng(923)
    splits, cuts, leaf, stats, attempts, trace = train(
        *prepare(x), y, draws, init, mode, 8, stream, schedule)
    margin = np.full(len(x), init)
    for t, choices in enumerate(draws):
        p = expit(margin)
        ids, w, features, borders, counts, ref = _tree(
            x, p-y, p*(1.-p), choices, mode, schedule[t], ref_rng)
        np.testing.assert_array_equal(splits[t], features)
        np.testing.assert_array_equal(cuts[t], borders)
        np.testing.assert_array_equal(attempts[t], counts)
        np.testing.assert_allclose(trace[t], ref, atol=1e-12, rtol=0.)
        np.testing.assert_allclose(leaf[t, :len(w)], .04*w, atol=1e-13, rtol=0.)
        assert not leaf[t, len(w):].any()
        step = .04*w[ids]
        margin += step
        loss = np.logaddexp(0., (1.-2.*y)*margin).mean()
        np.testing.assert_allclose(stats[t], [np.linalg.norm(step)/np.sqrt(len(x)),
                                              .04, loss, 0., len(w)], atol=1e-13, rtol=0.)
    np.testing.assert_array_equal(ref_rng.integers(200, size=8), stream.integers(200, size=8))
    if mode == 2:
        assert np.any((trace[..., 2] > 0.) & (trace[..., 2] < 1.))
        assert np.any((trace[..., 2] == 0.) & (trace[..., 3] > 0.))
        assert trace[..., 4].max() > 0.


@pytest.mark.parametrize("mode", [1, 2])
@pytest.mark.parametrize("copies", [1, 2])
def test_negative_first_split_does_not_prevent_search_for_interactions(mode, copies):
    x = np.tile([[0., 0.], [1., 0.], [0., 1.], [1., 1.]], (copies, 1))
    y = np.tile([0., 1., 1., 0.], copies)
    draws = np.zeros((1, 3, 2, 2), dtype=np.int64)
    draws[0, 1, 1, 0] = 1
    stream = np.random.default_rng(19)
    splits, _, vals, _, attempts, trace = train(
        *prepare(x), y, draws, 0., mode, 8, stream, np.zeros((1, 3)))
    # At depth one both candidates coincide. At depth two only x1 is valid.
    # At depth three every candidate is a redundant refinement.
    np.testing.assert_array_equal(splits, [[0, 1, -1]])
    np.testing.assert_array_equal(attempts, [[2, 2, 2]])
    # Singleton children give a constant permutation score. With two copies
    # per child the interaction survives even though the first weight was zero.
    first = -1./6. if copies == 1 else -4./21.
    second = 0. if copies == 1 else 2./3.
    np.testing.assert_allclose(trace[0], [[first, 0., 0., 2., 0.],
                                         [second, 0., float(copies == 2), 1., 0.],
                                         [0., 0., 0., 0., 0.]], atol=1e-15)
    np.testing.assert_allclose(vals[0, :4], .04*second*(2.*y[:4]-1.), atol=1e-15)

"""Attribute a fixed-address transition change without the production recursion."""
from importlib.util import module_from_spec, spec_from_file_location
from itertools import combinations, product
from math import log
from pathlib import Path

import numpy as np
import pytest

from boostpaths.contrast_paths.integral import solve
from boostpaths.transition_audit import audit


def _trees(depth, h, prior):
    source = Path(__file__).with_name("test_contrast_integral232.py")
    spec = spec_from_file_location("oracle232", source)
    oracle = module_from_spec(spec)
    spec.loader.exec_module(oracle)
    bits = np.array(list(product((0, 1), repeat=depth)))
    return oracle._enumerate(bits, h, np.arange(len(h)), tuple(range(depth)), "pure", prior)


def _indices(addresses, order, cov, depth):
    # A participating bit flips the sign of the SVD direction. A fixed
    # ancestor bit would leave the node altogether. The expanded support
    # includes all addresses even if an individual cell has zero mass.
    anchor = addresses[0]
    chosen = []
    for j in range(depth):
        other = anchor ^ (1 << (depth - 1 - j))
        if other in addresses and cov[anchor, other] < 0:
            chosen.append(j)
    assert len(chosen) == order
    return tuple(chosen)


def _posterior(trees, g, h, depth, ridge, power, include_pairs):
    """Integrate each entire tree with dense linear algebra, then average."""
    n = len(g)
    records = []
    for prior, tree in trees:
        # A bridge keeps its four descendants, omitting only the local value.
        parts = [(_indices(where, order, cov, depth), cov / ridge)
                 for where, order, cov in tree if order == 1 or include_pairs]
        covariance = sum((block for _, block in parts), np.zeros((n, n)))
        system = np.eye(n) + power * covariance * h
        sign, logdet = np.linalg.slogdet(system)
        assert sign == 1
        mean = np.linalg.solve(system, power * (covariance @ g))
        logweight = log(prior) + .5 * (power * (g @ mean) - logdet)
        # Recover each component from the posterior residual of this tree.
        residual = power * (g - h * mean)
        singles = np.zeros((depth, n))
        pairs = np.zeros((depth, depth, n))
        for indices, block in parts:
            target = singles if len(indices) == 1 else pairs
            target[indices] += block @ residual
        np.testing.assert_allclose(singles.sum(axis=0) + pairs.sum(axis=(0, 1)), mean,
                                   rtol=0., atol=2e-12)
        records.append((logweight, singles, pairs))
    logs, singles, pairs = map(np.array, zip(*records, strict=True))
    logz = np.logaddexp.reduce(logs)
    weights = np.exp(logs - logz)
    return logz, np.einsum("s,sin->in", weights, singles), np.einsum("s,sijn->ijn", weights, pairs)


@pytest.mark.parametrize("empty", [(), (2,), (1, 4, 6), (0, 1, 2, 3)])
def test_three_bit_enumeration_identifies_every_increment(empty):
    h = np.array([4.1, 2.8, .9, .51, 1.1, 3.8, 2.7, .8])
    g = np.array([-.7, 3.5, 1.6, -2.2, -4.4, .1, 1.4, 5.2])
    g[list(empty)] = h[list(empty)] = 0.
    ridge, power, prior = 1.25, .71, .59
    trees = list(_trees(3, h, prior))
    p, bp, pairs = _posterior(trees, g, h, 3, ridge, power, True)
    q, bq, _ = _posterior(trees, g, h, 3, ridge, power, False)
    result = audit(g, h, 3, ridge=ridge, power=power, prior=prior)
    mu = power * g.sum() / (ridge + power * h.sum())
    assert result.log_ratio == pytest.approx(p - q, abs=2e-12)
    for actual, expected in (
        (result.pure, mu + bp.sum(axis=0) + pairs.sum(axis=(0, 1))),
        (result.bridge, mu + bq.sum(axis=0)),
        (result.by_pair, pairs),
        (result.by_bit, bp - bq),
        (result.direct, pairs.sum(axis=(0, 1))),
        (result.reweighted, (bp - bq).sum(axis=0)),
    ):
        np.testing.assert_allclose(actual, expected, rtol=0., atol=2e-12)
    if not empty:
        assert all(np.linalg.norm(pairs[i, j]) > 1e-7 for i, j in combinations(range(3), 2))
        assert all(np.linalg.norm(row) > 1e-7 for row in bp - bq)


@pytest.mark.parametrize("depth", range(7))
def test_shapes_reconstruction_and_centering(depth):
    rng = np.random.default_rng([233, depth])
    n = 1 << depth
    h = rng.uniform(.25, 4., n)
    if depth >= 3:
        h[1::5] = 0.
    g = np.sqrt(h) * rng.normal(size=n)
    original = g.copy(), h.copy()
    a = audit(g, h, depth)
    np.testing.assert_array_equal(g, original[0])
    np.testing.assert_array_equal(h, original[1])
    pure, p = solve(g, h, depth, "pure")
    bridge, q = solve(g, h, depth, "bridge")
    assert a.by_pair.shape == (depth, depth, n)
    assert a.by_bit.shape == (depth, n)
    assert a.pure.shape == a.bridge.shape == a.direct.shape == a.reweighted.shape == (n,)
    assert a.log_ratio == pytest.approx(p[3]-q[3], abs=1e-12)
    np.testing.assert_array_equal(a.by_pair[np.tril_indices(depth)], 0.)
    for actual, expected in ((a.pure, pure), (a.bridge, bridge),
                             (a.by_pair.sum(axis=(0, 1)), a.direct),
                             (a.by_bit.sum(axis=0), a.reweighted),
                             (a.direct + a.reweighted, pure - bridge)):
        np.testing.assert_allclose(actual, expected, rtol=0., atol=2e-12)
    np.testing.assert_allclose(a.by_bit @ h, 0., rtol=0., atol=2e-12)
    # Each pure two-bit contrast has zero weighted row and column margins.
    bits = np.array(list(product((0, 1), repeat=depth)))
    for i, j in combinations(range(depth), 2):
        for k in (i, j):
            for side in (0, 1):
                mask = bits[:, k] == side
                assert abs(a.by_pair[i, j, mask] @ h[mask]) < 2e-12


@pytest.mark.parametrize("occupied", [[], [3], [0, 7], [0, 3, 5]])
def test_no_admissible_pair(occupied):
    # Fewer than four occupied addresses cannot support a four-way branch.
    h = np.zeros(8)
    h[occupied] = 2.
    g = h * np.arange(-3., 5.)
    a = audit(g, h, 3)
    reference, _ = solve(g, h, 3, "pure")
    np.testing.assert_allclose(a.pure, reference, rtol=0., atol=1e-12)
    np.testing.assert_allclose(a.bridge, reference, rtol=0., atol=1e-12)
    assert abs(a.log_ratio) < 1e-12
    for part in (a.by_pair, a.by_bit, a.direct, a.reweighted):
        np.testing.assert_allclose(part, 0., atol=1e-12, rtol=0.)


def test_only_the_second_bit_changes_when_pair_coefficient_is_zero():
    g = np.array([1., -1., 1., -1.])
    a = audit(g, np.full(4, 6.), 2)
    assert a.log_ratio < 0.
    np.testing.assert_allclose(a.by_pair, 0., rtol=0., atol=1e-13)
    np.testing.assert_allclose(a.by_bit[0], 0., rtol=0., atol=1e-13)
    np.testing.assert_allclose(a.by_bit[1], a.pure-a.bridge, rtol=0., atol=1e-13)
    assert (a.by_bit[1] @ g) > 0.


def test_six_bit_components_follow_permutations_and_complements():
    rng = np.random.default_rng(233422)
    h = rng.uniform(.25, 2., 64)
    h[2::7] = 0.
    g = rng.normal(size=64) * np.sqrt(h)
    bits = np.array(list(product((0, 1), repeat=6)))
    permutation = [3, 5, 1, 0, 4, 2]
    new_bits = bits[:, permutation] ^ [1, 0, 0, 1, 0, 1]
    new_ids = new_bits @ (1 << np.arange(6)[::-1])
    a = audit(g, h, 6)
    b = audit(g[np.argsort(new_ids)], h[np.argsort(new_ids)], 6)
    assert b.log_ratio == pytest.approx(a.log_ratio, abs=1e-12)
    np.testing.assert_allclose(b.by_bit[:, new_ids], a.by_bit[permutation], rtol=0., atol=1e-12)
    for i, j in combinations(range(6), 2):
        u, v = sorted((permutation[i], permutation[j]))
        np.testing.assert_allclose(b.by_pair[i, j, new_ids], a.by_pair[u, v],
                                   rtol=0., atol=1e-12)

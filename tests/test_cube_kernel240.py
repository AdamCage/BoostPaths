"""Numerical tests for a single projected Jacobi step on leaf corrections."""
from itertools import product

import numpy as np
import pytest

from boostpaths.cube_paths.kernel import smooth


def _cube(d):
    # Distances between explicitly enumerated vertices, independent of
    # the bit-address manipulation in the implementation.
    points = np.array(list(product((0, 1), repeat=d)), dtype=int)
    graph = np.count_nonzero(points[:, None] != points[None, :], axis=2) == 1
    return points, graph


def _reference(raw, revised, mass, graph, neighbors):
    if len(raw) == 1:
        return revised.copy()
    r = revised - raw
    numer = mass * r
    if neighbors:
        numer += 4 * (graph @ r)
    unconstrained = numer / (mass + 4 * graph.sum(axis=1))
    # The middle of zero, the proposal and the unconstrained value
    # projects onto the interval in either orientation.
    v = np.median(np.stack((np.zeros_like(r), r, unconstrained)), axis=0)
    return np.where(v == 0., raw, raw + v)


def _energy_bound(graph, mass, r, v):
    # E(u) = 1/2 ||u-r||^2_M + 2 sum_edges (u_i-u_j)^2.
    # Count each undirected edge once and include the tether in E(v).
    i, j = np.nonzero(np.triu(graph, 1))
    tether = .5 * np.dot(mass, (v-r)**2)
    before = 2 * np.sum((r[i]-r[j])**2)
    after = 2 * np.sum((v[i]-v[j])**2) + tether
    assert before - after >= tether - 2.e-12 * max(1., before, after)


@pytest.mark.parametrize("d", range(7))
@pytest.mark.parametrize("neighbors", [False, True])
def test_dense_hamming_reference_and_energy(d, neighbors):
    rng = np.random.default_rng([240, d])
    _, graph = _cube(d)
    for _ in range(24):
        raw = rng.uniform(-1., 1., 2**d)
        mass = np.exp(rng.uniform(-12., 12., len(raw)))
        mass[rng.random(len(raw)) < .2] = 0.
        revised = raw + rng.normal(size=len(raw))
        keep = (mass == 0.) | (rng.random(len(raw)) < .25)
        revised[keep] = raw[keep]
        inputs = raw, revised, mass
        copies = [a.copy() for a in inputs]
        expected = _reference(*inputs, graph, neighbors)
        out = smooth(*inputs, neighbors)
        assert out.shape == raw.shape and out.dtype == np.float64
        for observed, original in zip(inputs, copies, strict=True):
            np.testing.assert_array_equal(observed.view("u8"), original.view("u8"))
        np.testing.assert_allclose(out, expected, rtol=2.e-14, atol=2.e-15)
        np.testing.assert_array_equal(out[keep].view("u8"), raw[keep].view("u8"))
        assert np.all(out >= np.minimum(raw, revised) - 2.e-15)
        assert np.all(out <= np.maximum(raw, revised) + 2.e-15)
        if neighbors:
            _energy_bound(graph, mass, revised-raw, out-raw)


@pytest.mark.parametrize("neighbors", [False, True])
def test_no_split_and_empty_addresses(neighbors):
    # Avoid a 0/0 at zero depth and do not transport mass to empty leaves.
    for original, new, weight in ((-.125, .375, 4.), (-.25, -.25, 0.)):
        result = smooth(np.array([original]), np.array([new]), np.array([weight]), neighbors)
        np.testing.assert_array_equal(result, [new])
    raw = np.array([-0., 0., np.nextafter(0., 1.), -.125, 1., -2., 0., -0.])
    out = smooth(raw, raw.copy(), np.zeros_like(raw), neighbors)
    np.testing.assert_array_equal(out.view("u8"), raw.view("u8"))


def test_signed_zero_rollback_and_upper_clip():
    # The first address crosses zero. The second and third keep their
    # proposed displacements despite a much larger negative neighbor.
    raw = np.array([-0., 1., 2., 4.])
    revised = raw + np.array([1., -1., -2., -9.])
    out = smooth(raw, revised, np.ones(4), True)
    assert out[0] == 0. and np.signbit(out[0])
    np.testing.assert_array_equal(out[1:3], revised[1:3])
    assert out[3] == pytest.approx(4. - 21./9.)
    # A zero correction is also locked when its neighbors agree.
    raw[0] = revised[0] = -0.
    out = smooth(raw, revised, np.array([0., 1., 1., 1.]), True)
    assert out[0] == 0. and np.signbit(out[0])


@pytest.mark.parametrize("neighbors", [False, True])
def test_cube_isometries_and_change_of_origin(neighbors):
    rng = np.random.default_rng(240011)
    for d in range(1, 7):
        points, _ = _cube(d)
        n = len(points)
        raw, revised, origin = rng.normal(size=(3, n))
        mass = rng.uniform(.25, 50., n)
        images = (points[:, rng.permutation(d)] + rng.integers(2, size=d)) % 2
        order = images @ (2 ** np.arange(d)[::-1])
        out = smooth(raw, revised, mass, neighbors)
        permuted = smooth(raw[order], revised[order], mass[order], neighbors)
        np.testing.assert_allclose(permuted, out[order], atol=2.e-14, rtol=2.e-14)
        shifted = smooth(origin - raw, origin - revised, mass, neighbors)
        np.testing.assert_allclose(shifted, origin - out, atol=2.e-14, rtol=2.e-14)


@pytest.mark.parametrize("d", [1, 3, 6])
def test_walsh_modes_and_sharp_energy_bound(d):
    # A parity of order k has cube adjacency eigenvalue d-2k.
    points, graph = _cube(d)
    raw = np.zeros(len(points))
    for k in range(d+1):
        r = (-1.)**points[:, :k].sum(axis=1)
        for weight in (2., 4.*d, 12.*d):
            mass = np.full_like(raw, weight)
            v = smooth(raw, r, mass, True)
            factor = max(0., (weight+4*(d-2*k))/(weight+4*d))
            np.testing.assert_allclose(v, factor*r, rtol=0., atol=1.e-15)
            damped = smooth(raw, r, mass, False)
            np.testing.assert_allclose(damped, weight/(weight+4*d)*r, rtol=0., atol=1.e-15)
            if k == d and weight >= 4*d:
                # The alternating mode attains the lower bound exactly.
                a, b = np.nonzero(np.triu(graph, 1))
                drop = 2*np.sum((r[a]-r[b])**2 - (v[a]-v[b])**2)
                assert drop == pytest.approx(np.dot(mass, (v-r)**2))

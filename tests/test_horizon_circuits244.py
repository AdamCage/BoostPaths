"""Independent finite checks of the multi-moment panel theorem in study 244.

Circuits use integer minors. The two LPs use the primal problems only, with
explicit absolute deviations for TV. No call to the one-moment search code.
"""
from fractions import Fraction as F
from itertools import combinations

import numpy as np
import pytest
from scipy.optimize import linprog


def _det(a):
    if not a:
        return 1
    return sum((-1)**j * v * _det([row[:j] + row[j+1:] for row in a[1:]])
               for j, v in enumerate(a[0]))


def _circuits(B):
    """Cofactors certify rank |S|-1. No zero cofactor permits a smaller support."""
    n, r = B.shape
    rows = B.tolist()
    assert n > r and np.all(B[:, 0] == 1)
    assert any(_det(list(block)) for block in combinations(rows, r))
    for size in range(2, r + 2):
        for support in combinations(range(n), size):
            for cols in combinations(range(r), size - 1):
                block = [[rows[i][j] for j in cols] for i in support]
                a = [(-1)**i * _det(block[:i] + block[i+1:]) for i in range(size)]
                if not all(a):
                    continue
                z = [F(0)] * n
                mass = sum(map(abs, a))
                for i, v in zip(support, a):
                    z[i] = F(v, mass)
                if all(sum(v * row[j] for v, row in zip(z, rows)) == 0 for j in range(r)):
                    yield tuple(z)
                    yield tuple(-v for v in z)
                    break


def _capacity(circuits):
    return (max(sum(v > 0 for v in z) for z in circuits),
            max(abs(v) for z in circuits for v in z))


def _distance(B, h):
    """Distance to the column space by a free-coefficient uniform fit."""
    n, r = B.shape
    box = np.column_stack((np.vstack((B, -B)), -np.ones(2*n)))
    fit = linprog(np.r_[np.zeros(r), 1.], A_ub=box, b_ub=np.r_[h, -h],
                  bounds=(None, None), method="highs")
    assert fit.success
    assert np.max(abs(h - B @ fit.x[:-1])) == pytest.approx(fit.fun, abs=1e-9)
    return fit.fun


def _maximum(B, h, m, t):
    """Enumerate *all* original panels and optimize q, |q-p| for each."""
    n = len(B)
    eye = np.eye(n)
    A = np.block([[eye, -eye], [-eye, -eye],
                  [np.zeros((1, n)), np.ones((1, n))]])
    E = np.column_stack((B.T, np.zeros_like(B.T)))
    best = -np.inf
    for D in combinations(range(n), m):
        p = np.zeros(n)
        p[list(D)] = 1/m
        ans = linprog(np.r_[h, np.zeros(n)], A_ub=A, b_ub=np.r_[p, -p, 2*float(t)],
                      A_eq=E, b_eq=p @ B, bounds=[(0, 1/m)]*n + [(0, None)]*n,
                      method="highs")
        assert ans.success
        q = ans.x[:n]
        assert np.max(abs((p - q) @ B)) < 1e-8
        assert abs(p - q).sum() <= 2*float(t) + 1e-8
        value = (p - q) @ h
        if value > best:
            best, before, after = value, p, q
    return best, before, after


def _design(*points):
    return np.array([(1, *p) for p in points], dtype=int)


SQUARE = _design((0, 0), (1, 0), (1, 1), (0, 1))
TRAPEZOID = _design((0, 0), (2, 0), (1, 1), (0, 1))
CENTRES = _design((0, 0), (3, 0), (0, 3), (1, 1), (1, 1), (1, 1))
EDGE = _design((0, 0), (1, 0), (2, 0), (0, 0), (0, 1))
PENTAGON = _design(*[(i, i*i) for i in range(5)])
OCTAHEDRON = _design((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0),
                     (0, 0, 1), (0, 0, -1))


@pytest.mark.parametrize("B,s,kappa,count", [
    pytest.param(SQUARE, 2, F(1, 4), 1, id="square"),
    pytest.param(TRAPEZOID, 2, F(1, 3), 1, id="unequal-diagonals"),
    pytest.param(CENTRES, 3, F(1, 2), 6, id="repeated-centre"),
    pytest.param(EDGE, 2, F(1, 2), 3, id="duplicate-collinear-and-coloop"),
    pytest.param(PENTAGON, 2, F(4, 9), 5, id="different-circuit-masses"),
    pytest.param(OCTAHEDRON, 2, F(1, 4), 3, id="three-calibration-coordinates"),
    pytest.param(_design((), (), (), ()), 1, F(1, 2), 6, id="mass-only"),
])
def test_circuit_capacity_iff(B, s, kappa, count):
    n, r = B.shape
    circuits = list(_circuits(B))
    assert len(set(circuits)) == len(circuits) == 2*count
    assert _capacity(circuits) == (s, kappa)
    assert s <= r and kappa <= F(1, 2)
    rng = np.random.default_rng(244 + 10*n + r)
    h = rng.normal(size=n)
    distance = _distance(B, h)
    assert distance > 0
    for m in range(1, n):
        limit = 1 / (2*m*kappa)
        fits = min(m, n-m) >= s
        if fits:
            for t in (limit / 3, limit):
                best, _, _ = _maximum(B, h, m, t)
                assert best == pytest.approx(2*float(t)*distance, abs=1e-9)
            # A contact contrast uniquely exposes each normalized circuit.
            for z in circuits:
                v = np.array(z, dtype=float)
                contact = np.sign(v)
                assert _distance(B, contact) == pytest.approx(1.)
                best, p, q = _maximum(B, contact, m, limit)
                assert best == pytest.approx(2*float(limit), abs=1e-9)
                np.testing.assert_allclose(p-q, 2*float(limit)*v, atol=1e-9, rtol=0)
            if limit >= 1:
                continue
            # Violate only the atom budget.
            t = (1 + limit) / 2
            bad = next(z for z in circuits if max(map(abs, z)) == kappa)
        else:
            # Violate only the outgoing or incoming support size.
            t = F(1, 2*m)
            bad = next(z for z in circuits if sum(v > 0 for v in z) > m
                       or sum(v < 0 for v in z) > n-m)
        contact = np.sign(np.array(bad, dtype=float))
        assert _distance(B, contact) == pytest.approx(1.)
        loss, _, _ = _maximum(B, contact, m, t)
        assert -1e-9 <= loss < 2*float(t) - 1e-8


@pytest.mark.parametrize("m,orientation", [(2, 1), (4, -1)])
def test_insufficient_support_can_annihilate_all_turnover_gain(m, orientation):
    h = orientation * np.array([1., 1., 1., 0., 0., 0.])
    assert _distance(CENTRES, h) == pytest.approx(.5)
    assert _maximum(CENTRES, h, m, 1)[0] == pytest.approx(0., abs=1e-9)


def test_square_full_turnover_and_affine_invariance():
    h = np.array([1., -1., 1., -1.])
    affine = SQUARE @ np.array([7., -4., 3.])
    assert _distance(SQUARE, affine) == pytest.approx(0., abs=1e-9)
    for t in (0., .5, .75, 1.):
        best, p, q = _maximum(SQUARE, h+affine, 2, t)
        assert best == pytest.approx(2*t, abs=1e-9)
        assert (p-q) @ affine == pytest.approx(0., abs=1e-9)
        if t == 1:
            np.testing.assert_allclose(p, [.5, 0, .5, 0], atol=1e-9)
            np.testing.assert_allclose(q, [0, .5, 0, .5], atol=1e-9)


def test_calibrated_signed_top_k_boundary_is_sharp():
    # Exact one-reference Shapley values for f(x) = sum(x) are x - reference.
    b = TRAPEZOID[:, 1]
    h = np.array([1., -1., 1., -1.])
    t = .75
    best, p, q = _maximum(TRAPEZOID, h, 2, t)
    assert best == pytest.approx(2*t*_distance(TRAPEZOID, h))
    for gap_reduction in (0., .01):
        gap = h + best - p @ h - gap_reduction
        phi = np.column_stack((np.full(4, 20.), (10-b+gap)/2, (10-b-gap)/2))
        x = np.array([20., 5., 5.])
        refs = x - phi
        np.testing.assert_allclose(refs.sum(axis=1), b, atol=1e-9)
        initial, changed = p @ (x-refs), q @ (x-refs)
        assert initial[0] > initial[1] > initial[2] > 0.
        assert initial[1]-initial[2] == pytest.approx(best-gap_reduction)
        assert changed[1]-changed[2] == pytest.approx(-gap_reduction, abs=1e-9)

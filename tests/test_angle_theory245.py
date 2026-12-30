"""Numerical checks of the jump penalty and angular split comparison.

All calculations use fixed synthetic designs. No boosting code is imported.
"""
from itertools import product
from math import hypot, log, sqrt

import numpy as np
import pytest
from scipy.stats import binom

from boostpaths.angle_paths import kernel


def _splits(tree):
    """Return pairs of descendant leaf sets in an arbitrary binary topology."""
    if isinstance(tree, int):
        return [tree], []
    left, a = _splits(tree[0])
    right, b = _splits(tree[1])
    return left + right, [(left, right)] + a + b


def _leaf_problem(ids, g, h, splits, ridge, root_penalty=0.):
    # Free parameters are the terminal predictions. The penalty is on the
    # difference of daughter means, each averaged over its entire subtree.
    design = np.eye(ids.max()+1)[ids]
    mass = h @ design
    jumps = np.zeros((len(splits), len(mass)))
    for j, (left, right) in enumerate(splits):
        jumps[j, left] = mass[left]/sum(mass[left])
        jumps[j, right] = -mass[right]/sum(mass[right])
    normal = design.T @ (h[:, None]*design) + ridge*(jumps.T @ jumps)
    weights = mass / mass.sum()
    normal += root_penalty * np.outer(weights, weights)
    leaf = np.linalg.solve(normal, design.T @ g)
    pred = design @ leaf
    differences = jumps @ leaf
    optimum = (2*g @ pred - h @ (pred**2) - ridge*(differences @ differences)
               - root_penalty*(weights @ leaf)**2)
    return pred, differences, optimum


def _node_solution(ids, g, h, splits, ridge, root_penalty):
    prediction = np.full(len(g), g.sum()/(h.sum()+root_penalty))
    score = g.sum()**2 / (h.sum()+root_penalty)
    coeffs, columns, masses = [], [np.ones(len(g))], [h.sum()]
    for left, right in splits:
        inside = np.isin(ids, left+right)
        active = np.isin(ids, left)
        total, part = h[inside].sum(), h[active].sum()
        v = part*(total-part)/total
        t = g[active].sum() - g[inside].sum()*part/total
        col = active.astype(float) - (part/total)*inside
        columns.append(col)
        masses.append(v)
        coeffs.append(t/(v+ridge))
        prediction += coeffs[-1]*col
        score += t*t/(v+ridge)
    basis = np.column_stack(columns)
    np.testing.assert_allclose(basis.T @ (h[:, None]*basis), np.diag(masses),
                               atol=2e-14, rtol=2e-14)
    return prediction, coeffs, score


@pytest.mark.parametrize("ridge", [0., .125, 3., 400.])
@pytest.mark.parametrize("shrink_root", [True, False])
def test_jump_solution_on_arbitrary_topologies(ridge, shrink_root):
    root_penalty = ridge if shrink_root else 0.
    rng = np.random.default_rng(245011)
    trees = [0, (0, 1), ((0, 2), (1, 3)), (4, ((1, (0, 2)), 3))]
    for n_leaves in range(3, 15):
        forest = list(range(n_leaves))
        while len(forest) > 1:
            rng.shuffle(forest)
            forest.append((forest.pop(), forest.pop()))
        trees.append(forest[0])
    for tree in trees:
        leaves, splits = _splits(tree)
        ids = np.repeat(leaves, rng.integers(1, 8, size=len(leaves)))
        rng.shuffle(ids)
        h = rng.uniform(.002, .25, len(ids))
        g = rng.normal(size=len(ids))
        pred, jumps, score = _node_solution(ids, g, h, splits, ridge, root_penalty)
        truth, differences, optimum = _leaf_problem(ids, g, h, splits, ridge, root_penalty)
        np.testing.assert_allclose(pred, truth, atol=2e-10, rtol=1e-10)
        np.testing.assert_allclose(jumps, differences, atol=2e-10, rtol=1e-10)
        assert score == pytest.approx(optimum, abs=1e-9, rel=1e-10)
        assert h @ pred == pytest.approx(g.sum()*h.sum()/(h.sum()+root_penalty), abs=1e-11)
        assert score <= sum(g*g/h) + 1e-10
        if not ridge:
            means = np.bincount(ids, weights=g)/np.bincount(ids, weights=h)
            np.testing.assert_allclose(pred, means[ids], atol=1e-10)


def _bit(A, h, ridge):
    """Euclidean representation after multiplying by sqrt(h)."""
    if A.all() or not A.any():
        return np.zeros(len(h)), 0., 0.
    part = h[A].sum()
    v = part*h[~A].sum()/h.sum()
    u = np.sqrt(h)*(A-part/h.sum())/sqrt(v)
    return u, v, v/(v+ridge)


def _gain(A, g, h, ridge):
    # Direct constrained two-leaf regression with a single jump penalty.
    if A.all() or not A.any():
        return 0.
    pred, _, value = _leaf_problem(A.astype(int), g, h, [([1], [0])], ridge)
    assert h @ pred == pytest.approx(g.sum(), abs=1e-10)
    return value - g.sum()**2/h.sum()


def _angle(ca, cb, rho):
    s2 = max(0., 1-rho*rho)
    return (cb-ca + hypot(cb-ca, 2*sqrt(ca*cb*s2)))/2


def _rules(A, C):
    for i, j in product((False, True), repeat=2):
        yield (A == i) & (C == j)
    yield A ^ C


def _charge(mode, A, B, h, ridge):
    return kernel._charge(mode, h[~A].sum(), h[A].sum(),
                          h[B & ~A].sum(), h[B & A].sum(), ridge)


def _tables():
    # All four cells, structural zeros, one observation per cell and
    # highly unequal masses. A is always an admissible first split.
    for counts in ((1, 1, 1, 1), (2, 0, 3, 1), (0, 2, 1, 0),
                   (3, 0, 5, 0), (0, 1, 2, 3), (2, 5, 6, 3)):
        cells = np.repeat(np.arange(4), counts)
        yield cells >= 2, (cells % 2).astype(bool)


@pytest.mark.parametrize("ridge", [0., .5, 4.])
def test_angle_is_sharp_for_each_boolean_rule(ridge):
    rng = np.random.default_rng(245012)
    for A, C in _tables():
        h = rng.uniform(.01, .25, len(A))
        u, _, ca = _bit(A, h, ridge)
        for B in _rules(A, C):
            v, _, cb = _bit(B, h, ridge)
            # Complementary or identical masks give the same projector.
            parallel = np.array_equal(A, B) or np.array_equal(~A, B)
            rho = 1. if parallel else u @ v
            upper = _angle(ca, cb, rho)
            lower = -_angle(cb, ca, rho)
            diff = cb*np.outer(v, v) - ca*np.outer(u, u)
            eig, vec = np.linalg.eigh(diff)
            assert upper == pytest.approx(eig[-1], abs=2e-13)
            assert _charge(kernel.ANGLE, A, B, h, ridge) == pytest.approx(eig[-1], abs=2e-13)
            assert _charge(kernel.OPEN, A, B, h, ridge) == 0.
            assert _charge(kernel.FLAT, A, B, h, ridge) == 1.
            assert lower == pytest.approx(eig[0], abs=2e-13)
            np.testing.assert_allclose(eig[1:-1], 0., atol=2e-13)
            if parallel or not cb:
                assert upper == pytest.approx(0., abs=1e-13)
                assert _charge(kernel.RESIDUAL, A, B, h, ridge) == 0.
            for z in (vec[:, -1], rng.normal(size=len(A))):
                g = np.sqrt(h)*z
                gain = _gain(B, g, h, ridge) - _gain(A, g, h, ridge)
                assert gain == pytest.approx(z @ diff @ z, abs=1e-10)
                energy = sum(g*g/h) - g.sum()**2/h.sum()
                assert lower*energy-1e-10 <= gain <= upper*energy+1e-10
            # The positive eigendirection has zero weighted intercept.
            if upper > 1e-12:
                g = np.sqrt(h)*vec[:, -1]
                assert abs(g.sum()) < 1e-10
                attained = _gain(B, g, h, ridge) - _gain(A, g, h, ridge)
                assert attained == pytest.approx(upper, abs=1e-10)


@pytest.mark.parametrize("ridge", [0., 1., 20.])
def test_residual_after_the_first_axis_and_joint_bound_for_five_rules(ridge):
    rng = np.random.default_rng(245013)
    for A, C in _tables():
        h = rng.uniform(.01, .25, len(A))
        z = rng.normal(size=len(A))
        u, va, ca = _bit(A, h, ridge)
        x = z @ u
        child = [_bit(C[A == a], h[A == a], 0.) for a in (0, 1)]
        mass = np.array([v for _, v, _ in child])
        scores = np.array([z[A == a] @ w for a, (w, _, _) in enumerate(child)])
        for j, B in enumerate(_rules(A, C)):
            v, vb, cb = _bit(B, h, ridge)
            if not vb or np.array_equal(A, B) or np.array_equal(~A, B):
                continue
            rho = u @ v
            s2 = 1-rho*rho
            y = z @ (v-rho*u)/sqrt(s2)
            if j < 4:
                assert y == pytest.approx((2*(j % 2)-1)*scores[j//2])
            else:
                xor = (np.sqrt(mass)*scores) @ [1., -1.] / sqrt(mass.sum())
                assert y == pytest.approx(xor)
            a = ca-cb*rho*rho
            assert a > 0
            bound = ca*cb*s2/a
            slope = np.average(B[A], weights=h[A])-np.average(B[~A], weights=h[~A])
            assert slope == pytest.approx(rho*sqrt(vb/va))
            assert bound == pytest.approx(vb*s2/(vb*s2+ridge*(1-slope*slope)))
            assert 0 < bound <= 1+1e-12
            angle = _angle(ca, cb, rho)
            gain = cb*(z @ v)**2-ca*x*x
            assert gain <= bound*(scores @ scores)+1e-12
            assert gain <= angle*(x*x + scores @ scores)+1e-12
            # Optimize freely over the strength of the axis at fixed y=1.
            unit = (v-rho*u)/sqrt(s2)
            witness = unit + (cb*rho*sqrt(s2)/a)*u
            sharp = cb*(witness @ v)**2-ca*(witness @ u)**2
            assert sharp == pytest.approx(bound, abs=1e-11)
            assert _charge(kernel.RESIDUAL, A, B, h, ridge) == pytest.approx(sharp, abs=1e-11)


def test_nearly_identical_balanced_bits_separate_the_two_constants():
    A = np.array([0, 0, 1, 1], dtype=bool)
    C = np.array([0, 1, 1, 0], dtype=bool)
    for eps in (.1, .001, 1e-6):
        h = np.array([.25, eps, eps, .25])
        u, _, c = _bit(A, h, 2.)
        v, _, other = _bit(A ^ C, h, 2.)
        assert c == pytest.approx(other)
        rho = u @ v
        s = sqrt(1-rho**2)
        angle = _angle(c, other, rho)
        residual = c*other*s*s/(c-other*rho*rho)
        assert residual == pytest.approx(c)
        assert residual/angle == pytest.approx(1/s)
        assert _charge(kernel.RESIDUAL, A, A ^ C, h, 2.) == pytest.approx(c)
        assert _charge(kernel.ANGLE, A, A ^ C, h, 2.) == pytest.approx(angle)
    assert residual/angle > 200


def test_angular_penalty_does_not_control_spurious_pairs_under_an_axis_signal():
    # N fixed pairs, one observation from each side of A in each pair.
    # Truth is Bernoulli(.3) on A=0 and Bernoulli(.7) on A=1. Each of the N
    # other columns marks one pair. Working p=.5 so h=.25 throughout.
    N = 512
    p = .3
    rho = 1-2/N
    tau = 2*log(5*N)
    # L = successes on side 1 minus successes on side 0. If one pair has
    # labels (1,0), toggling it changes L to L+2 and preserves both masses.
    # Both sides of the comparison have the same shrinkage c.
    least = next(l for l in range(N+1) if 8*(l+1)/N > tau*sqrt(1-rho*rho))
    assert 8*least/N <= tau*sqrt(1-rho*rho)
    # No independence between L and the event of a reversed pair is needed.
    # L+N is binomial(2N, 1-p), and all N reversed-pair events are independent.
    lower = 1 - binom.cdf(N+least-1, 2*N, 1-p) - (1-p*p)**N
    assert lower > .9999
    # Even the best marker alone cannot win the initial axis competition.
    # |T_marker| <= 2 and its mass is (N-1)/(2N).
    ridge = 3.
    assert (.5*least)**2/(N/8+ridge) > 4/((N-1)/(2*N)+ridge)
    # For the population gradients every XOR is strictly worse than A.
    assert (rho*rho-1) * (N*(1-2*p)/2)**2/(N/8+ridge) < 0

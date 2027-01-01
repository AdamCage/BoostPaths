"""Numerical checks of equations (5)–(8) in research/profile265/theory.md.

All systems are small frozen quadratics. No model fitting or data files.
"""
import numpy as np
import pytest
from scipy.optimize import brentq, root


def _check(K, rhs, levels, starts, tau):
    """Compare sequential profiling with a dense simultaneous solve in (u,d)."""
    D, c, A = K.diagonal()[:-1], K[-1, :-1], K[-1, -1]
    np.testing.assert_allclose(K[:-1, :-1], np.diag(D), atol=1.e-12)
    M = np.diag(D)-np.outer(c, c)/A
    P = (c/D) @ c/A
    assert 0. <= P < 1.
    # Each field penalty uses the sum of its local squares, excluding cross-level terms.
    metrics = np.zeros((len(starts), len(rhs), len(rhs)))
    for sl, f in levels:
        metrics[f, sl, sl] = M[sl, sl]

    def full(point):
        """Value, half-gradient and its Jacobian before eliminating the scalar."""
        value = (2*rhs-K @ point) @ point
        score, derivative = rhs-K @ point, -K
        if tau:
            for h, W in zip(starts, metrics, strict=True):
                v = W @ point
                R = np.sqrt(h*h+point @ v)
                value -= 2*tau*(R-h)
                score -= tau*v/R
                derivative -= tau*(W/R-np.outer(v, v)/R**3)
        return value, score, derivative

    point = np.zeros_like(rhs)
    u = point[:-1]
    u[0] = rhs[0]/D[0]
    point[-1] = (rhs[-1]-c @ u)/A
    gain = lower = D[0]*u[0]**2 + A*point[-1]**2
    radii = np.array(starts, dtype=float)
    snapshots = []
    for sl, f in levels:
        ell = rhs[sl]-c[sl]*point[-1]
        base = (ell/D[sl]) @ ell
        mixed = (ell/D[sl]) @ c[sl]
        coupling = (c[sl]/D[sl]) @ c[sl]
        Q = base+mixed**2/(A-coupling)
        assert base <= Q <= base/(1-coupling/A)+1.e-12
        h = radii[f]
        a = np.sqrt(Q)
        r = brentq(lambda z: z+tau*z/np.hypot(h, z)-a, 0., a, xtol=1.e-14) if tau and a else a
        if a:
            u[sl] = (r/a)*(ell+c[sl]*mixed/(A-coupling))/D[sl]
        point[-1] = (rhs[-1]-c @ u)/A
        radii[f] = np.hypot(h, r)
        snapshots.append((point[-1], radii[f]))
        lower += r*r
        gain += 2*a*r-r*r-2*tau*(radii[f]-h)

    value, gradient, _ = full(point)
    assert value == pytest.approx(gain, abs=1.e-10, rel=1.e-11)
    assert lower <= value+1.e-10
    lag, history = np.zeros_like(u), np.zeros_like(u)
    lag[0] = -c[0]*point[-1]
    for (sl, f), (d, R) in zip(levels, snapshots, strict=True):
        lag[sl] = c[sl]*(d-point[-1])
        if tau:
            history[sl] = tau*(1/R-1/radii[f])*(M[sl, sl] @ u[sl])
    e = lag+history
    np.testing.assert_allclose(np.r_[e, 0.], gradient, atol=1.e-11, rtol=1.e-11)
    certificate = e @ (e/D) + ((e/D) @ c)**2/(A-(c/D) @ c)
    dense = gradient @ np.linalg.solve(K, gradient)
    assert certificate == pytest.approx(dense, abs=1.e-10, rel=1.e-11)

    joint = np.linalg.solve(K, rhs)
    if tau:
        # Solve the full nonlinear stationarity system independently of the sweep.
        joint = root(lambda x: full(x)[1:], joint, jac=True, tol=1.e-12).x
    optimum, score, _ = full(joint)
    # Strong concavity controls the remaining numerical optimization error.
    unresolved = score @ np.linalg.solve(K, score)
    assert unresolved < 1.e-16
    assert value <= optimum+1.e-10
    assert optimum+unresolved <= value+certificate+1.e-10
    if not tau:
        assert optimum-value == pytest.approx(certificate, abs=1.e-10)
    kappa = tau/(4*min(starts)) if tau else 0.
    assert lag @ (lag/D) <= P*value+1.e-10
    assert history @ (history/D) <= kappa**2*value+1.e-10
    factor = (1-P)/(1+2*kappa*np.sqrt(P)+kappa**2)
    assert factor*(optimum+unresolved) <= value+1.e-10
    return point, joint, value, optimum, certificate, P


@pytest.mark.parametrize("tau", [0., .3])
def test_frozen_trees_with_repeated_fields(tau):
    rng = np.random.default_rng(265061)
    levels = [(slice(1, 2), 0), (slice(2, 4), 1), (slice(4, 8), 0), (slice(8, 16), 1)]
    for _ in range(12):
        # Nested binary partitions give 1, 2, 4, 8 eligible parents in successive levels.
        leaf = np.repeat(np.arange(16), rng.integers(3, 10, 16))
        p = rng.uniform(.03, .97, len(leaf))
        h, g = p*(1-p)+.01, rng.binomial(1, p)-p
        X = np.zeros((len(leaf), 16))
        X[:, 0] = 1.
        for depth, (sl, _) in enumerate(levels):
            parent = leaf >> (4-depth)
            right = (leaf >> (3-depth)) % 2
            for j in range(2**depth):
                rows = parent == j
                X[rows, sl.start+j] = right[rows]-np.average(right[rows], weights=h[rows])
        B = X @ rng.normal(size=16) + rng.normal(size=len(leaf))
        design = np.column_stack((X, B))
        ridge = rng.uniform(.05, 2.)
        K = design.T @ (h[:, None]*design)+np.diag([ridge]*16+[4.])
        starts = [2*tau, 3*tau]
        result = _check(K, design.T @ g, levels, starts, tau)
        assert 1-result[-1] >= 4/K[-1, -1]-1.e-12
        # Rescaling the signal and its ridge together preserves the fitted increment.
        scale = np.r_[np.ones(16), -2.]
        transformed = _check(K*np.outer(scale, scale), scale*(design.T @ g), levels, starts, tau)
        np.testing.assert_allclose(result[0], scale*transformed[0], atol=1.e-11)
        np.testing.assert_allclose(result[2:], transformed[2:], atol=1.e-11)


def test_exact_gap_from_committing_a_level_even_with_orthogonal_root():
    # Each cell 00,01,10,11 has four rows, with 1,1,2,4 positives respectively.
    # Only the right child takes the second split.
    first, second = np.repeat([[0., 0.], [0., 1.], [1., 0.], [1., 1.]], 4, axis=0).T
    y = np.concatenate([np.arange(4) < n for n in (1, 1, 2, 4)])
    x1, x2 = first-.5, first*(second-.5)
    design = np.column_stack((np.ones(16), x1, x2, x1+x2))
    K = design.T @ design/4 + np.diag([1., 1., 1., 4.])
    assert K[0, -1] == 0.
    levels = [(slice(1, 2), 0), (slice(2, 3), 1)]
    seq, joint, value, optimum, certificate, _ = _check(K, design.T @ (y-.5), levels, [0., 0.], 0.)
    np.testing.assert_allclose(seq, [0., 4/5, 11/20, 7/20])
    np.testing.assert_allclose(joint, [0., 24/29, 16/29, 10/29])
    np.testing.assert_allclose([value, optimum, certificate], [81/25, 94/29, 1/725])


def test_sharp_root_only_limit_for_centered_signal():
    ratios = []
    for n in (4, 16, 128, 4096, 65536):
        # Two blocks of n rows. B is +1 and -1, p is 1/2 and 1/n.
        # Positive counts n/2+1 and zero give opposite gradient sums.
        left, right = n/4, 1-1/n
        K = np.array([[left+right+1, left-right], [left-right, left+right+4]])
        _, _, value, optimum, _, P = _check(K, np.array([0., 2.]), [], [], 0.)
        assert value/optimum == pytest.approx(1-P, abs=1.e-12)
        ratios.append(value/optimum)
    assert ratios[0] > .99 and ratios[-1] < .001
    assert np.all(np.diff(ratios) < 0.)


def test_zero_coupling_and_zero_offers():
    K = np.diag([4., 1.5, 2., 4.])
    levels = [(slice(1, 2), 0), (slice(2, 3), 0)]
    for rhs, tau in ((np.array([2., 1., -3., 0.]), 0.), (np.zeros(4), .3)):
        seq, joint, _, _, certificate, P = _check(K, rhs, levels, [2*tau], tau)
        assert P == certificate == 0.
        np.testing.assert_allclose(seq, joint, atol=1.e-13)


def test_history_alone_can_prevent_joint_optimality():
    K, rhs = np.eye(4), np.array([0., .6, 3., 0.])
    repeated = [(slice(1, 2), 0), (slice(2, 3), 0)]
    seq, joint, value, optimum, certificate, P = _check(K, rhs, repeated, [.6], .3)
    assert P == 0. and seq[1] < joint[1]
    assert 0. < optimum-value < certificate
    # The joint radial solution shrinks the two offers by the same fraction.
    assert joint[1]/rhs[1] == pytest.approx(joint[2]/rhs[2])
    separate = [(slice(1, 2), 0), (slice(2, 3), 1)]
    seq, joint, _, _, certificate, _ = _check(K, rhs, separate, [.6, .6], .3)
    assert certificate == 0.
    np.testing.assert_allclose(seq, joint, atol=1.e-12)

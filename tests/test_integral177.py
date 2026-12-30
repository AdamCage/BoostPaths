"""Direct Gaussian integrals over every gate pattern of a tiny 2 x 3 x 2 tree.

This oracle does not call the kernel's contrast or message routines. Each
candidate uses one dense system with all selected contrasts and the intercept.
"""
from itertools import product
from math import fsum, log

import numpy as np
import pytest

from boostpaths.subtree_kernel import integrate


FANOUT = (2, 3, 2)
LEAVES = list(product(*(range(b) for b in FANOUT)))
PREFIXES = [prefix for depth in range(len(FANOUT))
            for prefix in product(*(range(b) for b in FANOUT[:depth]))]


def _bases(ids, h):
    """Use one independent SVD for each occupied sibling set on the full tree."""
    result = {}
    for prefix in PREFIXES:
        depth = len(prefix)
        child = np.array([[float(leaf[:depth+1] == (*prefix, j))
                           for j in range(FANOUT[depth])] for leaf in LEAVES])
        mass = h @ child[ids]
        if np.count_nonzero(mass) >= 2:
            _, _, vh = np.linalg.svd(mass[None, :], full_matrices=True)
            result[prefix] = child @ vh[1:].T
    return result


def _patterns(bases, prior, nested):
    # Enumerate binary subsets, forbidding every selected descendant of a
    # closed gate in the nested case. An unreachable gate incurs no prior cost.
    for bits in product([False, True], repeat=len(bases)):
        opened = dict(zip(bases, bits, strict=True))
        reached = {p: not nested or all(opened.get(p[:i], True) for i in range(len(p)))
                   for p in PREFIXES}
        if any(opened[p] and not reached[p] for p in bases):
            continue
        retained = [reached[p] and opened.get(p, True) for p in PREFIXES]
        weight = np.prod([prior if flag else 1-prior for p, flag in opened.items()
                          if reached[p]])
        yield retained, weight


def _joint(design, ids, g, h, ridge, power):
    """Integrate against an isotropic normal prior on the joint coefficients."""
    x = design[ids]
    dim = design.shape[1]
    precision = ridge*np.eye(dim) + power*x.T @ (h[:, None]*x)
    natural = power*x.T @ g
    sign, logdet = np.linalg.slogdet(precision)
    assert sign == 1
    posterior = np.linalg.solve(precision, natural)
    log_integral = (natural @ posterior + dim*log(ridge) - logdet)/2
    return design @ posterior, log_integral


def _average(ids, g, h, ridge, power, prior, nested):
    bases = _bases(ids, h)
    intercept = np.ones((len(LEAVES), 1))
    # The kernel reports evidence relative to the intercept-only fit.
    _, baseline = _joint(intercept, ids, g, h, ridge, power)
    patterns = list(_patterns(bases, prior, nested))
    assert fsum(prob for _, prob in patterns) == pytest.approx(1., abs=2e-14, rel=0.)
    if len(bases) == len(PREFIXES):
        assert len(patterns) == (82 if nested else 512)
    logits, log_mass, retained = [], [], []
    for gates, prob in patterns:
        columns = [bases[p] for p, keep in zip(PREFIXES, gates, strict=True) if keep and p in bases]
        design = np.hstack([intercept, *columns])
        values, evidence = _joint(design, ids, g, h, ridge, power)
        logits.append(values)
        log_mass.append(log(prob) + evidence - baseline)
        retained.append(gates)
    logz = np.logaddexp.reduce(log_mass)
    weights = np.exp(log_mass - logz)
    return (weights @ np.asarray(logits), weights @ np.asarray(retained),
            np.array([p in bases for p in PREFIXES]), logz)


def _assert_integral(ids, g, h, ridge, power, prior, nested):
    expected = _average(ids, g, h, ridge, power, prior, nested)
    step, retain, active, logz = integrate(ids, np.array(FANOUT, dtype=np.int64),
                                           g, h, ridge, power, prior, nested)
    assert step.shape == (12,) and retain.shape == active.shape == (9,)
    np.testing.assert_array_equal(active, expected[2])
    np.testing.assert_allclose(step, expected[0], rtol=2e-11, atol=2e-12)
    np.testing.assert_allclose(retain, expected[1], rtol=2e-11, atol=2e-12)
    assert np.isfinite(logz) and logz == pytest.approx(expected[3], rel=2e-11, abs=2e-12)
    assert np.all((retain >= 0) & (retain <= 1))
    return step, retain, active, logz


@pytest.mark.parametrize("nested", [False, True], ids=["local", "nested"])
@pytest.mark.parametrize("ridge,power,prior", [
    (1., 1., .5), (.071, .37, .82), (3.4, .001, .01), (.14, .99, 1.-1e-7)])
def test_all_gates_joint_dense_integral(nested, ridge, power, prior):
    rng = np.random.default_rng(177019)
    ids = rng.permutation(np.r_[np.arange(12), rng.integers(12, size=47)])
    p = rng.uniform(.002, .998, size=len(ids))
    g = rng.integers(2, size=len(ids)) - p
    h = p*(1-p)
    _, _, active, _ = _assert_integral(ids, g, h, ridge, power, prior, nested)
    assert active.all()


@pytest.mark.parametrize("nested", [False, True], ids=["local", "nested"])
@pytest.mark.parametrize("addresses", [
    [2, 2, 3, 6, 6, 8, 9],  # Single occupied child at prefix (0,), active grandchild.
    [0, 0, 1, 3, 5, 5],     # The root must transparently forward its descendants.
    [2, 3, 8, 8, 9, 9],     # Two transparent middle nodes on either side of the root.
    [1, 1, 2, 2, 6, 11],    # Two active ternary nodes with interior/edge holes.
    [9, 9, 9],              # Common intercept only, all other leaves unobserved.
])
def test_holes_and_single_child_are_not_charged(nested, addresses):
    ids = np.asarray(addresses, dtype=np.int64)
    g = np.linspace(-.8, .4, len(ids))
    h = np.geomspace(1e-6, .25, len(ids))
    ridge, power, prior = .83, .67, .21
    step, retain, active, logz = _assert_integral(ids, g, h, ridge, power, prior, nested)
    for i, prefix in enumerate(PREFIXES):
        if not active[i]:
            # Inactive gates always propagate the reach probability, even
            # when all descendants of this address have zero observations.
            reach = retain[PREFIXES.index(prefix[:-1])] if nested and prefix else 1.
            assert retain[i] == pytest.approx(reach, abs=1e-14)
    if len(set(ids)) == 1:
        np.testing.assert_allclose(step, power*g.sum()/(ridge+power*h.sum()), atol=1e-15)
        assert not active.any() and logz == 0.


def test_deep_evidence_reaches_the_root_only_when_nested():
    ids = np.repeat(np.arange(12), 8)
    g = np.tile(np.repeat([-0.5, 0.5], 8), 6)
    h = np.full(len(ids), .25)
    local, nested = [_assert_integral(ids, g, h, .4, 1., .2, flag) for flag in (False, True)]
    assert local[1][0] < .2 < nested[1][0]
    assert nested[1][0] > .99
    assert np.max(np.abs(local[0]-nested[0])) > 1e-6

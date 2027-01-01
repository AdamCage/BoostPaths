"""Direct product inversion and finite-outcome checks for SieveBoost penalties."""
from itertools import product
from math import exp, fsum, hypot, log, prod, sqrt

import numpy as np
import pytest
from scipy.optimize import brentq
from scipy.special import expit

from boostpaths.sieve_paths.bounds import penalties
from boostpaths.sieve_paths.gate import solve


def _direct(f, d, y, groups, alpha, m):
    """Evaluate the defining product on the original scale, solving for mu."""
    r, u, v = [], [], []
    for g in sorted(set(groups)):
        rows = np.flatnonzero(groups == g)
        r.append(fsum(abs(d[i]) for i in rows))
        u.append(fsum(abs(d[i]) for i in rows if (d[i] >= 0) == y[i]))
        v.append(fsum(abs(d[i])/(1+exp(-f[i] if d[i] >= 0 else f[i])) for i in rows))
    size = hypot(*r)
    if not size:
        return 0., 0.
    target = 2*m/alpha
    terms = []
    for power in range(-3, 6):
        rate = 2.**power*sqrt(8*log(target))/size
        q = [min(z, .9/rate) for z in v]
        capital = prod(1+rate*(a-b) for a, b in zip(u, q))
        terms.append((rate, fsum(q), capital))

    def e(mu):
        return fsum(capital*exp(rate*(center-mu)) for rate, center, capital in terms)/len(terms)

    lower = 0. if e(0.) <= target else brentq(lambda z: e(z)-target, 0., fsum(u))
    return size*sqrt(.5*log(target)), fsum(u)-lower


def test_direct_inversion_with_repeated_and_unequal_groups():
    rng = np.random.default_rng(259011)
    f = rng.normal(-1., 1., 72)
    d = rng.normal(size=(len(f), 4))
    d[:, 2] = 0.
    groups = rng.integers(3, 27, len(f))*100000000
    y = d[:, 0] > 0
    c, h, b = penalties(f, d, y, groups, .1)
    expected = [_direct(f, v, y, groups, .1, d.shape[1]) for v in d.T]
    np.testing.assert_allclose(np.column_stack((h, b)), expected, atol=1e-11, rtol=1e-12)
    assert 0 < b[0] < np.maximum(0., d[:, 0]).sum()+np.maximum(0., -d[:, 0]).sum()
    np.testing.assert_array_equal(c, np.minimum(h, b))
    assert c[2] == h[2] == b[2] == 0.


def test_nonnegative_cap_and_both_charges_can_win():
    n = 2000
    y = np.arange(n) < 30
    d = np.column_stack((np.ones(n), -np.ones(n), 1.-2.*y))
    c, h, b = penalties(np.full(n, -6.), d, y, np.arange(n), .05)
    assert 0 < c[0] == b[0] < 30 < h[0]
    assert c[2] == b[2] == 0. < h[2]
    y = np.arange(n) % 2
    c, h, b = penalties(np.zeros(n), np.ones((n, 1)), y, np.arange(n), .05)
    assert 0 < c[0] == h[0] < b[0]


def test_full_dependence_within_groups_and_joint_adaptive_choice():
    # Each independent bit controls three rows. The three responses can
    # never agree. Their weighted signed contributions align exactly.
    groups = np.repeat(np.arange(9), 3)
    signs = np.tile([1., -1., 1.], 9)
    d = np.column_stack((np.tile([.25, -.25, .5], 9), -.3*signs))
    f = signs*(-1.5)
    prob = np.linspace(.08, .20, 9)
    truth = np.where(signs > 0, prob[groups], 1.-prob[groups])
    alpha = .25
    bad = harm = 0.
    grid = np.array(list(product([0., .25, 1.], repeat=2)))
    changes = d @ grid.T
    offset = (np.logaddexp(0., f[:, None]+changes) - np.logaddexp(0., f[:, None])).sum(0)
    true_gain = truth @ changes - offset
    for bits in product([0, 1], repeat=9):
        mass = prod(np.where(bits, prob, 1.-prob))
        y = np.asarray(bits)[groups] == (signs > 0)
        c, h, _ = penalties(f, d, y, groups, alpha)
        assert h[0] == pytest.approx(3.*sqrt(.5*log(4/alpha)))
        bound = y @ changes - offset - grid @ c
        bad += mass * np.any(bound > true_gain + 1e-12)
        harm += mass * (true_gain[bound.argmax()] < -1e-12)
    assert 0 < bad <= alpha
    assert harm <= bad


def test_two_half_adaptive_dictionaries_and_removal_bound_by_enumeration():
    # One bit per independent group, opposite labels within each group.
    # Half A's pilot determines half B's dictionary and conversely.
    group = np.repeat(np.arange(8), 2)
    orient = np.tile([1., -1.], 8)
    prob = np.linspace(.035, .105, 8)
    target = np.where(orient > 0, prob[group], 1.-prob[group])
    total_alpha = .1
    missed = harmed = selected = mass_sum = 0.
    for bits in product([0, 1], repeat=8):
        z = np.asarray(bits)
        weight = prod(np.where(z, prob, 1.-prob))
        mass_sum += weight
        y = z[group] == (orient > 0)
        f, d, charges = np.empty(len(y)), np.empty((len(y), 2)), np.zeros(2)
        for half in (0, 1):
            held = group // 4 == half
            other = z[np.arange(8) // 4 != half]
            f[held] = orient[held] * (-1.6 + .4*other.mean())
            d[held, 0] = orient[held] * (.5 + .25*other.sum())
            d[held, 1] = orient[held] * np.repeat(.25 - other, 2)
            charges += penalties(f[held], d[held], y[held], group[held], total_alpha/2)[0]
        beta, value, gap = solve(f, d, y, charges)
        selected += weight * np.any(beta > 0)
        gradient = d.T @ (y - expit(f+d @ beta)) - charges
        assert gap == pytest.approx((np.maximum(gradient, 0.)-gradient*beta).sum(), abs=1.e-12)
        failure = np.any(d.T @ (y-target) > charges + 1.e-12)
        missed += weight * failure
        # Compare with every subset deletion and one simultaneous partial reduction.
        vectors = beta * np.array([[1., 1.], [1., 0.], [0., 1.], [0., 0.], [.7, .4]])
        changes = d @ vectors.T
        offset = (np.logaddexp(0., f[:, None]+changes)-np.logaddexp(0., f[:, None])).sum(0)
        true_gain = target @ changes - offset
        bound = y @ changes - offset - vectors @ charges
        assert value == pytest.approx(bound[0], abs=1.e-12)
        assert (bound[0]-bound).min() >= -gap - 1.e-12
        if not failure:
            assert np.all(true_gain[0]-true_gain >= bound[0]-bound-1.e-12)
        harmed += weight * np.any(true_gain[0]-true_gain < -gap-1.e-12)
    assert mass_sum == pytest.approx(1.)
    assert 0 < selected and 0 < missed <= total_alpha
    assert harmed <= missed


def test_rare_labels_example_changes_if_groups_are_larger():
    y = np.arange(2000) < 30
    base = np.full(len(y), -6.)
    d = np.ones((len(y), 1))
    c, h, b = penalties(base, d, y, np.arange(len(y)), .05)
    assert h[0] == pytest.approx(60.73614619)
    assert c[0] == b[0] == pytest.approx(14.63544973)
    gain = (np.logaddexp(0., base)-np.logaddexp(0., base+1.)+y).sum()
    assert gain-c[0] == pytest.approx(6.88522356)
    grouped = penalties(base, d, y, np.arange(len(y))//10, .05)[0]
    assert grouped[0] == pytest.approx(27.97494518)
    assert solve(base, d, y, grouped)[0][0] == 0.


def test_units_complement_relabeling_and_group_weight_homogeneity():
    rng = np.random.default_rng(259012)
    f, d = rng.normal(size=50), rng.normal(size=(50, 3))
    f[:2] = [1.e6, -1.e6]
    y = rng.integers(0, 2, len(f))
    groups = np.arange(len(f)) // 3
    scale = np.array([1.e-190, 1., 1.e190])
    p = rng.permutation(len(f))
    expected = penalties(f, d, y, groups, .01)
    actual = penalties(-f[p], -d[p]*scale, 1-y[p], (200-groups)[p], .01)
    repeated = penalties(*[np.repeat(z, 5, axis=0) for z in (f, d, y, groups)], .01)
    for a, b, c in zip(expected, actual, repeated):
        np.testing.assert_allclose(a, b/scale, rtol=1e-13)
        np.testing.assert_allclose(a, c/5, rtol=1e-13)


def test_empty_dictionary_and_input_checks():
    for v in penalties([0.], np.empty((1, 0)), [1], [1], .05):
        assert v.shape == (0,)
    args = [[0.], [[1.]], [1], [1], .05]
    for i, bad in [(0, [np.inf]), (0, [[0.]]), (1, [[np.nan]]), (1, [1.]), (1, [[1.], [1.]]),
                   (2, [2]), (2, [[1]]), (3, [0.2]), (3, [0, 1]), (4, 0.), (4, 1.), (4, np.nan)]:
        with pytest.raises(ValueError):
            penalties(*args[:i], bad, *args[i+1:])

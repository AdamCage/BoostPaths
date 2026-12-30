"""Check the two orders of the fixed-level exchange game without fitting trees."""
from itertools import product
from math import fsum

import numpy as np
import pytest

from boostpaths.cycle_paths import kernel
from research.gate252 import proof


def _rounding_mixture(s):
    """Round successive cumulative magnitudes using a single uniform offset.

    Integrate over the offset exactly between its breakpoints. Each atom uses
    floor or ceil of the total mass, preserving the common integer budget.
    """
    ends = np.r_[0., np.cumsum(np.abs(s))]
    points = sorted({0., 1., *(-ends % 1.)})
    for left, right in zip(points, points[1:]):
        if right-left > 1.e-13:
            move = np.sign(s)*np.diff(np.floor(ends+(left+right)/2))
            yield right-left, tuple(move.astype(int))


def _face_bound(weights, budget):
    """Maximize sum w*f*(1-f) by scanning supports, including the empty one."""
    best = 0.
    for mask in range(1, 1 << len(weights)):
        w = [v for j, v in enumerate(weights) if mask & (1 << j)]
        # Solve the equality constraint on this face unless the center fits.
        multiplier = max(0, len(w)-2*budget)/fsum(1./v for v in w)
        f = [(.5-.5*multiplier/v) for v in w]
        if min(f) >= -1.e-13:
            best = max(best, fsum(v*a*(1-a) for v, a in zip(w, f)))
    return best


def _certify(rows, k, budget):
    """Exhaust integer attacks and prove both bounds on the committed value."""
    work = np.full((len(rows), 9), np.nan)
    work[:, 2:6] = np.asarray(rows, float).reshape(-1, 4)
    worst, clean, spent, price, top, clips = kernel.solve(work, float(k), budget)
    result, jumps = proof.oracle(rows, k, budget)
    z, d, lo, hi, b, s, available = work[:, 2:].T
    np.testing.assert_allclose(b, jumps, atol=1.e-11, rtol=1.e-11)
    np.testing.assert_array_equal(available, np.where(z*k > 0, -lo, hi))
    assert clips == np.count_nonzero(np.abs(s) > 1.e-10)
    assert top == pytest.approx(max(np.abs(k*b), default=0.))
    assert 0. <= price and abs(price*(budget-spent)) < 1.e-9
    for move, limit, jump in zip(np.abs(s), available, b):
        if move < limit-1.e-10:
            assert abs(k*jump) <= price+1.e-10
        if move > 1.e-10:
            assert abs(k*jump) >= price-1.e-10
    assert spent == pytest.approx(np.abs(s).sum(), abs=1.e-11)
    assert spent <= budget+1.e-11

    attacks = [a for a in product(*(range(int(l), int(h)+1) for l, h in zip(lo, hi)))
               if sum(map(abs, a)) <= budget]
    changed = z+k*np.array(attacks, float)
    # Keep b fixed for one game. Optimize it separately at every integer
    # attack for the opposite order of play.
    payoff = ((2*changed-d*b)*b).sum(axis=1)
    after_refit = (changed**2/d).sum(axis=1)
    nominal = (z*z/d).sum()
    tol = 2.e-11*(1+nominal)
    assert worst == pytest.approx(payoff.min(), abs=tol)
    assert clean == pytest.approx(payoff[attacks.index((0,)*len(rows))], abs=tol)
    assert -tol <= worst <= clean+tol and clean <= nominal+tol

    # A mixture of integer attacks bounds every possible choice of jumps
    # above by max_b E[payoff]. Equality certifies global optimality.
    mixed = np.zeros(len(rows))
    mass = 0.
    for prob, move in _rounding_mixture(s):
        assert move in attacks
        mixed += prob*np.array(move)
        mass += prob
        assert payoff[attacks.index(move)] == pytest.approx(worst, abs=tol)
    assert mass == pytest.approx(1., abs=1.e-11)
    np.testing.assert_allclose(mixed, s, atol=1.e-11, rtol=1.e-11)
    np.testing.assert_allclose(b, (z+k*mixed)/d, atol=tol, rtol=1.e-11)
    assert ((z+k*mixed)**2/d).sum() == pytest.approx(worst, abs=tol)

    integer = after_refit.min()
    bound = _face_bound(k*k/d, budget)
    assert -tol <= integer-worst <= bound+tol
    for name, value in dict(nominal=nominal, worst=worst, clean=clean, spent=spent,
                            integer=integer, gap=integer-worst, bound=bound).items():
        assert result[name] == pytest.approx(value, abs=tol)
    assert result["error"] <= tol
    return result, b


def test_bounds_are_exactly_the_physical_tables_with_both_margins_fixed():
    # All 6**4 combinations (n_cell, positives_cell) with n_cell <= 2.
    # Generate the feasible set solely from margin equalities and counts.
    def margins(p):
        a, b, c, d = p
        return a+b, c+d, a+c, b+d

    for n in product(range(3), repeat=4):
        classes = {}
        for p in product(*(range(v+1) for v in n)):
            classes.setdefault(margins(p), set()).add(p)
        for tables in classes.values():
            for p in tables:
                lo, hi = kernel.bounds(np.array(n, np.int64), np.array(p, np.int64))
                a, b, c, d = p
                assert {(a+s, b-s, c-s, d+s) for s in range(lo, hi+1)} == tables


@pytest.mark.parametrize("k", [1, -1, -2])
def test_random_small_games_with_all_signed_integer_attacks(k):
    rng = np.random.default_rng(252011+k)
    for _ in range(48):
        m = int(rng.integers(1, 6))
        z = rng.normal(0., 3., m)
        d = np.exp(rng.uniform(-2., 2., m))
        lo, hi = rng.integers(0, 3, size=(2, m))
        rows = list(zip(z, d, -lo, hi))
        for budget in (0, 1, 2, 3, 2*m+2):
            _certify(rows, k, budget)


@pytest.mark.parametrize("k", [1, -1, -2])
def test_physical_half_targets_attain_the_sharp_bound_for_every_budget(k):
    # Equal cell sizes q within a parent, positive counts (1,0,0,1).
    # H=q, constant logits zero, z=k/2, only moves -1 and 0.
    share = .5 if k == -2 else .25
    rows = [(k/2, .125+q*share*(1-share), -1, 0) for q in range(1, 8)]
    for budget in range(len(rows)+2):
        result, _ = _certify(rows, k, budget)
        assert result["integer"] == pytest.approx(result["nominal"])
        assert result["gap"] == pytest.approx(result["bound"], abs=1.e-11)
        if 2*budget >= len(rows):
            assert result["worst"] == pytest.approx(0., abs=1.e-15)
            assert result["spent"] == pytest.approx(len(rows)/2)


def test_two_parents_one_exchange_have_no_pure_saddle():
    # The committed jumps must insure both parents. Refitting after an
    # exchange can instead change the sign of only the affected jump.
    result, b = _certify([(.75, 1., -1, 0)]*2, 1, 1)
    np.testing.assert_allclose(b, [.25, .25])
    assert result["worst"] == pytest.approx(1/8)
    assert result["integer"] == pytest.approx(5/8)
    assert result["gap"] == pytest.approx(1/2)


@pytest.mark.parametrize("mask,k", [(1, 1), (2, -1), (4, -1), (8, 1),
                                     (6, -2), (10, 0), (12, 0)])
def test_logistic_shift_and_centered_gradient_with_row_specific_logits(mask, k):
    # Nonconstant logits, unequal cell sizes and a positive stabilizer. All
    # legal labels have the same total, so the parent intercept cancels.
    rng = np.random.default_rng(252012)
    n = np.array([4, 5, 6, 7])
    cells = np.repeat(np.arange(4), n)
    x = np.column_stack((cells//2, cells%2)).astype(np.uint8)
    flag = ((mask >> cells) & 1).astype(float)
    order = rng.permutation(len(x)).astype(np.int64)
    raw = rng.normal(size=len(x))*2.
    prob = 1./(1.+np.exp(-raw))
    h = prob*(1.-prob)+.07
    centered = flag-h.dot(flag)/h.sum()
    reg = .63
    jump = -.83
    delta = .17+centered*jump
    answers = {}
    for s in range(-2, 3):
        counts = np.array([2, 2, 3, 4])+s*np.array([1, -1, -1, 1])
        y = np.concatenate([np.arange(a) < b for a, b in zip(n, counts)]).astype(float)
        g = y-prob-.07*(raw+.4)
        out = np.zeros(9)
        out[:2] = g.sum(), h.sum()
        spread = kernel._extract(x, y, order, 0, len(x), 0, 0, 1, 0, mask, g, h, reg, 1, out)
        assert spread == pytest.approx(1./(1./np.bincount(cells, weights=h)).sum())
        np.testing.assert_allclose(out[2:6], [g.dot(centered), reg+h.dot(centered**2),
                                              -2-s, 2-s], atol=1.e-13)
        # Difference of actual logistic improvements, not a local expansion.
        before = np.logaddexp(0., (1.-2*y)*raw).sum()
        after = np.logaddexp(0., (1.-2*y)*(raw+delta)).sum()
        answers[s] = out[2], before-after
    for s, (z, improvement) in answers.items():
        assert z-answers[0][0] == pytest.approx(s*k, abs=1.e-12)
        assert improvement-answers[0][1] == pytest.approx(s*k*jump, abs=1.e-12)


@pytest.mark.parametrize("rows", [
    [],
    [(0., 1., -1, 1)],
    [(1., 1., 0, 2), (-2., .5, -2, 0), (3., .2, 0, 0)],
    [(3., 1., -1, 1), (-2., 1., 0, 2), (-2., 1., 0, 2)],
    [(4., .5, -1, 0), (1., 2., -2, 0), (-.5, 1., 0, 2)],
])
def test_empty_frozen_tied_and_saturated_faces(rows):
    for budget in (0, 1, 2, 5, 50):
        _certify(rows, 1, budget)


@pytest.mark.parametrize("row,k,budget", [
    ((0., 1., -1, 1), 0, 1),
    ((0., 1., -1, 1), -1, True),
    ((0., 1., -1, 1), 1, -1),
    ((0., 1., -.5, 1), -2, 1),
    ((0., 1., 1, 2), 1, 1),
    ((np.nan, 1., 0, 0), 1, 1),
    ((1., 0., 0, 0), -2, 1),
])
def test_oracle_rejects_invalid_games(row, k, budget):
    with pytest.raises(ValueError):
        proof.oracle([row], k, budget)
